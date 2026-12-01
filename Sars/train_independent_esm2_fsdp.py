#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Task4 independent evaluation — ESM2-650M full fine-tuning with 2-GPU FSDP.

Key properties
--------------
- Same frozen Task4 independent split as task4_independent_baselines_v1.
- Full ESM2-650M fine-tuning (no freezing / no LoRA).
- PyTorch FSDP FULL_SHARD: parameters, gradients, and optimizer states are sharded.
- Transformer-layer auto wrapping using EsmLayer.
- BF16 mixed precision on RTX 3090 when supported.
- Validation-best checkpoint selected by sequence-level ROC-AUC only.
- Sequence/profile thresholds selected on validation by Youden J only.
- Final independent test evaluated once after reloading the validation-best checkpoint.
- Profile score uses symmetric trimmed mean (default 5% each tail), matching frozen Task4 pipeline.
- No sklearn dependency.

Launch with torchrun, e.g.:
  CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
    task4_esm2_fsdp_v1.py --seed 42 --batch_size 8 --grad_accum 4 --eval_batch_size 16

Effective global batch = batch_size * world_size * grad_accum.
For 2 GPUs: 8 * 2 * 4 = 64.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import functools
import gc
import json
import math
import os
import random
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Subset

from torch.distributed.fsdp import (
    BackwardPrefetch,
    FullyShardedDataParallel as FSDP,
    FullStateDictConfig,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy


DEFAULT_DATA_DIR = "/HARD-DRIVE/GPJ/drugDiscovery/sars/datas/task4_independent_v1"
DEFAULT_OUT_DIR = "/HARD-DRIVE/GPJ/drugDiscovery/sars/results/task4_independent_baselines_v1"
EXPECTED_COUNTS = {"train": 20100, "val": 4603, "test": 5076}
EXPECTED_PROFILES = {"train": 148, "val": 32, "test": 40}


# ======================================================================================
# Utilities / reproducibility
# ======================================================================================

def rank0() -> bool:
    return (not dist.is_initialized()) or dist.get_rank() == 0


def rprint(*args, **kwargs):
    if rank0():
        print(*args, **kwargs, flush=True)


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_dist():
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank, dist.get_rank(), dist.get_world_size(), torch.device("cuda", local_rank)


def cleanup_dist():
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def gpu_mem_gb(device: torch.device) -> Tuple[float, float, float]:
    alloc = torch.cuda.memory_allocated(device) / 1024**3
    reserved = torch.cuda.memory_reserved(device) / 1024**3
    peak = torch.cuda.max_memory_allocated(device) / 1024**3
    return alloc, reserved, peak


# ======================================================================================
# Data
# ======================================================================================

def read_jsonl(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception as e:
                raise RuntimeError(f"Bad JSON at {path}:{line_no}: {e}") from e
    return rows


def disease_to_label(value) -> int:
    if value is None:
        return 0
    s = str(value).strip().lower()
    if s in {"", "none", "healthy", "health", "control", "0", "false", "negative"}:
        return 0
    if s in {"sars-cov-2", "sars_cov_2", "sarscov2", "covid", "covid-19", "1", "true", "positive"}:
        return 1
    return 1


def normalize_sequence(seq: str) -> str:
    seq = "".join(str(seq).split()).upper()
    if not seq:
        raise ValueError("Encountered empty sequence")
    return seq


def prepare_rows(rows: List[dict], split_name: str) -> List[dict]:
    out = []
    for i, r in enumerate(rows):
        for key in ["sequence", "Run", "Disease"]:
            if key not in r:
                raise KeyError(f"{split_name} row {i} has no '{key}' field")
        rr = dict(r)
        rr["sequence"] = normalize_sequence(rr["sequence"])
        rr["label"] = disease_to_label(rr["Disease"])
        rr["_index"] = i
        out.append(rr)
    return out


def validate_split(rows: List[dict], split_name: str, expected_n: int, expected_profiles: int) -> None:
    if len(rows) != expected_n:
        raise RuntimeError(f"{split_name}: expected {expected_n}, found {len(rows)}")
    runs = defaultdict(list)
    for r in rows:
        runs[str(r["Run"])].append(int(r["label"]))
    if len(runs) != expected_profiles:
        raise RuntimeError(f"{split_name}: expected {expected_profiles} profiles, found {len(runs)}")
    bad = [k for k, ys in runs.items() if len(set(ys)) != 1]
    if bad:
        raise RuntimeError(f"{split_name}: inconsistent labels inside Runs: {bad[:5]}")
    counts = Counter(int(r["label"]) for r in rows)
    rprint(f"[{split_name}] sequences={len(rows)} profiles={len(runs)} label0={counts.get(0,0)} label1={counts.get(1,0)}")


class Task4Dataset(Dataset):
    def __init__(self, rows: List[dict]):
        self.rows = rows
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, idx):
        r = self.rows[idx]
        return r["sequence"], int(r["label"]), idx


def collate_records(batch):
    seqs = [x[0] for x in batch]
    labels = torch.tensor([x[1] for x in batch], dtype=torch.long)
    idxs = [x[2] for x in batch]
    return seqs, labels, idxs


def make_train_loader(rows, batch_size, seed, num_workers, rank, world_size):
    ds = Task4Dataset(rows)
    sampler = DistributedSampler(
        ds,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=seed,
        drop_last=False,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_records,
        drop_last=False,
        persistent_workers=(num_workers > 0),
    )
    return loader, sampler


def make_eval_loader(rows, batch_size, num_workers, rank, world_size):
    # Avoid DistributedSampler padding/duplication in evaluation.
    indices = list(range(rank, len(rows), world_size))
    subset = Subset(Task4Dataset(rows), indices)
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_records,
        drop_last=False,
        persistent_workers=(num_workers > 0),
    )


# ======================================================================================
# Metrics
# ======================================================================================

def _average_ranks(values: np.ndarray) -> np.ndarray:
    n = len(values)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        v = values[order[i]]
        while j < n and values[order[j]] == v:
            j += 1
        ranks[order[i:j]] = ((i + 1) + j) / 2.0
        i = j
    return ranks


def roc_auc_binary(y_true, y_score) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos = y == 1
    neg = y == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _average_ranks(s)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision_binary(y_true, y_score) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys == 1)
    ranks = np.arange(1, len(ys) + 1, dtype=np.float64)
    precision = tp / ranks
    return float(precision[ys == 1].sum() / n_pos)


def confusion_at_threshold(y_true, y_score, threshold):
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pred = (s >= threshold).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return tp, tn, fp, fn


def select_youden_threshold(y_true, y_score) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    thresholds = np.unique(s)
    if len(thresholds) == 0:
        return 0.5
    candidates = np.concatenate(([np.nextafter(thresholds.max(), np.inf)], thresholds[::-1]))
    best_thr, best_j = 0.5, -np.inf
    for thr in candidates:
        tp, tn, fp, fn = confusion_at_threshold(y, s, float(thr))
        tpr = tp / (tp + fn) if (tp + fn) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        j = tpr - fpr
        if j > best_j:
            best_j, best_thr = j, float(thr)
    return best_thr


def compute_metrics(y_true, y_score, threshold) -> dict:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    tp, tn, fp, fn = confusion_at_threshold(y, s, threshold)
    n = len(y)
    accuracy = (tp + tn) / n if n else float("nan")
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn - fp * fn) / denom) if denom else 0.0
    return {
        "roc_auc": roc_auc_binary(y, s),
        "pr_auc": average_precision_binary(y, s),
        "accuracy": float(accuracy),
        "f1": float(f1),
        "mcc": float(mcc),
        "threshold": float(threshold),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def trimmed_mean(values: Sequence[float], trim_fraction: float) -> float:
    x = np.sort(np.asarray(values, dtype=np.float64))
    if len(x) == 0:
        return float("nan")
    k = int(math.floor(len(x) * trim_fraction))
    if 2 * k >= len(x):
        k = 0
    return float(x[k:len(x)-k].mean() if k > 0 else x.mean())


def aggregate_profiles(rows: List[dict], probs: Sequence[float], trim_fraction: float) -> List[dict]:
    by_run = {}
    for r, p in zip(rows, probs):
        run = str(r["Run"])
        y = int(r["label"])
        if run not in by_run:
            by_run[run] = {"Run": run, "Disease": r.get("Disease", ""), "label": y, "probs": []}
        elif by_run[run]["label"] != y:
            raise RuntimeError(f"Conflicting labels within Run={run}")
        by_run[run]["probs"].append(float(p))
    out = []
    for run in sorted(by_run):
        item = by_run[run]
        out.append({
            "Run": run,
            "Disease": item["Disease"],
            "label": int(item["label"]),
            "n_sequences": len(item["probs"]),
            "prob": trimmed_mean(item["probs"], trim_fraction),
        })
    return out


def save_sequence_predictions(path, rows, probs, threshold):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["index", "Run", "Author", "Subject", "Disease", "label", "prob", "pred", "sequence"])
        for i, (r, p) in enumerate(zip(rows, probs)):
            w.writerow([i, r.get("Run", ""), r.get("Author", ""), r.get("Subject", ""), r.get("Disease", ""),
                        int(r["label"]), f"{float(p):.10f}", int(float(p) >= threshold), r["sequence"]])


def save_profile_predictions(path, profile_rows, threshold):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Run", "Disease", "label", "n_sequences", "prob", "pred"])
        for r in profile_rows:
            w.writerow([r["Run"], r["Disease"], int(r["label"]), int(r["n_sequences"]),
                        f"{float(r['prob']):.10f}", int(float(r["prob"]) >= threshold)])


# ======================================================================================
# Model
# ======================================================================================

def discover_esm2_path(user_path: str | None) -> str:
    candidates = []
    if user_path:
        candidates.append(user_path)
    if os.environ.get("ESM2_PATH"):
        candidates.append(os.environ["ESM2_PATH"])
    candidates.extend([
        "/HARD-DRIVE/GPJ/drugDiscovery/LLMModels/esm2_t33_650M_UR50D",
    ])
    for p in candidates:
        if p and os.path.isdir(p) and os.path.isfile(os.path.join(p, "config.json")):
            return p
    raise FileNotFoundError("Could not locate local ESM2-650M; pass --esm2_path")


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(hidden.dtype)
    denom = m.sum(dim=1, keepdim=True).clamp_min(1.0)
    return (hidden * m.unsqueeze(-1)).sum(dim=1) / denom


class ESM2Classifier(nn.Module):
    def __init__(self, model_path: str, max_length: int = 512, gradient_checkpointing: bool = False):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        if rank0():
            print(f"[ESM2] loading from: {model_path}", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.encoder = AutoModel.from_pretrained(model_path, local_files_only=True)
        if gradient_checkpointing:
            if hasattr(self.encoder, "gradient_checkpointing_enable"):
                try:
                    self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                except TypeError:
                    self.encoder.gradient_checkpointing_enable()
                if rank0():
                    print("[ESM2] gradient checkpointing: ENABLED", flush=True)
            else:
                raise RuntimeError("ESM2 model does not support gradient checkpointing")
        if hasattr(self.encoder.config, "use_cache"):
            self.encoder.config.use_cache = False
        self.hidden_size = int(self.encoder.config.hidden_size)
        self.classifier = nn.Linear(self.hidden_size, 2)
        self.max_length = int(max_length)

    def forward(self, seqs: List[str]) -> torch.Tensor:
        device = next(self.parameters()).device
        batch = self.tokenizer(
            seqs,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
            return_special_tokens_mask=True,
        )
        special = batch.pop("special_tokens_mask").to(device)
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        out = self.encoder(**batch)
        hidden = out.last_hidden_state
        mask = batch["attention_mask"].bool() & (~special.bool())
        pooled = mean_pool(hidden, mask)
        return self.classifier(pooled)


def build_fsdp_model(args, device, sync_module_states=False):
    from transformers.models.esm.modeling_esm import EsmLayer

    base = ESM2Classifier(
        discover_esm2_path(args.esm2_path),
        max_length=args.max_length,
        gradient_checkpointing=args.gradient_checkpointing,
    )

    # All ranks use the same seed, so the newly initialized classifier starts identically.
    # On reload, rank0 loads the best checkpoint and sync_module_states=True broadcasts it.
    if sync_module_states:
        if rank0():
            try:
                checkpoint = torch.load(args._best_ckpt_path, map_location="cpu", weights_only=False)
            except TypeError:
                checkpoint = torch.load(args._best_ckpt_path, map_location="cpu")
            base.load_state_dict(checkpoint["model_state"], strict=True)
        base = base.to(device)

    auto_wrap = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={EsmLayer},
    )

    if torch.cuda.is_bf16_supported():
        param_dtype = torch.bfloat16
        reduce_dtype = torch.float32
        buffer_dtype = torch.bfloat16
    else:
        param_dtype = torch.float16
        reduce_dtype = torch.float32
        buffer_dtype = torch.float16

    mp_policy = MixedPrecision(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        buffer_dtype=buffer_dtype,
    )

    fsdp = FSDP(
        base,
        auto_wrap_policy=auto_wrap,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=mp_policy,
        backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
        device_id=device,
        sync_module_states=sync_module_states,
        limit_all_gathers=True,
        use_orig_params=True,
    )
    return fsdp


# ======================================================================================
# Distributed prediction / checkpointing
# ======================================================================================

@torch.no_grad()
def distributed_predict(model, rows, batch_size, device, num_workers, rank, world_size):
    model.eval()
    loader = make_eval_loader(rows, batch_size, num_workers, rank, world_size)
    local_pairs = []
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for seqs, labels, idxs in loader:
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            logits = model(seqs)
            p = torch.softmax(logits.float(), dim=-1)[:, 1]
        p = p.detach().cpu().numpy().tolist()
        local_pairs.extend((int(i), float(v)) for i, v in zip(idxs, p))

    gathered = [None for _ in range(world_size)] if rank == 0 else None
    dist.gather_object(local_pairs, gathered, dst=0)
    if rank != 0:
        return None

    probs = np.zeros(len(rows), dtype=np.float64)
    seen = np.zeros(len(rows), dtype=np.int64)
    for part in gathered:
        for idx, val in part:
            probs[idx] = val
            seen[idx] += 1
    if not np.all(seen == 1):
        bad = np.where(seen != 1)[0][:20].tolist()
        raise RuntimeError(f"Distributed evaluation coverage error at indices {bad}, counts={seen[bad].tolist()}")
    return probs


def save_full_model_checkpoint(model, path, metadata):
    cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, cfg):
        state = model.state_dict()
    if rank0():
        obj = dict(metadata)
        obj["model_state"] = state
        tmp = path + ".tmp"
        torch.save(obj, tmp)
        os.replace(tmp, path)
        del state, obj
        gc.collect()
    dist.barrier()


# ======================================================================================
# Train one seed
# ======================================================================================

def run_seed(args, train_rows, val_rows, test_rows, local_rank, rank, world_size, device):
    seed = args.seed
    set_seed(seed)

    run_dir = os.path.join(args.out_dir, "esm2", f"seed{seed}")
    if rank0():
        os.makedirs(run_dir, exist_ok=True)
    dist.barrier()
    metrics_path = os.path.join(run_dir, "metrics.json")
    best_ckpt = os.path.join(run_dir, "best_model_fsdp.pt")
    args._best_ckpt_path = best_ckpt

    skip = torch.tensor([1 if (rank0() and os.path.isfile(metrics_path) and not args.force) else 0], device=device)
    dist.broadcast(skip, src=0)
    if int(skip.item()) == 1:
        rprint(f"[SKIP] seed={seed}: metrics already exist: {metrics_path}")
        return

    global_effective_batch = args.batch_size * world_size * args.grad_accum
    rprint("=" * 112)
    rprint(f"TASK4 ESM2-650M FSDP | seed={seed} | world_size={world_size}")
    rprint("=" * 112)
    rprint(f"per-GPU micro-batch={args.batch_size} | grad_accum={args.grad_accum} | global effective batch={global_effective_batch}")
    rprint(f"eval batch/GPU={args.eval_batch_size} | epochs={args.epochs} | lr={args.lr}")
    rprint(f"gradient checkpointing={args.gradient_checkpointing}")

    torch.cuda.reset_peak_memory_stats(device)
    model = build_fsdp_model(args, device, sync_module_states=False)

    local_params = sum(p.numel() for p in model.parameters())
    rprint(f"FSDP initialized. Local visible parameter elements (post-wrap) ~ {local_params/1e6:.2f}M")

    train_loader, train_sampler = make_train_loader(
        train_rows, args.batch_size, seed, args.num_workers, rank, world_size
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        foreach=False,
    )

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    from transformers import get_linear_schedule_with_warmup
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=0, num_training_steps=total_steps
    )

    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=not use_bf16)
    rprint(f"mixed precision compute dtype={amp_dtype}; GradScaler={not use_bf16}")

    best_val_auc = -float("inf")
    best_epoch = -1
    history = []
    global_opt_step = 0

    for epoch in range(1, args.epochs + 1):
        train_sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_seen = 0
        t0 = time.time()
        last_log = t0

        for micro_step, (seqs, labels, idxs) in enumerate(train_loader, 1):
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                logits = model(seqs)
                loss = criterion(logits, labels)
                loss_for_backward = loss / args.grad_accum

            if scaler.is_enabled():
                scaler.scale(loss_for_backward).backward()
            else:
                loss_for_backward.backward()

            do_step = (micro_step % args.grad_accum == 0) or (micro_step == len(train_loader))
            if do_step:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                model.clip_grad_norm_(args.max_grad_norm)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_opt_step += 1

                if rank0() and (global_opt_step % args.log_every == 0 or global_opt_step == 1):
                    alloc, reserved, peak = gpu_mem_gb(device)
                    now = time.time()
                    rprint(
                        f"[train] epoch={epoch:02d} opt_step={global_opt_step:05d}/{total_steps:05d} "
                        f"micro={micro_step:05d}/{len(train_loader):05d} "
                        f"loss={float(loss.detach().cpu()):.5f} "
                        f"GPU alloc/res/peak={alloc:.1f}/{reserved:.1f}/{peak:.1f} GiB "
                        f"+{now-last_log:.1f}s"
                    )
                    last_log = now

            running_loss += float(loss.detach().cpu()) * len(seqs)
            n_seen += len(seqs)

        # Average train loss across ranks.
        stats = torch.tensor([running_loss, float(n_seen)], dtype=torch.float64, device=device)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        train_loss = float(stats[0].item() / max(1.0, stats[1].item()))

        val_probs = distributed_predict(
            model, val_rows, args.eval_batch_size, device, args.num_workers, rank, world_size
        )

        if rank0():
            val_y = [int(r["label"]) for r in val_rows]
            val_thr = select_youden_threshold(val_y, val_probs)
            val_seq = compute_metrics(val_y, val_probs, val_thr)
            val_profiles = aggregate_profiles(val_rows, val_probs, args.trim_fraction)
            py = [r["label"] for r in val_profiles]
            pp = [r["prob"] for r in val_profiles]
            pthr = select_youden_threshold(py, pp)
            val_prof = compute_metrics(py, pp, pthr)
            val_auc = float(val_seq["roc_auc"])
            elapsed = time.time() - t0
            row = {"epoch": epoch, "train_loss": train_loss, "val_sequence": val_seq,
                   "val_profile": val_prof, "elapsed_sec": elapsed}
            history.append(row)
            rprint(
                f"epoch={epoch:02d} loss={train_loss:.6f} | "
                f"VAL seq AUC={val_seq['roc_auc']:.6f} PR={val_seq['pr_auc']:.6f} "
                f"MCC={val_seq['mcc']:.6f} F1={val_seq['f1']:.6f} thr={val_thr:.6f} | "
                f"profile AUC={val_prof['roc_auc']:.6f} MCC={val_prof['mcc']:.6f} thr={pthr:.6f} | "
                f"{elapsed:.1f}s"
            )
        else:
            val_auc = 0.0

        auc_t = torch.tensor([val_auc], dtype=torch.float64, device=device)
        dist.broadcast(auc_t, src=0)
        val_auc = float(auc_t.item())

        improved = val_auc > best_val_auc
        if improved:
            best_val_auc = val_auc
            best_epoch = epoch
            save_full_model_checkpoint(
                model,
                best_ckpt,
                {
                    "experiment": "task4_independent_esm2_fsdp_v1",
                    "seed": seed,
                    "epoch": epoch,
                    "val_sequence_roc_auc": best_val_auc,
                    "world_size": world_size,
                    "batch_size_per_gpu": args.batch_size,
                    "grad_accum": args.grad_accum,
                    "global_effective_batch": global_effective_batch,
                },
            )
            rprint(f"  -> saved validation-best full checkpoint: {best_ckpt}")

        if rank0():
            with open(os.path.join(run_dir, "history_fsdp.json"), "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)
        dist.barrier()

    if best_epoch < 0:
        raise RuntimeError("No best checkpoint saved")

    rprint(f"\nReloading best checkpoint: epoch={best_epoch}, val seq AUC={best_val_auc:.6f}")

    # Free optimizer/training model first.
    del optimizer, scheduler, model, scaler
    gc.collect()
    torch.cuda.empty_cache()
    dist.barrier()

    # Rebuild model; rank0 loads full checkpoint, then FSDP broadcasts to all ranks.
    set_seed(seed)
    model = build_fsdp_model(args, device, sync_module_states=True)
    dist.barrier()

    # Validation thresholds are frozen from the reloaded validation-best model.
    val_probs = distributed_predict(
        model, val_rows, args.eval_batch_size, device, args.num_workers, rank, world_size
    )
    if rank0():
        val_y = [int(r["label"]) for r in val_rows]
        seq_threshold = select_youden_threshold(val_y, val_probs)
        val_seq_metrics = compute_metrics(val_y, val_probs, seq_threshold)
        val_profiles = aggregate_profiles(val_rows, val_probs, args.trim_fraction)
        vpy = [r["label"] for r in val_profiles]
        vpp = [r["prob"] for r in val_profiles]
        profile_threshold = select_youden_threshold(vpy, vpp)
        val_profile_metrics = compute_metrics(vpy, vpp, profile_threshold)
    else:
        seq_threshold = 0.0
        profile_threshold = 0.0
        val_seq_metrics = None
        val_profile_metrics = None
        val_profiles = None

    thr = torch.tensor([seq_threshold, profile_threshold], dtype=torch.float64, device=device)
    dist.broadcast(thr, src=0)
    seq_threshold, profile_threshold = float(thr[0].item()), float(thr[1].item())

    # One-shot independent test.
    test_probs = distributed_predict(
        model, test_rows, args.eval_batch_size, device, args.num_workers, rank, world_size
    )

    if rank0():
        test_y = [int(r["label"]) for r in test_rows]
        test_seq_metrics = compute_metrics(test_y, test_probs, seq_threshold)
        test_profiles = aggregate_profiles(test_rows, test_probs, args.trim_fraction)
        tpy = [r["label"] for r in test_profiles]
        tpp = [r["prob"] for r in test_profiles]
        test_profile_metrics = compute_metrics(tpy, tpp, profile_threshold)

        save_sequence_predictions(os.path.join(run_dir, "val_sequence_predictions.csv"), val_rows, val_probs, seq_threshold)
        save_profile_predictions(os.path.join(run_dir, "val_profile_predictions.csv"), val_profiles, profile_threshold)
        save_sequence_predictions(os.path.join(run_dir, "test_sequence_predictions.csv"), test_rows, test_probs, seq_threshold)
        save_profile_predictions(os.path.join(run_dir, "test_profile_predictions.csv"), test_profiles, profile_threshold)

        result = {
            "experiment": "task4_independent_baselines_v1",
            "training_backend": "PyTorch FSDP FULL_SHARD",
            "model": "esm2",
            "display_name": "ESM2-650M",
            "seed": seed,
            "best_epoch": best_epoch,
            "selection_metric": "validation sequence ROC-AUC",
            "trim_fraction_each_tail": args.trim_fraction,
            "sequence_threshold_source": "validation Youden J",
            "profile_threshold_source": "validation Youden J",
            "sequence_threshold": seq_threshold,
            "profile_threshold": profile_threshold,
            "world_size": world_size,
            "batch_size_per_gpu": args.batch_size,
            "grad_accum": args.grad_accum,
            "global_effective_batch": global_effective_batch,
            "validation": {"sequence": val_seq_metrics, "profile": val_profile_metrics},
            "independent_test": {"sequence": test_seq_metrics, "profile": test_profile_metrics},
            "data": {
                "train_sequences": len(train_rows), "val_sequences": len(val_rows), "test_sequences": len(test_rows),
                "train_profiles": len({r['Run'] for r in train_rows}),
                "val_profiles": len({r['Run'] for r in val_rows}),
                "test_profiles": len({r['Run'] for r in test_rows}),
            },
        }
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

        rprint("\n" + "-" * 112)
        rprint(f"FINAL INDEPENDENT TEST | ESM2-650M | seed={seed}")
        rprint("-" * 112)
        rprint("Sequence-level:")
        rprint(json.dumps(test_seq_metrics, indent=2))
        rprint("Profile-level:")
        rprint(json.dumps(test_profile_metrics, indent=2))
        rprint(f"Saved: {metrics_path}")

    dist.barrier()
    del model
    gc.collect()
    torch.cuda.empty_cache()


# ======================================================================================
# CLI
# ======================================================================================

def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
    p.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--esm2_path", default=None)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--trim_fraction", type=float, default=0.05)
    p.add_argument("--batch_size", type=int, default=8, help="per-GPU micro-batch")
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--eval_batch_size", type=int, default=16, help="per-GPU eval batch")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--log_every", type=int, default=25, help="optimizer steps between progress logs")
    p.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=False,
                   help="Default OFF under FSDP for speed; enable only if FSDP still OOMs")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    local_rank, rank, world_size, device = setup_dist()
    try:
        if world_size < 2:
            raise RuntimeError("This script is intended for >=2 GPUs. Launch with torchrun --nproc_per_node=2.")
        if not (0.0 <= args.trim_fraction < 0.5):
            raise ValueError("--trim_fraction must be in [0,0.5)")

        if rank0():
            print("=" * 112, flush=True)
            print("TASK4 ESM2-650M FSDP INDEPENDENT BASELINE", flush=True)
            print("=" * 112, flush=True)
            print(f"torch={torch.__version__}", flush=True)
            print(f"world_size={world_size}", flush=True)
            print(f"visible GPUs={torch.cuda.device_count()}", flush=True)
            for i in range(torch.cuda.device_count()):
                print(f"  cuda:{i} -> {torch.cuda.get_device_name(i)}", flush=True)
            print(f"data_dir={args.data_dir}", flush=True)
            print(f"out_dir={args.out_dir}", flush=True)
            print(f"seed={args.seed}", flush=True)
            print(f"trim each tail={args.trim_fraction}", flush=True)

        paths = {s: os.path.join(args.data_dir, f"{s}.jsonl") for s in ["train", "val", "test"]}
        for pth in paths.values():
            if not os.path.isfile(pth):
                raise FileNotFoundError(pth)
        train_rows = prepare_rows(read_jsonl(paths["train"]), "train")
        val_rows = prepare_rows(read_jsonl(paths["val"]), "val")
        test_rows = prepare_rows(read_jsonl(paths["test"]), "test")

        validate_split(train_rows, "train", EXPECTED_COUNTS["train"], EXPECTED_PROFILES["train"])
        validate_split(val_rows, "val", EXPECTED_COUNTS["val"], EXPECTED_PROFILES["val"])
        validate_split(test_rows, "test", EXPECTED_COUNTS["test"], EXPECTED_PROFILES["test"])

        tr = {str(r["Run"]) for r in train_rows}
        va = {str(r["Run"]) for r in val_rows}
        te = {str(r["Run"]) for r in test_rows}
        if (tr & va) or (tr & te) or (va & te):
            raise RuntimeError("Run/profile overlap detected")

        dist.barrier()
        run_seed(args, train_rows, val_rows, test_rows, local_rank, rank, world_size, device)
    finally:
        cleanup_dist()


if __name__ == "__main__":
    main()
