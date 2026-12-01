#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import gc
import json
import math
import random
import shutil
import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import Dataset
from torch.utils.data import DataLoader, Dataset as TorchDataset
from transformers import AutoTokenizer, TrainingArguments, set_seed

# Exact tested Task4 same-Run ICL implementation.
from icl_core import (
    Task4PureModel,
    RepertoireEpisodeDataset,
    RepertoireEpisodeCollator,
    RepertoireContextICLModel,
    CompactICLTrainer,
    compute_metrics as icl_compute_metrics,
    infer_episode_dataset,
    strip_module_prefix,
)

# Already-tested independent split utilities / metrics.
from train_independent_baselines import (
    read_jsonl,
    prepare_rows,
    validate_split,
    roc_auc_binary,
    average_precision_binary,
    select_youden_threshold,
    compute_metrics as binary_metrics,
    aggregate_profiles,
)

K = 2
EPS = 1e-6
EXPECTED = {
    "train": (20100, 148),
    "val":   (4603, 32),
    "test":  (5076, 40),
}


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Task4 independent Final Ours: same-Run K=2 ICL + frozen E0 RAG",
    )

    p.add_argument("--stage", choices=["run", "summarize"], default="run")
    p.add_argument("--seed", type=int, default=42)

    root = "/HARD-DRIVE/GPJ/drugDiscovery/sars"

    p.add_argument(
        "--data_dir",
        default=f"{root}/datas/task4_independent_v1",
    )
    p.add_argument(
        "--pure_model_root",
        default=f"{root}/trained_models/task4_independent_puresft_v1",
    )
    p.add_argument(
        "--pure_result_root",
        default=f"{root}/results/task4_independent_puresft_v1",
    )
    p.add_argument(
        "--model_root",
        default=f"{root}/trained_models/task4_independent_final_ours_v1",
    )
    p.add_argument(
        "--result_root",
        default=f"{root}/results/task4_independent_final_ours_v1",
    )

    p.add_argument(
        "--qwen_path",
        default="/HARD-DRIVE/GPJ/drugDiscovery/LLMModels/Qwen3-0.6B",
    )
    p.add_argument(
        "--esm_path",
        default="/HARD-DRIVE/GPJ/drugDiscovery/LLMModels/esm2_t33_650M_UR50D",
    )
    p.add_argument(
        "--mlp_ckpt",
        default=f"{root}/trained_models/pretrained/stage1_projector_weights.pt",
    )

    # Frozen K=2 context-consumer training defaults.
    p.add_argument("--min_run_size", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--eval_batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--epochs", type=float, default=5.0)
    p.add_argument("--qwen_lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--infer_batch_size", type=int, default=8)

    # Fixed one-draw context protocol.  Keep identical across model seeds.
    p.add_argument("--context_seed", type=int, default=888)
    p.add_argument("--context_repeat", type=int, default=0)

    # Frozen E0 retrieval/fusion.
    p.add_argument("--seq_k", type=int, default=16)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--embedding_batch_size", type=int, default=32)
    p.add_argument("--retrieval_query_batch_size", type=int, default=128)
    p.add_argument("--trim_fraction", type=float, default=0.05)

    # Historical SARSModel constructor compatibility.
    p.add_argument("--esm_strategy", type=str, default="lora")
    p.add_argument("--qwen_strategy", type=str, default="lora")
    p.add_argument("--projector_lr", type=float, default=1e-4)
    p.add_argument("--esm_lr", type=float, default=5e-5)

    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


# =============================================================================
# Generic utilities
# =============================================================================

def set_all_seeds(seed: int):
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    set_seed(int(seed))


def dump_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def conv(x):
        if isinstance(x, dict):
            return {str(k): conv(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [conv(v) for v in x]
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return float(x)
        if isinstance(x, Path):
            return str(x)
        return x

    with path.open("w", encoding="utf-8") as f:
        json.dump(conv(obj), f, indent=2, ensure_ascii=False, allow_nan=True)


def sigmoid_np(z):
    z = np.asarray(z, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def logit_np(p):
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)
    return np.log(p) - np.log1p(-p)


def rows_to_hf(rows: List[dict], split_code: int):
    # Stable IDs are needed only to align episode inference and stored Pure logits.
    out = []
    base = int(split_code) * 1_000_000
    for i, r in enumerate(rows):
        out.append({
            "sample_id": base + i,
            "Run": str(r["Run"]),
            "sequence": str(r["sequence"]),
            "label": int(r["label"]),
            "Disease": str(r.get("Disease", "")),
            "Author": str(r.get("Author", "")),
            "Subject": str(r.get("Subject", "")),
        })
    return Dataset.from_list(out)


def assert_all_runs_eligible(raw, min_run_size, K, split_name):
    runs = np.asarray([str(x) for x in raw["Run"]], dtype=object)
    counts = pd.Series(runs).value_counts()
    needed = max(int(min_run_size), int(K) + 1)
    bad = counts[counts < needed]
    if len(bad):
        raise RuntimeError(
            f"{split_name}: {len(bad)} Runs have fewer than {needed} sequences: "
            f"{bad.head(10).to_dict()}"
        )
    print(
        f"[{split_name}] all {len(counts)} profiles eligible for K={K}; "
        f"min profile size={int(counts.min())}"
    )


def get_tokenizers(args):
    qtok = AutoTokenizer.from_pretrained(
        args.qwen_path,
        trust_remote_code=True,
    )
    if qtok.pad_token is None:
        qtok.pad_token = qtok.eos_token

    etok = AutoTokenizer.from_pretrained(args.esm_path)

    zero = qtok.encode("0", add_special_tokens=False)
    one = qtok.encode("1", add_special_tokens=False)
    if len(zero) != 1 or len(one) != 1:
        raise RuntimeError("Native Qwen tokens '0' and '1' must each be exactly one token.")

    return qtok, etok, int(zero[0]), int(one[0])


# =============================================================================
# Pure-SFT checkpoint / prediction alignment
# =============================================================================

def pure_checkpoint_path(args, seed):
    return Path(args.pure_model_root) / f"seed{seed}" / "pytorch_model.bin"


def pure_prediction_path(args, seed, split):
    return Path(args.pure_result_root) / f"seed{seed}" / f"{split}_sequence_predictions.csv"


def load_pure_model(args, seed, qtok, neg_id, pos_id):
    p = pure_checkpoint_path(args, seed)
    if not p.exists():
        raise FileNotFoundError(p)

    pure = Task4PureModel(args, qtok, neg_id, pos_id)
    state = torch.load(p, map_location="cpu", weights_only=False)
    state = strip_module_prefix(state)
    pure.load_state_dict(state, strict=True)

    print(f"[Pure-SFT] strict checkpoint load:\n  {p}")
    return pure


def load_pure_predictions(args, seed, split, rows, raw_hf):
    p = pure_prediction_path(args, seed, split)
    if not p.exists():
        raise FileNotFoundError(p)

    df = pd.read_csv(p)
    req = {"Run", "sequence", "label", "logit", "probability"}
    missing = req - set(df.columns)
    if missing:
        raise RuntimeError(f"{p} missing {sorted(missing)}")

    if len(df) != len(rows):
        raise RuntimeError(f"{split}: Pure prediction length mismatch")

    expected_run = np.asarray([str(r["Run"]) for r in rows], dtype=object)
    expected_seq = np.asarray([str(r["sequence"]) for r in rows], dtype=object)
    expected_y = np.asarray([int(r["label"]) for r in rows], dtype=np.int64)

    if not np.array_equal(df["Run"].astype(str).to_numpy(object), expected_run):
        raise RuntimeError(f"{split}: Pure prediction Run/order mismatch")
    if not np.array_equal(df["sequence"].astype(str).to_numpy(object), expected_seq):
        raise RuntimeError(f"{split}: Pure prediction sequence/order mismatch")
    if not np.array_equal(df["label"].to_numpy(np.int64), expected_y):
        raise RuntimeError(f"{split}: Pure prediction label/order mismatch")

    z = df["logit"].to_numpy(np.float64)
    p0 = df["probability"].to_numpy(np.float64)

    err = float(np.max(np.abs(sigmoid_np(z) - p0)))
    if err > 1e-5:
        raise RuntimeError(f"{split}: Pure sigmoid/logit mismatch {err}")

    ids = np.asarray(raw_hf["sample_id"], dtype=np.int64)
    return df, z, p0, {
        int(i): float(v) for i, v in zip(ids.tolist(), z.tolist())
    }


# =============================================================================
# Same-Run K=2 ICL
# =============================================================================

def train_icl_adapter(
    args,
    seed,
    train_raw,
    val_raw,
    qtok,
    etok,
    neg_id,
    pos_id,
    model_dir,
):
    pure = load_pure_model(args, seed, qtok, neg_id, pos_id)
    model = RepertoireContextICLModel(
        pure_model=pure,
        qtok=qtok,
        neg_id=neg_id,
        pos_id=pos_id,
        K=K,
    )
    del pure
    gc.collect()

    train_ds = RepertoireEpisodeDataset(
        train_raw,
        K=K,
        min_run_size=args.min_run_size,
        mode="same",
        train_mode=True,
        seed=int(seed) + 101,
    )

    # Validation draw is fixed across seeds.
    val_ds = RepertoireEpisodeDataset(
        val_raw,
        K=K,
        min_run_size=args.min_run_size,
        mode="same",
        train_mode=False,
        seed=int(args.context_seed),
        context_repeat=int(args.context_repeat),
    )

    collator = RepertoireEpisodeCollator(etok, include_metadata=False)

    targs = TrainingArguments(
        output_dir=str(model_dir),

        seed=int(seed),
        data_seed=int(seed),

        per_device_train_batch_size=int(args.batch_size),
        per_device_eval_batch_size=int(args.eval_batch_size),
        gradient_accumulation_steps=int(args.grad_accum),

        num_train_epochs=float(args.epochs),
        learning_rate=float(args.qwen_lr),
        weight_decay=float(args.weight_decay),
        warmup_ratio=float(args.warmup_ratio),
        lr_scheduler_type="cosine",

        bf16=True,
        gradient_checkpointing=False,
        max_grad_norm=1.0,

        logging_steps=10,

        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_auc",
        greater_is_better=True,

        label_names=["labels"],
        remove_unused_columns=False,
        report_to="none",
        ddp_find_unused_parameters=False,

        save_safetensors=False,
        save_only_model=False,

        dataloader_num_workers=int(args.num_workers),
        dataloader_pin_memory=True,
    )

    trainer = CompactICLTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        compute_metrics=icl_compute_metrics,
    )

    trainer.train()

    model = trainer.accelerator.unwrap_model(trainer.model)

    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    full = model.state_dict()
    delta = {
        k: v.detach().cpu()
        for k, v in full.items()
        if k in trainable
    }
    if not delta:
        raise RuntimeError("ICL best delta is empty.")

    best_delta_path = Path(model_dir) / "best_context_delta.bin"
    torch.save(delta, best_delta_path)

    print("\n[ICL] best checkpoint:", trainer.state.best_model_checkpoint)
    print("[ICL] best validation AUC:", trainer.state.best_metric)
    print("[ICL] compact final delta:", best_delta_path)

    return trainer, model


def infer_one_context_draw(
    args,
    model,
    raw,
    etok,
    device,
    pure_logit_by_id,
):
    ds = RepertoireEpisodeDataset(
        raw,
        K=K,
        min_run_size=args.min_run_size,
        mode="same",
        train_mode=False,
        seed=int(args.context_seed),
        context_repeat=int(args.context_repeat),
    )

    collator = RepertoireEpisodeCollator(etok, include_metadata=True)

    df = infer_episode_dataset(
        model=model,
        dataset=ds,
        collator=collator,
        batch_size=int(args.infer_batch_size),
        device=device,
        pure_logit_by_id=pure_logit_by_id,
        num_workers=int(args.num_workers),
    )

    # Complete frozen independent split must remain represented.
    expected_ids = np.asarray(raw["sample_id"], dtype=np.int64)
    got_ids = df["sample_id"].to_numpy(np.int64)
    if set(got_ids.tolist()) != set(expected_ids.tolist()):
        missing = sorted(set(expected_ids.tolist()) - set(got_ids.tolist()))[:20]
        raise RuntimeError(f"ICL inference did not cover complete split; missing={missing}")

    df = (
        df.set_index("sample_id", drop=False)
        .loc[expected_ids]
        .reset_index(drop=True)
    )

    if not np.array_equal(
        df["label"].to_numpy(np.int64),
        np.asarray(raw["label"], dtype=np.int64),
    ):
        raise RuntimeError("ICL label alignment failure")

    return df


# =============================================================================
# Fine-tuned ESM representations + frozen E0 RAG
# =============================================================================

class EmbeddingDataset(TorchDataset):
    def __init__(self, raw):
        self.raw = raw

    def __len__(self):
        return len(self.raw)

    def __getitem__(self, i):
        return {
            "sample_id": int(self.raw[i]["sample_id"]),
            "sequence": str(self.raw[i]["sequence"]),
            "label": int(self.raw[i]["label"]),
            "Run": str(self.raw[i]["Run"]),
        }


class EmbeddingCollator:
    def __init__(self, tokenizer):
        self.tok = tokenizer

    def __call__(self, batch):
        seqs = [x["sequence"] for x in batch]
        enc = self.tok(
            seqs,
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "sample_id": np.asarray([x["sample_id"] for x in batch], dtype=np.int64),
            "sequence": np.asarray(seqs, dtype=object),
            "label": np.asarray([x["label"] for x in batch], dtype=np.int64),
            "Run": np.asarray([x["Run"] for x in batch], dtype=object),
        }


@torch.inference_mode()
def extract_finetuned_esm_embeddings(
    esm_model,
    etok,
    raw,
    batch_size,
    num_workers,
    device,
):
    loader = DataLoader(
        EmbeddingDataset(raw),
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=True,
        collate_fn=EmbeddingCollator(etok),
    )

    esm_model.eval()
    esm_model.to(device)

    reps = []
    ids_out = []
    seq_out = []
    label_out = []
    run_out = []

    for step, batch in enumerate(loader, 1):
        ids = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)

        out = esm_model(
            input_ids=ids,
            attention_mask=mask,
        )
        h = out.last_hidden_state.float()

        # Exclude BOS/EOS and padding, matching frozen Task4 retrieval geometry.
        residue_mask = mask.bool().clone()
        residue_mask[:, 0] = False
        lengths = mask.sum(dim=1).long()
        row = torch.arange(h.shape[0], device=device)
        eos_pos = lengths - 1
        residue_mask[row, eos_pos] = False

        w = residue_mask.unsqueeze(-1).float()
        pooled = (h * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        pooled = F.normalize(pooled, p=2, dim=-1)

        reps.append(pooled.cpu().numpy().astype(np.float32))
        ids_out.append(batch["sample_id"])
        seq_out.extend(batch["sequence"].tolist())
        label_out.append(batch["label"])
        run_out.extend(batch["Run"].tolist())

        if step % 25 == 0 or step == len(loader):
            print(f"[embedding] {step}/{len(loader)}", flush=True)

    return {
        "repr": np.concatenate(reps, axis=0),
        "sample_id": np.concatenate(ids_out, axis=0),
        "sequence": np.asarray(seq_out, dtype=object),
        "label": np.concatenate(label_out, axis=0),
        "Run": np.asarray(run_out, dtype=object),
    }


def exact_sequence_map(train_sequences):
    d = defaultdict(list)
    for i, s in enumerate(train_sequences):
        d[str(s)].append(int(i))
    return d


@torch.inference_mode()
def e0_retrieval(
    train_repr,
    query_repr,
    train_sequences,
    query_sequences,
    train_labels,
    seq_k,
    temperature,
    query_batch_size,
    device,
):
    train_repr = np.asarray(train_repr, dtype=np.float32)
    query_repr = np.asarray(query_repr, dtype=np.float32)
    train_labels = np.asarray(train_labels, dtype=np.int64)

    if len(train_repr) != len(train_labels):
        raise RuntimeError("RAG TRAIN representation/label mismatch")
    if int(seq_k) >= len(train_repr):
        raise ValueError("seq_k must be smaller than TRAIN memory size")

    bank = torch.from_numpy(train_repr).to(device, dtype=torch.float32)
    ybank = torch.from_numpy(train_labels.astype(np.float32)).to(device)
    exact_map = exact_sequence_map(train_sequences)

    p_local_all = []
    top1_all = []

    T = float(temperature)

    for start in range(0, len(query_repr), int(query_batch_size)):
        end = min(start + int(query_batch_size), len(query_repr))
        q = torch.from_numpy(query_repr[start:end]).to(device, dtype=torch.float32)

        sim = q @ bank.T

        # Frozen exact-sequence exclusion.
        for j, seq in enumerate(query_sequences[start:end]):
            hits = exact_map.get(str(seq))
            if hits:
                idx = torch.as_tensor(hits, dtype=torch.long, device=device)
                sim[j, idx] = -float("inf")

        top_sim, top_idx = torch.topk(
            sim,
            k=int(seq_k),
            dim=1,
            largest=True,
            sorted=True,
        )

        if torch.isinf(top_sim).any():
            raise RuntimeError("Insufficient non-identical TRAIN neighbors")

        w = torch.softmax(top_sim / T, dim=1)
        p_local = torch.sum(w * ybank[top_idx], dim=1)

        p_local_all.append(p_local.cpu().numpy())
        top1_all.append(top_sim[:, 0].cpu().numpy())

        print(f"[RAG] queries {start}:{end}/{len(query_repr)}", flush=True)

    p_local = np.concatenate(p_local_all).astype(np.float64)
    top1 = np.concatenate(top1_all).astype(np.float64)

    prior = float(np.mean(train_labels))
    evidence = logit_np(p_local) - logit_np(prior)

    return {
        "p_local": p_local,
        "prior": prior,
        "evidence": evidence,
        "top1_similarity": top1,
    }


# =============================================================================
# Evaluation
# =============================================================================

def evaluate_method(rows, probabilities, seq_threshold, trim_fraction, profile_threshold=None):
    y = np.asarray([int(r["label"]) for r in rows], dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)

    seq_metrics = binary_metrics(y, p, float(seq_threshold))

    profiles = aggregate_profiles(rows, p, float(trim_fraction))
    py = np.asarray([int(r["label"]) for r in profiles], dtype=np.int64)
    pp = np.asarray([float(r["prob"]) for r in profiles], dtype=np.float64)

    if profile_threshold is None:
        profile_threshold = select_youden_threshold(py, pp)

    prof_metrics = binary_metrics(py, pp, float(profile_threshold))
    return seq_metrics, profiles, prof_metrics


def save_sequence_table(
    path,
    rows,
    pure_z,
    icl_z,
    evidence,
    rag_z,
    final_z,
    final_seq_threshold,
):
    out = []
    for i, r in enumerate(rows):
        p_pure = float(sigmoid_np([pure_z[i]])[0])
        p_icl = float(sigmoid_np([icl_z[i]])[0])
        p_rag = float(sigmoid_np([rag_z[i]])[0])
        p_final = float(sigmoid_np([final_z[i]])[0])

        out.append({
            "Run": str(r["Run"]),
            "Author": r.get("Author", ""),
            "Subject": r.get("Subject", ""),
            "Disease": r.get("Disease", ""),
            "sequence": str(r["sequence"]),
            "label": int(r["label"]),
            "pure_logit": float(pure_z[i]),
            "pure_probability": p_pure,
            "icl_logit": float(icl_z[i]),
            "icl_probability": p_icl,
            "E0_evidence": float(evidence[i]),
            "rag_logit": float(rag_z[i]),
            "rag_probability": p_rag,
            "icl_rag_logit": float(final_z[i]),
            "icl_rag_probability": p_final,
            "final_prediction": int(p_final >= float(final_seq_threshold)),
        })

    pd.DataFrame(out).to_csv(path, index=False)


def run_seed(args):
    seed = int(args.seed)
    set_all_seeds(seed)

    if int(args.min_run_size) < K + 1:
        raise ValueError(f"min_run_size must be >= K+1={K+1}")

    result_dir = Path(args.result_root) / f"seed{seed}"
    model_dir = Path(args.model_root) / f"seed{seed}"

    metrics_path = result_dir / "metrics.json"
    if metrics_path.exists() and not args.overwrite:
        print(f"[SKIP] already complete: {metrics_path}")
        return

    if args.overwrite:
        for d in [result_dir, model_dir]:
            if d.exists():
                shutil.rmtree(d)

    result_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # Frozen independent split
    # -------------------------------------------------------------------------
    data_dir = Path(args.data_dir)
    train_rows = prepare_rows(read_jsonl(str(data_dir / "train.jsonl")), "train")
    val_rows = prepare_rows(read_jsonl(str(data_dir / "val.jsonl")), "val")
    test_rows = prepare_rows(read_jsonl(str(data_dir / "test.jsonl")), "test")

    validate_split(train_rows, "train", *EXPECTED["train"])
    validate_split(val_rows, "val", *EXPECTED["val"])
    validate_split(test_rows, "test", *EXPECTED["test"])

    train_raw = rows_to_hf(train_rows, 0)
    val_raw = rows_to_hf(val_rows, 1)
    test_raw = rows_to_hf(test_rows, 2)

    assert_all_runs_eligible(train_raw, args.min_run_size, K, "train")
    assert_all_runs_eligible(val_raw, args.min_run_size, K, "val")
    assert_all_runs_eligible(test_raw, args.min_run_size, K, "test")

    print("\n" + "=" * 118)
    print(f"TASK4 INDEPENDENT FINAL OURS | seed={seed}")
    print("=" * 118)
    print("Final method        : same-Run K=2 ICL + frozen E0 RAG")
    print("context labels      : NEVER USED")
    print("context draw        : fixed across seeds")
    print(f"context seed/repeat : {args.context_seed}/{args.context_repeat}")
    print(f"ICL batch/accum     : {args.batch_size}/{args.grad_accum}")
    print(f"ICL epochs          : {args.epochs}")
    print(f"RAG Top-K / T       : {args.seq_k} / {args.temperature}")
    print(f"RAG alpha           : {args.alpha}")
    print(f"profile trim        : {args.trim_fraction}")
    print("test tuning         : NONE")
    print("=" * 118)

    qtok, etok, neg_id, pos_id = get_tokenizers(args)

    # -------------------------------------------------------------------------
    # Pure predictions already produced by the preceding frozen experiment.
    # -------------------------------------------------------------------------
    _, val_pure_z, val_pure_p, val_pure_by_id = load_pure_predictions(
        args, seed, "val", val_rows, val_raw
    )
    _, test_pure_z, test_pure_p, test_pure_by_id = load_pure_predictions(
        args, seed, "test", test_rows, test_raw
    )

    # -------------------------------------------------------------------------
    # Train same-Run K=2 ICL adapter using TRAIN, select only on VAL.
    # -------------------------------------------------------------------------
    trainer, icl_model = train_icl_adapter(
        args=args,
        seed=seed,
        train_raw=train_raw,
        val_raw=val_raw,
        qtok=qtok,
        etok=etok,
        neg_id=neg_id,
        pos_id=pos_id,
        model_dir=model_dir,
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    icl_model.to(device)
    icl_model.eval()

    val_icl_df = infer_one_context_draw(
        args, icl_model, val_raw, etok, device, val_pure_by_id
    )
    test_icl_df = infer_one_context_draw(
        args, icl_model, test_raw, etok, device, test_pure_by_id
    )

    val_icl_z = val_icl_df["model_logit"].to_numpy(np.float64)
    test_icl_z = test_icl_df["model_logit"].to_numpy(np.float64)

    # -------------------------------------------------------------------------
    # Extract corresponding Pure-SFT fine-tuned ESM representations.
    # Reuse the ESM inside the ICL model: it is frozen and unchanged by ICL.
    # -------------------------------------------------------------------------
    train_emb = extract_finetuned_esm_embeddings(
        icl_model.esm, etok, train_raw,
        args.embedding_batch_size, args.num_workers, device,
    )
    val_emb = extract_finetuned_esm_embeddings(
        icl_model.esm, etok, val_raw,
        args.embedding_batch_size, args.num_workers, device,
    )
    test_emb = extract_finetuned_esm_embeddings(
        icl_model.esm, etok, test_raw,
        args.embedding_batch_size, args.num_workers, device,
    )

    # -------------------------------------------------------------------------
    # Frozen E0 RAG: TRAIN is the only labeled retrieval memory.
    # -------------------------------------------------------------------------
    train_y = np.asarray(train_raw["label"], dtype=np.int64)
    train_seq = np.asarray(train_raw["sequence"], dtype=object)

    val_r = e0_retrieval(
        train_repr=train_emb["repr"],
        query_repr=val_emb["repr"],
        train_sequences=train_seq,
        query_sequences=np.asarray(val_raw["sequence"], dtype=object),
        train_labels=train_y,
        seq_k=args.seq_k,
        temperature=args.temperature,
        query_batch_size=args.retrieval_query_batch_size,
        device=device,
    )
    test_r = e0_retrieval(
        train_repr=train_emb["repr"],
        query_repr=test_emb["repr"],
        train_sequences=train_seq,
        query_sequences=np.asarray(test_raw["sequence"], dtype=object),
        train_labels=train_y,
        seq_k=args.seq_k,
        temperature=args.temperature,
        query_batch_size=args.retrieval_query_batch_size,
        device=device,
    )

    val_delta = float(args.alpha) * val_r["evidence"]
    test_delta = float(args.alpha) * test_r["evidence"]

    val_rag_z = val_pure_z + val_delta
    test_rag_z = test_pure_z + test_delta

    val_final_z = val_icl_z + val_delta
    test_final_z = test_icl_z + test_delta

    methods = {
        "Pure-SFT": (val_pure_z, test_pure_z),
        "Pure-SFT+RAG_E0": (val_rag_z, test_rag_z),
        "ICL_K2": (val_icl_z, test_icl_z),
        "ICL_K2+RAG_E0": (val_final_z, test_final_z),
    }

    method_results = {}
    profile_tables = {}

    # -------------------------------------------------------------------------
    # Independent threshold protocol:
    # each complete method selects its threshold on VAL only.
    # TEST is never read to choose a threshold.
    # -------------------------------------------------------------------------
    val_y = np.asarray([r["label"] for r in val_rows], dtype=np.int64)
    test_y = np.asarray([r["label"] for r in test_rows], dtype=np.int64)

    for method, (vz, tz) in methods.items():
        vp = sigmoid_np(vz)
        tp = sigmoid_np(tz)

        seq_thr = select_youden_threshold(val_y, vp)

        val_seq_metrics, val_profiles, val_prof_tmp = evaluate_method(
            val_rows, vp, seq_thr, args.trim_fraction, profile_threshold=None
        )
        profile_thr = float(val_prof_tmp["threshold"])

        test_seq_metrics, test_profiles, test_prof_metrics = evaluate_method(
            test_rows, tp, seq_thr, args.trim_fraction, profile_threshold=profile_thr
        )

        method_results[method] = {
            "sequence_threshold_selected_on_validation": float(seq_thr),
            "profile_threshold_selected_on_validation": float(profile_thr),
            "validation": {
                "sequence": val_seq_metrics,
                "profile": val_prof_tmp,
            },
            "independent_test": {
                "sequence": test_seq_metrics,
                "profile": test_prof_metrics,
            },
        }
        profile_tables[method] = {
            "val": val_profiles,
            "test": test_profiles,
        }

    # -------------------------------------------------------------------------
    # Save per-sequence / per-profile predictions.
    # -------------------------------------------------------------------------
    final_seq_thr = method_results["ICL_K2+RAG_E0"][
        "sequence_threshold_selected_on_validation"
    ]
    final_prof_thr = method_results["ICL_K2+RAG_E0"][
        "profile_threshold_selected_on_validation"
    ]

    save_sequence_table(
        result_dir / "val_sequence_predictions_all_methods.csv",
        val_rows,
        val_pure_z, val_icl_z, val_r["evidence"], val_rag_z, val_final_z,
        final_seq_thr,
    )
    save_sequence_table(
        result_dir / "test_sequence_predictions_all_methods.csv",
        test_rows,
        test_pure_z, test_icl_z, test_r["evidence"], test_rag_z, test_final_z,
        final_seq_thr,
    )

    # Save ICL peer audit.
    val_icl_df.to_csv(result_dir / "val_icl_peer_audit.csv", index=False)
    test_icl_df.to_csv(result_dir / "test_icl_peer_audit.csv", index=False)

    for split, table in [
        ("val", profile_tables["ICL_K2+RAG_E0"]["val"]),
        ("test", profile_tables["ICL_K2+RAG_E0"]["test"]),
    ]:
        dfp = pd.DataFrame(table)
        dfp["prediction"] = (
            dfp["prob"].to_numpy(np.float64) >= float(final_prof_thr)
        ).astype(np.int64)
        dfp.to_csv(result_dir / f"{split}_profile_predictions_final_ours.csv", index=False)

    # Retrieval diagnostics.
    pd.DataFrame({
        "Run": [str(r["Run"]) for r in val_rows],
        "label": [int(r["label"]) for r in val_rows],
        "local_label_probability": val_r["p_local"],
        "E0_evidence": val_r["evidence"],
        "top1_similarity": val_r["top1_similarity"],
    }).to_csv(result_dir / "val_rag_audit.csv", index=False)

    pd.DataFrame({
        "Run": [str(r["Run"]) for r in test_rows],
        "label": [int(r["label"]) for r in test_rows],
        "local_label_probability": test_r["p_local"],
        "E0_evidence": test_r["evidence"],
        "top1_similarity": test_r["top1_similarity"],
    }).to_csv(result_dir / "test_rag_audit.csv", index=False)

    metrics = {
        "experiment": "task4_independent_final_ours_v1",
        "seed": seed,
        "final_method": "same-Run K=2 ICL + frozen E0 RAG",
        "protocol": {
            "K": K,
            "min_run_size": int(args.min_run_size),
            "context_labels_used": False,
            "context_seed": int(args.context_seed),
            "context_repeat": int(args.context_repeat),
            "context_draw_fixed_across_model_seeds": True,
            "retrieval_memory": "TRAIN sequences only",
            "retrieval_representation": (
                "corresponding Pure-SFT fine-tuned ESM; non-special residue mean; L2-normalized"
            ),
            "seq_k": int(args.seq_k),
            "temperature": float(args.temperature),
            "alpha": float(args.alpha),
            "E0": "logit(p_local_label) - logit(train_sequence_positive_prior)",
            "fusion": "z_final = z_ICL + alpha * E0",
            "trim_fraction": float(args.trim_fraction),
            "checkpoint_selection": "validation sequence ROC-AUC only",
            "threshold_selection": "validation only",
            "test_tuning": False,
        },
        "training": {
            "icl_epochs": float(args.epochs),
            "icl_batch_size": int(args.batch_size),
            "icl_grad_accum": int(args.grad_accum),
            "icl_effective_batch": int(args.batch_size * args.grad_accum),
            "qwen_lr": float(args.qwen_lr),
            "weight_decay": float(args.weight_decay),
            "best_icl_checkpoint": trainer.state.best_model_checkpoint,
            "best_icl_validation_auc": (
                None if trainer.state.best_metric is None
                else float(trainer.state.best_metric)
            ),
        },
        "counts": {
            "train_sequences": len(train_rows),
            "val_sequences": len(val_rows),
            "test_sequences": len(test_rows),
            "train_profiles": len(set(str(r["Run"]) for r in train_rows)),
            "val_profiles": len(set(str(r["Run"]) for r in val_rows)),
            "test_profiles": len(set(str(r["Run"]) for r in test_rows)),
        },
        "retrieval": {
            "train_positive_prior": float(val_r["prior"]),
            "val_mean_top1_similarity": float(np.mean(val_r["top1_similarity"])),
            "test_mean_top1_similarity": float(np.mean(test_r["top1_similarity"])),
            "val_mean_abs_E0": float(np.mean(np.abs(val_r["evidence"]))),
            "test_mean_abs_E0": float(np.mean(np.abs(test_r["evidence"]))),
        },
        "methods": method_results,
    }

    dump_json(metrics, metrics_path)

    # Keep final compact delta but remove intermediate Trainer checkpoints.
    for p in model_dir.glob("checkpoint-*"):
        if p.is_dir():
            shutil.rmtree(p)

    print("\n" + "=" * 118)
    print("INDEPENDENT TEST RESULTS")
    print("=" * 118)

    for method in ["Pure-SFT", "Pure-SFT+RAG_E0", "ICL_K2", "ICL_K2+RAG_E0"]:
        m = method_results[method]["independent_test"]
        print(
            f"\n{method}\n"
            f"  sequence | ROC-AUC {m['sequence']['roc_auc']:.6f} | "
            f"PR-AUC {m['sequence']['pr_auc']:.6f} | "
            f"F1 {m['sequence']['f1']:.6f} | MCC {m['sequence']['mcc']:.6f}\n"
            f"  profile  | ROC-AUC {m['profile']['roc_auc']:.6f} | "
            f"PR-AUC {m['profile']['pr_auc']:.6f} | "
            f"F1 {m['profile']['f1']:.6f} | MCC {m['profile']['mcc']:.6f}"
        )

    print("\nSaved:", metrics_path)

    del trainer, icl_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =============================================================================
# 3-seed summary
# =============================================================================

def summarize(args):
    root = Path(args.result_root)
    seeds = [42, 888, 2026]
    methods = ["Pure-SFT", "Pure-SFT+RAG_E0", "ICL_K2", "ICL_K2+RAG_E0"]

    records = []

    for seed in seeds:
        p = root / f"seed{seed}" / "metrics.json"
        if not p.exists():
            print(f"[MISSING] {p}")
            continue

        with p.open("r", encoding="utf-8") as f:
            m = json.load(f)

        for method in methods:
            for level in ["sequence", "profile"]:
                vals = m["methods"][method]["independent_test"][level]
                records.append({
                    "seed": seed,
                    "method": method,
                    "level": level,
                    **{
                        k: float(vals[k])
                        for k in ["roc_auc", "pr_auc", "accuracy", "f1", "mcc"]
                    },
                })

    if not records:
        raise RuntimeError("No completed seed metrics found.")

    df = pd.DataFrame(records)
    df.to_csv(root / "per_seed_metrics.csv", index=False)

    summary_rows = []

    print("\n" + "=" * 124)
    print("TASK4 INDEPENDENT FINAL OURS — 3-SEED SUMMARY")
    print("=" * 124)

    for method in methods:
        print(f"\n{method}")
        for level in ["sequence", "profile"]:
            g = df[(df["method"] == method) & (df["level"] == level)]
            if len(g) == 0:
                continue

            vals_out = {}
            for metric in ["roc_auc", "pr_auc", "accuracy", "f1", "mcc"]:
                x = g[metric].to_numpy(np.float64)
                mean = float(np.mean(x))
                sd = float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")
                vals_out[metric] = (mean, sd)

                summary_rows.append({
                    "method": method,
                    "level": level,
                    "metric": metric,
                    "mean": mean,
                    "sd": sd,
                    "n_seeds": int(len(x)),
                    "values": ";".join(f"{v:.10f}" for v in x),
                })

            print(
                f"  {level:<8s} | "
                f"ROC-AUC {vals_out['roc_auc'][0]:.6f} ± {vals_out['roc_auc'][1]:.6f} | "
                f"PR-AUC {vals_out['pr_auc'][0]:.6f} ± {vals_out['pr_auc'][1]:.6f} | "
                f"F1 {vals_out['f1'][0]:.6f} ± {vals_out['f1'][1]:.6f} | "
                f"MCC {vals_out['mcc'][0]:.6f} ± {vals_out['mcc'][1]:.6f}"
            )

    pd.DataFrame(summary_rows).to_csv(root / "summary.csv", index=False)
    dump_json(summary_rows, root / "summary.json")

    # Paired final-vs-Pure deltas by seed.
    paired = []
    for level in ["sequence", "profile"]:
        b = (
            df[(df["method"] == "Pure-SFT") & (df["level"] == level)]
            .sort_values("seed")
            .reset_index(drop=True)
        )
        f = (
            df[(df["method"] == "ICL_K2+RAG_E0") & (df["level"] == level)]
            .sort_values("seed")
            .reset_index(drop=True)
        )

        if len(b) == len(f) and len(b) > 0 and b["seed"].tolist() == f["seed"].tolist():
            for metric in ["roc_auc", "pr_auc", "f1", "mcc"]:
                d = f[metric].to_numpy(np.float64) - b[metric].to_numpy(np.float64)
                paired.append({
                    "level": level,
                    "metric": metric,
                    "mean_delta": float(np.mean(d)),
                    "sd_delta": float(np.std(d, ddof=1)) if len(d) > 1 else float("nan"),
                    "positive_seeds": int(np.sum(d > 0)),
                    "values": ";".join(f"{v:+.10f}" for v in d),
                })

    pd.DataFrame(paired).to_csv(root / "paired_final_vs_pure.csv", index=False)

    print("\nSaved:")
    print(" ", root / "per_seed_metrics.csv")
    print(" ", root / "summary.csv")
    print(" ", root / "paired_final_vs_pure.csv")


def main():
    args = parse_args()

    print("=" * 118)
    print("TASK4 INDEPENDENT FINAL OURS v1")
    print("=" * 118)
    print("stage       :", args.stage)
    print("seed        :", args.seed)
    print("data        :", args.data_dir)
    print("Pure models :", args.pure_model_root)
    print("Pure results:", args.pure_result_root)
    print("output      :", args.result_root)

    if torch.cuda.is_available():
        print("GPU         :", torch.cuda.get_device_name(0))
        print(
            "GPU memory  :",
            f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB",
        )

    if args.stage == "run":
        run_seed(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
