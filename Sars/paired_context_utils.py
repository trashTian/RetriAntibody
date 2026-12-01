#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Cached-neighbor context utilities for the SARS-CoV-2 retrieval comparison.

Provides the episode dataset used to replace the Same-Run K=2 context selector
with precomputed generic Top-2 neighbors while keeping the downstream consumer
fixed.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset as TorchDataset
from datasets import load_from_disk
from transformers import AutoModel, AutoTokenizer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from transformers import TrainingArguments

# Exact validated Task4 context consumer / dataset / inference implementation.
from icl_core import (
    SEED,
    Task4PureModel,
    strip_module_prefix,
    RepertoireEpisodeDataset,
    RepertoireEpisodeCollator,
    RepertoireContextICLModel,
    CompactICLTrainer,
    get_tokenizers,
    infer_episode_dataset,
    set_all_seeds,
)



K = 2

ROOT = "/HARD-DRIVE/GPJ/drugDiscovery/sars"

DEFAULT_DATA_BASE = (
    f"{ROOT}/QAS/stage2_sft_sars_10fold_seed888_clean"
)
DEFAULT_PURE_MODEL_BASE = (
    f"{ROOT}/trained_models/sft/sft_sars_clean_seed888"
)
DEFAULT_PURE_RESULT_ROOT = (
    f"{ROOT}/results/sars_pure_sft_seed888"
)
DEFAULT_MODEL_ROOT = (
    f"{ROOT}/trained_models/"
    "task4_rq2_paired_context_selection_10fold_v2_seed888"
)
DEFAULT_OUTPUT_ROOT = (
    f"{ROOT}/results/"
    "task4_rq2_paired_context_selection_10fold_v2_seed888"
)
DEFAULT_QWEN = (
    "/HARD-DRIVE/GPJ/drugDiscovery/LLMModels/Qwen3-0.6B"
)
DEFAULT_ESM = (
    "/HARD-DRIVE/GPJ/drugDiscovery/LLMModels/esm2_t33_650M_UR50D"
)
DEFAULT_MLP = (
    f"{ROOT}/trained_models/pretrained/stage1_projector_weights.pt"
)


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Task4 RQ2 paired SAME_RUN vs GENERIC K=2 ICL, outer-10",
    )

    p.add_argument(
        "--stage",
        choices=["prepare", "fold", "launch", "summarize", "all"],
        default="fold",
    )
    p.add_argument("--outer_fold", type=int, default=0)
    p.add_argument("--folds", type=str, default="0,1,2,3,4,5,6,7,8,9")
    p.add_argument("--devices", type=str, default="0,1,2,3")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)

    p.add_argument("--data_base_dir", default=DEFAULT_DATA_BASE)
    p.add_argument("--pure_model_base_dir", default=DEFAULT_PURE_MODEL_BASE)
    p.add_argument("--pure_result_root", default=DEFAULT_PURE_RESULT_ROOT)
    p.add_argument("--model_output_root", default=DEFAULT_MODEL_ROOT)
    p.add_argument("--output_root", default=DEFAULT_OUTPUT_ROOT)

    p.add_argument("--qwen_path", default=DEFAULT_QWEN)
    p.add_argument("--esm_path", default=DEFAULT_ESM)
    p.add_argument("--mlp_ckpt", default=DEFAULT_MLP)

    # Fixed paired protocol.
    p.add_argument("--min_run_size", type=int, default=9)
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--qwen_lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.03)

    p.add_argument("--infer_batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=4)

    # Shared generic-retrieval embedding cache.
    p.add_argument("--embed_batch_size", type=int, default=32)
    p.add_argument("--max_seq_length", type=int, default=512)
    p.add_argument("--retrieval_query_chunk", type=int, default=256)
    p.add_argument("--retrieval_bank_chunk", type=int, default=8192)
    p.add_argument(
        "--reuse_embedding_cache",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    # Model-constructor compatibility.
    p.add_argument("--esm_strategy", type=str, default="lora")
    p.add_argument("--qwen_strategy", type=str, default="lora")
    p.add_argument("--projector_lr", type=float, default=1e-4)
    p.add_argument("--esm_lr", type=float, default=5e-5)

    p.add_argument("--trim_fraction", type=float, default=0.05)
    p.add_argument("--overwrite", action="store_true")

    return p.parse_args()


def parse_csv_ints(s: str) -> List[int]:
    out = sorted(set(int(x.strip()) for x in str(s).split(",") if x.strip()))
    if not out:
        raise ValueError("empty integer list")
    return out


def parse_devices(s: str) -> List[str]:
    out = [x.strip() for x in str(s).split(",") if x.strip()]
    if not out:
        raise ValueError("--devices is empty")
    return out


# =============================================================================
# Basic utilities
# =============================================================================

def dump_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def conv(v):
        if isinstance(v, dict):
            return {str(k): conv(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [conv(x) for x in v]
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.integer):
            return int(v)
        if isinstance(v, np.floating):
            return float(v)
        if isinstance(v, Path):
            return str(v)
        return v

    with path.open("w", encoding="utf-8") as f:
        json.dump(conv(obj), f, indent=2, ensure_ascii=False, allow_nan=True)


def sigmoid_np(z):
    z = np.asarray(z, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def sequence_metrics(y, logit):
    y = np.asarray(y, dtype=np.int64)
    z = np.asarray(logit, dtype=np.float64)
    p = sigmoid_np(z)
    pred = (p >= 0.5).astype(np.int64)

    return {
        "AUC": float(roc_auc_score(y, z)),
        "PR_AUC": float(average_precision_score(y, p)),
        "MCC_05": float(matthews_corrcoef(y, pred)),
        "F1_05": float(f1_score(y, pred, zero_division=0)),
        "ACC_05": float(accuracy_score(y, pred)),
        "N": int(len(y)),
    }


def trimmed_mean(x, frac):
    x = np.sort(np.asarray(x, dtype=np.float64))
    if len(x) == 0:
        return np.nan
    k = int(math.floor(len(x) * float(frac)))
    if k <= 0 or 2 * k >= len(x):
        return float(np.mean(x))
    return float(np.mean(x[k:len(x)-k]))


def run_level_metrics(df, prob_col, trim_fraction):
    rows = []
    for run, g in df.groupby("Run", sort=True):
        yy = np.unique(g["label"].to_numpy(np.int64))
        if len(yy) != 1:
            raise RuntimeError(f"Run {run} has inconsistent labels")
        rows.append({
            "Run": str(run),
            "label": int(yy[0]),
            "probability": trimmed_mean(
                g[prob_col].to_numpy(np.float64),
                trim_fraction,
            ),
        })

    prof = pd.DataFrame(rows)
    y = prof["label"].to_numpy(np.int64)
    p = prof["probability"].to_numpy(np.float64)

    return {
        "AUC": float(roc_auc_score(y, p)),
        "PR_AUC": float(average_precision_score(y, p)),
        "N_RUNS": int(len(prof)),
    }, prof


def mean_sd(x):
    a = np.asarray(x, dtype=np.float64)
    return (
        float(a.mean()),
        float(a.std(ddof=1)) if len(a) > 1 else 0.0,
    )


# =============================================================================
# Standalone generic ESM2 retrieval / outer-fold utilities
# =============================================================================


def parse_folds(s: str):
    out = sorted(set(int(x.strip()) for x in str(s).split(",") if x.strip()))
    if not out or any(x < 0 or x > 9 for x in out):
        raise ValueError("--folds must contain values from 0..9")
    return out


def fold_data_path(args, fold):
    return Path(args.data_base_dir) / f"fold_{int(fold)}"


def outer_pure_model_path(args, fold):
    return (
        Path(args.pure_model_base_dir)
        / f"fold_{int(fold)}"
        / f"pure_sft_sars_fold{int(fold)}"
        / "pytorch_model.bin"
    )


def pure_prediction_path(args, fold):
    return (
        Path(args.pure_result_root)
        / f"fold_{int(fold)}"
        / "sequence_predictions.csv"
    )


def normalize_seq(x) -> str:
    return "".join(str(x).strip().upper().split())


def load_outer_fold(args, fold):
    p = fold_data_path(args, fold)
    if not p.exists():
        raise FileNotFoundError(p)
    ds = load_from_disk(str(p))
    if "train" not in ds or "test" not in ds:
        raise RuntimeError(f"{p}: expected DatasetDict with train/test")
    return ds["train"], ds["test"]


def load_outer_pure(args, fold, qtok, neg_id, pos_id):
    p = outer_pure_model_path(args, fold)
    if not p.exists():
        raise FileNotFoundError(p)

    model = Task4PureModel(args, qtok, neg_id, pos_id)
    state = torch.load(p, map_location="cpu", weights_only=False)
    state = strip_module_prefix(state)
    model.load_state_dict(state, strict=True)
    print(f"[fold {fold}] strictly loaded outer Pure-SFT:\n  {p}")
    return model


def load_pure_test_predictions(args, fold, test_raw):
    p = pure_prediction_path(args, fold)
    if not p.exists():
        raise FileNotFoundError(p)

    df = pd.read_csv(p)
    req = {"sample_id", "Run", "label", "logit", "probability"}
    missing = req - set(df.columns)
    if missing:
        raise RuntimeError(f"{p} missing columns: {sorted(missing)}")

    raw_ids = np.asarray(test_raw["sample_id"], dtype=np.int64)
    got_ids = df["sample_id"].to_numpy(np.int64)
    if not np.array_equal(raw_ids, got_ids):
        raise RuntimeError(f"fold {fold}: Pure-SFT/test sample_id mismatch")

    raw_runs = np.asarray([str(x) for x in test_raw["Run"]], dtype=object)
    got_runs = df["Run"].astype(str).to_numpy(object)
    if not np.array_equal(raw_runs, got_runs):
        raise RuntimeError(f"fold {fold}: Pure-SFT/test Run mismatch")

    raw_y = np.asarray(test_raw["label"], dtype=np.int64)
    if not np.array_equal(raw_y, df["label"].to_numpy(np.int64)):
        raise RuntimeError(f"fold {fold}: Pure-SFT/test label mismatch")

    err = float(
        np.max(
            np.abs(
                sigmoid_np(df["logit"].to_numpy(np.float64))
                - df["probability"].to_numpy(np.float64)
            )
        )
    )
    if err > 1e-5:
        raise RuntimeError(f"fold {fold}: Pure-SFT sigmoid/logit mismatch {err}")

    return df


class SimpleSeqDataset(TorchDataset):
    def __init__(self, seqs):
        self.seqs = list(seqs)

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, i):
        return int(i), self.seqs[i]


class ESMSeqCollator:
    def __init__(self, tok, max_seq_length):
        self.tok = tok
        self.max_seq_length = int(max_seq_length)

    def __call__(self, batch):
        idx = [x[0] for x in batch]
        seq = [x[1] for x in batch]
        enc = self.tok(
            seq,
            padding=True,
            truncation=True,
            max_length=self.max_seq_length,
            return_tensors="pt",
        )
        return {
            "index": torch.tensor(idx, dtype=torch.long),
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
        }


def shared_embedding_cache_path(args):
    return Path(args.output_root) / "shared_pretrained_esm2_unique_sequences.npz"


def collect_unique_sequences(args):
    seqs = set()
    for fold in parse_folds(args.folds):
        tr, te = load_outer_fold(args, fold)
        seqs.update(normalize_seq(x) for x in tr["sequence"])
        seqs.update(normalize_seq(x) for x in te["sequence"])
    out = sorted(seqs)
    if not out:
        raise RuntimeError("No sequences found")
    return out


def prepare_shared_embeddings(args):
    path = shared_embedding_cache_path(args)
    path.parent.mkdir(parents=True, exist_ok=True)

    if args.reuse_embedding_cache and path.exists():
        with np.load(path, allow_pickle=False) as z:
            if {"sequence", "embedding"}.issubset(z.files):
                print(f"[PREPARE] reuse: {path}")
                print(f"[PREPARE] unique sequences={len(z['sequence']):,}")
                return

    seqs = collect_unique_sequences(args)

    print("=" * 118)
    print("TASK4 RQ2 — PRETRAINED ESM2 WHOLE-SEQUENCE EMBEDDING CACHE")
    print("=" * 118)
    print(f"unique sequences : {len(seqs):,}")
    print(f"ESM2             : {args.esm_path}")
    print(f"device           : {args.device}")
    print(f"batch            : {args.embed_batch_size}")
    print("=" * 118)

    device = torch.device(args.device)
    tok = AutoTokenizer.from_pretrained(args.esm_path)
    model = AutoModel.from_pretrained(args.esm_path)
    model.eval().to(device)

    loader = DataLoader(
        SimpleSeqDataset(seqs),
        batch_size=int(args.embed_batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=True,
        collate_fn=ESMSeqCollator(tok, args.max_seq_length),
    )

    idx_all = []
    emb_all = []

    for step, batch in enumerate(loader, 1):
        ids = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=(device.type == "cuda"),
        ):
            h = model(
                input_ids=ids,
                attention_mask=mask,
            ).last_hidden_state

        # ESM convention: exclude BOS and EOS; padding already masked.
        valid = mask.bool().clone()
        valid[:, 0] = False
        lengths = mask.long().sum(dim=1)
        row = torch.arange(len(ids), device=device)
        eos = torch.clamp(lengths - 1, min=0)
        valid[row, eos] = False

        pooled = (
            h.float() * valid.unsqueeze(-1).float()
        ).sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp_min(1).float()

        pooled = torch.nn.functional.normalize(
            pooled.float(), p=2, dim=1
        )

        idx_all.append(batch["index"].numpy())
        emb_all.append(pooled.cpu().to(torch.float16).numpy())

        if step % 50 == 0 or step == len(loader):
            done = min(step * int(args.embed_batch_size), len(seqs))
            print(f"[PREPARE] {done:,}/{len(seqs):,}", flush=True)

    idx = np.concatenate(idx_all)
    emb = np.concatenate(emb_all)
    order = np.argsort(idx)
    emb = emb[order]

    max_len = max(len(s) for s in seqs)
    np.savez_compressed(
        path,
        sequence=np.asarray(seqs, dtype=f"<U{max_len}"),
        embedding=emb,
    )

    dump_json(
        {
            "representation": (
                "pretrained ESM2-650M final-layer residue embeddings, "
                "BOS/EOS excluded, whole-sequence mean pool, L2-normalized"
            ),
            "n_unique_sequences": len(seqs),
            "embedding_dim": int(emb.shape[1]),
            "max_seq_length": int(args.max_seq_length),
            "cache": str(path),
        },
        Path(args.output_root) / "embedding_cache_manifest.json",
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_embedding_lookup(args):
    path = shared_embedding_cache_path(args)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing embedding cache:\n{path}\nRun --stage prepare first."
        )
    z = np.load(path, allow_pickle=False)
    seq = z["sequence"].astype(str)
    emb = np.asarray(z["embedding"], dtype=np.float16)
    lookup = {s: i for i, s in enumerate(seq.tolist())}
    return lookup, emb


def embeddings_for_raw(raw, lookup, emb):
    seqs = [normalize_seq(x) for x in raw["sequence"]]
    ids = []
    for s in seqs:
        if s not in lookup:
            raise RuntimeError(
                "Sequence absent from shared embedding cache. "
                "Re-run --stage prepare with --no-reuse_embedding_cache."
            )
        ids.append(lookup[s])
    return np.asarray(emb[np.asarray(ids, dtype=np.int64)], dtype=np.float32)


def same_pool_cosine_topk(
    embeddings,
    K,
    device,
    query_chunk=256,
    bank_chunk=8192,
):
    x = np.asarray(embeddings, dtype=np.float32)
    x = x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)

    n = len(x)
    if n <= K:
        raise RuntimeError(f"Need >K rows, got n={n}, K={K}")

    out_sim = np.empty((n, K), dtype=np.float32)
    out_idx = np.empty((n, K), dtype=np.int64)

    dev = torch.device(device)

    for qs in range(0, n, int(query_chunk)):
        qe = min(qs + int(query_chunk), n)
        q = torch.from_numpy(x[qs:qe]).to(dev, dtype=torch.float16)
        nq = qe - qs

        best_s = torch.full(
            (nq, K),
            -float("inf"),
            device=dev,
            dtype=torch.float32,
        )
        best_i = torch.full(
            (nq, K),
            -1,
            device=dev,
            dtype=torch.long,
        )

        for bs in range(0, n, int(bank_chunk)):
            be = min(bs + int(bank_chunk), n)
            b = torch.from_numpy(x[bs:be]).to(dev, dtype=torch.float16)
            sim = (q @ b.T).float()

            # Exclude query ROW itself. Exact duplicate sequences in other rows
            # remain eligible, matching the information budget of the existing
            # same-Run context protocol (which excludes query row, not duplicates).
            q_global = torch.arange(qs, qe, device=dev)
            inside = (q_global >= bs) & (q_global < be)
            if inside.any():
                rr = torch.nonzero(inside, as_tuple=False).squeeze(1)
                cc = q_global[inside] - bs
                sim[rr, cc] = -float("inf")

            lk = min(K, be - bs)
            sv, si = torch.topk(
                sim, k=lk, dim=1, largest=True, sorted=True
            )
            si = si + bs

            cat_s = torch.cat([best_s, sv], dim=1)
            cat_i = torch.cat([best_i, si], dim=1)

            best_s, pos = torch.topk(
                cat_s, k=K, dim=1, largest=True, sorted=True
            )
            best_i = torch.gather(cat_i, 1, pos)

            del b, sim, sv, si, cat_s, cat_i, pos

        out_sim[qs:qe] = best_s.cpu().numpy()
        out_idx[qs:qe] = best_i.cpu().numpy()

        print(f"[GENERIC RETRIEVAL] {qe:,}/{n:,}", flush=True)

        del q, best_s, best_i
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if np.any(out_idx < 0):
        raise RuntimeError("Generic Top-K retrieval produced invalid index")

    return out_sim, out_idx


def eligible_query_indices(raw, min_run_size):
    runs = np.asarray([str(x) for x in raw["Run"]], dtype=object)
    counts = defaultdict(int)
    for r in runs.tolist():
        counts[str(r)] += 1

    eligible_runs = {
        r for r, n in counts.items()
        if int(n) >= int(min_run_size)
    }
    qidx = np.asarray(
        [i for i, r in enumerate(runs.tolist()) if str(r) in eligible_runs],
        dtype=np.int64,
    )

    y = np.asarray(raw["label"], dtype=np.int64)[qidx]
    if len(qidx) == 0 or len(np.unique(y)) != 2:
        raise RuntimeError(
            "Generic query population must be non-empty and contain both labels"
        )
    return qidx, eligible_runs


class GenericSimilarityEpisodeDataset(TorchDataset):
    """
    K generic sequence-similar peers followed by one query.

    Run is used ONLY:
      (a) to preserve the same query eligibility population as the task-aligned
          K=2 protocol;
      (b) for diagnostics after retrieval.

    Run is NEVER used to select peers.
    """

    def __init__(
        self,
        raw_ds,
        neighbor_idx,
        neighbor_sim,
        K,
        min_run_size,
        context_repeat=0,
    ):
        super().__init__()
        self.raw = raw_ds
        self.K = int(K)
        self.neighbor_idx = np.asarray(neighbor_idx, dtype=np.int64)
        self.neighbor_sim = np.asarray(neighbor_sim, dtype=np.float32)
        self.context_repeat = int(context_repeat)

        if self.neighbor_idx.shape != (len(raw_ds), self.K):
            raise RuntimeError(
                f"neighbor_idx shape {self.neighbor_idx.shape} "
                f"!= {(len(raw_ds), self.K)}"
            )

        req = {"sample_id", "Run", "sequence", "label"}
        missing = req - set(raw_ds.column_names)
        if missing:
            raise RuntimeError(f"Dataset missing fields: {sorted(missing)}")

        self.query_indices, self.eligible_runs = eligible_query_indices(
            raw_ds, min_run_size
        )

    def __len__(self):
        return int(len(self.query_indices))

    def __getitem__(self, item_idx):
        qidx = int(self.query_indices[int(item_idx)])
        q = self.raw[qidx]

        peer_idx = self.neighbor_idx[qidx, : self.K]
        if np.any(peer_idx == qidx):
            raise RuntimeError("Query row leaked into generic peer set")

        peer_sequences = [
            str(self.raw[int(i)]["sequence"])
            for i in peer_idx.tolist()
        ]
        peer_ids = [
            int(self.raw[int(i)]["sample_id"])
            for i in peer_idx.tolist()
        ]

        peer_runs = [
            str(self.raw[int(i)]["Run"])
            for i in peer_idx.tolist()
        ]

        return {
            "sequences": peer_sequences + [str(q["sequence"])],
            "labels": int(q["label"]),
            "query_sample_id": int(q["sample_id"]),
            "query_run": str(q["Run"]),
            # Metadata only; inference utility expects one donor_Run field.
            "donor_run": "GENERIC_SIMILARITY:" + "|".join(peer_runs),
            "peer_sample_ids": peer_ids,
            "context_repeat": int(self.context_repeat),
        }


def retrieval_cache_path(args, fold, split_name):
    return (
        Path(args.output_root)
        / f"fold_{fold}"
        / f"{split_name}_generic_top{K}.npz"
    )


def get_or_build_split_retrieval(
    args,
    fold,
    split_name,
    raw,
    lookup,
    shared_emb,
):
    p = retrieval_cache_path(args, fold, split_name)
    p.parent.mkdir(parents=True, exist_ok=True)

    if p.exists() and not args.overwrite:
        z = np.load(p, allow_pickle=False)
        idx = np.asarray(z["neighbor_idx"], dtype=np.int64)
        sim = np.asarray(z["neighbor_sim"], dtype=np.float32)
        sample_id = np.asarray(z["sample_id"], dtype=np.int64)

        expected = np.asarray(raw["sample_id"], dtype=np.int64)
        if (
            idx.shape == (len(raw), K)
            and sim.shape == (len(raw), K)
            and np.array_equal(sample_id, expected)
        ):
            print(f"[fold {fold} {split_name}] reuse generic retrieval: {p}")
            return idx, sim

    emb = embeddings_for_raw(raw, lookup, shared_emb)

    sim, idx = same_pool_cosine_topk(
        emb,
        K=K,
        device=args.device,
        query_chunk=args.retrieval_query_chunk,
        bank_chunk=args.retrieval_bank_chunk,
    )

    np.savez_compressed(
        p,
        neighbor_idx=idx.astype(np.int32),
        neighbor_sim=sim.astype(np.float32),
        sample_id=np.asarray(raw["sample_id"], dtype=np.int64),
    )
    return idx, sim


def retrieval_diagnostics(raw, idx, sim, min_run_size):
    qidx, _ = eligible_query_indices(raw, min_run_size)
    runs = np.asarray([str(x) for x in raw["Run"]], dtype=object)

    same = []
    for q in qidx.tolist():
        for j in idx[q].tolist():
            same.append(str(runs[q]) == str(runs[int(j)]))

    top1 = sim[qidx, 0]
    top2 = sim[qidx, 1]

    return {
        "n_eligible_queries": int(len(qidx)),
        "mean_top1_cosine": float(np.mean(top1)),
        "mean_top2_cosine": float(np.mean(top2)),
        "median_top1_cosine": float(np.median(top1)),
        "fraction_generic_peers_accidentally_same_run": float(np.mean(same)),
        "fraction_queries_both_generic_peers_same_run": float(
            np.mean(
                [
                    (
                        str(runs[q]) == str(runs[int(idx[q, 0])])
                        and str(runs[q]) == str(runs[int(idx[q, 1])])
                    )
                    for q in qidx.tolist()
                ]
            )
        ),
    }


# =============================================================================
# Neutral prompt — IDENTICAL for SAME_RUN and GENERIC
# =============================================================================

class NeutralContextICLModel(RepertoireContextICLModel):
    def _build_prompt_buffers(self, tok):
        im_start = tok.convert_tokens_to_ids("<|im_start|>")
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        if im_start is None or im_end is None or im_start < 0 or im_end < 0:
            raise RuntimeError("Qwen ChatML special tokens are unavailable.")

        user = tok.encode("user", add_special_tokens=False)
        assistant = tok.encode("assistant", add_special_tokens=False)
        nl = tok.encode("\n", add_special_tokens=False)

        intro = (
            f"You are given {self.K} unlabeled context sequence"
            + ("s" if self.K != 1 else "")
            + ". Use the context sequences together with the query sequence "
              "to predict the query class.\n"
        )

        self._reg_ids(
            "prefix_ids",
            [im_start]
            + user
            + nl
            + tok.encode(intro, add_special_tokens=False),
        )

        for j in range(self.K):
            self._reg_ids(
                f"context_marker_{j}_ids",
                tok.encode(
                    f"\nUnlabeled context sequence {j + 1}:\n",
                    add_special_tokens=False,
                ),
            )

        self._reg_ids(
            "query_marker_ids",
            tok.encode("\nQuery sequence:\n", add_special_tokens=False),
        )

        suffix = (
            tok.encode(
                "\nPredict the class of the query sequence. "
                "Return only the class token 0 or 1.",
                add_special_tokens=False,
            )
            + [im_end]
            + nl
            + [im_start]
            + assistant
            + nl
        )
        self._reg_ids("suffix_ids", suffix)


# =============================================================================
# Paired dataset construction
# =============================================================================

def make_same_run_dataset(raw, args, fold, split_name):
    # train_mode=False intentionally freezes one deterministic K=2 context
    # set per query for the full 3-epoch paired control.
    split_offset = {
        "train": 0,
        "test": 100000,
    }[split_name]

    return RepertoireEpisodeDataset(
        raw_ds=raw,
        K=K,
        min_run_size=args.min_run_size,
        mode="same",
        train_mode=False,
        seed=SEED + 1000 * int(fold) + split_offset,
        context_repeat=0,
    )


def make_generic_dataset(raw, idx, sim, args):
    return GenericSimilarityEpisodeDataset(
        raw_ds=raw,
        neighbor_idx=idx,
        neighbor_sim=sim,
        K=K,
        min_run_size=args.min_run_size,
        context_repeat=0,
    )


def assert_same_query_population(a, b, raw, label):
    ai = np.asarray(a.query_indices, dtype=np.int64)
    bi = np.asarray(b.query_indices, dtype=np.int64)

    a_ids = np.asarray(raw["sample_id"], dtype=np.int64)[ai]
    b_ids = np.asarray(raw["sample_id"], dtype=np.int64)[bi]

    if not np.array_equal(a_ids, b_ids):
        raise RuntimeError(
            f"{label}: SAME_RUN and GENERIC query populations differ"
        )


# =============================================================================
# Generic-retrieval diagnostics
# =============================================================================

def generic_extra_diagnostics(raw, idx, args):
    qidx, _ = eligible_query_indices(raw, args.min_run_size)
    seq = np.asarray(
        [normalize_seq(x) for x in raw["sequence"]],
        dtype=object,
    )
    runs = np.asarray([str(x) for x in raw["Run"]], dtype=object)

    peer_exact = []
    query_any_exact = []
    query_same_counts = []

    for q in qidx.tolist():
        peers = np.asarray(idx[q, :K], dtype=np.int64)

        exact = [seq[q] == seq[int(j)] for j in peers.tolist()]
        same = [str(runs[q]) == str(runs[int(j)]) for j in peers.tolist()]

        peer_exact.extend(exact)
        query_any_exact.append(any(exact))
        query_same_counts.append(sum(bool(x) for x in same))

    query_same_counts = np.asarray(query_same_counts, dtype=np.int64)

    return {
        "peer_exact_sequence_fraction": float(np.mean(peer_exact)),
        "query_any_exact_sequence_peer_fraction": float(
            np.mean(query_any_exact)
        ),
        "query_same_run_peer_count_fraction_0": float(
            np.mean(query_same_counts == 0)
        ),
        "query_same_run_peer_count_fraction_1": float(
            np.mean(query_same_counts == 1)
        ),
        "query_same_run_peer_count_fraction_2": float(
            np.mean(query_same_counts == 2)
        ),
    }


# =============================================================================
# Fixed 3-epoch branch training
# =============================================================================

def save_trainable_delta(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    state = model.state_dict()
    delta = {
        k: v.detach().cpu()
        for k, v in state.items()
        if k in trainable
    }
    if not delta:
        raise RuntimeError("Trainable delta is empty")

    torch.save(delta, path)
    return len(delta)


def train_branch(
    args,
    fold,
    branch_name,
    train_ds,
    test_ds,
    qtok,
    etok,
    neg_id,
    pos_id,
    pure_logit_by_id,
):
    branch_name = str(branch_name).upper()
    if branch_name not in {"SAME_RUN", "GENERIC"}:
        raise ValueError(branch_name)

    model_dir = (
        Path(args.model_output_root)
        / f"fold_{fold}"
        / branch_name
    )
    model_dir.mkdir(parents=True, exist_ok=True)

    # Exact same seed for both paired branches.
    branch_seed = SEED + 1000 * int(fold) + 4242
    set_all_seeds(branch_seed)

    pure = load_outer_pure(
        args, fold, qtok, neg_id, pos_id
    )
    model = NeutralContextICLModel(
        pure, qtok, neg_id, pos_id, K
    )
    del pure
    gc.collect()

    collator = RepertoireEpisodeCollator(
        etok,
        include_metadata=False,
    )

    targs = TrainingArguments(
        output_dir=str(model_dir),
        seed=branch_seed,
        data_seed=branch_seed,
        per_device_train_batch_size=int(args.batch_size),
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

        # Critical paired-control choice:
        # fixed 3 epochs, NO validation, NO checkpoint selection.
        eval_strategy="no",
        save_strategy="no",
        load_best_model_at_end=False,

        label_names=["labels"],
        remove_unused_columns=False,
        report_to="none",
        ddp_find_unused_parameters=False,
        dataloader_num_workers=int(args.num_workers),
        dataloader_pin_memory=True,
    )

    trainer = CompactICLTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        data_collator=collator,
    )

    print("\n" + "=" * 122)
    print(
        f"FOLD {fold} | {branch_name} | "
        f"fixed {args.epochs:g} epochs | "
        "NO VALIDATION / NO BEST-CHECKPOINT SELECTION"
    )
    print("=" * 122)

    trainer.train()

    model = trainer.accelerator.unwrap_model(trainer.model)

    delta_path = model_dir / "final_context_delta.bin"
    n_delta = save_trainable_delta(model, delta_path)

    model.to(torch.device(args.device))
    model.eval()

    meta_collator = RepertoireEpisodeCollator(
        etok,
        include_metadata=True,
    )

    pred = infer_episode_dataset(
        model=model,
        dataset=test_ds,
        collator=meta_collator,
        batch_size=args.infer_batch_size,
        device=torch.device(args.device),
        pure_logit_by_id=pure_logit_by_id,
        num_workers=args.num_workers,
    )

    pred["branch"] = branch_name

    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return pred, delta_path, n_delta


# =============================================================================
# One outer fold
# =============================================================================

def run_fold(args, fold):
    fold = int(fold)
    if fold < 0 or fold > 9:
        raise ValueError("outer fold must be 0..9")

    outdir = Path(args.output_root) / f"fold_{fold}"
    done = outdir / "paired_metrics.json"

    if done.exists() and not args.overwrite:
        print(f"[fold {fold}] complete -> SKIP: {done}")
        return

    if args.overwrite:
        if outdir.exists():
            shutil.rmtree(outdir)
        fold_model_dir = Path(args.model_output_root) / f"fold_{fold}"
        if fold_model_dir.exists():
            shutil.rmtree(fold_model_dir)

    outdir.mkdir(parents=True, exist_ok=True)

    outer_train, outer_test = load_outer_fold(args, fold)

    # Generic Top-2 within the SAME current split.
    lookup, shared_emb = load_embedding_lookup(args)

    tr_idx, tr_sim = get_or_build_split_retrieval(
        args=args,
        fold=fold,
        split_name="paired_train",
        raw=outer_train,
        lookup=lookup,
        shared_emb=shared_emb,
    )
    te_idx, te_sim = get_or_build_split_retrieval(
        args=args,
        fold=fold,
        split_name="paired_test",
        raw=outer_test,
        lookup=lookup,
        shared_emb=shared_emb,
    )

    generic_train = make_generic_dataset(
        outer_train, tr_idx, tr_sim, args
    )
    generic_test = make_generic_dataset(
        outer_test, te_idx, te_sim, args
    )

    same_train = make_same_run_dataset(
        outer_train, args, fold, "train"
    )
    same_test = make_same_run_dataset(
        outer_test, args, fold, "test"
    )

    # Strictly identical query populations.
    assert_same_query_population(
        same_train, generic_train, outer_train, "TRAIN"
    )
    assert_same_query_population(
        same_test, generic_test, outer_test, "TEST"
    )

    # Generic diagnostics before any model training.
    generic_diag_train = retrieval_diagnostics(
        outer_train,
        tr_idx,
        tr_sim,
        args.min_run_size,
    )
    generic_diag_train.update(
        generic_extra_diagnostics(
            outer_train, tr_idx, args
        )
    )

    generic_diag_test = retrieval_diagnostics(
        outer_test,
        te_idx,
        te_sim,
        args.min_run_size,
    )
    generic_diag_test.update(
        generic_extra_diagnostics(
            outer_test, te_idx, args
        )
    )

    qtok, etok, neg_id, pos_id = get_tokenizers(args)

    pure_df = load_pure_test_predictions(
        args, fold, outer_test
    )
    pure_logit_by_id = {
        int(r.sample_id): float(r.logit)
        for r in pure_df.itertuples()
    }

    print("\n" + "=" * 126)
    print(f"TASK4 RQ2 PAIRED CONTROL — OUTER FOLD {fold}")
    print("=" * 126)
    print(f"outer TRAIN sequences : {len(outer_train):,}")
    print(f"outer TEST sequences  : {len(outer_test):,}")
    print(f"paired TRAIN queries  : {len(same_train):,}")
    print(f"paired TEST queries   : {len(same_test):,}")
    print(f"K                     : {K}")
    print(f"epochs                : {args.epochs:g} [FIXED]")
    print("prompt                : NEUTRAL and IDENTICAL")
    print("checkpoint selection  : NONE")
    print("outer TEST in training: NO")
    print(
        "generic TEST peer same-Run rate: "
        f"{generic_diag_test['fraction_generic_peers_accidentally_same_run']:.3%}"
    )
    print(
        "generic TEST any exact duplicate: "
        f"{generic_diag_test['query_any_exact_sequence_peer_fraction']:.3%}"
    )
    print("=" * 126)

    # Train SAME_RUN and GENERIC from the SAME frozen initializer, with SAME seed.
    same_pred, same_delta, same_n = train_branch(
        args=args,
        fold=fold,
        branch_name="SAME_RUN",
        train_ds=same_train,
        test_ds=same_test,
        qtok=qtok,
        etok=etok,
        neg_id=neg_id,
        pos_id=pos_id,
        pure_logit_by_id=pure_logit_by_id,
    )

    generic_pred, generic_delta, generic_n = train_branch(
        args=args,
        fold=fold,
        branch_name="GENERIC",
        train_ds=generic_train,
        test_ds=generic_test,
        qtok=qtok,
        etok=etok,
        neg_id=neg_id,
        pos_id=pos_id,
        pure_logit_by_id=pure_logit_by_id,
    )

    # Strict sample-wise alignment.
    s = same_pred[
        ["sample_id", "Run", "label", "pure_logit", "model_logit",
         "arithmetic_logit", "peer_sample_ids"]
    ].copy()
    s = s.rename(columns={
        "model_logit": "same_run_logit",
        "arithmetic_logit": "same_run_arithmetic_logit",
        "peer_sample_ids": "same_run_peer_sample_ids",
    })

    g = generic_pred[
        ["sample_id", "Run", "label", "pure_logit", "model_logit",
         "arithmetic_logit", "peer_sample_ids"]
    ].copy()
    g = g.rename(columns={
        "model_logit": "generic_logit",
        "arithmetic_logit": "generic_arithmetic_logit",
        "peer_sample_ids": "generic_peer_sample_ids",
        "pure_logit": "generic_pure_logit",
        "Run": "generic_Run",
        "label": "generic_label",
    })

    merged = s.merge(
        g,
        on="sample_id",
        how="inner",
        validate="one_to_one",
    )

    if len(merged) != len(s) or len(merged) != len(g):
        raise RuntimeError("Paired TEST sample alignment failure")

    if not np.array_equal(
        merged["label"].to_numpy(np.int64),
        merged["generic_label"].to_numpy(np.int64),
    ):
        raise RuntimeError("Paired TEST label mismatch")

    if not np.array_equal(
        merged["Run"].astype(str).to_numpy(object),
        merged["generic_Run"].astype(str).to_numpy(object),
    ):
        raise RuntimeError("Paired TEST Run mismatch")

    max_pure_diff = float(
        np.max(
            np.abs(
                merged["pure_logit"].to_numpy(np.float64)
                - merged["generic_pure_logit"].to_numpy(np.float64)
            )
        )
    )
    if max_pure_diff > 1e-8:
        raise RuntimeError(
            f"Pure logit mismatch between paired branches: {max_pure_diff}"
        )

    merged.drop(
        columns=["generic_Run", "generic_label", "generic_pure_logit"],
        inplace=True,
    )

    y = merged["label"].to_numpy(np.int64)
    z_pure = merged["pure_logit"].to_numpy(np.float64)
    z_same = merged["same_run_logit"].to_numpy(np.float64)
    z_generic = merged["generic_logit"].to_numpy(np.float64)

    pure_m = sequence_metrics(y, z_pure)
    same_m = sequence_metrics(y, z_same)
    generic_m = sequence_metrics(y, z_generic)

    merged["pure_probability"] = sigmoid_np(z_pure)
    merged["same_run_probability"] = sigmoid_np(z_same)
    merged["generic_probability"] = sigmoid_np(z_generic)

    run_pure, run_pure_df = run_level_metrics(
        merged, "pure_probability", args.trim_fraction
    )
    run_same, run_same_df = run_level_metrics(
        merged, "same_run_probability", args.trim_fraction
    )
    run_generic, run_generic_df = run_level_metrics(
        merged, "generic_probability", args.trim_fraction
    )

    pred_path = outdir / "paired_sequence_predictions.csv.gz"
    merged.to_csv(pred_path, index=False, compression="gzip")

    run_pure_df.to_csv(outdir / "run_predictions_pure.csv", index=False)
    run_same_df.to_csv(outdir / "run_predictions_same_run.csv", index=False)
    run_generic_df.to_csv(outdir / "run_predictions_generic.csv", index=False)

    result = {
        "experiment": "task4_rq2_paired_context_selection_10fold_v2",
        "outer_fold": fold,
        "protocol": {
            "K": K,
            "epochs_fixed": float(args.epochs),
            "validation_used": False,
            "checkpoint_selection": "none",
            "prompt": "neutral and identical",
            "same_run_context": "two deterministic unlabeled peers from query Run",
            "generic_context": (
                "pretrained ESM2 whole-sequence cosine Top-2 "
                "from the current unlabeled split"
            ),
            "context_labels_supplied": False,
            "outer_test_used_in_training": False,
        },
        "counts": {
            "outer_train_sequences": len(outer_train),
            "outer_test_sequences": len(outer_test),
            "paired_train_queries": len(same_train),
            "paired_test_queries": len(same_test),
        },
        "sequence_level": {
            "Pure": pure_m,
            "SameRun": same_m,
            "Generic": generic_m,
            "paired_deltas": {
                "SameRun_minus_Generic_AUC": (
                    same_m["AUC"] - generic_m["AUC"]
                ),
                "SameRun_minus_Generic_PR_AUC": (
                    same_m["PR_AUC"] - generic_m["PR_AUC"]
                ),
                "SameRun_minus_Pure_AUC": (
                    same_m["AUC"] - pure_m["AUC"]
                ),
                "Generic_minus_Pure_AUC": (
                    generic_m["AUC"] - pure_m["AUC"]
                ),
            },
        },
        "run_level": {
            "Pure": run_pure,
            "SameRun": run_same,
            "Generic": run_generic,
            "paired_deltas": {
                "SameRun_minus_Generic_AUC": (
                    run_same["AUC"] - run_generic["AUC"]
                ),
                "SameRun_minus_Pure_AUC": (
                    run_same["AUC"] - run_pure["AUC"]
                ),
                "Generic_minus_Pure_AUC": (
                    run_generic["AUC"] - run_pure["AUC"]
                ),
            },
        },
        "generic_retrieval_diagnostics": {
            "train": generic_diag_train,
            "test": generic_diag_test,
        },
        "artifacts": {
            "same_run_delta": str(same_delta),
            "generic_delta": str(generic_delta),
            "same_run_trainable_tensors": int(same_n),
            "generic_trainable_tensors": int(generic_n),
            "paired_predictions": str(pred_path),
        },
    }

    dump_json(result, done)
    dump_json(
        result["generic_retrieval_diagnostics"],
        outdir / "generic_retrieval_diagnostics.json",
    )

    print("\n" + "-" * 126)
    print(f"OUTER TEST — PAIRED FOLD {fold}")
    print("-" * 126)
    print(
        f"Pure AUC       : {pure_m['AUC']:.6f}"
    )
    print(
        f"Same-Run AUC   : {same_m['AUC']:.6f} "
        f"({same_m['AUC'] - pure_m['AUC']:+.6f} vs Pure)"
    )
    print(
        f"Generic AUC    : {generic_m['AUC']:.6f} "
        f"({generic_m['AUC'] - pure_m['AUC']:+.6f} vs Pure)"
    )
    print(
        f"Same-Run - Generic AUC: "
        f"{same_m['AUC'] - generic_m['AUC']:+.6f}"
    )
    print(
        "Generic peers same-Run: "
        f"{generic_diag_test['fraction_generic_peers_accidentally_same_run']:.3%}"
    )
    print(
        "Generic queries with >=1 exact duplicate peer: "
        f"{generic_diag_test['query_any_exact_sequence_peer_fraction']:.3%}"
    )
    print("-" * 126)


# =============================================================================
# 4-GPU launcher
# =============================================================================

def worker_common_args(args):
    out = [
        "--folds", args.folds,
        "--data_base_dir", args.data_base_dir,
        "--pure_model_base_dir", args.pure_model_base_dir,
        "--pure_result_root", args.pure_result_root,
        "--model_output_root", args.model_output_root,
        "--output_root", args.output_root,
        "--qwen_path", args.qwen_path,
        "--esm_path", args.esm_path,
        "--mlp_ckpt", args.mlp_ckpt,
        "--min_run_size", str(args.min_run_size),
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--grad_accum", str(args.grad_accum),
        "--qwen_lr", str(args.qwen_lr),
        "--weight_decay", str(args.weight_decay),
        "--warmup_ratio", str(args.warmup_ratio),
        "--infer_batch_size", str(args.infer_batch_size),
        "--num_workers", str(args.num_workers),
        "--embed_batch_size", str(args.embed_batch_size),
        "--max_seq_length", str(args.max_seq_length),
        "--retrieval_query_chunk", str(args.retrieval_query_chunk),
        "--retrieval_bank_chunk", str(args.retrieval_bank_chunk),
        "--esm_strategy", args.esm_strategy,
        "--qwen_strategy", args.qwen_strategy,
        "--projector_lr", str(args.projector_lr),
        "--esm_lr", str(args.esm_lr),
        "--trim_fraction", str(args.trim_fraction),
    ]
    if args.overwrite:
        out.append("--overwrite")
    return out


def launch_folds(args):
    folds = parse_csv_ints(args.folds)
    devices = parse_devices(args.devices)

    log_root = Path(args.output_root) / "launcher_logs"
    log_root.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 126)
    print("TASK4 RQ2 PAIRED CONTROL — 4-GPU LAUNCHER")
    print("=" * 126)
    print(f"folds   : {folds}")
    print(f"devices : {devices}")
    print(
        "schedule: each GPU runs ONE outer fold at a time; "
        "within a fold SAME_RUN and GENERIC train sequentially"
    )
    print("=" * 126)

    running = {}
    pending = list(folds)
    failures = []

    while pending or running:
        # Fill free GPUs.
        used_devices = {info["device"] for info in running.values()}
        free_devices = [d for d in devices if d not in used_devices]

        while pending and free_devices:
            fold = pending.pop(0)
            dev = free_devices.pop(0)

            log_path = log_root / f"fold_{fold}_gpu_{dev}.log"
            log_handle = open(log_path, "w", encoding="utf-8")

            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--stage", "fold",
                "--outer_fold", str(fold),
                "--device", "cuda:0",
                "--worker",
                *worker_common_args(args),
            ]

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(dev)
            env.setdefault(
                "PYTORCH_CUDA_ALLOC_CONF",
                "expandable_segments:True",
            )

            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
            running[fold] = {
                "proc": proc,
                "device": dev,
                "log": str(log_path),
                "handle": log_handle,
            }
            print(
                f"[launch] fold={fold} -> physical GPU {dev} "
                f"| pid={proc.pid} | log={log_path}"
            )

        if not running:
            break

        time.sleep(5.0)

        finished = []
        for fold, info in running.items():
            ret = info["proc"].poll()
            if ret is not None:
                info["handle"].close()
                finished.append(fold)

                if ret == 0:
                    print(
                        f"[done] fold={fold} on GPU {info['device']}"
                    )
                else:
                    print(
                        f"[FAIL] fold={fold} on GPU {info['device']} "
                        f"| exit={ret} | log={info['log']}"
                    )
                    failures.append(
                        (fold, ret, info["log"])
                    )

        for fold in finished:
            running.pop(fold, None)

    if failures:
        msg = "\n".join(
            f"fold {f}: exit={r}, log={l}"
            for f, r, l in failures
        )
        raise RuntimeError(
            "One or more outer folds failed:\n" + msg
        )


# =============================================================================
# 10-fold summary
# =============================================================================

def summarize(args):
    folds = parse_csv_ints(args.folds)

    rows = []
    missing = []

    for fold in folds:
        p = (
            Path(args.output_root)
            / f"fold_{fold}"
            / "paired_metrics.json"
        )
        if not p.exists():
            missing.append(str(p))
            continue

        r = json.loads(p.read_text(encoding="utf-8"))

        seq = r["sequence_level"]
        run = r["run_level"]
        gd = r["generic_retrieval_diagnostics"]["test"]

        rows.append({
            "fold": fold,

            "Pure_AUC": float(seq["Pure"]["AUC"]),
            "SameRun_AUC": float(seq["SameRun"]["AUC"]),
            "Generic_AUC": float(seq["Generic"]["AUC"]),
            "SameRun_minus_Generic_AUC": float(
                seq["paired_deltas"]["SameRun_minus_Generic_AUC"]
            ),
            "SameRun_minus_Pure_AUC": float(
                seq["paired_deltas"]["SameRun_minus_Pure_AUC"]
            ),
            "Generic_minus_Pure_AUC": float(
                seq["paired_deltas"]["Generic_minus_Pure_AUC"]
            ),

            "Pure_PR_AUC": float(seq["Pure"]["PR_AUC"]),
            "SameRun_PR_AUC": float(seq["SameRun"]["PR_AUC"]),
            "Generic_PR_AUC": float(seq["Generic"]["PR_AUC"]),
            "SameRun_minus_Generic_PR_AUC": float(
                seq["paired_deltas"]["SameRun_minus_Generic_PR_AUC"]
            ),

            "SameRun_MCC_05": float(seq["SameRun"]["MCC_05"]),
            "Generic_MCC_05": float(seq["Generic"]["MCC_05"]),
            "SameRun_F1_05": float(seq["SameRun"]["F1_05"]),
            "Generic_F1_05": float(seq["Generic"]["F1_05"]),

            "Run_SameRun_AUC": float(run["SameRun"]["AUC"]),
            "Run_Generic_AUC": float(run["Generic"]["AUC"]),
            "Run_SameRun_minus_Generic_AUC": float(
                run["paired_deltas"]["SameRun_minus_Generic_AUC"]
            ),

            "GenericPeerSameRunFraction": float(
                gd["fraction_generic_peers_accidentally_same_run"]
            ),
            "GenericQueryAnyExactDuplicateFraction": float(
                gd["query_any_exact_sequence_peer_fraction"]
            ),
            "GenericQuerySameRunCount0Fraction": float(
                gd["query_same_run_peer_count_fraction_0"]
            ),
            "GenericQuerySameRunCount1Fraction": float(
                gd["query_same_run_peer_count_fraction_1"]
            ),
            "GenericQuerySameRunCount2Fraction": float(
                gd["query_same_run_peer_count_fraction_2"]
            ),
            "MeanGenericTop1Cosine": float(
                gd["mean_top1_cosine"]
            ),
        })

    if missing:
        raise FileNotFoundError(
            "Missing fold results:\n" + "\n".join(missing)
        )

    df = pd.DataFrame(rows).sort_values("fold")
    outroot = Path(args.output_root)
    outroot.mkdir(parents=True, exist_ok=True)

    df.to_csv(outroot / "per_fold_paired_metrics.csv", index=False)

    keys = [
        "Pure_AUC",
        "SameRun_AUC",
        "Generic_AUC",
        "SameRun_minus_Generic_AUC",
        "SameRun_minus_Pure_AUC",
        "Generic_minus_Pure_AUC",

        "Pure_PR_AUC",
        "SameRun_PR_AUC",
        "Generic_PR_AUC",
        "SameRun_minus_Generic_PR_AUC",

        "SameRun_MCC_05",
        "Generic_MCC_05",
        "SameRun_F1_05",
        "Generic_F1_05",

        "Run_SameRun_AUC",
        "Run_Generic_AUC",
        "Run_SameRun_minus_Generic_AUC",

        "GenericPeerSameRunFraction",
        "GenericQueryAnyExactDuplicateFraction",
        "GenericQuerySameRunCount0Fraction",
        "GenericQuerySameRunCount1Fraction",
        "GenericQuerySameRunCount2Fraction",
        "MeanGenericTop1Cosine",
    ]

    summary = {}
    summary_rows = []

    for key in keys:
        m, s = mean_sd(df[key].to_numpy(np.float64))
        summary[key] = {
            "mean": m,
            "std": s,
        }
        summary_rows.append({
            "metric": key,
            "mean": m,
            "std": s,
        })

    pd.DataFrame(summary_rows).to_csv(
        outroot / "summary_10fold.csv",
        index=False,
    )

    final = {
        "experiment": "task4_rq2_paired_context_selection_10fold_v2",
        "folds": folds,
        "protocol": {
            "K": K,
            "epochs_fixed": float(args.epochs),
            "neutral_prompt": True,
            "validation_used": False,
            "checkpoint_selection": "none",
            "primary_endpoint": "sequence-level ROC-AUC",
        },
        "summary": summary,
        "primary_paired_effect": {
            "SameRun_minus_Generic_AUC_mean": (
                summary["SameRun_minus_Generic_AUC"]["mean"]
            ),
            "SameRun_minus_Generic_AUC_std": (
                summary["SameRun_minus_Generic_AUC"]["std"]
            ),
        },
    }

    dump_json(final, outroot / "final_summary.json")

    print("\n" + "=" * 126)
    print("TASK4 RQ2 — PAIRED CONTEXT-SELECTION CONTROL — 10-FOLD")
    print("=" * 126)
    print(
        "Pure-SFT       : "
        f"AUC {summary['Pure_AUC']['mean']:.6f} "
        f"± {summary['Pure_AUC']['std']:.6f}"
    )
    print(
        "Generic Top-2  : "
        f"AUC {summary['Generic_AUC']['mean']:.6f} "
        f"± {summary['Generic_AUC']['std']:.6f}"
    )
    print(
        "Same-Run Top-2 : "
        f"AUC {summary['SameRun_AUC']['mean']:.6f} "
        f"± {summary['SameRun_AUC']['std']:.6f}"
    )
    print("-" * 126)
    print(
        "PRIMARY paired Δ (Same-Run - Generic): "
        f"{summary['SameRun_minus_Generic_AUC']['mean']:+.6f} "
        f"± {summary['SameRun_minus_Generic_AUC']['std']:.6f}"
    )
    print(
        "Generic - Pure : "
        f"{summary['Generic_minus_Pure_AUC']['mean']:+.6f} "
        f"± {summary['Generic_minus_Pure_AUC']['std']:.6f}"
    )
    print(
        "SameRun - Pure : "
        f"{summary['SameRun_minus_Pure_AUC']['mean']:+.6f} "
        f"± {summary['SameRun_minus_Pure_AUC']['std']:.6f}"
    )
    print("-" * 126)
    print(
        "Generic peer same-Run rate : "
        f"{summary['GenericPeerSameRunFraction']['mean']:.3%} "
        f"± {summary['GenericPeerSameRunFraction']['std']:.3%}"
    )
    print(
        "Generic query any exact dup: "
        f"{summary['GenericQueryAnyExactDuplicateFraction']['mean']:.3%} "
        f"± {summary['GenericQueryAnyExactDuplicateFraction']['std']:.3%}"
    )
    print("=" * 126)


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()

    # Direct-usage guard: this is the only local Python dependency.
    dep = Path(__file__).resolve().parent / "task4_repertoire_context_icl_feasibility_v1.py"
    if not dep.exists():
        raise FileNotFoundError(
            "Required file is missing from the same scripts directory:\n"
            f"  {dep}\n"
            "Copy task4_repertoire_context_icl_feasibility_v1.py next to this script."
        )

    folds = parse_csv_ints(args.folds)
    if any(f < 0 or f > 9 for f in folds):
        raise ValueError("folds must be in 0..9")

    if K != 2:
        raise RuntimeError("This frozen paired RQ2 protocol requires K=2")

    if float(args.epochs) != 3.0:
        print(
            "WARNING: the predeclared paired RQ2 protocol uses exactly 3 epochs. "
            f"You requested {args.epochs}."
        )

    # gutil functions expect these exact argument names, which this parser
    # intentionally exposes.
    if args.stage in {"prepare", "all"}:
        prepare_shared_embeddings(args)

    if args.stage == "fold":
        if not shared_embedding_cache_path(args).exists():
            raise FileNotFoundError(
                "Missing shared ESM2 cache. Run --stage prepare first."
            )
        run_fold(args, args.outer_fold)

    elif args.stage in {"launch", "all"}:
        if not shared_embedding_cache_path(args).exists():
            raise FileNotFoundError(
                "Missing shared ESM2 cache. Run --stage prepare first."
            )
        launch_folds(args)

    if args.stage in {"summarize", "all"}:
        summarize(args)


if __name__ == "__main__":
    main()
