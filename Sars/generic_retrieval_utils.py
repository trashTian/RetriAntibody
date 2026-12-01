#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generic whole-sequence retrieval utilities for SARS-CoV-2 prediction.

Provides sequence IO, pretrained ESM2 embedding, similarity retrieval, and
eligible-query utilities used by the retrieval-strategy comparison.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datasets import Dataset, load_from_disk
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset as TorchDataset
from transformers import AutoModel, AutoTokenizer, TrainingArguments


# Reuse the exact tested Task4 context-consumer implementation.
from task4_repertoire_context_icl_feasibility_v1 import (
    SEED,
    Task4PureModel,
    RepertoireEpisodeCollator,
    RepertoireContextICLModel,
    CompactICLTrainer,
    get_tokenizers,
    compute_metrics,
    infer_episode_dataset,
    strip_module_prefix,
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
    "task4_generic_similarity_icl_k2_outer10_rq2_v1_seed888"
)
DEFAULT_OUTPUT_ROOT = (
    f"{ROOT}/results/"
    "task4_generic_similarity_icl_k2_outer10_rq2_v1_seed888"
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
        description="Task4 RQ2 generic whole-sequence Top-2 ICL outer-10",
    )

    p.add_argument(
        "--stage",
        choices=["prepare", "fold", "folds", "summarize", "all"],
        default="fold",
    )
    p.add_argument("--outer_fold", type=int, default=0)
    p.add_argument("--folds", type=str, default="0,1,2,3,4,5,6,7,8,9")

    p.add_argument("--data_base_dir", default=DEFAULT_DATA_BASE)
    p.add_argument("--pure_model_base_dir", default=DEFAULT_PURE_MODEL_BASE)
    p.add_argument("--pure_result_root", default=DEFAULT_PURE_RESULT_ROOT)
    p.add_argument("--model_output_root", default=DEFAULT_MODEL_ROOT)
    p.add_argument("--output_root", default=DEFAULT_OUTPUT_ROOT)

    p.add_argument("--qwen_path", default=DEFAULT_QWEN)
    p.add_argument("--esm_path", default=DEFAULT_ESM)
    p.add_argument("--mlp_ckpt", default=DEFAULT_MLP)

    # Same eligibility as the frozen K=2 Task4 protocol.
    p.add_argument("--min_run_size", type=int, default=9)

    # Reconstructed clean outer-TRAIN inner split.
    p.add_argument("--inner_valid_fraction", type=float, default=0.20)
    p.add_argument("--split_seed", type=int, default=2026)

    # Same visible/validated context-consumer training defaults.
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--eval_batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--epochs", type=float, default=5.0)
    p.add_argument("--qwen_lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--infer_batch_size", type=int, default=8)

    # Generic pretrained-ESM2 retrieval cache.
    p.add_argument("--embed_batch_size", type=int, default=64)
    p.add_argument("--max_seq_length", type=int, default=512)
    p.add_argument("--retrieval_query_chunk", type=int, default=256)
    p.add_argument("--retrieval_bank_chunk", type=int, default=8192)

    p.add_argument("--device", default="cuda:0")

    # Constructor compatibility with the existing SARSModel.
    p.add_argument("--esm_strategy", type=str, default="lora")
    p.add_argument("--qwen_strategy", type=str, default="lora")
    p.add_argument("--projector_lr", type=float, default=1e-4)
    p.add_argument("--esm_lr", type=float, default=5e-5)

    p.add_argument("--overwrite", action="store_true")
    p.add_argument(
        "--reuse_embedding_cache",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    return p.parse_args()


def parse_folds(s: str) -> List[int]:
    out = sorted(set(int(x.strip()) for x in str(s).split(",") if x.strip()))
    if not out or any(x < 0 or x > 9 for x in out):
        raise ValueError("--folds must contain values from 0..9")
    return out


# =============================================================================
# Utilities
# =============================================================================

def normalize_seq(x) -> str:
    return "".join(str(x).strip().upper().split())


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


def youden_threshold(y, p):
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    fpr, tpr, th = roc_curve(y, p)
    good = np.isfinite(th)
    fpr, tpr, th = fpr[good], tpr[good], th[good]
    if len(th) == 0:
        return 0.5
    return float(th[int(np.argmax(tpr - fpr))])


def sequence_metrics_with_base_threshold(y, pure_logit, method_logit):
    """
    Match the frozen Task4 sequence-level reporting convention:
    choose Youden threshold from Pure-SFT on the SAME fold/query population,
    then freeze that threshold for the compared method.
    """
    y = np.asarray(y, dtype=np.int64)
    zp = np.asarray(pure_logit, dtype=np.float64)
    zm = np.asarray(method_logit, dtype=np.float64)

    pp = sigmoid_np(zp)
    pm = sigmoid_np(zm)

    thr = youden_threshold(y, pp)
    pred = (pm >= thr).astype(np.int64)

    return {
        "AUC": float(roc_auc_score(y, zm)),
        "PR_AUC": float(average_precision_score(y, zm)),
        "MCC_BaseThr": float(matthews_corrcoef(y, pred)),
        "F1_BaseThr": float(f1_score(y, pred, zero_division=0)),
        "ACC_BaseThr": float(accuracy_score(y, pred)),
        "BaseThreshold": float(thr),
    }


def mean_sd(vals):
    a = np.asarray(vals, dtype=np.float64)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


# =============================================================================
# Outer-fold data / frozen Pure-SFT artifacts
# =============================================================================

def fold_data_path(args, fold):
    return Path(args.data_base_dir) / f"fold_{fold}"


def outer_pure_model_path(args, fold):
    return (
        Path(args.pure_model_base_dir)
        / f"fold_{fold}"
        / f"pure_sft_sars_fold{fold}"
        / "pytorch_model.bin"
    )


def pure_prediction_path(args, fold):
    return (
        Path(args.pure_result_root)
        / f"fold_{fold}"
        / "sequence_predictions.csv"
    )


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


# =============================================================================
# Clean inner train/valid split BY RUN
# =============================================================================

def split_outer_train_by_run(raw, valid_fraction, seed):
    required = {"Run", "label", "sample_id", "sequence"}
    missing = required - set(raw.column_names)
    if missing:
        raise RuntimeError(f"Outer TRAIN missing fields: {sorted(missing)}")

    runs = np.asarray([str(x) for x in raw["Run"]], dtype=object)
    y = np.asarray(raw["label"], dtype=np.int64)

    run_to_label = {}
    for r, yy in zip(runs.tolist(), y.tolist()):
        if r in run_to_label and run_to_label[r] != int(yy):
            raise RuntimeError(f"Run {r} has inconsistent labels")
        run_to_label[r] = int(yy)

    unique_runs = np.asarray(sorted(run_to_label), dtype=object)
    run_y = np.asarray([run_to_label[r] for r in unique_runs], dtype=np.int64)

    train_runs, valid_runs = train_test_split(
        unique_runs,
        test_size=float(valid_fraction),
        random_state=int(seed),
        stratify=run_y,
    )

    tr_set = set(str(x) for x in train_runs.tolist())
    va_set = set(str(x) for x in valid_runs.tolist())

    if tr_set & va_set:
        raise RuntimeError("Run leakage in inner split")

    tr_idx = [i for i, r in enumerate(runs.tolist()) if str(r) in tr_set]
    va_idx = [i for i, r in enumerate(runs.tolist()) if str(r) in va_set]

    inner_train = raw.select(tr_idx)
    inner_valid = raw.select(va_idx)

    manifest = {
        "n_outer_train_sequences": len(raw),
        "n_runs_total": len(unique_runs),
        "n_train_runs": len(tr_set),
        "n_valid_runs": len(va_set),
        "n_inner_train_sequences": len(inner_train),
        "n_inner_valid_sequences": len(inner_valid),
        "valid_fraction": float(valid_fraction),
        "split_seed": int(seed),
        "train_run_label_counts": {
            "0": int(sum(run_to_label[r] == 0 for r in tr_set)),
            "1": int(sum(run_to_label[r] == 1 for r in tr_set)),
        },
        "valid_run_label_counts": {
            "0": int(sum(run_to_label[r] == 0 for r in va_set)),
            "1": int(sum(run_to_label[r] == 1 for r in va_set)),
        },
        "run_disjoint": True,
    }
    return inner_train, inner_valid, manifest


# =============================================================================
# Shared pretrained ESM2 whole-sequence embeddings
# =============================================================================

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


@torch.inference_mode()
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


# =============================================================================
# Generic cosine Top-K within one unlabeled split
# =============================================================================

@torch.inference_mode()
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


# =============================================================================
# Generic episode dataset
# =============================================================================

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


# =============================================================================
# Generic prompt wrapper
# =============================================================================

class GenericSimilarityICLModel(RepertoireContextICLModel):
    """
    Same architecture/trainable parameters as RepertoireContextICLModel,
    but the instruction truthfully describes generic similarity-selected context.
    """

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
            + " selected by generic whole-sequence similarity to the query. "
              "Use the context sequences together with the query sequence "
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
# Retrieval cache per split
# =============================================================================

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
# Train / test one outer fold
# =============================================================================

def train_and_test_fold(args, fold):
    fold = int(fold)
    if fold < 0 or fold > 9:
        raise ValueError("outer fold must be 0..9")

    outdir = Path(args.output_root) / f"fold_{fold}"
    model_dir = Path(args.model_output_root) / f"fold_{fold}" / "K_2"

    metrics_path = outdir / "metrics.json"
    if metrics_path.exists() and not args.overwrite:
        print(f"[fold {fold}] complete -> SKIP: {metrics_path}")
        return

    if args.overwrite:
        if outdir.exists():
            shutil.rmtree(outdir)
        if model_dir.exists():
            shutil.rmtree(model_dir)

    outdir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    outer_train, outer_test = load_outer_fold(args, fold)

    inner_train, inner_valid, split_manifest = split_outer_train_by_run(
        outer_train,
        valid_fraction=args.inner_valid_fraction,
        seed=args.split_seed + fold,
    )
    dump_json(split_manifest, outdir / "split_manifest.json")

    lookup, shared_emb = load_embedding_lookup(args)

    train_idx, train_sim = get_or_build_split_retrieval(
        args, fold, "train", inner_train, lookup, shared_emb
    )
    valid_idx, valid_sim = get_or_build_split_retrieval(
        args, fold, "valid", inner_valid, lookup, shared_emb
    )

    train_diag = retrieval_diagnostics(
        inner_train, train_idx, train_sim, args.min_run_size
    )
    valid_diag = retrieval_diagnostics(
        inner_valid, valid_idx, valid_sim, args.min_run_size
    )

    print("\n" + "=" * 126)
    print(f"TASK4 RQ2 GENERIC-SIMILARITY ICL | OUTER FOLD {fold}")
    print("=" * 126)
    print(f"inner TRAIN sequences : {len(inner_train):,}")
    print(f"inner VALID sequences : {len(inner_valid):,}")
    print(f"outer TEST sequences  : {len(outer_test):,} [NOT USED IN TRAINING]")
    print(f"K                     : {K}")
    print("retriever             : pretrained ESM2 whole-sequence cosine")
    print("Run used for retrieval: NO")
    print(
        "TRAIN accidental same-Run peer fraction: "
        f"{train_diag['fraction_generic_peers_accidentally_same_run']:.3%}"
    )
    print(
        "VALID accidental same-Run peer fraction: "
        f"{valid_diag['fraction_generic_peers_accidentally_same_run']:.3%}"
    )
    print("=" * 126)

    train_ds = GenericSimilarityEpisodeDataset(
        inner_train,
        train_idx,
        train_sim,
        K=K,
        min_run_size=args.min_run_size,
        context_repeat=0,
    )
    valid_ds = GenericSimilarityEpisodeDataset(
        inner_valid,
        valid_idx,
        valid_sim,
        K=K,
        min_run_size=args.min_run_size,
        context_repeat=0,
    )

    qtok, etok, neg_id, pos_id = get_tokenizers(args)
    collator = RepertoireEpisodeCollator(etok, include_metadata=False)

    set_all_seeds(SEED + 1000 * fold + 777)

    pure = load_outer_pure(args, fold, qtok, neg_id, pos_id)
    model = GenericSimilarityICLModel(
        pure, qtok, neg_id, pos_id, K
    )
    del pure
    gc.collect()

    targs = TrainingArguments(
        output_dir=str(model_dir),
        seed=SEED,
        data_seed=SEED,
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
        eval_dataset=valid_ds,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    final_valid = trainer.evaluate(
        eval_dataset=valid_ds,
        metric_key_prefix="inner_valid",
    )

    model = trainer.accelerator.unwrap_model(trainer.model)

    trainable = {
        n for n, p in model.named_parameters()
        if p.requires_grad
    }
    full_state = model.state_dict()
    best_delta = {
        k: v.detach().cpu()
        for k, v in full_state.items()
        if k in trainable
    }
    if not best_delta:
        raise RuntimeError("best_context_delta would be empty")

    torch.save(best_delta, model_dir / "best_context_delta.bin")

    # -------------------------------------------------------------------------
    # Outer TEST only after checkpoint is frozen.
    # -------------------------------------------------------------------------
    test_idx, test_sim = get_or_build_split_retrieval(
        args, fold, "test", outer_test, lookup, shared_emb
    )
    test_diag = retrieval_diagnostics(
        outer_test, test_idx, test_sim, args.min_run_size
    )

    pure_df = load_pure_test_predictions(args, fold, outer_test)
    pure_logit_by_id = {
        int(r.sample_id): float(r.logit)
        for r in pure_df.itertuples()
    }

    test_ds = GenericSimilarityEpisodeDataset(
        outer_test,
        test_idx,
        test_sim,
        K=K,
        min_run_size=args.min_run_size,
        context_repeat=0,
    )

    device = torch.device(args.device)
    model.to(device)
    model.eval()

    meta_collator = RepertoireEpisodeCollator(
        etok, include_metadata=True
    )

    episode = infer_episode_dataset(
        model,
        test_ds,
        meta_collator,
        args.infer_batch_size,
        device,
        pure_logit_by_id,
        args.num_workers,
    )

    episode["generic_icl_probability"] = sigmoid_np(
        episode["model_logit"].to_numpy(np.float64)
    )
    episode["pure_probability"] = sigmoid_np(
        episode["pure_logit"].to_numpy(np.float64)
    )
    episode["arithmetic_probability"] = sigmoid_np(
        episode["arithmetic_logit"].to_numpy(np.float64)
    )

    pred_path = outdir / "sequence_predictions_generic_icl.csv.gz"
    episode.to_csv(pred_path, index=False, compression="gzip")

    y = episode["label"].to_numpy(np.int64)
    z_pure = episode["pure_logit"].to_numpy(np.float64)
    z_arith = episode["arithmetic_logit"].to_numpy(np.float64)
    z_generic = episode["model_logit"].to_numpy(np.float64)

    pure_m = sequence_metrics_with_base_threshold(
        y, z_pure, z_pure
    )
    arith_m = sequence_metrics_with_base_threshold(
        y, z_pure, z_arith
    )
    generic_m = sequence_metrics_with_base_threshold(
        y, z_pure, z_generic
    )

    summary = {
        "experiment": (
            "Task4 RQ2 Generic Whole-Sequence Similarity K=2 ICL"
        ),
        "outer_fold": fold,
        "K": K,
        "outer_test_read_during_training": False,
        "context_labels_used": False,
        "generic_retrieval_uses_Run": False,
        "generic_retrieval_source": (
            "same current unlabeled split as query; query row excluded"
        ),
        "representation": (
            "pretrained ESM2-650M final-layer residue mean pooling"
        ),
        "inner_split": split_manifest,
        "inner_valid_metrics": {
            k: float(v)
            for k, v in final_valid.items()
            if isinstance(v, (int, float, np.floating))
        },
        "retrieval_diagnostics": {
            "inner_train": train_diag,
            "inner_valid": valid_diag,
            "outer_test": test_diag,
        },
        "test_query_n": int(len(episode)),
        "Pure": pure_m,
        "ArithmeticGenericK2": arith_m,
        "GenericICLK2": generic_m,
        "paired_AUC_deltas": {
            "GenericICL_minus_Pure": (
                generic_m["AUC"] - pure_m["AUC"]
            ),
            "GenericICL_minus_Arithmetic": (
                generic_m["AUC"] - arith_m["AUC"]
            ),
        },
        "artifacts": {
            "best_context_delta": str(
                model_dir / "best_context_delta.bin"
            ),
            "sequence_predictions": str(pred_path),
        },
    }

    dump_json(summary, metrics_path)
    dump_json(
        summary["retrieval_diagnostics"],
        outdir / "generic_retrieval_diagnostics.json",
    )

    print("\n" + "-" * 126)
    print(f"OUTER TEST — FOLD {fold}")
    print("-" * 126)
    print(
        f"Pure AUC                 : {pure_m['AUC']:.6f}"
    )
    print(
        f"Arithmetic generic K2    : {arith_m['AUC']:.6f} "
        f"({arith_m['AUC'] - pure_m['AUC']:+.6f})"
    )
    print(
        f"Generic similarity ICL   : {generic_m['AUC']:.6f} "
        f"({generic_m['AUC'] - pure_m['AUC']:+.6f})"
    )
    print(
        "Generic peers accidentally same-Run: "
        f"{test_diag['fraction_generic_peers_accidentally_same_run']:.3%}"
    )
    print("-" * 126)

    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =============================================================================
# 10-fold summary
# =============================================================================

def summarize(args):
    folds = parse_folds(args.folds)
    rows = []
    missing = []

    for fold in folds:
        p = Path(args.output_root) / f"fold_{fold}" / "metrics.json"
        if not p.exists():
            missing.append(str(p))
            continue

        r = json.loads(p.read_text(encoding="utf-8"))

        rows.append({
            "fold": fold,
            "n": int(r["test_query_n"]),

            "Pure_AUC": float(r["Pure"]["AUC"]),
            "Pure_PR_AUC": float(r["Pure"]["PR_AUC"]),
            "Pure_MCC": float(r["Pure"]["MCC_BaseThr"]),
            "Pure_F1": float(r["Pure"]["F1_BaseThr"]),

            "GenericICL_AUC": float(r["GenericICLK2"]["AUC"]),
            "GenericICL_PR_AUC": float(r["GenericICLK2"]["PR_AUC"]),
            "GenericICL_MCC": float(r["GenericICLK2"]["MCC_BaseThr"]),
            "GenericICL_F1": float(r["GenericICLK2"]["F1_BaseThr"]),

            "Arithmetic_AUC": float(
                r["ArithmeticGenericK2"]["AUC"]
            ),

            "Generic_minus_Pure_AUC": float(
                r["paired_AUC_deltas"]["GenericICL_minus_Pure"]
            ),
            "Generic_minus_Arithmetic_AUC": float(
                r["paired_AUC_deltas"]["GenericICL_minus_Arithmetic"]
            ),

            "GenericPeerSameRunFraction": float(
                r["retrieval_diagnostics"]["outer_test"][
                    "fraction_generic_peers_accidentally_same_run"
                ]
            ),
            "BothGenericPeersSameRunFraction": float(
                r["retrieval_diagnostics"]["outer_test"][
                    "fraction_queries_both_generic_peers_same_run"
                ]
            ),
            "MeanTop1Cosine": float(
                r["retrieval_diagnostics"]["outer_test"][
                    "mean_top1_cosine"
                ]
            ),
        })

    if missing:
        raise FileNotFoundError(
            "Missing fold metrics:\n" + "\n".join(missing)
        )

    df = pd.DataFrame(rows).sort_values("fold")
    outroot = Path(args.output_root)
    outroot.mkdir(parents=True, exist_ok=True)
    df.to_csv(outroot / "per_fold_metrics.csv", index=False)

    metrics = [
        "Pure_AUC", "Pure_PR_AUC", "Pure_MCC", "Pure_F1",
        "GenericICL_AUC", "GenericICL_PR_AUC",
        "GenericICL_MCC", "GenericICL_F1",
        "Arithmetic_AUC",
        "Generic_minus_Pure_AUC",
        "Generic_minus_Arithmetic_AUC",
        "GenericPeerSameRunFraction",
        "BothGenericPeersSameRunFraction",
        "MeanTop1Cosine",
    ]

    summary_rows = []
    summary_dict = {}

    for key in metrics:
        m, s = mean_sd(df[key].to_numpy(np.float64))
        summary_rows.append({
            "metric": key,
            "mean": m,
            "std": s,
        })
        summary_dict[key] = {"mean": m, "std": s}

    pd.DataFrame(summary_rows).to_csv(
        outroot / "summary_10fold.csv",
        index=False,
    )

    final = {
        "experiment": (
            "Task4 RQ2 Generic Whole-Sequence Similarity K=2 ICL"
        ),
        "folds": folds,
        "K": K,
        "summary": summary_dict,
        "task_aligned_reference": {
            "SequenceLevel_ICL_AUC_mean": 0.945679,
            "SequenceLevel_ICL_AUC_std": 0.024462,
            "SequenceLevel_ICL_PR_AUC_mean": 0.923184,
            "SequenceLevel_ICL_PR_AUC_std": 0.047904,
            "SequenceLevel_ICL_MCC_mean": 0.711526,
            "SequenceLevel_ICL_MCC_std": 0.098624,
            "SequenceLevel_ICL_F1_mean": 0.839356,
            "SequenceLevel_ICL_F1_std": 0.067792,
        },
        "rq2_task_aligned_minus_generic_auc": (
            0.945679
            - summary_dict["GenericICL_AUC"]["mean"]
        ),
    }
    dump_json(final, outroot / "final_summary.json")

    print("\n" + "=" * 126)
    print("TASK4 RQ2 — GENERIC WHOLE-SEQUENCE SIMILARITY K=2 ICL — 10-FOLD")
    print("=" * 126)
    print(
        "Pure-SFT                    : "
        f"AUC {summary_dict['Pure_AUC']['mean']:.6f} "
        f"± {summary_dict['Pure_AUC']['std']:.6f}"
    )
    print(
        "Generic similarity K=2 ICL : "
        f"AUC {summary_dict['GenericICL_AUC']['mean']:.6f} "
        f"± {summary_dict['GenericICL_AUC']['std']:.6f}"
    )
    print(
        "  Δ Generic - Pure          : "
        f"{summary_dict['Generic_minus_Pure_AUC']['mean']:+.6f} "
        f"± {summary_dict['Generic_minus_Pure_AUC']['std']:.6f}"
    )
    print(
        "Task-aligned same-Run K=2   : "
        "AUC 0.945679 ± 0.024462"
    )
    print(
        "Task-aligned - Generic      : "
        f"{final['rq2_task_aligned_minus_generic_auc']:+.6f}"
    )
    print("-" * 126)
    print(
        "Generic peer same-Run rate  : "
        f"{summary_dict['GenericPeerSameRunFraction']['mean']:.3%} "
        f"± {summary_dict['GenericPeerSameRunFraction']['std']:.3%}"
    )
    print(
        "Mean generic top1 cosine    : "
        f"{summary_dict['MeanTop1Cosine']['mean']:.6f} "
        f"± {summary_dict['MeanTop1Cosine']['std']:.6f}"
    )
    print("=" * 126)


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()
    folds = parse_folds(args.folds)

    if not (0.0 < args.inner_valid_fraction < 0.5):
        raise ValueError("--inner_valid_fraction must be in (0, 0.5)")

    if args.min_run_size < K + 1:
        raise ValueError("--min_run_size must be >= K+1")

    if args.stage in {"prepare", "all"}:
        prepare_shared_embeddings(args)

    if args.stage == "fold":
        if not shared_embedding_cache_path(args).exists():
            raise FileNotFoundError(
                "Run --stage prepare first."
            )
        train_and_test_fold(args, args.outer_fold)

    elif args.stage in {"folds", "all"}:
        if not shared_embedding_cache_path(args).exists():
            prepare_shared_embeddings(args)
        for fold in folds:
            train_and_test_fold(args, fold)

    if args.stage in {"summarize", "all"}:
        summarize(args)


if __name__ == "__main__":
    main()
