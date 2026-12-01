#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Train the HER2 Local Mutational Field (LMF) predictor.

TRAIN-only CDR-H3 neighbors are retrieved using local mutational proximity
and seed-specific adapted-ESM similarity. The retrieved neighborhood is
summarized as a position-resolved Local Mutational Field and encoded by a
small Transformer.

The primary model is `lmf_full`. Prediction fusion uses prior-centered
LMF log-odds evidence with fixed alpha=1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


# =============================================================================
# Constants / defaults
# =============================================================================

EPS = 1e-8
AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX-"
AA_TO_INT = {aa: i for i, aa in enumerate(AA_ALPHABET)}
N_AA = len(AA_ALPHABET)
WT_CDR3 = "WGGDGFYAMD"

DEFAULT_H0_DIR = (
    "/data1/gpj/AIDD/unifyllm/analysis/her2_final_3seed_v1/"
    "stage_h05_puresft_frozen_cache"
)
DEFAULT_OUTPUT_DIR = (
    "/data1/gpj/AIDD/unifyllm/analysis/her2_final_3seed_v1/"
    "stage_h2_independent_lmf_v1"
)
DEFAULT_SEEDS = (42, 888, 2026)


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="HER2 H2: 3-seed independent Local Mutational Field branch"
    )

    p.add_argument(
        "--stage",
        choices=["all", "prepare", "train", "aggregate", "worker"],
        default="all",
    )
    p.add_argument("--h0_dir", type=str, default=DEFAULT_H0_DIR)
    p.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--seeds", type=str, default="42,888,2026")
    p.add_argument(
        "--devices",
        type=str,
        default="0,1,2",
        help="Physical CUDA IDs for the 3 seed workers.",
    )
    p.add_argument("--sequential", action="store_true")
    p.add_argument("--overwrite", action="store_true")

    # Worker mode.
    p.add_argument("--worker_seed", type=int, default=None)
    p.add_argument("--device", type=str, default="cuda:0")

    # Frozen retrieval protocol.
    p.add_argument("--candidate_pool", type=int, default=256)
    p.add_argument("--k", type=int, default=64)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--beta_pos", type=float, default=0.5)
    p.add_argument("--beta_exact", type=float, default=1.0)
    p.add_argument("--beta_esm", type=float, default=0.5)
    p.add_argument("--prior_strength", type=float, default=0.5)
    p.add_argument("--wt_cdr3", type=str, default=WT_CDR3)
    p.add_argument(
        "--retrieval_query_batch_size",
        type=int,
        default=64,
        help="Query batch for seed-specific ESM cosine over candidate pools.",
    )
    p.add_argument(
        "--candidate_build_block",
        type=int,
        default=128,
        help="CPU block size for shared Hamming candidate construction.",
    )

    # LMF field.
    p.add_argument("--aa_rate_prior_strength", type=float, default=2.0)

    # Fixed inner split; deliberately NOT tied to model seed.
    p.add_argument("--inner_valid_fraction", type=float, default=0.10)
    p.add_argument("--inner_split_seed", type=int, default=20261003)

    # Small 10-token Transformer.
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--num_heads", type=int, default=4)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--ff_dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.10)

    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--min_epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--eval_batch_size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)

    # Primary H2 fusion is fixed and should remain 1.0 for the formal run.
    p.add_argument("--fixed_alpha", type=float, default=1.0)

    return p.parse_args()


# =============================================================================
# Generic helpers
# =============================================================================

def parse_ints(s: str) -> List[int]:
    out = [int(x.strip()) for x in str(s).split(",") if x.strip()]
    if not out:
        raise ValueError("Empty integer list")
    return out


def parse_strs(s: str) -> List[str]:
    out = [x.strip() for x in str(s).split(",") if x.strip()]
    if not out:
        raise ValueError("Empty string list")
    return out


def dump_json(obj, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def cv(x):
        if isinstance(x, dict):
            return {str(k): cv(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [cv(v) for v in x]
        if isinstance(x, Path):
            return str(x)
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return float(x)
        return x

    with open(path, "w", encoding="utf-8") as f:
        json.dump(cv(obj), f, indent=2, ensure_ascii=False)


def set_seed(seed: int):
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def sigmoid_np(x):
    x = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def safe_logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def evaluate_binary(y, p):
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    pred = (p >= 0.5).astype(np.int64)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "mcc_05": float(matthews_corrcoef(y, pred)),
        "f1_05": float(f1_score(y, pred, zero_division=0)),
        "accuracy_05": float(accuracy_score(y, pred)),
        "precision_05": float(precision_score(y, pred, zero_division=0)),
        "recall_05": float(recall_score(y, pred, zero_division=0)),
    }


def encode_sequences(seqs: Sequence[str]) -> np.ndarray:
    seqs = [str(x).strip().upper() for x in seqs]
    if not seqs:
        return np.empty((0, 0), dtype=np.uint8)
    L = len(seqs[0])
    out = np.empty((len(seqs), L), dtype=np.uint8)
    for i, seq in enumerate(seqs):
        if len(seq) != L:
            raise ValueError(f"Non-uniform sequence length at row {i}: {len(seq)} != {L}")
        for j, aa in enumerate(seq):
            out[i, j] = AA_TO_INT.get(aa, AA_TO_INT["X"])
    return out


def array_sha256(x: np.ndarray) -> str:
    x = np.ascontiguousarray(x)
    h = hashlib.sha256()
    h.update(str(x.shape).encode("utf-8"))
    h.update(str(x.dtype).encode("utf-8"))
    h.update(x.view(np.uint8))
    return h.hexdigest()


def dataframe_key_sha256(df: pd.DataFrame, columns: Sequence[str]) -> str:
    h = hashlib.sha256()
    for row in df[list(columns)].itertuples(index=False, name=None):
        h.update(("\t".join(map(str, row)) + "\n").encode("utf-8"))
    return h.hexdigest()


def sample_sd(x):
    x = np.asarray(x, dtype=np.float64)
    return float(x.std(ddof=1)) if len(x) > 1 else 0.0


# =============================================================================
# H0 input loading / audit
# =============================================================================

def h0_seed_dir(h0_dir: Path, seed: int) -> Path:
    return Path(h0_dir) / f"seed_{seed}"


def load_h0_seed(h0_dir: Path, seed: int):
    d = h0_seed_dir(h0_dir, seed)
    required = [
        d / "train_manifest.csv",
        d / "validation_manifest.csv",
        d / "train_retrieval_embeddings.npy",
        d / "validation_retrieval_embeddings.npy",
        d / "validation_predictions.csv",
    ]
    missing = [p for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"H0 cache for seed {seed} is incomplete:\n" + "\n".join(map(str, missing))
        )

    tr = pd.read_csv(d / "train_manifest.csv")
    va = pd.read_csv(d / "validation_manifest.csv")
    tr_emb = np.load(d / "train_retrieval_embeddings.npy").astype(np.float32)
    va_emb = np.load(d / "validation_retrieval_embeddings.npy").astype(np.float32)
    pred = pd.read_csv(d / "validation_predictions.csv")

    needed_manifest = {"embedding_row", "sample_id", "label", "cdr3"}
    for name, df in [("train", tr), ("validation", va)]:
        miss = needed_manifest - set(df.columns)
        if miss:
            raise ValueError(f"seed {seed} {name} manifest missing {sorted(miss)}")
        if not np.array_equal(df["embedding_row"].to_numpy(), np.arange(len(df))):
            raise RuntimeError(f"seed {seed} {name}: embedding_row is not contiguous 0..N-1")
        df["sample_id"] = df["sample_id"].astype(str)
        df["cdr3"] = df["cdr3"].astype(str).str.strip().str.upper()
        df["label"] = df["label"].astype(int)

    if len(tr_emb) != len(tr) or len(va_emb) != len(va):
        raise RuntimeError(f"seed {seed}: embedding/manifest row mismatch")
    if tr_emb.ndim != 2 or va_emb.ndim != 2 or tr_emb.shape[1] != va_emb.shape[1]:
        raise RuntimeError(f"seed {seed}: invalid embedding shapes {tr_emb.shape}, {va_emb.shape}")
    if not np.all(np.isfinite(tr_emb)) or not np.all(np.isfinite(va_emb)):
        raise RuntimeError(f"seed {seed}: non-finite H0 embeddings")

    # H0 files are L2-normalized by construction; recheck before cosine use.
    tr_norm_err = float(np.max(np.abs(np.linalg.norm(tr_emb, axis=1) - 1.0)))
    va_norm_err = float(np.max(np.abs(np.linalg.norm(va_emb, axis=1) - 1.0)))
    if tr_norm_err > 1e-3 or va_norm_err > 1e-3:
        raise RuntimeError(
            f"seed {seed}: H0 retrieval embeddings are not L2 normalized "
            f"(train err={tr_norm_err}, valid err={va_norm_err})"
        )

    needed_pred = {"sample_id", "label", "logit_diff", "pred_prob"}
    miss = needed_pred - set(pred.columns)
    if miss:
        raise ValueError(f"seed {seed}: validation_predictions.csv missing {sorted(miss)}")
    pred["sample_id"] = pred["sample_id"].astype(str)
    pred["label"] = pred["label"].astype(int)

    aligned = va[["embedding_row", "sample_id", "cdr3", "label"]].merge(
        pred[["sample_id", "label", "logit_diff", "pred_prob"]],
        on=["sample_id", "label"],
        how="left",
        validate="one_to_one",
    ).sort_values("embedding_row").reset_index(drop=True)
    if aligned["logit_diff"].isna().any():
        raise RuntimeError(f"seed {seed}: could not align H0 validation predictions to manifest")

    return {
        "seed_dir": d,
        "train_manifest": tr,
        "valid_manifest": va,
        "train_emb": tr_emb,
        "valid_emb": va_emb,
        "valid_pred": aligned,
        "train_norm_max_error": tr_norm_err,
        "valid_norm_max_error": va_norm_err,
    }


def audit_shared_h0(h0_dir: Path, seeds: Sequence[int], outdir: Path):
    loaded = {seed: load_h0_seed(h0_dir, seed) for seed in seeds}
    ref_seed = int(seeds[0])
    ref = loaded[ref_seed]

    cols = ["embedding_row", "sample_id", "label", "cdr3"]
    for seed in seeds[1:]:
        for split_key in ["train_manifest", "valid_manifest"]:
            a = ref[split_key][cols].reset_index(drop=True)
            b = loaded[seed][split_key][cols].reset_index(drop=True)
            if not a.equals(b):
                raise RuntimeError(
                    f"H0 manifests differ between seeds {ref_seed} and {seed}: {split_key}"
                )

    tr = ref["train_manifest"]
    va = ref["valid_manifest"]
    train_seqs = tr["cdr3"].astype(str).str.upper().tolist()
    valid_seqs = va["cdr3"].astype(str).str.upper().tolist()

    lengths = sorted(set(map(len, train_seqs + valid_seqs)))
    if lengths != [10]:
        raise RuntimeError(f"Expected uniform 10-aa HER2 CDR-H3; got lengths={lengths}")

    train_prior = float(tr["label"].mean())
    audit = {
        "seeds": list(map(int, seeds)),
        "n_train": int(len(tr)),
        "n_validation": int(len(va)),
        "train_prior": train_prior,
        "train_key_sha256": dataframe_key_sha256(tr, cols),
        "validation_key_sha256": dataframe_key_sha256(va, cols),
        "embedding_dim": int(ref["train_emb"].shape[1]),
        "seed_embedding_norm_max_error": {
            str(seed): {
                "train": loaded[seed]["train_norm_max_error"],
                "validation": loaded[seed]["valid_norm_max_error"],
            }
            for seed in seeds
        },
        "test_read": False,
    }
    dump_json(audit, outdir / "shared_h0_input_audit.json")
    return loaded, audit


# =============================================================================
# Shared seed-independent Hamming candidate pools / mutation descriptors
# =============================================================================

def build_candidate_split(
    query_codes: np.ndarray,
    bank_codes: np.ndarray,
    wt_code: np.ndarray,
    candidate_pool: int,
    block_size: int,
    split_name: str,
):
    nq = len(query_codes)
    nb = len(bank_codes)
    M = min(int(candidate_pool), nb)
    if M <= 0:
        raise ValueError("candidate_pool must be > 0")

    idx_out = np.empty((nq, M), dtype=np.int32)
    ham_out = np.empty((nq, M), dtype=np.uint8)
    posj_out = np.empty((nq, M), dtype=np.float32)
    exactj_out = np.empty((nq, M), dtype=np.float32)

    bank_mut = bank_codes != wt_code[None, :]

    min_ham = np.empty(nq, dtype=np.uint8)
    exact_counts = np.empty(nq, dtype=np.int32)

    for start in range(0, nq, int(block_size)):
        end = min(start + int(block_size), nq)
        q = query_codes[start:end]
        # [B, NB, L], ~20 MB for default B=128, NB~15k, L=10.
        dist = np.count_nonzero(
            q[:, None, :] != bank_codes[None, :, :],
            axis=2,
        ).astype(np.int16)

        for local in range(end - start):
            row = dist[local]
            exact_counts[start + local] = int(np.sum(row == 0))
            d = row.copy()
            # Formal H2 rule: exclude ALL exact CDR-H3 matches for both TRAIN and VALID.
            d[d == 0] = 99
            if int(np.sum(d < 99)) < M:
                raise RuntimeError(
                    f"{split_name} row {start+local}: fewer than {M} non-exact TRAIN candidates"
                )

            # Deterministic Hamming-local candidate selection.  We deliberately
            # avoid argpartition here because ties at the candidate-pool boundary
            # can select an arbitrary subset on different NumPy builds.  Hamming
            # takes only integer values 1..L after exact-match exclusion, so we
            # fill the pool shell-by-shell and use TRAIN index as the tie-break.
            selected = []
            remaining = M
            for hh in range(1, q.shape[1] + 1):
                at_h = np.flatnonzero(d == hh)  # already ascending TRAIN index
                if len(at_h) == 0:
                    continue
                take_n = min(remaining, len(at_h))
                selected.append(at_h[:take_n].astype(np.int32, copy=False))
                remaining -= take_n
                if remaining == 0:
                    break
            if remaining != 0:
                raise RuntimeError(
                    f"{split_name} row {start+local}: could not fill deterministic "
                    f"candidate pool M={M}; remaining={remaining}"
                )
            cand = np.concatenate(selected).astype(np.int32, copy=False)

            qi = start + local
            idx_out[qi] = cand
            ham_out[qi] = d[cand].astype(np.uint8)
            min_ham[qi] = int(d[cand[0]])

            q_mut = q[local] != wt_code
            c_mut = bank_mut[cand]

            pos_inter = np.sum(c_mut & q_mut[None, :], axis=1)
            pos_union = np.sum(c_mut | q_mut[None, :], axis=1)
            posj = pos_inter / np.maximum(pos_union, 1)

            shared_exact = np.sum(
                c_mut
                & q_mut[None, :]
                & (bank_codes[cand] == q[local][None, :]),
                axis=1,
            )
            nmut_q = int(q_mut.sum())
            nmut_c = c_mut.sum(axis=1)
            exact_union = nmut_q + nmut_c - shared_exact
            exactj = shared_exact / np.maximum(exact_union, 1)

            posj_out[qi] = posj.astype(np.float32)
            exactj_out[qi] = exactj.astype(np.float32)

        print(
            f"[{split_name} shared candidates] {end:,}/{nq:,}",
            flush=True,
        )

    return {
        "candidate_idx": idx_out,
        "hamming": ham_out,
        "pos_jaccard": posj_out,
        "exact_jaccard": exactj_out,
        "min_hamming": min_ham,
        "exact_train_count": exact_counts,
    }


def prepare_shared_candidates(args, seeds: Sequence[int]):
    h0_dir = Path(args.h0_dir).expanduser().resolve()
    outdir = Path(args.output_dir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    shared_path = outdir / "shared_candidates_v1.npz"
    audit_path = outdir / "shared_candidate_audit.json"

    loaded, h0_audit = audit_shared_h0(h0_dir, seeds, outdir)
    ref = loaded[int(seeds[0])]
    tr = ref["train_manifest"]
    va = ref["valid_manifest"]

    if shared_path.exists() and audit_path.exists() and not args.overwrite:
        print(f"[prepare] using existing shared candidate cache: {shared_path}")
        return

    train_seqs = tr["cdr3"].astype(str).str.strip().str.upper().tolist()
    valid_seqs = va["cdr3"].astype(str).str.strip().str.upper().tolist()
    bank_codes = encode_sequences(train_seqs)
    valid_codes = encode_sequences(valid_seqs)
    wt = str(args.wt_cdr3).strip().upper()
    if len(wt) != bank_codes.shape[1]:
        raise ValueError(f"WT length {len(wt)} != CDR-H3 length {bank_codes.shape[1]}")
    wt_code = encode_sequences([wt])[0]

    print("\nBuilding seed-independent TRAIN -> TRAIN candidate pools...")
    train_cand = build_candidate_split(
        bank_codes,
        bank_codes,
        wt_code,
        args.candidate_pool,
        args.candidate_build_block,
        "train",
    )
    print("\nBuilding seed-independent VALID -> TRAIN candidate pools...")
    valid_cand = build_candidate_split(
        valid_codes,
        bank_codes,
        wt_code,
        args.candidate_pool,
        args.candidate_build_block,
        "validation",
    )

    np.savez_compressed(
        shared_path,
        train_candidate_idx=train_cand["candidate_idx"],
        train_hamming=train_cand["hamming"],
        train_pos_jaccard=train_cand["pos_jaccard"],
        train_exact_jaccard=train_cand["exact_jaccard"],
        train_min_hamming=train_cand["min_hamming"],
        train_exact_train_count=train_cand["exact_train_count"],
        valid_candidate_idx=valid_cand["candidate_idx"],
        valid_hamming=valid_cand["hamming"],
        valid_pos_jaccard=valid_cand["pos_jaccard"],
        valid_exact_jaccard=valid_cand["exact_jaccard"],
        valid_min_hamming=valid_cand["min_hamming"],
        valid_exact_train_count=valid_cand["exact_train_count"],
    )

    audit = {
        "h0": h0_audit,
        "candidate_pool": int(args.candidate_pool),
        "wt_cdr3": wt,
        "exact_cdr3_exclusion": True,
        "train": {
            "min_hamming_mean": float(np.mean(train_cand["min_hamming"])),
            "min_hamming_median": float(np.median(train_cand["min_hamming"])),
            "min_hamming_max": int(np.max(train_cand["min_hamming"])),
            "queries_with_exact_train_match_before_exclusion": int(
                np.sum(train_cand["exact_train_count"] > 0)
            ),
        },
        "validation": {
            "min_hamming_mean": float(np.mean(valid_cand["min_hamming"])),
            "min_hamming_median": float(np.median(valid_cand["min_hamming"])),
            "min_hamming_max": int(np.max(valid_cand["min_hamming"])),
            "queries_with_exact_train_match_before_exclusion": int(
                np.sum(valid_cand["exact_train_count"] > 0)
            ),
        },
        "shared_candidate_npz_sha256": array_sha256(train_cand["candidate_idx"]),
        "test_read": False,
    }
    dump_json(audit, audit_path)

    print("\n" + "=" * 110)
    print("HER2 H2 PREPARE COMPLETE")
    print("=" * 110)
    print(f"TRAIN min-Hamming mean/median/max : {audit['train']['min_hamming_mean']:.3f} / "
          f"{audit['train']['min_hamming_median']:.3f} / {audit['train']['min_hamming_max']}")
    print(f"VALID min-Hamming mean/median/max : {audit['validation']['min_hamming_mean']:.3f} / "
          f"{audit['validation']['min_hamming_median']:.3f} / {audit['validation']['min_hamming_max']}")
    print(f"saved: {shared_path}")
    print("TEST: NOT READ")
    print("=" * 110)


def load_shared_candidates(outdir: Path):
    path = Path(outdir) / "shared_candidates_v1.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run --stage prepare or --stage all first."
        )
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


# =============================================================================
# Seed-specific landscape top-K graph using H0 adapted-ESM cosine
# =============================================================================

@torch.inference_mode()
def candidate_cosine_gpu(
    bank_emb: np.ndarray,
    query_emb: np.ndarray,
    candidate_idx: np.ndarray,
    device: torch.device,
    query_batch_size: int,
    split_name: str,
):
    bank_t = torch.from_numpy(bank_emb).to(device=device, dtype=torch.float32)
    out = np.empty(candidate_idx.shape, dtype=np.float32)

    for start in range(0, len(query_emb), int(query_batch_size)):
        end = min(start + int(query_batch_size), len(query_emb))
        q = torch.from_numpy(query_emb[start:end]).to(device=device, dtype=torch.float32)
        idx = torch.from_numpy(candidate_idx[start:end].astype(np.int64)).to(device)
        neigh = bank_t[idx]  # [B,M,D]
        sim = torch.sum(neigh * q[:, None, :], dim=-1)
        out[start:end] = sim.cpu().numpy().astype(np.float32)
        del q, idx, neigh, sim
        print(f"[{split_name} ESM cosine] {end:,}/{len(query_emb):,}", flush=True)

    del bank_t
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def finalize_topk_graph(
    candidate_idx,
    hamming,
    posj,
    exactj,
    esmcos,
    bank_labels,
    train_prior,
    args,
):
    T = max(float(args.temperature), 1e-6)
    score = (
        -hamming.astype(np.float32) / T
        + float(args.beta_pos) * posj.astype(np.float32)
        + float(args.beta_exact) * exactj.astype(np.float32)
        + float(args.beta_esm) * esmcos.astype(np.float32)
    )

    K = min(int(args.k), score.shape[1])
    order = np.argsort(-score, axis=1, kind="stable")[:, :K]

    def take(a):
        return np.take_along_axis(a, order, axis=1)

    idx = take(candidate_idx).astype(np.int32)
    ham = take(hamming).astype(np.uint8)
    pj = take(posj).astype(np.float32)
    ej = take(exactj).astype(np.float32)
    ec = take(esmcos).astype(np.float32)
    sc = take(score).astype(np.float32)

    # Preserve the established absolute-kernel weighting used by LMF v1.
    raww = np.exp(np.clip(sc, -50.0, 20.0)).astype(np.float32)
    normw = raww / np.clip(raww.sum(axis=1, keepdims=True), EPS, None)

    yy = bank_labels[idx].astype(np.float32)
    local_mass = raww.sum(axis=1).astype(np.float64)
    p_r = (
        np.sum(raww.astype(np.float64) * yy.astype(np.float64), axis=1)
        + float(args.prior_strength) * float(train_prior)
    ) / np.clip(local_mass + float(args.prior_strength), EPS, None)
    p_r = np.clip(p_r, 1e-6, 1.0 - 1e-6).astype(np.float32)

    return {
        "neighbor_idx": idx,
        "hamming": ham,
        "pos_jaccard": pj,
        "exact_jaccard": ej,
        "esm_cosine": ec,
        "landscape_score": sc,
        "raw_kernel_weight": raww,
        "normalized_topk_weight": normw.astype(np.float32),
        "p_r": p_r,
        "e_r": (
            safe_logit(p_r) - float(safe_logit(train_prior))
        ).astype(np.float32),
        "min_hamming_topk": ham.min(axis=1).astype(np.uint8),
        "mean_hamming_topk": ham.mean(axis=1).astype(np.float32),
        "effective_n": (
            (raww.sum(axis=1) ** 2)
            / np.clip(np.sum(raww ** 2, axis=1), EPS, None)
        ).astype(np.float32),
    }


def save_graph(path: Path, graph: Dict[str, np.ndarray]):
    np.savez_compressed(path, **graph)


# =============================================================================
# LMF tensor: exact 123-dim established representation
# =============================================================================

def build_lmf_tensor(
    query_sequences,
    graph,
    bank_sequences,
    bank_labels,
    train_prior,
    aa_rate_prior_strength,
):
    """
    Returns X [N,10,123].

    Established LMF-v1 token layout:
      query AA one-hot                      22
      total weighted AA mass               22
      positive weighted AA mass            22
      negative weighted AA mass            22
      smoothed binder rate per AA           22
      scalar local relation features        13
                                           ---
                                           123

    Keeping the 123-dim layout preserves the validated LMF representation.
    """
    qseqs = [str(x).strip().upper() for x in query_sequences]
    bseqs = [str(x).strip().upper() for x in bank_sequences]
    qcodes = encode_sequences(qseqs)
    bcodes = encode_sequences(bseqs)

    idx = graph["neighbor_idx"].astype(np.int64)
    yn = bank_labels[idx].astype(np.float32)
    w = graph["normalized_topk_weight"].astype(np.float32)
    w = w / np.clip(w.sum(axis=1, keepdims=True), EPS, None)

    ham = graph["hamming"].astype(np.float32)
    esm = graph["esm_cosine"].astype(np.float32)
    score = graph["landscape_score"].astype(np.float32)
    posj = graph["pos_jaccard"].astype(np.float32)
    exactj = graph["exact_jaccard"].astype(np.float32)

    N, K = idx.shape
    L = qcodes.shape[1]
    A = N_AA
    if L != 10:
        raise ValueError(f"Expected 10-aa CDR-H3, got L={L}")

    total_mass = np.zeros((N, L, A), dtype=np.float32)
    pos_mass = np.zeros((N, L, A), dtype=np.float32)
    count = np.zeros((N, L, A), dtype=np.float32)
    pos_count = np.zeros((N, L, A), dtype=np.float32)

    row_flat = np.repeat(np.arange(N, dtype=np.int64), K)
    w_flat = w.reshape(-1)
    y_flat = yn.reshape(-1)
    neigh_codes = bcodes[idx]  # [N,K,L]

    for j in range(L):
        aa_flat = neigh_codes[:, :, j].reshape(-1)
        np.add.at(total_mass[:, j, :], (row_flat, aa_flat), w_flat)
        np.add.at(pos_mass[:, j, :], (row_flat, aa_flat), w_flat * y_flat)
        np.add.at(count[:, j, :], (row_flat, aa_flat), 1.0)
        np.add.at(pos_count[:, j, :], (row_flat, aa_flat), y_flat)

    neg_mass = total_mass - pos_mass
    prior_strength = float(aa_rate_prior_strength)
    binder_rate = (
        pos_count + prior_strength * float(train_prior)
    ) / np.maximum(count + prior_strength, EPS)

    query_aa = np.zeros((N, L, A), dtype=np.float32)
    rows = np.arange(N)[:, None]
    positions = np.arange(L)[None, :]
    query_aa[rows, positions, qcodes] = 1.0

    scalar_list = []
    for j in range(L):
        diff = (neigh_codes[:, :, j] != qcodes[:, j][:, None]).astype(np.float32)
        same = 1.0 - diff

        mut_w_mass = np.sum(w * diff, axis=1)
        same_w_mass = np.sum(w * same, axis=1)
        mut_pos_mass = np.sum(w * diff * yn, axis=1)
        mut_neg_mass = np.sum(w * diff * (1.0 - yn), axis=1)
        same_pos_mass = np.sum(w * same * yn, axis=1)
        mut_count_frac = np.mean(diff, axis=1)

        mut_rate = mut_pos_mass / np.clip(mut_w_mass, EPS, None)
        same_rate = same_pos_mass / np.clip(same_w_mass, EPS, None)
        mut_rate[mut_w_mass <= EPS] = float(train_prior)
        same_rate[same_w_mass <= EPS] = float(train_prior)

        def mut_wmean(arr):
            num = np.sum(w * diff * arr, axis=1)
            val = num / np.clip(mut_w_mass, EPS, None)
            val[mut_w_mass <= EPS] = 0.0
            return val.astype(np.float32)

        scalars_j = np.column_stack(
            [
                mut_w_mass,
                same_w_mass,
                mut_count_frac,
                mut_pos_mass,
                mut_neg_mass,
                same_pos_mass,
                mut_rate,
                same_rate,
                mut_wmean(ham),
                mut_wmean(esm),
                mut_wmean(score),
                mut_wmean(posj),
                mut_wmean(exactj),
            ]
        ).astype(np.float32)
        scalar_list.append(scalars_j)

    scalars = np.stack(scalar_list, axis=1)
    X = np.concatenate(
        [
            query_aa,
            total_mass,
            pos_mass,
            neg_mass,
            binder_rate.astype(np.float32),
            scalars,
        ],
        axis=-1,
    ).astype(np.float32)

    layout = {
        "query_aa_start": 0,
        "query_aa_end": A,
        "field_start": A,
        "field_end": int(X.shape[-1]),
        "n_aa": A,
        "n_scalar_features": int(scalars.shape[-1]),
        "token_dim": int(X.shape[-1]),
        "expected_token_dim": 123,
    }
    if X.shape[-1] != 123:
        raise RuntimeError(f"LMF token dimension drifted: {X.shape[-1]} != 123")
    if not np.all(np.isfinite(X)):
        raise RuntimeError("Non-finite LMF tensor values")
    return X, layout


# =============================================================================
# LMF model / scaling / training
# =============================================================================

class LMFTransformer(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim=128,
        num_heads=4,
        num_layers=2,
        ff_dim=256,
        dropout=0.1,
        length=10,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.pos_emb = nn.Parameter(torch.zeros(1, length, hidden_dim))
        nn.init.normal_(self.pos_emb, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        h = self.input_proj(x) + self.pos_emb
        h = self.encoder(h)
        h = self.out_norm(h)
        return self.head(h.mean(dim=1)).squeeze(-1)


def fit_continuous_scaler(X, idx, layout):
    start = int(layout["field_start"])
    vals = X[idx, :, start:].reshape(-1, X.shape[-1] - start)
    mu = vals.mean(axis=0, keepdims=True).astype(np.float32)
    sd = vals.std(axis=0, keepdims=True).astype(np.float32)
    sd = np.where(sd < 1e-6, 1.0, sd).astype(np.float32)
    return mu, sd


def apply_scaler(X, mu, sd, layout):
    out = X.copy()
    start = int(layout["field_start"])
    out[:, :, start:] = (
        out[:, :, start:] - mu[None, :, :]
    ) / sd[None, :, :]
    return out


def apply_variant_mask(X, variant, layout):
    out = X.copy()
    qa0, qa1 = int(layout["query_aa_start"]), int(layout["query_aa_end"])
    f0, f1 = int(layout["field_start"]), int(layout["field_end"])
    if variant == "query_only":
        out[:, :, f0:f1] = 0.0
    elif variant == "field_only":
        out[:, :, qa0:qa1] = 0.0
    elif variant == "lmf_full":
        pass
    else:
        raise ValueError(variant)
    return out


def make_model(args, input_dim):
    return LMFTransformer(
        input_dim=input_dim,
        hidden_dim=int(args.hidden_dim),
        num_heads=int(args.num_heads),
        num_layers=int(args.num_layers),
        ff_dim=int(args.ff_dim),
        dropout=float(args.dropout),
        length=10,
    )


def train_epochs(model, X, y, epochs, args, device, seed):
    ds = TensorDataset(
        torch.from_numpy(X),
        torch.from_numpy(y.astype(np.float32)),
    )
    g = torch.Generator()
    g.manual_seed(int(seed))
    dl = DataLoader(
        ds,
        batch_size=int(args.batch_size),
        shuffle=True,
        generator=g,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    loss_fn = nn.BCEWithLogitsLoss()
    history = []

    for epoch in range(1, int(epochs) + 1):
        model.train()
        losses = []
        for xb, yb in dl:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            z = model(xb)
            loss = loss_fn(z, yb)
            loss.backward()
            if float(args.grad_clip) > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
            opt.step()
            losses.append(float(loss.detach().cpu()))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses))})
    return history


@torch.inference_mode()
def predict_logits(model, X, device, batch_size):
    model.eval()
    dl = DataLoader(
        TensorDataset(torch.from_numpy(X)),
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    out = []
    for (xb,) in dl:
        out.append(model(xb.to(device, non_blocking=True)).float().cpu().numpy())
    return np.concatenate(out)


def select_epoch_phase_a(
    X_train,
    y_train,
    fit_idx,
    inner_idx,
    layout,
    variant,
    model_seed,
    args,
    device,
):
    mu, sd = fit_continuous_scaler(X_train, fit_idx, layout)
    X = apply_variant_mask(apply_scaler(X_train, mu, sd, layout), variant, layout)

    set_seed(model_seed)
    model = make_model(args, X.shape[-1]).to(device)
    ds = TensorDataset(
        torch.from_numpy(X[fit_idx]),
        torch.from_numpy(y_train[fit_idx].astype(np.float32)),
    )
    g = torch.Generator()
    g.manual_seed(int(model_seed))
    dl = DataLoader(
        ds,
        batch_size=int(args.batch_size),
        shuffle=True,
        generator=g,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    loss_fn = nn.BCEWithLogitsLoss()

    best_auc = -np.inf
    best_pr = -np.inf
    best_epoch = 1
    no_improve = 0
    history = []

    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        losses = []
        for xb, yb in dl:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            z = model(xb)
            loss = loss_fn(z, yb)
            loss.backward()
            if float(args.grad_clip) > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
            opt.step()
            losses.append(float(loss.detach().cpu()))

        z_inner = predict_logits(model, X[inner_idx], device, args.eval_batch_size)
        p_inner = sigmoid_np(z_inner)
        auc = float(roc_auc_score(y_train[inner_idx], p_inner))
        pr = float(average_precision_score(y_train[inner_idx], p_inner))
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "inner_auc": auc,
                "inner_pr_auc": pr,
            }
        )
        print(
            f"    [{variant} seed={model_seed}] phaseA epoch={epoch:02d} "
            f"loss={np.mean(losses):.5f} inner_auc={auc:.6f}",
            flush=True,
        )

        if auc > best_auc + 1e-5:
            best_auc = auc
            best_pr = pr
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1

        if epoch >= int(args.min_epochs) and no_improve >= int(args.patience):
            break

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "best_epoch": int(best_epoch),
        "best_inner_auc": float(best_auc),
        "inner_pr_auc_at_best_auc": float(best_pr),
        "history": history,
    }


def fit_final_phase_b(
    X_train,
    y_train,
    X_valid,
    y_valid,
    layout,
    variant,
    model_seed,
    selected_epoch,
    args,
    device,
    variant_dir: Path,
):
    # Full-TRAIN scaler: external VALID still untouched.
    all_idx = np.arange(len(y_train), dtype=np.int64)
    mu, sd = fit_continuous_scaler(X_train, all_idx, layout)
    Xtr = apply_variant_mask(apply_scaler(X_train, mu, sd, layout), variant, layout)
    Xva = apply_variant_mask(apply_scaler(X_valid, mu, sd, layout), variant, layout)

    # Fresh initialization for the full-TRAIN fit.
    set_seed(model_seed)
    model = make_model(args, Xtr.shape[-1]).to(device)
    train_history = train_epochs(
        model,
        Xtr,
        y_train,
        int(selected_epoch),
        args,
        device,
        model_seed,
    )

    z_valid = predict_logits(model, Xva, device, args.eval_batch_size)
    p_valid = sigmoid_np(z_valid)
    metrics = evaluate_binary(y_valid, p_valid)

    variant_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {k: v.detach().cpu() for k, v in model.state_dict().items()},
        variant_dir / "model_state.pt",
    )
    np.savez_compressed(
        variant_dir / "scaler.npz",
        mu=mu,
        sd=sd,
    )
    pd.DataFrame(train_history).to_csv(variant_dir / "phase_b_train_history.csv", index=False)
    np.save(variant_dir / "validation_logits.npy", z_valid.astype(np.float32))
    np.save(variant_dir / "validation_prob.npy", p_valid.astype(np.float32))

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return p_valid, z_valid, metrics


# =============================================================================
# Per-seed worker
# =============================================================================

def run_seed_worker(args):
    if args.worker_seed is None:
        raise ValueError("--worker_seed required in worker mode")
    seed = int(args.worker_seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA worker requested but torch.cuda.is_available() is False")

    h0_dir = Path(args.h0_dir).expanduser().resolve()
    outdir = Path(args.output_dir).expanduser().resolve()
    seed_dir = outdir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    final_marker = seed_dir / "seed_summary.json"
    if final_marker.exists() and not args.overwrite:
        print(f"[seed {seed}] already complete: {final_marker}")
        return

    h0 = load_h0_seed(h0_dir, seed)
    shared = load_shared_candidates(outdir)

    trm = h0["train_manifest"]
    vam = h0["valid_manifest"]
    bank_sequences = trm["cdr3"].astype(str).str.upper().to_numpy()
    valid_sequences = vam["cdr3"].astype(str).str.upper().to_numpy()
    bank_labels = trm["label"].to_numpy(dtype=np.int64)
    y_valid = vam["label"].to_numpy(dtype=np.int64)
    train_prior = float(bank_labels.mean())

    # -----------------------------
    # Seed-specific graph
    # -----------------------------
    print("\n" + "=" * 110)
    print(f"H2 seed {seed}: seed-specific landscape graph")
    print("=" * 110)

    train_esmcos = candidate_cosine_gpu(
        h0["train_emb"],
        h0["train_emb"],
        shared["train_candidate_idx"],
        device,
        args.retrieval_query_batch_size,
        "train",
    )
    valid_esmcos = candidate_cosine_gpu(
        h0["train_emb"],
        h0["valid_emb"],
        shared["valid_candidate_idx"],
        device,
        args.retrieval_query_batch_size,
        "validation",
    )

    train_graph = finalize_topk_graph(
        shared["train_candidate_idx"],
        shared["train_hamming"],
        shared["train_pos_jaccard"],
        shared["train_exact_jaccard"],
        train_esmcos,
        bank_labels,
        train_prior,
        args,
    )
    valid_graph = finalize_topk_graph(
        shared["valid_candidate_idx"],
        shared["valid_hamming"],
        shared["valid_pos_jaccard"],
        shared["valid_exact_jaccard"],
        valid_esmcos,
        bank_labels,
        train_prior,
        args,
    )
    save_graph(seed_dir / "train_retrieval_graph.npz", train_graph)
    save_graph(seed_dir / "validation_retrieval_graph.npz", valid_graph)

    raw_ret_metrics = evaluate_binary(y_valid, valid_graph["p_r"])
    retrieval_audit = {
        "seed": seed,
        "candidate_pool": int(args.candidate_pool),
        "k": int(args.k),
        "temperature": float(args.temperature),
        "beta_pos": float(args.beta_pos),
        "beta_exact": float(args.beta_exact),
        "beta_esm": float(args.beta_esm),
        "prior_strength": float(args.prior_strength),
        "train_prior": train_prior,
        "train_mean_topk_hamming": float(train_graph["mean_hamming_topk"].mean()),
        "valid_mean_topk_hamming": float(valid_graph["mean_hamming_topk"].mean()),
        "valid_raw_retrieval_metrics": raw_ret_metrics,
        "test_read": False,
    }
    dump_json(retrieval_audit, seed_dir / "retrieval_audit.json")

    # -----------------------------
    # LMF tensors
    # -----------------------------
    print(f"\n[seed {seed}] Building 123-dim LMF tensors...")
    X_train, layout = build_lmf_tensor(
        bank_sequences,
        train_graph,
        bank_sequences,
        bank_labels,
        train_prior,
        args.aa_rate_prior_strength,
    )
    X_valid, layout2 = build_lmf_tensor(
        valid_sequences,
        valid_graph,
        bank_sequences,
        bank_labels,
        train_prior,
        args.aa_rate_prior_strength,
    )
    if layout != layout2:
        raise RuntimeError("TRAIN/VALID LMF layout mismatch")
    dump_json(layout, seed_dir / "lmf_feature_layout.json")
    np.savez_compressed(
        seed_dir / "lmf_feature_tensors.npz",
        X_train=X_train,
        y_train=bank_labels,
        X_valid=X_valid,
        y_valid=y_valid,
    )

    # One fixed inner split shared across the three formal seeds.
    all_idx = np.arange(len(bank_labels), dtype=np.int64)
    fit_idx, inner_idx = train_test_split(
        all_idx,
        test_size=float(args.inner_valid_fraction),
        stratify=bank_labels,
        random_state=int(args.inner_split_seed),
    )
    np.savez_compressed(
        seed_dir / "inner_split.npz",
        fit_idx=fit_idx,
        inner_idx=inner_idx,
    )

    variants = ["query_only", "field_only", "lmf_full"]
    variant_probs = {}
    variant_metrics = {}
    variant_selection = {}

    for variant in variants:
        print("\n" + "-" * 110)
        print(f"seed={seed} | variant={variant}")
        print("-" * 110)
        vdir = seed_dir / f"variant_{variant}"
        phase_a = select_epoch_phase_a(
            X_train,
            bank_labels,
            fit_idx,
            inner_idx,
            layout,
            variant,
            seed,
            args,
            device,
        )
        vdir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(phase_a["history"]).to_csv(vdir / "phase_a_history.csv", index=False)
        dump_json(
            {
                "variant": variant,
                "model_seed": seed,
                "inner_split_seed": int(args.inner_split_seed),
                "inner_valid_fraction": float(args.inner_valid_fraction),
                "best_epoch": int(phase_a["best_epoch"]),
                "best_inner_auc": float(phase_a["best_inner_auc"]),
                "inner_pr_auc_at_best_auc": float(phase_a["inner_pr_auc_at_best_auc"]),
            },
            vdir / "phase_a_selection.json",
        )

        p_valid, z_valid, metrics = fit_final_phase_b(
            X_train,
            bank_labels,
            X_valid,
            y_valid,
            layout,
            variant,
            seed,
            int(phase_a["best_epoch"]),
            args,
            device,
            vdir,
        )
        variant_probs[variant] = p_valid
        variant_metrics[variant] = metrics
        variant_selection[variant] = {
            "best_epoch": int(phase_a["best_epoch"]),
            "best_inner_auc": float(phase_a["best_inner_auc"]),
        }
        dump_json(metrics, vdir / "validation_metrics.json")

    # -----------------------------
    # Fixed alpha=1 fusion
    # -----------------------------
    h0_pred = h0["valid_pred"]
    z_sft = h0_pred["logit_diff"].to_numpy(dtype=np.float64)
    p_sft = h0_pred["pred_prob"].to_numpy(dtype=np.float64)
    p_lmf = np.asarray(variant_probs["lmf_full"], dtype=np.float64)
    evidence = safe_logit(p_lmf) - float(safe_logit(train_prior))
    p_fused = sigmoid_np(z_sft + float(args.fixed_alpha) * evidence)

    pred_df = pd.DataFrame(
        {
            "row_index": np.arange(len(y_valid)),
            "sample_id": vam["sample_id"].astype(str),
            "cdr3": valid_sequences,
            "label": y_valid,
            "pure_sft_logit": z_sft,
            "pure_sft_prob": p_sft,
            "raw_retrieval_prob": valid_graph["p_r"],
            "raw_retrieval_evidence": valid_graph["e_r"],
            "query_only_prob": variant_probs["query_only"],
            "field_only_prob": variant_probs["field_only"],
            "lmf_full_prob": p_lmf,
            "lmf_evidence": evidence,
            "puresft_plus_lmf_alpha1_prob": p_fused,
        }
    )
    pred_df.to_csv(seed_dir / "validation_predictions.csv", index=False)

    methods = {
        "pure_sft": p_sft,
        "raw_retrieval": valid_graph["p_r"],
        "query_only": variant_probs["query_only"],
        "field_only": variant_probs["field_only"],
        "lmf_full": p_lmf,
        "puresft_plus_lmf_alpha1": p_fused,
    }
    metric_rows = []
    for name, p in methods.items():
        metric_rows.append({"seed": seed, "method": name, **evaluate_binary(y_valid, p)})
    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(seed_dir / "per_method_metrics.csv", index=False)

    seed_summary = {
        "seed": seed,
        "train_prior": train_prior,
        "retrieval": retrieval_audit,
        "variant_selection": variant_selection,
        "variant_validation_metrics": variant_metrics,
        "fixed_alpha": float(args.fixed_alpha),
        "fusion_validation_metrics": evaluate_binary(y_valid, p_fused),
        "pure_sft_validation_metrics": evaluate_binary(y_valid, p_sft),
        "delta_fused_minus_puresft_auc": float(
            roc_auc_score(y_valid, p_fused) - roc_auc_score(y_valid, p_sft)
        ),
        "test_read": False,
    }
    dump_json(seed_summary, final_marker)

    print("\n" + "=" * 110)
    print(f"HER2 H2 SEED {seed} COMPLETE")
    print("=" * 110)
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("TEST: NOT READ")
    print("=" * 110)


# =============================================================================
# Master launcher / aggregation
# =============================================================================

def worker_command(args, seed: int):
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--stage", "worker",
        "--worker_seed", str(seed),
        "--device", "cuda:0",
        "--h0_dir", str(Path(args.h0_dir).expanduser().resolve()),
        "--output_dir", str(Path(args.output_dir).expanduser().resolve()),
        "--candidate_pool", str(args.candidate_pool),
        "--k", str(args.k),
        "--temperature", str(args.temperature),
        "--beta_pos", str(args.beta_pos),
        "--beta_exact", str(args.beta_exact),
        "--beta_esm", str(args.beta_esm),
        "--prior_strength", str(args.prior_strength),
        "--wt_cdr3", str(args.wt_cdr3),
        "--retrieval_query_batch_size", str(args.retrieval_query_batch_size),
        "--aa_rate_prior_strength", str(args.aa_rate_prior_strength),
        "--inner_valid_fraction", str(args.inner_valid_fraction),
        "--inner_split_seed", str(args.inner_split_seed),
        "--hidden_dim", str(args.hidden_dim),
        "--num_heads", str(args.num_heads),
        "--num_layers", str(args.num_layers),
        "--ff_dim", str(args.ff_dim),
        "--dropout", str(args.dropout),
        "--epochs", str(args.epochs),
        "--patience", str(args.patience),
        "--min_epochs", str(args.min_epochs),
        "--batch_size", str(args.batch_size),
        "--eval_batch_size", str(args.eval_batch_size),
        "--lr", str(args.lr),
        "--weight_decay", str(args.weight_decay),
        "--grad_clip", str(args.grad_clip),
        "--fixed_alpha", str(args.fixed_alpha),
    ]
    if args.overwrite:
        cmd.append("--overwrite")
    return cmd


def tail_file(path: Path, n=60):
    try:
        lines = path.read_text(errors="replace").splitlines()
        return "\n".join(lines[-n:])
    except Exception:
        return "<could not read log>"


def launch_workers(args, seeds: Sequence[int]):
    devices = parse_strs(args.devices)
    if args.sequential:
        devices = [devices[0]] * len(seeds)
    elif len(devices) < len(seeds):
        raise ValueError(
            f"Need >= {len(seeds)} devices for parallel run, got {devices}; use --sequential otherwise."
        )

    outdir = Path(args.output_dir).expanduser().resolve()
    print("\n" + "=" * 110)
    print("HER2 H2 — MASTER LAUNCHER")
    print("=" * 110)
    print(f"seeds   : {list(seeds)}")
    print(f"devices : {devices}")
    print(f"parallel: {not args.sequential}")
    print(f"output  : {outdir}")
    print("TEST    : NEVER READ")
    print("=" * 110)

    if args.sequential:
        for seed, dev in zip(seeds, devices):
            log = outdir / f"seed_{seed}" / "worker.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(dev)
            with open(log, "w", encoding="utf-8") as f:
                rc = subprocess.call(worker_command(args, seed), env=env, stdout=f, stderr=subprocess.STDOUT)
            if rc != 0:
                raise RuntimeError(f"seed {seed} failed (exit={rc})\n{tail_file(log)}")
            print(f"[done] seed={seed} on GPU {dev}")
        return

    procs = []
    for seed, dev in zip(seeds, devices):
        log = outdir / f"seed_{seed}" / "worker.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(dev)
        f = open(log, "w", encoding="utf-8")
        p = subprocess.Popen(worker_command(args, seed), env=env, stdout=f, stderr=subprocess.STDOUT)
        procs.append((seed, dev, p, f, log))
        print(f"[launch] seed={seed} -> physical GPU {dev} | pid={p.pid} | log={log}")

    failures = []
    for seed, dev, p, f, log in procs:
        rc = p.wait()
        f.close()
        if rc != 0:
            failures.append((seed, rc, log))
        else:
            print(f"[done] seed={seed} on GPU {dev}")
    if failures:
        msg = []
        for seed, rc, log in failures:
            msg.append(f"\n[FAILED] seed={seed} exit={rc}; tail of {log}:\n{tail_file(log)}")
        raise RuntimeError("\n".join(msg))


def aggregate_results(args, seeds: Sequence[int]):
    outdir = Path(args.output_dir).expanduser().resolve()
    frames = []
    for seed in seeds:
        p = outdir / f"seed_{seed}" / "per_method_metrics.csv"
        if not p.exists():
            raise FileNotFoundError(f"Missing completed seed metrics: {p}")
        frames.append(pd.read_csv(p))
    all_df = pd.concat(frames, ignore_index=True)
    all_df.to_csv(outdir / "per_seed_validation_metrics.csv", index=False)

    method_order = [
        "pure_sft",
        "raw_retrieval",
        "query_only",
        "field_only",
        "lmf_full",
        "puresft_plus_lmf_alpha1",
    ]
    metric_cols = [
        "roc_auc",
        "pr_auc",
        "mcc_05",
        "f1_05",
        "accuracy_05",
        "precision_05",
        "recall_05",
    ]
    rows = []
    for method in method_order:
        sub = all_df[all_df["method"] == method].sort_values("seed")
        if len(sub) != len(seeds):
            raise RuntimeError(f"method={method}: expected {len(seeds)} seed rows, got {len(sub)}")
        row = {"method": method}
        for m in metric_cols:
            vals = sub[m].to_numpy(dtype=np.float64)
            row[f"{m}_mean"] = float(vals.mean())
            row[f"{m}_sd"] = sample_sd(vals)
        rows.append(row)
    agg = pd.DataFrame(rows)
    agg.to_csv(outdir / "aggregate_validation_metrics.csv", index=False)

    # Paired per-seed deltas: these are the primary H2 comparisons.
    comparisons = [
        ("puresft_plus_lmf_alpha1", "pure_sft"),
        ("lmf_full", "raw_retrieval"),
        ("field_only", "query_only"),
    ]
    delta_rows = []
    for new, ref in comparisons:
        a = all_df[all_df["method"] == new].sort_values("seed").reset_index(drop=True)
        b = all_df[all_df["method"] == ref].sort_values("seed").reset_index(drop=True)
        if not np.array_equal(a["seed"].to_numpy(), b["seed"].to_numpy()):
            raise RuntimeError(f"Seed alignment mismatch for {new} vs {ref}")
        for seed_i in range(len(a)):
            row = {"seed": int(a.loc[seed_i, "seed"]), "comparison": f"{new}_minus_{ref}"}
            for m in metric_cols:
                row[f"delta_{m}"] = float(a.loc[seed_i, m] - b.loc[seed_i, m])
            delta_rows.append(row)
    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(outdir / "paired_seed_deltas.csv", index=False)

    delta_summary = {}
    for comp, sub in delta_df.groupby("comparison"):
        delta_summary[comp] = {}
        for m in metric_cols:
            vals = sub[f"delta_{m}"].to_numpy(dtype=np.float64)
            delta_summary[comp][m] = {
                "mean": float(vals.mean()),
                "sd_sample": sample_sd(vals),
                "values": vals.tolist(),
            }

    summary = {
        "seeds": list(map(int, seeds)),
        "fixed_alpha": float(args.fixed_alpha),
        "aggregate": agg.to_dict(orient="records"),
        "paired_seed_deltas": delta_summary,
        "selection": {
            "external_validation_used_for_training_or_epoch_selection": False,
            "inner_split_seed": int(args.inner_split_seed),
            "inner_valid_fraction": float(args.inner_valid_fraction),
            "alpha_tuning_performed": False,
        },
        "test_read": False,
    }
    dump_json(summary, outdir / "aggregate_validation_summary.json")

    # Console report.
    print("\n" + "=" * 122)
    print("HER2 H2 — 3-SEED VALIDATION AGGREGATE")
    print("=" * 122)
    show = all_df[
        ["seed", "method", "roc_auc", "pr_auc", "mcc_05", "f1_05"]
    ].copy()
    print(show.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("-" * 122)
    for _, r in agg.iterrows():
        print(
            f"{r['method']:28s}  "
            f"AUC {r['roc_auc_mean']:.6f} ± {r['roc_auc_sd']:.6f}  "
            f"PR {r['pr_auc_mean']:.6f} ± {r['pr_auc_sd']:.6f}  "
            f"MCC {r['mcc_05_mean']:.6f} ± {r['mcc_05_sd']:.6f}  "
            f"F1 {r['f1_05_mean']:.6f} ± {r['f1_05_sd']:.6f}"
        )

    key = delta_summary["puresft_plus_lmf_alpha1_minus_pure_sft"]
    print("-" * 122)
    print(
        "PRIMARY H2 Δ (Pure-SFT + LMF alpha=1 minus Pure-SFT):\n"
        f"  ΔAUC = {key['roc_auc']['mean']:+.6f} ± {key['roc_auc']['sd_sample']:.6f}\n"
        f"  ΔPR  = {key['pr_auc']['mean']:+.6f} ± {key['pr_auc']['sd_sample']:.6f}\n"
        f"  ΔMCC = {key['mcc_05']['mean']:+.6f} ± {key['mcc_05']['sd_sample']:.6f}\n"
        f"  ΔF1  = {key['f1_05']['mean']:+.6f} ± {key['f1_05']['sd_sample']:.6f}"
    )
    print(f"TEST: NOT READ\noutput: {outdir}")
    print("=" * 122)


def main():
    args = parse_args()
    seeds = parse_ints(args.seeds)
    if set(seeds) != set(DEFAULT_SEEDS):
        print(f"[warning] formal defaults are {DEFAULT_SEEDS}, requested seeds={seeds}")
    if abs(float(args.fixed_alpha) - 1.0) > 1e-12:
        print(
            f"[warning] primary H2 protocol fixes alpha=1.0; you requested {args.fixed_alpha}. "
            "Treat this as non-primary/exploratory."
        )

    outdir = Path(args.output_dir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    if args.stage == "worker":
        run_seed_worker(args)
        return

    if args.stage in ("all", "prepare"):
        prepare_shared_candidates(args, seeds)
        if args.stage == "prepare":
            return

    if args.stage in ("all", "train"):
        # train stage still verifies the shared cache exists.
        _ = load_shared_candidates(outdir)
        launch_workers(args, seeds)
        aggregate_results(args, seeds)
        return

    if args.stage == "aggregate":
        aggregate_results(args, seeds)
        return

    raise ValueError(args.stage)


if __name__ == "__main__":
    main()
