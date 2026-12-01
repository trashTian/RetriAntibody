#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Train the HER2 K=2 retrieved ICL predictor.

For each query, one binder and one non-binder are retrieved from the
training partition. Within each class, candidates are selected by minimum
CDR-H3 Hamming distance and then by seed-specific adapted-ESM similarity.
Exact CDR-H3 matches are excluded.

The ICL predictor is trained independently from the reference predictor.
Demonstration labels are used only as context; supervision is applied only
to the query label.
"""

from __future__ import annotations

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"
import argparse
import hashlib
import json
import math
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from datasets import load_from_disk
from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    set_seed,
)
from peft import LoraConfig, get_peft_model, TaskType
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
)


# =============================================================================
# Defaults
# =============================================================================

SEEDS_DEFAULT = (42, 888, 2026)

DEFAULT_DATA_PATH = (
    "/data1/gpj/AIDD/unifyllm/QAs/"
    "stage2_sft_her2_fullseq_retrieval_v1"
)
DEFAULT_H0_CACHE = (
    "/data1/gpj/AIDD/unifyllm/analysis/her2_final_3seed_v1/"
    "stage_h05_puresft_frozen_cache"
)
DEFAULT_OUTPUT_ROOT = (
    "/data1/gpj/AIDD/unifyllm/analysis/her2_final_3seed_v1/"
    "stage_h1_independent_k2_retrieved_icl_v1"
)
DEFAULT_QWEN_PATH = (
    "/data1/gpj/LLMModels/models/models/"
    "Qwen--Qwen3-0.6B/snapshots/master"
)
DEFAULT_ESM_PATH = (
    "/data1/gpj/LLMModels/models/facebook/esm2_t33_650M_UR50D"
)
DEFAULT_PROJECTOR = (
    "/data1/gpj/AIDD/unifyllm/trained_models/pretrained/"
    "stage1_projector_weights.pt"
)

EPS = 1e-12


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="HER2 H1 final 3-seed independent K=2 Retrieved Multimodal ICL"
    )

    p.add_argument(
        "--stage",
        choices=["prepare", "train", "all"],
        default="all",
    )
    p.add_argument("--seeds", default="42,888,2026")
    p.add_argument("--devices", default="0,1,2")
    p.add_argument("--sequential", action="store_true")

    p.add_argument("--data_path", default=DEFAULT_DATA_PATH)
    p.add_argument("--h0_cache", default=DEFAULT_H0_CACHE)
    p.add_argument("--output_root", default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--qwen_path", default=DEFAULT_QWEN_PATH)
    p.add_argument("--esm_path", default=DEFAULT_ESM_PATH)
    p.add_argument("--mlp_ckpt", default=DEFAULT_PROJECTOR)

    # Stage-II architecture. Frozen across all 3 seeds.
    p.add_argument("--max_seq_length", type=int, default=256)
    p.add_argument("--esm_lora_r", type=int, default=64)
    p.add_argument("--esm_lora_alpha", type=int, default=128)
    p.add_argument("--esm_lora_dropout", type=float, default=0.0)
    p.add_argument("--qwen_lora_r", type=int, default=64)
    p.add_argument("--qwen_lora_alpha", type=int, default=128)
    p.add_argument("--qwen_lora_dropout", type=float, default=0.01)
    p.add_argument("--use_dora", action="store_true")
    p.add_argument(
        "--freeze_norms",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument(
        "--freeze_embed_lm_head",
        action="store_true",
        help="Opt-in memory-saving ablation. Default keeps them trainable.",
    )

    # Optimization. Shared across all seeds.
    p.add_argument("--projector_lr", type=float, default=1e-4)
    p.add_argument("--esm_lr", type=float, default=2e-5)
    p.add_argument("--qwen_lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--eval_batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--epochs", type=float, default=10.0)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--logging_steps", type=int, default=20)
    p.add_argument("--save_total_limit", type=int, default=2)
    p.add_argument("--resume", action="store_true")

    # Preparation / integrity.
    p.add_argument(
        "--exclude_exact_cdr3",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Must normally remain True for the final H1 protocol.",
    )
    p.add_argument("--overwrite", action="store_true")

    # Internal worker mode, used by the master launcher.
    p.add_argument("--worker_seed", type=int, default=None)

    return p.parse_args()


# =============================================================================
# Generic helpers
# =============================================================================

def parse_int_list(x: str) -> List[int]:
    out = [int(v.strip()) for v in str(x).split(",") if v.strip()]
    if not out:
        raise ValueError("Empty integer list")
    return out


def parse_str_list(x: str) -> List[str]:
    out = [v.strip() for v in str(x).split(",") if v.strip()]
    if not out:
        raise ValueError("Empty string list")
    return out


def dump_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def stable_order_bit(sample_id: str) -> int:
    b = hashlib.sha256(str(sample_id).encode("utf-8")).digest()[0]
    return int(b & 1)


def sigmoid_np(z):
    z = np.asarray(z, dtype=np.float64)
    z = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def binary_metrics(y, p):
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


def normalize_cdr3(x: str) -> str:
    return str(x).strip().upper()


def cdr3_codes(seqs: Sequence[str]) -> np.ndarray:
    seqs = [normalize_cdr3(x) for x in seqs]
    lengths = sorted({len(x) for x in seqs})
    if len(lengths) != 1:
        raise RuntimeError(f"CDR-H3 lengths are inconsistent: {lengths}")
    L = lengths[0]
    return np.frombuffer(
        "".join(seqs).encode("ascii"),
        dtype=np.uint8,
    ).reshape(len(seqs), L)


def assert_l2_embeddings(x: np.ndarray, name: str):
    if x.ndim != 2:
        raise RuntimeError(f"{name}: expected rank-2 embeddings, got {x.shape}")
    if not np.isfinite(x).all():
        raise RuntimeError(f"{name}: embeddings contain NaN/Inf")
    n = np.linalg.norm(x.astype(np.float64), axis=1)
    max_dev = float(np.max(np.abs(n - 1.0)))
    if max_dev > 5e-3:
        raise RuntimeError(
            f"{name}: embeddings are not L2-normalized; max norm deviation={max_dev}"
        )


# =============================================================================
# H0-cache / dataset integrity
# =============================================================================

def verify_manifest_against_split(
    manifest: pd.DataFrame,
    hf_split,
    split_name: str,
):
    required = {
        "embedding_row", "sample_id", "label", "cdr3",
        "cdr_start", "cdr_end", "full_sequence_sha256", "cdr3_sha256",
    }
    missing = required - set(manifest.columns)
    if missing:
        raise RuntimeError(f"{split_name} manifest missing columns: {sorted(missing)}")

    if len(manifest) != len(hf_split):
        raise RuntimeError(
            f"{split_name}: manifest N={len(manifest)} != dataset N={len(hf_split)}"
        )

    rows = manifest.sort_values("embedding_row").reset_index(drop=True)
    if not np.array_equal(
        rows["embedding_row"].to_numpy(dtype=np.int64),
        np.arange(len(rows), dtype=np.int64),
    ):
        raise RuntimeError(f"{split_name}: embedding_row is not 0..N-1")

    for i in range(len(rows)):
        h = hf_split[i]
        m = rows.iloc[i]
        if str(h["sample_id"]) != str(m["sample_id"]):
            raise RuntimeError(f"{split_name}[{i}]: sample_id mismatch")
        if int(h["label"]) != int(m["label"]):
            raise RuntimeError(f"{split_name}[{i}]: label mismatch")
        if normalize_cdr3(h["cdr_sequence"]) != normalize_cdr3(m["cdr3"]):
            raise RuntimeError(f"{split_name}[{i}]: CDR-H3 mismatch")
        s = int(h["cdr_start"])
        e = int(h["cdr_end"])
        full_seq = str(h["sequence"])
        cdr = normalize_cdr3(h["cdr_sequence"])
        if normalize_cdr3(full_seq[s:e]) != cdr:
            raise RuntimeError(f"{split_name}[{i}]: CDR-H3 span mismatch")

    return rows


def load_seed_h0(seed: int, h0_root: Path, ds):
    d = h0_root / f"seed_{seed}"
    required_paths = {
        "train_manifest": d / "train_manifest.csv",
        "validation_manifest": d / "validation_manifest.csv",
        "train_emb": d / "train_retrieval_embeddings.npy",
        "validation_emb": d / "validation_retrieval_embeddings.npy",
        "validation_predictions": d / "validation_predictions.csv",
        "metrics": d / "metrics.json",
    }
    missing = [str(p) for p in required_paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "H0-cache is incomplete for seed " + str(seed) + ":\n" + "\n".join(missing)
        )

    train_m = verify_manifest_against_split(
        pd.read_csv(required_paths["train_manifest"]),
        ds["train"],
        f"seed{seed}/train",
    )
    val_m = verify_manifest_against_split(
        pd.read_csv(required_paths["validation_manifest"]),
        ds["validation"],
        f"seed{seed}/validation",
    )

    train_emb = np.load(required_paths["train_emb"], mmap_mode="r")
    val_emb = np.load(required_paths["validation_emb"], mmap_mode="r")
    if train_emb.shape[0] != len(train_m) or val_emb.shape[0] != len(val_m):
        raise RuntimeError(f"seed {seed}: H0 embedding row count mismatch")
    if train_emb.shape[1] != val_emb.shape[1]:
        raise RuntimeError(f"seed {seed}: train/validation embedding dims differ")
    assert_l2_embeddings(np.asarray(train_emb), f"seed{seed}/train")
    assert_l2_embeddings(np.asarray(val_emb), f"seed{seed}/validation")

    return {
        "dir": d,
        "train_manifest": train_m,
        "validation_manifest": val_m,
        "train_emb": train_emb,
        "validation_emb": val_emb,
        "validation_predictions": required_paths["validation_predictions"],
        "metrics": required_paths["metrics"],
    }


# =============================================================================
# H1a: deterministic K=2 pair preparation
# =============================================================================

def choose_contrast_demos(
    query_code: np.ndarray,
    query_emb: np.ndarray,
    train_codes: np.ndarray,
    train_emb: np.ndarray,
    train_labels: np.ndarray,
    exclude_exact_cdr3: bool,
    forbidden_train_index: Optional[int] = None,
) -> Tuple[Tuple[int, int, float, int], Tuple[int, int, float, int]]:
    """
    IMPORTANT: query label is intentionally absent from this function.

    Hamming distance is computed ONCE for the query. For each candidate class
    independently we choose:
        minimum Hamming -> maximum seed-specific cosine -> minimum TRAIN index.

    `forbidden_train_index` enforces mandatory self-exclusion for TRAIN queries
    even in an explicit --no-exclude_exact_cdr3 ablation.

    Returns:
      positive tuple: (train_index, hamming, cosine, tie_count)
      negative tuple: (train_index, hamming, cosine, tie_count)
    """
    d = np.count_nonzero(train_codes != query_code[None, :], axis=1)
    base_eligible = np.ones(len(train_labels), dtype=bool)
    if exclude_exact_cdr3:
        base_eligible &= d > 0
    if forbidden_train_index is not None:
        base_eligible[int(forbidden_train_index)] = False

    def select(target_class: int):
        eligible = base_eligible & (train_labels == int(target_class))
        if not np.any(eligible):
            raise RuntimeError(
                f"No eligible class={target_class} TRAIN demo after exclusions."
            )
        min_d = int(d[eligible].min())
        candidates = np.flatnonzero(eligible & (d == min_d))
        sims = np.asarray(train_emb[candidates], dtype=np.float32) @ np.asarray(
            query_emb, dtype=np.float32
        )
        # np.argmax returns the first max; candidates are ascending TRAIN indices.
        local_best = int(np.argmax(sims))
        idx = int(candidates[local_best])
        return idx, min_d, float(sims[local_best]), int(len(candidates))

    return select(1), select(0)


def build_pairs_for_split(
    seed: int,
    split_name: str,
    query_manifest: pd.DataFrame,
    query_emb: np.ndarray,
    train_manifest: pd.DataFrame,
    train_emb: np.ndarray,
    exclude_exact_cdr3: bool,
) -> pd.DataFrame:
    train_labels = train_manifest["label"].to_numpy(dtype=np.int64)
    train_cdr = train_manifest["cdr3"].astype(str).map(normalize_cdr3).tolist()
    query_cdr = query_manifest["cdr3"].astype(str).map(normalize_cdr3).tolist()

    train_codes = cdr3_codes(train_cdr)
    query_codes = cdr3_codes(query_cdr)
    if train_codes.shape[1] != query_codes.shape[1]:
        raise RuntimeError(
            f"{split_name}: query/train CDR-H3 lengths disagree: "
            f"{query_codes.shape[1]} vs {train_codes.shape[1]}"
        )

    rows = []
    for i in range(len(query_manifest)):
        # Query label is read only AFTER demo selection, for output/audit.
        qid = str(query_manifest.iloc[i]["sample_id"])

        forbidden_train_index = i if split_name == "train" else None
        (
            (pos_idx, pos_h, pos_cos, pos_ties),
            (neg_idx, neg_h, neg_cos, neg_ties),
        ) = choose_contrast_demos(
            query_code=query_codes[i],
            query_emb=query_emb[i],
            train_codes=train_codes,
            train_emb=train_emb,
            train_labels=train_labels,
            exclude_exact_cdr3=exclude_exact_cdr3,
            forbidden_train_index=forbidden_train_index,
        )

        if pos_idx == neg_idx:
            raise RuntimeError(f"{split_name}[{i}]: positive and negative demo collided")
        if int(train_labels[pos_idx]) != 1 or int(train_labels[neg_idx]) != 0:
            raise RuntimeError(f"{split_name}[{i}]: class-role corruption")

        order_bit = stable_order_bit(qid)
        if order_bit == 0:
            d1_idx, d2_idx = pos_idx, neg_idx
            d1_role, d2_role = "positive", "negative"
            d1_h, d2_h = pos_h, neg_h
            d1_cos, d2_cos = pos_cos, neg_cos
        else:
            d1_idx, d2_idx = neg_idx, pos_idx
            d1_role, d2_role = "negative", "positive"
            d1_h, d2_h = neg_h, pos_h
            d1_cos, d2_cos = neg_cos, pos_cos

        q_label = int(query_manifest.iloc[i]["label"])
        q_cdr = query_cdr[i]
        d1_cdr = train_cdr[d1_idx]
        d2_cdr = train_cdr[d2_idx]
        pair_hamming = int(
            np.count_nonzero(train_codes[pos_idx] != train_codes[neg_idx])
        )

        rows.append({
            "retriever_seed": int(seed),
            "split": split_name,
            "query_index": int(i),
            "query_sample_id": qid,
            "query_label": q_label,
            "query_cdr3": q_cdr,
            "positive_train_index": int(pos_idx),
            "positive_sample_id": str(train_manifest.iloc[pos_idx]["sample_id"]),
            "positive_hamming": int(pos_h),
            "positive_cosine": float(pos_cos),
            "positive_min_hamming_tie_count": int(pos_ties),
            "negative_train_index": int(neg_idx),
            "negative_sample_id": str(train_manifest.iloc[neg_idx]["sample_id"]),
            "negative_hamming": int(neg_h),
            "negative_cosine": float(neg_cos),
            "negative_min_hamming_tie_count": int(neg_ties),
            "pair_hamming": pair_hamming,
            "order_bit": int(order_bit),
            "demo1_train_index": int(d1_idx),
            "demo1_sample_id": str(train_manifest.iloc[d1_idx]["sample_id"]),
            "demo1_label": int(train_labels[d1_idx]),
            "demo1_role": d1_role,
            "demo1_hamming": int(d1_h),
            "demo1_cosine": float(d1_cos),
            "demo2_train_index": int(d2_idx),
            "demo2_sample_id": str(train_manifest.iloc[d2_idx]["sample_id"]),
            "demo2_label": int(train_labels[d2_idx]),
            "demo2_role": d2_role,
            "demo2_hamming": int(d2_h),
            "demo2_cosine": float(d2_cos),
            "query_label_used_for_retrieval": False,
            "exact_cdr3_excluded": bool(exclude_exact_cdr3),
        })

        if (i + 1) % 2000 == 0 or i + 1 == len(query_manifest):
            print(
                f"[prepare seed={seed} {split_name}] "
                f"{i+1:,}/{len(query_manifest):,}"
            )

    return pd.DataFrame(rows)


def audit_pairs(
    pairs: pd.DataFrame,
    split_name: str,
    train_manifest: pd.DataFrame,
    query_manifest: pd.DataFrame,
):
    if len(pairs) != len(query_manifest):
        raise RuntimeError(f"{split_name}: pair N mismatch")

    if pairs["query_label_used_for_retrieval"].astype(bool).any():
        raise RuntimeError(f"{split_name}: query-label retrieval leakage detected")

    if not (pairs["demo1_label"].to_numpy() + pairs["demo2_label"].to_numpy() == 1).all():
        raise RuntimeError(f"{split_name}: every episode must contain exactly one 0 and one 1 demo")

    if pairs["query_index"].duplicated().any():
        raise RuntimeError(f"{split_name}: duplicate query_index")

    if not np.array_equal(
        pairs["query_index"].to_numpy(dtype=np.int64),
        np.arange(len(pairs), dtype=np.int64),
    ):
        raise RuntimeError(f"{split_name}: pair order does not match query dataset order")

    # Strong exact-CDR exclusion audit.
    if bool(pairs["exact_cdr3_excluded"].all()):
        train_cdr = train_manifest["cdr3"].astype(str).map(normalize_cdr3).to_numpy()
        for col in ("demo1_train_index", "demo2_train_index"):
            idx = pairs[col].to_numpy(dtype=np.int64)
            demo_cdr = train_cdr[idx]
            if np.any(demo_cdr == pairs["query_cdr3"].astype(str).map(normalize_cdr3).to_numpy()):
                raise RuntimeError(f"{split_name}: exact CDR-H3 demo survived exclusion")

    role1_pos_fraction = float(np.mean(pairs["demo1_label"].to_numpy() == 1))
    return {
        "n": int(len(pairs)),
        "query_positive_fraction": float(pairs["query_label"].mean()),
        "demo1_positive_fraction": role1_pos_fraction,
        "positive_hamming_mean": float(pairs["positive_hamming"].mean()),
        "negative_hamming_mean": float(pairs["negative_hamming"].mean()),
        "positive_hamming_median": float(pairs["positive_hamming"].median()),
        "negative_hamming_median": float(pairs["negative_hamming"].median()),
        "positive_cosine_mean": float(pairs["positive_cosine"].mean()),
        "negative_cosine_mean": float(pairs["negative_cosine"].mean()),
        "pair_hamming_mean": float(pairs["pair_hamming"].mean()),
        "positive_tie_count_mean": float(
            pairs["positive_min_hamming_tie_count"].mean()
        ),
        "negative_tie_count_mean": float(
            pairs["negative_min_hamming_tie_count"].mean()
        ),
        "exact_cdr3_excluded": bool(pairs["exact_cdr3_excluded"].all()),
        "query_label_used_for_retrieval": False,
    }


def prepare_seed_pairs(
    args,
    seed: int,
    ds,
    output_root: Path,
):
    seed_dir = output_root / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    train_path = seed_dir / "train_pairs.csv"
    val_path = seed_dir / "validation_pairs.csv"
    audit_path = seed_dir / "pair_audit.json"

    if (
        not args.overwrite
        and train_path.exists()
        and val_path.exists()
        and audit_path.exists()
    ):
        print(f"[prepare seed={seed}] existing pair artifacts found; reusing")
        return load_json(audit_path)

    h0 = load_seed_h0(seed, Path(args.h0_cache), ds)

    train_pairs = build_pairs_for_split(
        seed=seed,
        split_name="train",
        query_manifest=h0["train_manifest"],
        query_emb=h0["train_emb"],
        train_manifest=h0["train_manifest"],
        train_emb=h0["train_emb"],
        exclude_exact_cdr3=bool(args.exclude_exact_cdr3),
    )
    val_pairs = build_pairs_for_split(
        seed=seed,
        split_name="validation",
        query_manifest=h0["validation_manifest"],
        query_emb=h0["validation_emb"],
        train_manifest=h0["train_manifest"],
        train_emb=h0["train_emb"],
        exclude_exact_cdr3=bool(args.exclude_exact_cdr3),
    )

    train_audit = audit_pairs(
        train_pairs, "train", h0["train_manifest"], h0["train_manifest"]
    )
    val_audit = audit_pairs(
        val_pairs, "validation", h0["train_manifest"], h0["validation_manifest"]
    )

    train_pairs.to_csv(train_path, index=False)
    val_pairs.to_csv(val_path, index=False)

    usage = pd.concat([
        train_pairs[["demo1_train_index"]].rename(columns={"demo1_train_index": "train_index"}),
        train_pairs[["demo2_train_index"]].rename(columns={"demo2_train_index": "train_index"}),
    ], ignore_index=True)["train_index"].value_counts().sort_index()
    usage_df = pd.DataFrame({
        "train_index": usage.index.astype(int),
        "usage_count": usage.values.astype(int),
    })
    usage_df.to_csv(seed_dir / "pair_demo_usage.csv", index=False)

    audit = {
        "version": "her2_h1_independent_k2_pair_v1",
        "seed": int(seed),
        "retrieval": {
            "K": 2,
            "positive_demos": 1,
            "negative_demos": 1,
            "primary_key": "minimum CDR-H3 Hamming distance within class",
            "tie_break": "maximum seed-specific H0 Pure-SFT adapted-ESM CDR-H3 cosine",
            "final_tie_break": "smallest TRAIN row index",
            "query_label_used": False,
            "old_rag_or_lmf_config_used": False,
            "exact_cdr3_excluded": bool(args.exclude_exact_cdr3),
            "demo_order": "SHA256(query_sample_id) parity; class order not fixed",
        },
        "train": train_audit,
        "validation": val_audit,
        "train_pairs_sha256": sha256_file(train_path),
        "validation_pairs_sha256": sha256_file(val_path),
        "h0_cache_dir": str(h0["dir"]),
        "h0_validation_metrics": load_json(h0["metrics"]),
    }
    dump_json(audit, audit_path)
    return audit


def run_prepare(args):
    if not args.exclude_exact_cdr3:
        print(
            "[WARNING] --no-exclude_exact_cdr3 changes the frozen H1 protocol. "
            "Use only for an explicit ablation."
        )

    data_path = Path(args.data_path).expanduser().resolve()
    h0_root = Path(args.h0_cache).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(data_path)
    if not h0_root.exists():
        raise FileNotFoundError(h0_root)

    ds = load_from_disk(str(data_path))
    if "train" not in ds or "validation" not in ds:
        raise RuntimeError("Dataset must contain train and validation splits")
    # Deliberately never access ds['test'].

    seeds = parse_int_list(args.seeds)
    audits = []
    for seed in seeds:
        audits.append(prepare_seed_pairs(args, seed, ds, output_root))

    summary = {
        "version": "her2_h1_prepare_3seed_v1",
        "seeds": seeds,
        "data_path": str(data_path),
        "h0_cache": str(h0_root),
        "output_root": str(output_root),
        "test_read": False,
        "protocol": {
            "K": 2,
            "one_positive_one_negative": True,
            "query_label_used_for_retrieval": False,
            "exact_cdr3_excluded": bool(args.exclude_exact_cdr3),
            "retrieval_rule": (
                "within each class: min CDR-H3 Hamming -> max seed-specific "
                "Pure-SFT adapted-ESM cosine -> min TRAIN index"
            ),
            "demo_order": "stable SHA256 query-id parity",
        },
        "per_seed": audits,
    }
    dump_json(summary, output_root / "prepare_summary.json")

    print("\n" + "=" * 118)
    print("HER2 H1a — 3-SEED K=2 PAIR PREPARATION COMPLETE")
    print("=" * 118)
    for a in audits:
        s = a["seed"]
        tr = a["train"]
        va = a["validation"]
        print(
            f"seed {s:4d} | "
            f"TRAIN h+(mean)={tr['positive_hamming_mean']:.3f} "
            f"h-(mean)={tr['negative_hamming_mean']:.3f} | "
            f"VALID h+(mean)={va['positive_hamming_mean']:.3f} "
            f"h-(mean)={va['negative_hamming_mean']:.3f} | "
            f"demo1+ fraction={va['demo1_positive_fraction']:.3f}"
        )
    print("TEST: NOT READ")
    print(f"output: {output_root}")
    print("=" * 118)


# =============================================================================
# H1b Dataset
# =============================================================================

class HER2K2ICLDataset(Dataset):
    def __init__(
        self,
        query_hf,
        train_hf,
        pairs: pd.DataFrame,
        qwen_tokenizer,
        esm_tokenizer,
        neg_token_id: int,
        pos_token_id: int,
        max_seq_length: int,
    ):
        self.query_hf = query_hf
        self.train_hf = train_hf
        self.pairs = pairs.reset_index(drop=True)
        self.qt = qwen_tokenizer
        self.et = esm_tokenizer
        self.neg_id = int(neg_token_id)
        self.pos_id = int(pos_token_id)
        self.max_seq_length = int(max_seq_length)

        if len(self.pairs) != len(self.query_hf):
            raise RuntimeError("Pair table length != query split length")
        if not np.array_equal(
            self.pairs["query_index"].to_numpy(dtype=np.int64),
            np.arange(len(self.pairs), dtype=np.int64),
        ):
            raise RuntimeError("Pair table row order != query split order")

        # Keep immutable Python lists for inexpensive lookup in __getitem__.
        self.query_sequences = [str(x) for x in query_hf["sequence"]]
        self.query_labels = [int(x) for x in query_hf["label"]]
        self.query_ids = [str(x) for x in query_hf["sample_id"]]
        self.query_cdr3 = [normalize_cdr3(x) for x in query_hf["cdr_sequence"]]
        self.train_sequences = [str(x) for x in train_hf["sequence"]]
        self.train_labels = [int(x) for x in train_hf["label"]]
        self.train_ids = [str(x) for x in train_hf["sample_id"]]

        self.im_start_id = self.qt.convert_tokens_to_ids("<|im_start|>")
        self.im_end_id = self.qt.convert_tokens_to_ids("<|im_end|>")
        if self.im_start_id is None or self.im_end_id is None:
            raise RuntimeError("Qwen tokenizer is missing ChatML special tokens")

        self.user_ids = self.qt.encode("user", add_special_tokens=False)
        self.asst_ids = self.qt.encode("assistant", add_special_tokens=False)
        self.nl_ids = self.qt.encode("\n", add_special_tokens=False)

        self.t0_suffix = self.qt.encode(
            "Task: HER2 Antibody Binding Classification\n"
            "Demonstration 1\nAntibody Sequence:",
            add_special_tokens=False,
        )
        self.after_demo1_pre = self.qt.encode("\nLabel: ", add_special_tokens=False)
        self.after_demo1_post = self.qt.encode(
            "\nDemonstration 2\nAntibody Sequence:",
            add_special_tokens=False,
        )
        self.after_demo2_pre = self.qt.encode("\nLabel: ", add_special_tokens=False)
        self.after_demo2_post = self.qt.encode(
            "\nQuery\nAntibody Sequence:",
            add_special_tokens=False,
        )
        self.target_tail = self.qt.encode("\nLabel:", add_special_tokens=False)

    def __len__(self):
        return len(self.pairs)

    def label_token(self, y: int) -> int:
        if int(y) == 0:
            return self.neg_id
        if int(y) == 1:
            return self.pos_id
        raise RuntimeError(f"Invalid binary label: {y}")

    def encode_protein(self, seq: str):
        enc = self.et(
            seq,
            padding=False,
            truncation=True,
            max_length=self.max_seq_length,
            return_tensors="pt",
        )
        return enc["input_ids"][0], enc["attention_mask"][0]

    def __getitem__(self, idx):
        idx = int(idx)
        p = self.pairs.iloc[idx]
        if int(p["query_index"]) != idx:
            raise RuntimeError("Pair/query index drift")
        if str(p["query_sample_id"]) != self.query_ids[idx]:
            raise RuntimeError("Pair/query sample_id drift")
        if int(p["query_label"]) != self.query_labels[idx]:
            raise RuntimeError("Pair/query label drift")

        d1 = int(p["demo1_train_index"])
        d2 = int(p["demo2_train_index"])
        y1 = int(p["demo1_label"])
        y2 = int(p["demo2_label"])
        if self.train_labels[d1] != y1 or self.train_labels[d2] != y2:
            raise RuntimeError("Pair/demo label drift")
        if y1 + y2 != 1:
            raise RuntimeError("K=2 episode is not label-balanced")

        # T0 -> P1 -> T1 -> P2 -> T2 -> Pq -> T3
        t0 = [self.im_start_id] + self.user_ids + self.nl_ids + self.t0_suffix
        t1 = self.after_demo1_pre + [self.label_token(y1)] + self.after_demo1_post
        t2 = self.after_demo2_pre + [self.label_token(y2)] + self.after_demo2_post
        t3 = (
            self.target_tail
            + [self.im_end_id]
            + self.nl_ids
            + [self.im_start_id]
            + self.asst_ids
            + self.nl_ids
        )

        protein_sequences = [
            self.train_sequences[d1],
            self.train_sequences[d2],
            self.query_sequences[idx],
        ]
        protein_ids, protein_masks = [], []
        for seq in protein_sequences:
            ids, mask = self.encode_protein(seq)
            protein_ids.append(ids)
            protein_masks.append(mask)

        return {
            "text_segments": [torch.tensor(x, dtype=torch.long) for x in (t0, t1, t2, t3)],
            "protein_ids": protein_ids,
            "protein_masks": protein_masks,
            "labels": int(self.query_labels[idx]),
        }


class K2ICLCollator:
    def __init__(self, qwen_pad_id: int, esm_pad_id: int):
        self.qwen_pad_id = int(qwen_pad_id)
        self.esm_pad_id = int(esm_pad_id)

    def __call__(self, batch):
        B = len(batch)
        S = len(batch[0]["text_segments"])
        P = len(batch[0]["protein_ids"])
        if S != 4 or P != 3 or S != P + 1:
            raise RuntimeError(f"Expected S=4, P=3; got S={S}, P={P}")

        max_t = max(
            seg.numel() for row in batch for seg in row["text_segments"]
        )
        max_p = max(
            ids.numel() for row in batch for ids in row["protein_ids"]
        )

        text_ids = torch.full(
            (B, S, max_t), self.qwen_pad_id, dtype=torch.long
        )
        text_mask = torch.zeros((B, S, max_t), dtype=torch.long)
        protein_ids = torch.full(
            (B, P, max_p), self.esm_pad_id, dtype=torch.long
        )
        protein_mask = torch.zeros((B, P, max_p), dtype=torch.long)

        for b, row in enumerate(batch):
            if len(row["text_segments"]) != S or len(row["protein_ids"]) != P:
                raise RuntimeError("Variable K within one batch is unsupported")
            for s, seg in enumerate(row["text_segments"]):
                L = seg.numel()
                text_ids[b, s, :L] = seg
                text_mask[b, s, :L] = 1
            for p, ids in enumerate(row["protein_ids"]):
                L = ids.numel()
                protein_ids[b, p, :L] = ids
                protein_mask[b, p, :L] = row["protein_masks"][p]

        labels = torch.tensor([row["labels"] for row in batch], dtype=torch.long)
        return {
            "text_ids": text_ids,
            "text_mask": text_mask,
            "protein_ids": protein_ids,
            "protein_mask": protein_mask,
            "labels": labels,
        }


# =============================================================================
# H1b model
# =============================================================================

class SwiGLUProjector(nn.Module):
    def __init__(self, esm_dim: int, llm_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(esm_dim, llm_dim, bias=False)
        self.up_proj = nn.Linear(esm_dim, llm_dim, bias=False)
        self.down_proj = nn.Linear(llm_dim, llm_dim, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def load_stage1_projector_state(path_str: str):
    p = Path(path_str).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(p)
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(str(p), device="cpu")
    else:
        state = torch.load(str(p), map_location="cpu", weights_only=False)
    if isinstance(state, dict):
        for wrapper in ("state_dict", "model"):
            if wrapper in state and isinstance(state[wrapper], dict):
                state = state[wrapper]
                break
    cleaned = {}
    for k, v in state.items():
        while k.startswith("module."):
            k = k[len("module."):]
        if k.startswith("projector."):
            k = k[len("projector."):]
        cleaned[k] = v
    expected = {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}
    matched = {k: v for k, v in cleaned.items() if k in expected}
    if set(matched) != expected:
        raise RuntimeError(
            f"Stage-1 projector mismatch; expected {sorted(expected)}, "
            f"found {sorted(matched)}"
        )
    return matched


class HER2IndependentK2ICLModel(nn.Module):
    def __init__(self, args, neg_token_id: int, pos_token_id: int):
        super().__init__()
        self.args = args
        self.neg_token_id = int(neg_token_id)
        self.pos_token_id = int(pos_token_id)
        self._keys_to_ignore_on_save = None

        # Fresh Stage-II BASE models. No Pure-SFT checkpoint is loaded here.
        self.esm = AutoModel.from_pretrained(
            args.esm_path,
            torch_dtype=torch.bfloat16,
        )
        self.esm.config.use_cache = False
        self.qwen = AutoModelForCausalLM.from_pretrained(
            args.qwen_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        self.qwen.config.use_cache = False

        self.projector = SwiGLUProjector(
            self.esm.config.hidden_size,
            self.qwen.config.hidden_size,
        ).to(dtype=torch.bfloat16)
        self.projector.load_state_dict(
            load_stage1_projector_state(args.mlp_ckpt),
            strict=True,
        )

        # Exclude ESM pooler: Stage-II loss uses last_hidden_state only.
        esm_cfg = LoraConfig(
            r=args.esm_lora_r,
            lora_alpha=args.esm_lora_alpha,
            lora_dropout=args.esm_lora_dropout,
            bias="none",
            target_modules=r"(?!.*pooler).*\.(query|key|value|dense)",
            use_dora=args.use_dora,
        )
        self.esm = get_peft_model(self.esm, esm_cfg)
        bad_pooler = [
            n for n, p in self.esm.named_parameters()
            if p.requires_grad and "pooler" in n.lower()
        ]
        if bad_pooler:
            raise RuntimeError(
                "Unused ESM pooler became trainable:\n" + "\n".join(bad_pooler)
            )

        modules_to_save = None if args.freeze_embed_lm_head else ["embed_tokens", "lm_head"]
        qwen_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=args.qwen_lora_r,
            lora_alpha=args.qwen_lora_alpha,
            lora_dropout=args.qwen_lora_dropout,
            bias="none",
            use_dora=args.use_dora,
            target_modules=(
                r".*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
            ),
            modules_to_save=modules_to_save,
        )
        self.qwen = get_peft_model(self.qwen, qwen_cfg)

        for p in self.projector.parameters():
            p.requires_grad = True

        if not args.freeze_norms:
            for name, p in self.named_parameters():
                ln = name.lower()
                if "norm" in ln or "ln" in ln:
                    p.requires_grad = True

    def load_state_dict(self, state_dict, strict=True):
        incompatible = super().load_state_dict(state_dict, strict=False)
        incompatible.missing_keys.clear()
        return incompatible

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        kwargs = dict(gradient_checkpointing_kwargs or {})
        kwargs["use_reentrant"] = False
        self.qwen.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=kwargs
        )
        if hasattr(self.qwen, "enable_input_require_grads"):
            self.qwen.enable_input_require_grads()
        self.esm.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=kwargs
        )

    def _assemble(self, text_ids, text_mask, protein_embeds, protein_mask):
        B, S, _ = text_ids.shape
        B2, P, _, _ = protein_embeds.shape
        if B != B2 or P != 3 or S != 4 or S != P + 1:
            raise RuntimeError("Invalid K=2 multimodal interleave dimensions")

        token_embed = self.qwen.get_input_embeddings()
        qwen_dtype = token_embed.weight.dtype
        protein_embeds = protein_embeds.to(qwen_dtype)

        seqs = []
        for b in range(B):
            pieces = []
            for p in range(P):
                tm = text_mask[b, p].bool()
                pieces.append(token_embed(text_ids[b, p][tm]))
                pm = protein_mask[b, p].bool()
                pieces.append(protein_embeds[b, p][pm])
            tm = text_mask[b, P].bool()
            pieces.append(token_embed(text_ids[b, P][tm]))
            seqs.append(torch.cat(pieces, dim=0))

        max_len = max(x.shape[0] for x in seqs)
        hidden = seqs[0].shape[-1]
        batch_emb = torch.zeros(
            (B, max_len, hidden),
            dtype=seqs[0].dtype,
            device=seqs[0].device,
        )
        batch_mask = torch.zeros(
            (B, max_len), dtype=torch.long, device=seqs[0].device
        )
        for b, emb in enumerate(seqs):
            L = emb.shape[0]
            batch_emb[b, :L] = emb
            batch_mask[b, :L] = 1
        return batch_emb, batch_mask

    def forward(
        self,
        text_ids,
        text_mask,
        protein_ids,
        protein_mask,
        labels=None,
    ):
        B, P, L = protein_ids.shape
        if P != 3:
            raise RuntimeError(f"Expected 3 protein blocks (2 demos + query), got {P}")

        flat_ids = protein_ids.reshape(B * P, L)
        flat_mask = protein_mask.reshape(B * P, L)
        seq_feats = self.esm(
            input_ids=flat_ids,
            attention_mask=flat_mask,
        ).last_hidden_state
        seq_embeds = self.projector(seq_feats).reshape(B, P, L, -1)

        inputs_embeds, final_mask = self._assemble(
            text_ids, text_mask, seq_embeds, protein_mask
        )
        position_ids = final_mask.cumsum(dim=-1) - 1
        position_ids.masked_fill_(final_mask == 0, 0)

        outputs = self.qwen(
            inputs_embeds=inputs_embeds,
            attention_mask=final_mask,
            position_ids=position_ids,
            use_cache=False,
            return_dict=True,
        )
        last_pos = final_mask.sum(dim=1).long() - 1
        bidx = torch.arange(B, device=outputs.logits.device)
        next_logits = outputs.logits[bidx, last_pos, :]
        neg_logits = next_logits[:, self.neg_token_id]
        pos_logits = next_logits[:, self.pos_token_id]
        diff = (pos_logits - neg_logits).float()

        loss = None
        if labels is not None:
            binary_logits = torch.stack([neg_logits, pos_logits], dim=-1)
            loss = F.cross_entropy(binary_logits.float(), labels.long())

        return {"loss": loss, "logits": diff}


# =============================================================================
# Trainer
# =============================================================================

def compute_metrics(eval_pred):
    pred = eval_pred.predictions
    if isinstance(pred, (tuple, list)):
        pred = pred[0]
    z = np.asarray(pred).reshape(-1)
    y = np.asarray(eval_pred.label_ids).reshape(-1).astype(np.int64)
    p = sigmoid_np(z)
    m = binary_metrics(y, p)
    return {
        "auc": m["roc_auc"],
        "pr_auc": m["pr_auc"],
        "mcc_05": m["mcc_05"],
        "f1_05": m["f1_05"],
        "accuracy_05": m["accuracy_05"],
        "precision_05": m["precision_05"],
        "recall_05": m["recall_05"],
    }


class HER2K2ICLTrainer(Trainer):
    def _save(self, output_dir=None, state_dict=None):
        output_dir = output_dir or self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        model = self.model.module if hasattr(self.model, "module") else self.model
        if state_dict is None:
            trainable_names = {
                n for n, p in model.named_parameters() if p.requires_grad
            }
            full_state = model.state_dict()
            state_dict = {
                k: v for k, v in full_state.items() if k in trainable_names
            }
        super()._save(output_dir, state_dict)

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer
        args = self.model.args
        groups_by_name = {"projector": [], "esm": [], "qwen": []}
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("projector."):
                groups_by_name["projector"].append(p)
            elif name.startswith("esm."):
                groups_by_name["esm"].append(p)
            elif name.startswith("qwen."):
                groups_by_name["qwen"].append(p)
            else:
                raise RuntimeError(f"Unexpected trainable parameter: {name}")

        groups = []
        if groups_by_name["projector"]:
            groups.append({
                "params": groups_by_name["projector"],
                "lr": args.projector_lr,
                "weight_decay": args.weight_decay,
            })
        if groups_by_name["esm"]:
            groups.append({
                "params": groups_by_name["esm"],
                "lr": args.esm_lr,
                "weight_decay": args.weight_decay,
            })
        if groups_by_name["qwen"]:
            groups.append({
                "params": groups_by_name["qwen"],
                "lr": args.qwen_lr,
                "weight_decay": args.weight_decay,
            })

        self.optimizer = torch.optim.AdamW(
            groups, betas=(0.9, 0.999), eps=1e-8
        )
        return self.optimizer


def count_trainable(model):
    out = {"esm": 0, "projector": 0, "qwen": 0, "other": 0}
    total = 0
    trainable = 0
    for n, p in model.named_parameters():
        total += p.numel()
        if not p.requires_grad:
            continue
        trainable += p.numel()
        if n.startswith("esm."):
            out["esm"] += p.numel()
        elif n.startswith("projector."):
            out["projector"] += p.numel()
        elif n.startswith("qwen."):
            out["qwen"] += p.numel()
        else:
            out["other"] += p.numel()
    out["total"] = int(total)
    out["trainable"] = int(trainable)
    return out


def run_train_worker(args):
    seed = int(args.worker_seed)
    output_root = Path(args.output_root).expanduser().resolve()
    seed_dir = output_root / f"seed_{seed}"
    train_pairs_path = seed_dir / "train_pairs.csv"
    val_pairs_path = seed_dir / "validation_pairs.csv"
    audit_path = seed_dir / "pair_audit.json"
    for p in (train_pairs_path, val_pairs_path, audit_path):
        if not p.exists():
            raise FileNotFoundError(
                f"H1 pair artifact missing: {p}. Run --stage prepare first."
            )

    # Reproducibility for Stage-II training.
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_seed(seed)

    data_path = Path(args.data_path).expanduser().resolve()
    ds = load_from_disk(str(data_path))
    if "train" not in ds or "validation" not in ds:
        raise RuntimeError("Dataset missing train/validation")
    # Deliberately never access ds['test'].

    train_pairs = pd.read_csv(train_pairs_path)
    val_pairs = pd.read_csv(val_pairs_path)

    qtok = AutoTokenizer.from_pretrained(
        args.qwen_path, trust_remote_code=True
    )
    etok = AutoTokenizer.from_pretrained(args.esm_path)
    if qtok.pad_token_id is None:
        if qtok.eos_token_id is None:
            raise RuntimeError("Qwen tokenizer has neither PAD nor EOS")
        qtok.pad_token = qtok.eos_token
    if etok.pad_token_id is None:
        raise RuntimeError("ESM tokenizer has no pad token")

    neg_ids = qtok.encode("0", add_special_tokens=False)
    pos_ids = qtok.encode("1", add_special_tokens=False)
    if len(neg_ids) != 1 or len(pos_ids) != 1:
        raise RuntimeError(f"Native labels are not one token: 0->{neg_ids}, 1->{pos_ids}")
    neg_id, pos_id = int(neg_ids[0]), int(pos_ids[0])

    train_set = HER2K2ICLDataset(
        query_hf=ds["train"],
        train_hf=ds["train"],
        pairs=train_pairs,
        qwen_tokenizer=qtok,
        esm_tokenizer=etok,
        neg_token_id=neg_id,
        pos_token_id=pos_id,
        max_seq_length=args.max_seq_length,
    )
    val_set = HER2K2ICLDataset(
        query_hf=ds["validation"],
        train_hf=ds["train"],
        pairs=val_pairs,
        qwen_tokenizer=qtok,
        esm_tokenizer=etok,
        neg_token_id=neg_id,
        pos_token_id=pos_id,
        max_seq_length=args.max_seq_length,
    )

    # Structural sanity checks before allocating the large trainable model.
    for name, dataset in (("train", train_set), ("validation", val_set)):
        for i in range(min(3, len(dataset))):
            row = dataset[i]
            if len(row["text_segments"]) != 4 or len(row["protein_ids"]) != 3:
                raise RuntimeError(f"{name}[{i}] malformed")

    collator = K2ICLCollator(
        qwen_pad_id=qtok.pad_token_id,
        esm_pad_id=etok.pad_token_id,
    )

    model = HER2IndependentK2ICLModel(
        args=args,
        neg_token_id=neg_id,
        pos_token_id=pos_id,
    )
    trainable = count_trainable(model)

    print("=" * 118)
    print("HER2 H1b — INDEPENDENT K=2 RETRIEVED MULTIMODAL ICL")
    print("=" * 118)
    print(f"seed                : {seed}")
    print(f"train N             : {len(train_set):,}")
    print(f"validation N        : {len(val_set):,}")
    print("TEST                : NOT READ")
    print("Stage-II init       : Base ESM + Stage-1 projector + Base Qwen")
    print("Pure-SFT weights    : NOT LOADED into Stage-II")
    print("K                   : 2 (one positive + one negative)")
    print("query label retrieval: NEVER")
    print(f"trainable params    : {trainable['trainable']:,}/{trainable['total']:,}")
    print(f"trainable groups    : ESM={trainable['esm']:,}, projector={trainable['projector']:,}, Qwen={trainable['qwen']:,}")
    print("=" * 118)

    train_out = seed_dir / "training"
    if args.overwrite and not args.resume:
        for p in (
            train_out,
            seed_dir / "best_model",
        ):
            if p.exists():
                shutil.rmtree(p)
        for p in (
            seed_dir / "validation_predictions.csv",
            seed_dir / "training_history.csv",
            seed_dir / "experiment_summary.json",
        ):
            if p.exists():
                p.unlink()
    elif (seed_dir / "experiment_summary.json").exists() and not args.resume:
        raise RuntimeError(
            f"Completed H1 output already exists for seed {seed}: "
            f"{seed_dir / 'experiment_summary.json'}. "
            "Use --overwrite to restart or --resume to continue."
        )
    train_out.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(train_out),
        seed=seed,
        data_seed=seed,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.qwen_lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="auc",
        greater_is_better=True,
        save_total_limit=args.save_total_limit,
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=args.logging_steps,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=True,
        save_only_model=False,
        save_safetensors=False,
        label_names=["labels"],
    )

    trainer = HER2K2ICLTrainer(
        model=model,
        args=training_args,
        train_dataset=train_set,
        eval_dataset=val_set,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    resume_ckpt = None
    if args.resume:
        candidates = sorted(
            train_out.glob("checkpoint-*"),
            key=lambda p: int(p.name.split("-")[-1]),
        )
        if candidates:
            resume_ckpt = str(candidates[-1])
            print(f"[resume] {resume_ckpt}")

    trainer.train(resume_from_checkpoint=resume_ckpt)

    best_dir = seed_dir / "best_model"
    trainer.save_model(str(best_dir))

    pred = trainer.predict(val_set, metric_key_prefix="validation")
    z = pred.predictions[0] if isinstance(pred.predictions, (tuple, list)) else pred.predictions
    z = np.asarray(z).reshape(-1)
    y = np.asarray(pred.label_ids).reshape(-1).astype(np.int64)
    prob = sigmoid_np(z)
    metrics = binary_metrics(y, prob)

    h0_val_path = Path(args.h0_cache) / f"seed_{seed}" / "validation_predictions.csv"
    h0_val = pd.read_csv(h0_val_path)
    if len(h0_val) != len(val_pairs):
        raise RuntimeError("H0 validation prediction length mismatch")
    if h0_val["sample_id"].astype(str).tolist() != val_pairs["query_sample_id"].astype(str).tolist():
        raise RuntimeError("H0/H1 validation sample order mismatch")
    pure_metrics = binary_metrics(
        h0_val["label"].to_numpy(dtype=np.int64),
        h0_val["pred_prob"].to_numpy(dtype=np.float64),
    )

    val_pred_df = pd.DataFrame({
        "row_index": np.arange(len(val_pairs), dtype=np.int64),
        "sample_id": val_pairs["query_sample_id"].astype(str),
        "cdr3": val_pairs["query_cdr3"].astype(str),
        "label": y,
        "icl_logit_diff": z,
        "icl_prob": prob,
        "pure_sft_prob": h0_val["pred_prob"].to_numpy(dtype=np.float64),
        "demo1_sample_id": val_pairs["demo1_sample_id"].astype(str),
        "demo1_label": val_pairs["demo1_label"].to_numpy(dtype=np.int64),
        "demo1_hamming": val_pairs["demo1_hamming"].to_numpy(dtype=np.int64),
        "demo1_cosine": val_pairs["demo1_cosine"].to_numpy(dtype=np.float64),
        "demo2_sample_id": val_pairs["demo2_sample_id"].astype(str),
        "demo2_label": val_pairs["demo2_label"].to_numpy(dtype=np.int64),
        "demo2_hamming": val_pairs["demo2_hamming"].to_numpy(dtype=np.int64),
        "demo2_cosine": val_pairs["demo2_cosine"].to_numpy(dtype=np.float64),
    })
    val_pred_df.to_csv(seed_dir / "validation_predictions.csv", index=False)

    pd.DataFrame(trainer.state.log_history).to_csv(
        seed_dir / "training_history.csv", index=False
    )

    summary = {
        "version": "her2_h1_independent_k2_icl_v1",
        "seed": seed,
        "test_read": False,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_validation_auc_reported_by_trainer": (
            None if trainer.state.best_metric is None else float(trainer.state.best_metric)
        ),
        "validation_metrics": metrics,
        "pure_sft_validation_metrics": pure_metrics,
        "delta_vs_pure_sft": {
            "roc_auc": float(metrics["roc_auc"] - pure_metrics["roc_auc"]),
            "pr_auc": float(metrics["pr_auc"] - pure_metrics["pr_auc"]),
            "mcc_05": float(metrics["mcc_05"] - pure_metrics["mcc_05"]),
            "f1_05": float(metrics["f1_05"] - pure_metrics["f1_05"]),
        },
        "pair_audit": load_json(audit_path),
        "architecture": {
            "K": 2,
            "one_positive_one_negative": True,
            "query_label_used_for_retrieval": False,
            "raw_amino_acid_tokenized_by_qwen": False,
            "stage2_initialization": "Base ESM + Stage-1 projector + Base Qwen",
            "pure_sft_loaded_into_stage2": False,
            "esm_lora_r": args.esm_lora_r,
            "esm_lora_alpha": args.esm_lora_alpha,
            "esm_lora_dropout": args.esm_lora_dropout,
            "qwen_lora_r": args.qwen_lora_r,
            "qwen_lora_alpha": args.qwen_lora_alpha,
            "qwen_lora_dropout": args.qwen_lora_dropout,
            "use_dora": bool(args.use_dora),
            "freeze_norms": bool(args.freeze_norms),
            "freeze_embed_lm_head": bool(args.freeze_embed_lm_head),
            "trainable_params": trainable,
        },
        "optimization": {
            "projector_lr": args.projector_lr,
            "esm_lr": args.esm_lr,
            "qwen_lr": args.qwen_lr,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "grad_accum": args.grad_accum,
            "epochs": args.epochs,
        },
    }
    dump_json(summary, seed_dir / "experiment_summary.json")

    print("\n" + "=" * 118)
    print("HER2 H1b — SEED COMPLETE")
    print("=" * 118)
    print(f"seed       : {seed}")
    print(f"Pure-SFT   : AUC={pure_metrics['roc_auc']:.6f} PR={pure_metrics['pr_auc']:.6f}")
    print(f"H1 ICL     : AUC={metrics['roc_auc']:.6f} PR={metrics['pr_auc']:.6f}")
    print(f"delta AUC  : {metrics['roc_auc'] - pure_metrics['roc_auc']:+.6f}")
    print(f"best model : {best_dir}")
    print("TEST       : NOT READ")
    print("=" * 118)


def aggregate_training(args):
    seeds = parse_int_list(args.seeds)
    root = Path(args.output_root).expanduser().resolve()
    rows = []
    for seed in seeds:
        p = root / f"seed_{seed}" / "experiment_summary.json"
        if not p.exists():
            raise FileNotFoundError(p)
        s = load_json(p)
        m = s["validation_metrics"]
        b = s["pure_sft_validation_metrics"]
        rows.append({
            "seed": seed,
            "pure_sft_roc_auc": b["roc_auc"],
            "pure_sft_pr_auc": b["pr_auc"],
            "pure_sft_mcc_05": b["mcc_05"],
            "pure_sft_f1_05": b["f1_05"],
            "icl_roc_auc": m["roc_auc"],
            "icl_pr_auc": m["pr_auc"],
            "icl_mcc_05": m["mcc_05"],
            "icl_f1_05": m["f1_05"],
            "delta_roc_auc": m["roc_auc"] - b["roc_auc"],
            "delta_pr_auc": m["pr_auc"] - b["pr_auc"],
            "delta_mcc_05": m["mcc_05"] - b["mcc_05"],
            "delta_f1_05": m["f1_05"] - b["f1_05"],
        })

    df = pd.DataFrame(rows)
    df.to_csv(root / "aggregate_validation_metrics.csv", index=False)

    metric_cols = [c for c in df.columns if c != "seed"]
    agg = {}
    for c in metric_cols:
        x = df[c].to_numpy(dtype=np.float64)
        agg[c] = {
            "mean": float(np.mean(x)),
            "sample_sd": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
        }
    summary = {
        "version": "her2_h1_aggregate_v1",
        "seeds": seeds,
        "n_seeds": len(seeds),
        "test_read": False,
        "per_seed": rows,
        "aggregate_mean_sample_sd": agg,
    }
    dump_json(summary, root / "aggregate_summary.json")

    print("\n" + "=" * 118)
    print("HER2 H1 — 3-SEED VALIDATION AGGREGATE")
    print("=" * 118)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("-" * 118)
    for c in ("pure_sft_roc_auc", "icl_roc_auc", "delta_roc_auc", "icl_pr_auc", "delta_pr_auc", "icl_mcc_05", "icl_f1_05"):
        a = agg[c]
        print(f"{c:20s}: {a['mean']:.6f} ± {a['sample_sd']:.6f}")
    print("TEST: NOT READ")
    print(f"output: {root}")
    print("=" * 118)


def launch_training(args):
    seeds = parse_int_list(args.seeds)
    devices = parse_str_list(args.devices)
    root = Path(args.output_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        for name in ("train_pairs.csv", "validation_pairs.csv", "pair_audit.json"):
            p = root / f"seed_{seed}" / name
            if not p.exists():
                raise FileNotFoundError(
                    f"Missing prepared H1 artifact: {p}. Run --stage prepare first."
                )

    if args.sequential:
        if not devices:
            raise ValueError("No device supplied")
        mapping = [(seed, devices[0]) for seed in seeds]
    else:
        if len(devices) < len(seeds):
            raise ValueError(
                f"Need >= {len(seeds)} devices for parallel run; got {devices}"
            )
        mapping = list(zip(seeds, devices[:len(seeds)]))

    script = Path(__file__).resolve()

    def worker_cmd(seed: int):
        cmd = [
            sys.executable, str(script),
            "--stage", "train",
            "--worker_seed", str(seed),
            "--seeds", args.seeds,
            "--devices", args.devices,
            "--data_path", args.data_path,
            "--h0_cache", args.h0_cache,
            "--output_root", args.output_root,
            "--qwen_path", args.qwen_path,
            "--esm_path", args.esm_path,
            "--mlp_ckpt", args.mlp_ckpt,
            "--max_seq_length", str(args.max_seq_length),
            "--esm_lora_r", str(args.esm_lora_r),
            "--esm_lora_alpha", str(args.esm_lora_alpha),
            "--esm_lora_dropout", str(args.esm_lora_dropout),
            "--qwen_lora_r", str(args.qwen_lora_r),
            "--qwen_lora_alpha", str(args.qwen_lora_alpha),
            "--qwen_lora_dropout", str(args.qwen_lora_dropout),
            "--projector_lr", str(args.projector_lr),
            "--esm_lr", str(args.esm_lr),
            "--qwen_lr", str(args.qwen_lr),
            "--weight_decay", str(args.weight_decay),
            "--warmup_ratio", str(args.warmup_ratio),
            "--batch_size", str(args.batch_size),
            "--eval_batch_size", str(args.eval_batch_size),
            "--grad_accum", str(args.grad_accum),
            "--epochs", str(args.epochs),
            "--num_workers", str(args.num_workers),
            "--logging_steps", str(args.logging_steps),
            "--save_total_limit", str(args.save_total_limit),
        ]
        if args.use_dora:
            cmd.append("--use_dora")
        cmd.append("--freeze_norms" if args.freeze_norms else "--no-freeze_norms")
        if args.freeze_embed_lm_head:
            cmd.append("--freeze_embed_lm_head")
        if args.resume:
            cmd.append("--resume")
        if args.overwrite:
            cmd.append("--overwrite")
        return cmd

    print("=" * 118)
    print("HER2 H1b — MASTER LAUNCHER")
    print("=" * 118)
    print(f"seeds   : {seeds}")
    print(f"devices : {devices}")
    print(f"parallel: {not args.sequential}")
    print(f"output  : {root}")
    print("TEST    : NEVER READ")
    print("=" * 118)

    if args.sequential:
        for seed, dev in mapping:
            log = root / f"seed_{seed}" / "worker.log"
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(dev)
            env["PYTHONHASHSEED"] = str(seed)
            with open(log, "w", encoding="utf-8") as f:
                proc = subprocess.run(
                    worker_cmd(seed), env=env, stdout=f, stderr=subprocess.STDOUT
                )
            if proc.returncode != 0:
                tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-80:]
                raise RuntimeError(
                    f"seed={seed} failed with exit={proc.returncode}\n" + "\n".join(tail)
                )
            print(f"[done] seed={seed} on GPU {dev}")
    else:
        jobs = []
        for seed, dev in mapping:
            log = root / f"seed_{seed}" / "worker.log"
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(dev)
            env["PYTHONHASHSEED"] = str(seed)
            fh = open(log, "w", encoding="utf-8")
            proc = subprocess.Popen(
                worker_cmd(seed), env=env, stdout=fh, stderr=subprocess.STDOUT
            )
            jobs.append((seed, dev, proc, fh, log))
            print(f"[launch] seed={seed} -> physical GPU {dev} | pid={proc.pid} | log={log}")

        failures = []
        for seed, dev, proc, fh, log in jobs:
            rc = proc.wait()
            fh.close()
            if rc == 0:
                print(f"[done] seed={seed} on GPU {dev}")
            else:
                tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-80:]
                failures.append((seed, rc, log, tail))
        if failures:
            msg = []
            for seed, rc, log, tail in failures:
                msg.append(
                    f"\n[FAILED] seed={seed} exit={rc}; tail of {log}:\n" + "\n".join(tail)
                )
            raise RuntimeError("\n".join(msg))

    aggregate_training(args)


# =============================================================================
# Entry point
# =============================================================================

def main():
    args = parse_args()

    # Worker subprocess: train exactly one seed; never recurse into launcher.
    if args.worker_seed is not None:
        if args.stage != "train":
            raise ValueError("Internal worker mode requires --stage train")
        run_train_worker(args)
        return

    if args.stage in ("prepare", "all"):
        run_prepare(args)

    if args.stage in ("train", "all"):
        launch_training(args)


if __name__ == "__main__":
    main()
