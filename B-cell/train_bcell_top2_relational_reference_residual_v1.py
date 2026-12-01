#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P4-0 — Top-2 Boundary-Conditioned Relational Reference Residual
================================================================

Purpose
-------
After P3C showed reproducible but weak single-sequence CDR3 correction,
this experiment tests the next predeclared hypothesis:

    remaining useful information is RELATIONAL rather than another local
    single-sequence feature.

For each query, frozen Pure-SFT defines c1/c2.  Frozen CDR3_ESM retrieval
provides K class-conditional references for c1 and K for c2.  The model sees
ONLY the relation structure of those references (similarity profiles), the
frozen c1/c2 identity, and the frozen Pure-SFT top1-top2 margin.  It predicts a
scalar residual on the SAME c1/c2 boundary; rank-3+ classes can never be
promoted.

No backbone training. No ESM/Qwen forward pass. No Fold0 TEST tuning.

TRAIN
-----
- honest OOF Pure-SFT candidates on Fold0 TRAIN
- exact P3B-0 discovery/validation split is reused
- frozen TRAIN CDR3_ESM retrieval cache is reused
- target: truth == c1 vs truth == c2
- loss: BCEWithLogits(base_margin + residual, target)
- final residual layer is zero initialized

TEST
----
- frozen retained Pure-SFT Fold0 TEST logits
- frozen held-out CDR3_ESM retrieval cache
- rows without valid frozen retrieval remain exactly Pure-SFT
- no threshold/beta/K/architecture search

Primary Strong-GO (predeclared here)
------------------------------------
ALL:
    mean seed ACC gain vs Pure-SFT >= +0.0050
    3/3 seeds positive vs Pure-SFT
    mean seed ACC - frozen CDR3-PCLF ACC >= +0.0020

Weak-GO:
    mean gain vs Pure-SFT >= +0.0025 and >=2/3 seeds positive

Otherwise:
    freeze this relational-similarity route; do not tune Fold0.

Default artifacts are the already-frozen B-cell pipeline artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# =============================================================================
# Frozen protocol constants
# =============================================================================

NUM_CLASSES = 6
FROZEN_K = 8
FROZEN_PCLF_ALPHA = 3.0
SEEDS_DEFAULT = "42,888,2026"

STRONG_GAIN_VS_PURE = 0.0050
STRONG_GAIN_VS_PCLF = 0.0020
WEAK_GAIN_VS_PURE = 0.0025

ROOT = "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM"

DEFAULT_OOF = (
    f"{ROOT}/analysis/bcell_crossfitted_episodic_icl_v1/"
    "fold_0/episodic_context_v1.npz"
)
DEFAULT_P3B0 = (
    f"{ROOT}/analysis/bcell_oof_boundary_conditioned_cdr3_learnability_v1"
)
DEFAULT_TRAIN_RETRIEVAL = (
    f"{ROOT}/analysis/bcell_cdr3_aware_retrieval_feasibility_v1/fold_0/"
    "retrieval_v2_cdr3valid_CDR3_ESM.npz"
)
DEFAULT_TEST_RETRIEVAL = (
    f"{ROOT}/analysis/bcell_cdr3_aware_retrieval_crossfold_confirmation_v1/"
    "fold_0/retrieval_CDR3_ESM.npz"
)
DEFAULT_TEST_FIELD = (
    f"{ROOT}/analysis/bcell_cdr3_aware_retrieval_crossfold_confirmation_v1/"
    "fold_0/field_CDR3_ESM.npz"
)
DEFAULT_TRAIN_CACHE = (
    f"{ROOT}/analysis/bcell_highcap_retained_cache_v1/fold_0/cache/"
    "train.merged.npz"
)
DEFAULT_TEST_CACHE = (
    f"{ROOT}/analysis/bcell_highcap_retained_cache_v1/fold_0/cache/"
    "test.merged.npz"
)
DEFAULT_P3C_SUMMARY = (
    f"{ROOT}/analysis/bcell_sameencoder_contextual_cdr3_residual_v1/fold_0/"
    "final_summary.json"
)
DEFAULT_OUTPUT = (
    f"{ROOT}/analysis/bcell_top2_relational_reference_residual_v1/fold_0"
)


# =============================================================================
# IO / utility
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="P4-0 top2 boundary-conditioned relational reference residual"
    )
    p.add_argument("--oof_artifact", default=DEFAULT_OOF)
    p.add_argument("--p3b0_dir", default=DEFAULT_P3B0)
    p.add_argument("--train_retrieval", default=DEFAULT_TRAIN_RETRIEVAL)
    p.add_argument("--test_retrieval", default=DEFAULT_TEST_RETRIEVAL)
    p.add_argument("--test_field", default=DEFAULT_TEST_FIELD)
    p.add_argument("--train_cache", default=DEFAULT_TRAIN_CACHE)
    p.add_argument("--test_cache", default=DEFAULT_TEST_CACHE)
    p.add_argument("--p3c_summary", default=DEFAULT_P3C_SUMMARY)
    p.add_argument("--output_dir", default=DEFAULT_OUTPUT)

    p.add_argument("--seeds", default=SEEDS_DEFAULT)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--eval_batch_size", type=int, default=4096)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--max_epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--hidden_dim", type=int, default=64)
    p.add_argument("--target_acc", type=float, default=0.581)
    return p.parse_args()


def parse_seeds(s):
    return [int(x) for x in str(s).split(",") if x.strip()]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def dump_json(obj, path):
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
            return None if not np.isfinite(x) else float(x)
        if isinstance(x, Path):
            return str(x)
        return x

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(conv(obj), f, indent=2, ensure_ascii=False)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_csv(rows, path):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys, seen = [], set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# =============================================================================
# Metrics / frozen candidate pair
# =============================================================================

def stable_top2(scores):
    z = np.asarray(scores, dtype=np.float64)
    safe = np.where(np.isfinite(z), z, -np.inf)
    order = np.argsort(-safe, axis=1, kind="mergesort")
    return order[:, 0].astype(np.int64), order[:, 1].astype(np.int64)


def normalize_probs(p):
    p = np.asarray(p, dtype=np.float64)
    if np.any(~np.isfinite(p)):
        raise RuntimeError("Probability array contains non-finite values")
    p = np.clip(p, 1e-12, None)
    return p / p.sum(axis=1, keepdims=True)


def pair_margin_from_probs(p, c1, c2):
    p = normalize_probs(p)
    ii = np.arange(len(p))
    return (
        np.log(p[ii, c1]) - np.log(p[ii, c2])
    ).astype(np.float64)


def pair_margin_from_logits(z, c1, c2):
    z = np.asarray(z, dtype=np.float64)
    ii = np.arange(len(z))
    return (z[ii, c1] - z[ii, c2]).astype(np.float64)


def confusion_np(y, pred):
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    np.add.at(cm, (np.asarray(y, dtype=np.int64), np.asarray(pred, dtype=np.int64)), 1)
    return cm


def balanced_accuracy(cm):
    cm = np.asarray(cm, dtype=np.float64)
    den = cm.sum(axis=1)
    keep = den > 0
    return float(np.mean(np.diag(cm)[keep] / den[keep])) if np.any(keep) else float("nan")


def macro_f1(cm):
    cm = np.asarray(cm, dtype=np.float64)
    vals = []
    for c in range(NUM_CLASSES):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        den = 2 * tp + fp + fn
        vals.append(0.0 if den <= 0 else float(2 * tp / den))
    return float(np.mean(vals))


def mcc_from_cm(cm):
    cm = np.asarray(cm, dtype=np.float64)
    t = cm.sum(axis=1)
    p = cm.sum(axis=0)
    n = cm.sum()
    c = np.trace(cm)
    num = c * n - np.dot(t, p)
    den2 = (n * n - np.dot(t, t)) * (n * n - np.dot(p, p))
    return 0.0 if den2 <= 0 else float(num / math.sqrt(den2))


def classification_metrics(y, pred):
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    cm = confusion_np(y, pred)
    return {
        "accuracy": float(np.mean(y == pred)),
        "balanced_accuracy": balanced_accuracy(cm),
        "macro_f1": macro_f1(cm),
        "mcc": mcc_from_cm(cm),
        "confusion_matrix": cm,
    }


def rescue_harm(y, base_pred, new_pred):
    y = np.asarray(y)
    b = np.asarray(base_pred)
    n = np.asarray(new_pred)
    bc = b == y
    nc = n == y
    rescue = (~bc) & nc
    harm = bc & (~nc)
    return {
        "rescued_n": int(rescue.sum()),
        "harmed_n": int(harm.sum()),
        "net_correct_n": int(rescue.sum() - harm.sum()),
        "changed_n": int(np.sum(b != n)),
        "rescue_mask": rescue,
        "harm_mask": harm,
    }


# =============================================================================
# Frozen retrieval loading / alignment
# =============================================================================

def load_retrieval(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path) as z:
        need = {"query_rows", "c1", "c2", "neighbor_idx", "neighbor_sim"}
        miss = need - set(z.files)
        if miss:
            raise RuntimeError(f"{path} missing {sorted(miss)}; available={z.files}")
        out = {
            "query_rows": np.asarray(z["query_rows"], dtype=np.int64),
            "c1": np.asarray(z["c1"], dtype=np.int64),
            "c2": np.asarray(z["c2"], dtype=np.int64),
            "neighbor_idx": np.asarray(z["neighbor_idx"], dtype=np.int64),
            "neighbor_sim": np.asarray(z["neighbor_sim"], dtype=np.float64),
        }
    q = out["query_rows"]
    ni = out["neighbor_idx"]
    ns = out["neighbor_sim"]
    if len(np.unique(q)) != len(q):
        raise RuntimeError(f"{path}: duplicate query_rows")
    if ni.ndim != 3 or ni.shape[:2] != (len(q), 2):
        raise RuntimeError(f"{path}: expected neighbor_idx [Q,2,K], got {ni.shape}")
    if ns.shape != ni.shape:
        raise RuntimeError(f"{path}: neighbor_sim shape mismatch")
    if ni.shape[2] < FROZEN_K:
        raise RuntimeError(
            f"{path}: retrieval K={ni.shape[2]} < frozen K={FROZEN_K}; do not change K"
        )
    if np.any(~np.isfinite(ns[:, :, :FROZEN_K])):
        raise RuntimeError(f"{path}: non-finite similarities in frozen top-{FROZEN_K}")
    return out


def align_retrieval_to_rows(ret, rows, expected_c1, expected_c2, name):
    """Return top-K similarities aligned to arbitrary dataset row indices."""
    rows = np.asarray(rows, dtype=np.int64)
    qrows = ret["query_rows"]
    pos = {int(r): i for i, r in enumerate(qrows.tolist())}
    missing = [int(r) for r in rows.tolist() if int(r) not in pos]
    if missing:
        raise RuntimeError(
            f"{name}: {len(missing)} requested rows absent from frozen retrieval; "
            f"first={missing[:20]}"
        )
    loc = np.asarray([pos[int(r)] for r in rows], dtype=np.int64)
    rc1 = ret["c1"][loc]
    rc2 = ret["c2"][loc]
    if not np.array_equal(rc1, np.asarray(expected_c1, dtype=np.int64)):
        raise RuntimeError(f"{name}: frozen retrieval c1 != reconstructed frozen c1")
    if not np.array_equal(rc2, np.asarray(expected_c2, dtype=np.int64)):
        raise RuntimeError(f"{name}: frozen retrieval c2 != reconstructed frozen c2")
    return (
        ret["neighbor_sim"][loc, 0, :FROZEN_K].astype(np.float32),
        ret["neighbor_sim"][loc, 1, :FROZEN_K].astype(np.float32),
        ret["neighbor_idx"][loc, :, :FROZEN_K].astype(np.int64),
    )


# =============================================================================
# Relational feature construction
# =============================================================================

def _stats(s):
    return np.stack(
        [
            s.mean(axis=1),
            s.std(axis=1),
            s.max(axis=1),
            s.min(axis=1),
            np.quantile(s, 0.25, axis=1),
            np.quantile(s, 0.50, axis=1),
            np.quantile(s, 0.75, axis=1),
        ],
        axis=1,
    ).astype(np.float32)


def build_relational_features(sim1, sim2, c1, c2, base_margin):
    """
    Fixed feature map; no TEST-selected feature engineering.

    Information supplied to the residual:
      - complete top-K similarity profile to c1 references
      - complete top-K similarity profile to c2 references
      - rank-wise c1-c2 contrast
      - class-bank distribution summaries
      - candidate-pair identity
      - frozen Pure-SFT base margin

    No truth label, PCLF evidence, raw sequence, or TEST-derived statistic enters.
    """
    sim1 = np.asarray(sim1, dtype=np.float32)
    sim2 = np.asarray(sim2, dtype=np.float32)
    c1 = np.asarray(c1, dtype=np.int64)
    c2 = np.asarray(c2, dtype=np.int64)
    m = np.asarray(base_margin, dtype=np.float32).reshape(-1, 1)

    if sim1.shape != sim2.shape or sim1.shape[1] != FROZEN_K:
        raise RuntimeError("Relational similarity shape mismatch")

    diff = sim1 - sim2
    st1 = _stats(sim1)
    st2 = _stats(sim2)
    stdiff = st1 - st2

    # Probability that a random c1 reference is more similar than a random c2
    # reference. This is a fixed rank-statistic, not a fitted threshold.
    dominance = (
        (sim1[:, :, None] > sim2[:, None, :]).mean(axis=(1, 2)).astype(np.float32)
        - 0.5
    )[:, None]

    onehot1 = np.eye(NUM_CLASSES, dtype=np.float32)[c1]
    onehot2 = np.eye(NUM_CLASSES, dtype=np.float32)[c2]

    x = np.concatenate(
        [
            sim1,
            sim2,
            diff,
            st1,
            st2,
            stdiff,
            dominance,
            m,
            onehot1,
            onehot2,
        ],
        axis=1,
    ).astype(np.float32)

    if np.any(~np.isfinite(x)):
        raise RuntimeError("Non-finite relational feature")
    return x


def standardize_train_valid_test(x, discovery_mask, x_test):
    discovery_mask = np.asarray(discovery_mask, dtype=bool)
    mean = x[discovery_mask].mean(axis=0)
    std = x[discovery_mask].std(axis=0)

    # Keep binary one-hot columns numerically safe; all columns still use the
    # same discovery-only normalization policy.
    std = np.where(std < 1e-6, 1.0, std)
    return (
        ((x - mean[None, :]) / std[None, :]).astype(np.float32),
        ((x_test - mean[None, :]) / std[None, :]).astype(np.float32),
        mean.astype(np.float32),
        std.astype(np.float32),
    )


# =============================================================================
# Protocol loading
# =============================================================================

def load_protocol(args):
    # Labels / frozen held-out logits.
    train_cache = Path(args.train_cache)
    test_cache = Path(args.test_cache)
    for p in (train_cache, test_cache):
        if not p.is_file():
            raise FileNotFoundError(p)

    with np.load(train_cache) as z:
        if "label" not in z.files:
            raise RuntimeError(f"{train_cache} missing label")
        y_train = np.asarray(z["label"], dtype=np.int64)

    with np.load(test_cache) as z:
        need = {"label", "logits"}
        miss = need - set(z.files)
        if miss:
            raise RuntimeError(f"{test_cache} missing {sorted(miss)}")
        y_test = np.asarray(z["label"], dtype=np.int64)
        test_logits = np.asarray(z["logits"], dtype=np.float64)

    # Honest OOF.
    oof_path = Path(args.oof_artifact)
    if not oof_path.is_file():
        raise FileNotFoundError(oof_path)
    with np.load(oof_path) as z:
        need = {"oof_mean_probs", "oof_covered", "train_query_group_id"}
        miss = need - set(z.files)
        if miss:
            raise RuntimeError(f"{oof_path} missing {sorted(miss)}; available={z.files}")
        oof_probs = np.asarray(z["oof_mean_probs"], dtype=np.float64)
        oof_covered = np.asarray(z["oof_covered"], dtype=bool)
        train_gid = np.asarray(z["train_query_group_id"], dtype=np.int64)

    if oof_probs.shape != (len(y_train), NUM_CLASSES):
        raise RuntimeError("OOF shape mismatch")

    # Exact frozen P3B-0 query universe + discovery/validation split.
    p3b0 = Path(args.p3b0_dir) / "audit_arrays.npz"
    if not p3b0.is_file():
        raise FileNotFoundError(p3b0)
    with np.load(p3b0) as z:
        need = {
            "query_rows", "labels", "c1", "c2", "base_margin",
            "discovery_mask", "validation_mask",
        }
        miss = need - set(z.files)
        if miss:
            raise RuntimeError(f"{p3b0} missing {sorted(miss)}; available={z.files}")
        qrows = np.asarray(z["query_rows"], dtype=np.int64)
        audit_y = np.asarray(z["labels"], dtype=np.int64)
        train_c1 = np.asarray(z["c1"], dtype=np.int64)
        train_c2 = np.asarray(z["c2"], dtype=np.int64)
        train_margin = np.asarray(z["base_margin"], dtype=np.float64)
        discovery = np.asarray(z["discovery_mask"], dtype=bool)
        validation = np.asarray(z["validation_mask"], dtype=bool)

    if not np.array_equal(audit_y, y_train[qrows]):
        raise RuntimeError("P3B-0 labels do not match retained TRAIN labels")
    if np.any(discovery & validation) or not np.all(discovery | validation):
        raise RuntimeError("P3B-0 discovery/validation partition invalid")
    if not np.all(oof_covered[qrows]):
        raise RuntimeError("P3B-0 contains non-OOF-covered rows")

    rc1, rc2 = stable_top2(oof_probs[qrows])
    if not np.array_equal(rc1, train_c1) or not np.array_equal(rc2, train_c2):
        raise RuntimeError("P3B-0 candidate pair != reconstructed stable OOF pair")
    rm = pair_margin_from_probs(oof_probs[qrows], train_c1, train_c2)
    if float(np.max(np.abs(rm - train_margin))) > 2e-5:
        raise RuntimeError("P3B-0 margins != reconstructed honest OOF margins")

    # Exact-sequence group split integrity.
    dg = set(train_gid[qrows[discovery]].tolist())
    vg = set(train_gid[qrows[validation]].tolist())
    if dg & vg:
        raise RuntimeError("Exact-sequence group leakage across discovery/validation")

    # Frozen TRAIN retrieval aligned to P3B-0 qrows.
    tr = load_retrieval(args.train_retrieval)
    tr_s1, tr_s2, tr_neighbors = align_retrieval_to_rows(
        tr, qrows, train_c1, train_c2, "TRAIN_CDR3_ESM"
    )

    # Retrieval class integrity.
    if np.any(tr_neighbors < 0) or np.any(tr_neighbors >= len(y_train)):
        raise RuntimeError("TRAIN retrieval contains out-of-range memory rows")
    if not np.all(y_train[tr_neighbors[:, 0, :]] == train_c1[:, None]):
        raise RuntimeError("TRAIN c1 retrieval bank label mismatch")
    if not np.all(y_train[tr_neighbors[:, 1, :]] == train_c2[:, None]):
        raise RuntimeError("TRAIN c2 retrieval bank label mismatch")

    train_x = build_relational_features(
        tr_s1, tr_s2, train_c1, train_c2, train_margin
    )
    train_target = (audit_y == train_c1).astype(np.float32)

    # Frozen TEST candidate pair and held-out retrieval.
    test_c1, test_c2 = stable_top2(test_logits)
    test_margin = pair_margin_from_logits(test_logits, test_c1, test_c2)
    if np.any(test_margin < -1e-10):
        raise RuntimeError("TEST top1/top2 margin unexpectedly negative")
    test_margin = np.maximum(test_margin, 0.0)

    te = load_retrieval(args.test_retrieval)
    test_qrows = te["query_rows"]
    if np.any(test_qrows < 0) or np.any(test_qrows >= len(y_test)):
        raise RuntimeError("TEST retrieval query rows out of range")
    if not np.array_equal(test_c1[test_qrows], te["c1"]):
        raise RuntimeError("TEST frozen retrieval c1 != retained Pure-SFT c1")
    if not np.array_equal(test_c2[test_qrows], te["c2"]):
        raise RuntimeError("TEST frozen retrieval c2 != retained Pure-SFT c2")

    te_s1 = te["neighbor_sim"][:, 0, :FROZEN_K].astype(np.float32)
    te_s2 = te["neighbor_sim"][:, 1, :FROZEN_K].astype(np.float32)
    te_neighbors = te["neighbor_idx"][:, :, :FROZEN_K]
    if np.any(te_neighbors < 0) or np.any(te_neighbors >= len(y_train)):
        raise RuntimeError("TEST retrieval contains out-of-range TRAIN memory rows")
    if not np.all(y_train[te_neighbors[:, 0, :]] == te["c1"][:, None]):
        raise RuntimeError("TEST c1 retrieval bank label mismatch")
    if not np.all(y_train[te_neighbors[:, 1, :]] == te["c2"][:, None]):
        raise RuntimeError("TEST c2 retrieval bank label mismatch")

    test_x_local = build_relational_features(
        te_s1,
        te_s2,
        test_c1[test_qrows],
        test_c2[test_qrows],
        test_margin[test_qrows],
    )

    train_x_z, test_x_z, feat_mean, feat_std = standardize_train_valid_test(
        train_x, discovery, test_x_local
    )

    # Frozen CDR3-PCLF comparison reconstructed from held-out field evidence.
    field_path = Path(args.test_field)
    if not field_path.is_file():
        raise FileNotFoundError(field_path)
    with np.load(field_path) as z:
        need = {"query_rows", "evidence"}
        miss = need - set(z.files)
        if miss:
            raise RuntimeError(f"{field_path} missing {sorted(miss)}")
        fq = np.asarray(z["query_rows"], dtype=np.int64)
        fe = np.asarray(z["evidence"], dtype=np.float64)

    if not np.array_equal(fq, test_qrows):
        raise RuntimeError("TEST field/retrieval query universe mismatch")
    if np.any(~np.isfinite(fe)):
        raise RuntimeError("Non-finite held-out PCLF evidence")

    pure_pred = test_c1.copy()
    pclf_pred = pure_pred.copy()
    pclf_margin_local = test_margin[test_qrows] + FROZEN_PCLF_ALPHA * fe
    pclf_pred[test_qrows[pclf_margin_local < 0.0]] = test_c2[test_qrows[pclf_margin_local < 0.0]]

    test_valid = np.zeros(len(y_test), dtype=bool)
    test_valid[test_qrows] = True
    truth_top2 = (y_test == test_c1) | (y_test == test_c2)

    return {
        "y_train": y_train,
        "y_test": y_test,
        "qrows": qrows,
        "train_c1": train_c1,
        "train_c2": train_c2,
        "train_margin": train_margin.astype(np.float32),
        "train_target": train_target,
        "train_x": train_x_z,
        "discovery": discovery,
        "validation": validation,
        "test_logits": test_logits,
        "test_c1": test_c1,
        "test_c2": test_c2,
        "test_margin": test_margin.astype(np.float32),
        "test_qrows": test_qrows,
        "test_x_local": test_x_z,
        "test_valid": test_valid,
        "truth_top2": truth_top2,
        "pure_pred": pure_pred,
        "pclf_pred": pclf_pred,
        "feature_mean": feat_mean,
        "feature_std": feat_std,
        "feature_dim": int(train_x_z.shape[1]),
        "paths": {
            "oof": oof_path,
            "p3b0": p3b0,
            "train_retrieval": Path(args.train_retrieval),
            "test_retrieval": Path(args.test_retrieval),
            "test_field": field_path,
            "train_cache": train_cache,
            "test_cache": test_cache,
        },
    }


# =============================================================================
# Residual model
# =============================================================================

class RelationalDataset(Dataset):
    def __init__(self, x, margin, target, rows):
        rows = np.asarray(rows, dtype=np.int64)
        self.x = torch.from_numpy(np.ascontiguousarray(x[rows], dtype=np.float32))
        self.margin = torch.from_numpy(
            np.ascontiguousarray(np.asarray(margin)[rows], dtype=np.float32)
        )
        self.target = torch.from_numpy(
            np.ascontiguousarray(np.asarray(target)[rows], dtype=np.float32)
        )

    def __len__(self):
        return len(self.target)

    def __getitem__(self, i):
        return self.x[i], self.margin[i], self.target[i]


class RelationalResidual(nn.Module):
    def __init__(self, in_dim, hidden_dim=64, dropout=0.10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.out = nn.Linear(hidden_dim, 1)
        # Exact Pure-SFT behavior at step 0.
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        return self.out(self.net(x)).squeeze(-1)


@torch.inference_mode()
def eval_nll(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_n = 0
    total_correct = 0
    for x, m, t in loader:
        x = x.to(device, non_blocking=True)
        m = m.to(device, non_blocking=True)
        t = t.to(device, non_blocking=True)
        z = m + model(x)
        loss = F.binary_cross_entropy_with_logits(z, t, reduction="sum")
        total_loss += float(loss.item())
        total_n += int(len(t))
        total_correct += int(((z >= 0) == (t >= 0.5)).sum().item())
    return total_loss / max(1, total_n), total_correct / max(1, total_n)


@torch.inference_mode()
def predict_residual(model, x, batch_size, device):
    model.eval()
    out = np.empty(len(x), dtype=np.float32)
    xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    for st in range(0, len(x), batch_size):
        ed = min(len(x), st + batch_size)
        xb = xt[st:ed].to(device, non_blocking=True)
        out[st:ed] = model(xb).float().cpu().numpy()
    return out


def train_one(args, data, seed, out_dir):
    set_seed(seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    disc_rows = np.flatnonzero(data["discovery"])
    valid_rows = np.flatnonzero(data["validation"])

    ds_train = RelationalDataset(
        data["train_x"], data["train_margin"], data["train_target"], disc_rows
    )
    ds_valid = RelationalDataset(
        data["train_x"], data["train_margin"], data["train_target"], valid_rows
    )

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(
        ds_train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        generator=g,
    )
    valid_loader = DataLoader(
        ds_valid,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = RelationalResidual(
        data["feature_dim"], hidden_dim=args.hidden_dim, dropout=args.dropout
    ).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    best_nll = float("inf")
    best_epoch = -1
    best_state = None
    bad_epochs = 0
    history = []

    for epoch in range(1, args.max_epochs + 1):
        model.train()
        train_loss = 0.0
        train_n = 0
        for x, m, t in train_loader:
            x = x.to(device, non_blocking=True)
            m = m.to(device, non_blocking=True)
            t = t.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            z = m + model(x)
            loss = F.binary_cross_entropy_with_logits(z, t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            train_loss += float(loss.item()) * len(t)
            train_n += int(len(t))

        valid_nll, valid_acc = eval_nll(model, valid_loader, device)
        row = {
            "epoch": epoch,
            "train_nll": train_loss / max(1, train_n),
            "valid_nll": valid_nll,
            "valid_pair_accuracy": valid_acc,
        }
        history.append(row)

        if valid_nll < best_nll - 1e-7:
            best_nll = valid_nll
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1

        print(
            f"[seed {seed}] epoch={epoch:02d} "
            f"trainNLL={row['train_nll']:.6f} "
            f"validNLL={valid_nll:.6f} pairACC={valid_acc:.6f}",
            flush=True,
        )
        if bad_epochs >= args.patience:
            break

    if best_state is None:
        raise RuntimeError("No best state selected")
    model.load_state_dict(best_state)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out_dir / "best_model.pt")
    save_csv(history, out_dir / "history.csv")

    # Held-out TEST is touched only after VALID-selected epoch is frozen.
    residual_local = predict_residual(
        model, data["test_x_local"], args.eval_batch_size, device
    )
    residual_full = np.zeros(len(data["y_test"]), dtype=np.float32)
    residual_full[data["test_qrows"]] = residual_local

    final_margin = data["test_margin"].astype(np.float64) + residual_full.astype(np.float64)
    pred = data["pure_pred"].copy()
    flip = data["test_valid"] & (final_margin < 0.0)
    pred[flip] = data["test_c2"][flip]

    y = data["y_test"]
    pure_metrics = classification_metrics(y, data["pure_pred"])
    new_metrics = classification_metrics(y, pred)
    rh = rescue_harm(y, data["pure_pred"], pred)

    pair_mask = data["test_valid"] & data["truth_top2"]
    pure_pair_acc = float(np.mean(data["pure_pred"][pair_mask] == y[pair_mask]))
    new_pair_acc = float(np.mean(pred[pair_mask] == y[pair_mask]))

    metrics = {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_valid_nll": best_nll,
        "pure_test": pure_metrics,
        "relational_test": new_metrics,
        "delta_accuracy_vs_pure": new_metrics["accuracy"] - pure_metrics["accuracy"],
        "pure_pair_accuracy": pure_pair_acc,
        "relational_pair_accuracy": new_pair_acc,
        "delta_pair_accuracy": new_pair_acc - pure_pair_acc,
        "rescue_harm": {
            "rescued_n": rh["rescued_n"],
            "harmed_n": rh["harmed_n"],
            "net_correct_n": rh["net_correct_n"],
            "changed_n": rh["changed_n"],
        },
        "residual": {
            "mean_abs_valid_test": float(np.mean(np.abs(residual_full[data["test_valid"]]))),
            "flip_n": int(flip.sum()),
        },
    }
    dump_json(metrics, out_dir / "metrics.json")
    np.savez_compressed(
        out_dir / "test_arrays.npz",
        labels=y.astype(np.int8),
        pure_pred=data["pure_pred"].astype(np.int8),
        pclf_pred=data["pclf_pred"].astype(np.int8),
        relational_pred=pred.astype(np.int8),
        c1=data["test_c1"].astype(np.int8),
        c2=data["test_c2"].astype(np.int8),
        base_margin=data["test_margin"].astype(np.float32),
        residual=residual_full.astype(np.float32),
        final_margin=final_margin.astype(np.float32),
        retrieval_valid=data["test_valid"].astype(np.uint8),
        truth_top2=data["truth_top2"].astype(np.uint8),
        flipped=flip.astype(np.uint8),
        rescued=rh["rescue_mask"].astype(np.uint8),
        harmed=rh["harm_mask"].astype(np.uint8),
    )

    print(
        f"[seed {seed}] TEST Pure={pure_metrics['accuracy']:.6f} "
        f"REL={new_metrics['accuracy']:.6f} "
        f"dPure={metrics['delta_accuracy_vs_pure']:+.6f} "
        f"pairDelta={metrics['delta_pair_accuracy']:+.6f} "
        f"rescue/harm/net={rh['rescued_n']}/{rh['harmed_n']}/{rh['net_correct_n']:+d}",
        flush=True,
    )
    return metrics


# =============================================================================
# Main / frozen verdict
# =============================================================================

def main():
    args = parse_args()
    seeds = parse_seeds(args.seeds)
    if seeds != [42, 888, 2026]:
        raise ValueError(
            f"Frozen primary seeds are [42,888,2026]; got {seeds}. "
            "Do not seed-search on Fold0 TEST."
        )
    if args.hidden_dim != 64 or abs(args.dropout - 0.10) > 1e-12:
        raise ValueError(
            "P4-0 architecture is frozen at hidden_dim=64, dropout=0.10. "
            "Do not architecture-search on Fold0 TEST."
        )

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 148)
    print("B-CELL P4-0 — TOP2 BOUNDARY-CONDITIONED RELATIONAL REFERENCE RESIDUAL")
    print("=" * 148)
    print(f"Frozen retrieval K       : {FROZEN_K}")
    print("Backbone forward pass    : NONE")
    print("Fold0 TEST tuning        : NONE")
    print("Rank3+ promotion         : DISABLED")
    print(f"Seeds                    : {seeds}")
    print("=" * 148)

    data = load_protocol(args)

    pure = classification_metrics(data["y_test"], data["pure_pred"])
    pclf = classification_metrics(data["y_test"], data["pclf_pred"])

    protocol = {
        "experiment": "bcell_top2_relational_reference_residual_v1",
        "hypothesis": (
            "after weak single-sequence CDR3 correction, remaining useful signal "
            "may lie in the relative similarity structure between the query and "
            "its two frozen candidate-specific reference sets"
        ),
        "frozen_k": FROZEN_K,
        "feature_map": (
            "top-K CDR3_ESM similarity profiles for c1/c2 + rank-wise contrast + "
            "fixed distribution summaries + dominance statistic + candidate IDs + "
            "Pure-SFT top1/top2 margin"
        ),
        "uses_pclf_as_model_input": False,
        "uses_test_labels_for_training_or_selection": False,
        "rank3_promotion": False,
        "split": "exact P3B-0 discovery/validation masks",
        "best_epoch": "minimum validation pair NLL",
        "seeds": seeds,
        "strong_go": {
            "mean_delta_vs_pure": STRONG_GAIN_VS_PURE,
            "all_seeds_positive": True,
            "mean_accuracy_minus_frozen_pclf": STRONG_GAIN_VS_PCLF,
        },
        "weak_go": {
            "mean_delta_vs_pure": WEAK_GAIN_VS_PURE,
            "positive_seeds_min": 2,
        },
        "feature_dim": data["feature_dim"],
        "source_paths": data["paths"],
    }
    dump_json(protocol, out / "protocol.json")
    np.savez_compressed(
        out / "feature_normalization.npz",
        mean=data["feature_mean"],
        std=data["feature_std"],
    )

    print(
        f"Pure-SFT TEST ACC         : {pure['accuracy']:.9f}\n"
        f"Frozen CDR3-PCLF ACC      : {pclf['accuracy']:.9f}\n"
        f"TRAIN relational rows     : {len(data['qrows']):,}\n"
        f"  discovery               : {int(data['discovery'].sum()):,}\n"
        f"  validation              : {int(data['validation'].sum()):,}\n"
        f"TEST retrieval-valid rows : {int(data['test_valid'].sum()):,}\n"
        f"Feature dim               : {data['feature_dim']}"
    )

    results = []
    for seed in seeds:
        results.append(train_one(args, data, seed, out / f"seed_{seed}"))

    rows = []
    for r in results:
        rows.append(
            {
                "seed": r["seed"],
                "best_epoch": r["best_epoch"],
                "best_valid_nll": r["best_valid_nll"],
                "pure_acc": r["pure_test"]["accuracy"],
                "relational_acc": r["relational_test"]["accuracy"],
                "delta_vs_pure": r["delta_accuracy_vs_pure"],
                "pair_delta": r["delta_pair_accuracy"],
                "rescued": r["rescue_harm"]["rescued_n"],
                "harmed": r["rescue_harm"]["harmed_n"],
                "net": r["rescue_harm"]["net_correct_n"],
            }
        )
    save_csv(rows, out / "seed_summary.csv")

    gains = np.asarray([r["delta_accuracy_vs_pure"] for r in results], dtype=np.float64)
    accs = np.asarray([r["relational_test"]["accuracy"] for r in results], dtype=np.float64)
    pair_gains = np.asarray([r["delta_pair_accuracy"] for r in results], dtype=np.float64)
    positive = int(np.sum(gains > 0))
    mean_gain = float(gains.mean())
    mean_acc = float(accs.mean())
    mean_vs_pclf = mean_acc - pclf["accuracy"]

    p3c_mean = None
    p3c_path = Path(args.p3c_summary)
    if p3c_path.is_file():
        try:
            p3c = load_json(p3c_path)
            p3c_mean = float(p3c["primary"]["mean_p3c_accuracy"])
        except Exception as e:
            print(f"[warning] could not read P3C summary: {type(e).__name__}: {e}")

    strong = (
        mean_gain >= STRONG_GAIN_VS_PURE
        and positive == len(seeds)
        and mean_vs_pclf >= STRONG_GAIN_VS_PCLF
    )
    weak = (
        mean_gain >= WEAK_GAIN_VS_PURE
        and positive >= 2
    )

    if strong:
        verdict = "STRONG_GO_RELATIONAL_STRUCTURE_FREEZE_AND_ESCALATE_TO_ICL_RAG"
        next_step = (
            "Freeze this retrieval/feature protocol. The next experiment may encode "
            "the same c1/c2 reference relation explicitly in Qwen ICL/RAG; do not "
            "retune Fold0."
        )
    elif weak:
        verdict = "WEAK_GO_RELATIONAL_SIGNAL_PRESENT_BUT_NOT_MAIN_METHOD_YET"
        next_step = (
            "Relational signal exists but is still too small for a full Qwen ICL/RAG "
            "training run. Freeze Fold0 and confirm only if needed; do not tune K or MLP."
        )
    else:
        verdict = "NO_GO_FREEZE_RELATIONAL_SIMILARITY_ROUTE"
        next_step = (
            "Do not tune Fold0. Close similarity-profile relational correction and seek "
            "a genuinely different information source within the fixed ESM2/Qwen backbone."
        )

    final = {
        "pure_test": pure,
        "frozen_cdr3_pclf_test": pclf,
        "primary": {
            "mean_relational_accuracy": mean_acc,
            "std_relational_accuracy": float(accs.std(ddof=1)),
            "mean_delta_vs_pure": mean_gain,
            "std_delta_vs_pure": float(gains.std(ddof=1)),
            "mean_delta_vs_pclf": mean_vs_pclf,
            "mean_pair_delta": float(pair_gains.mean()),
            "positive_seeds": positive,
            "verdict": verdict,
            "next_step": next_step,
        },
        "p3c_reference": {
            "summary_path": str(p3c_path),
            "mean_p3c_accuracy": p3c_mean,
            "mean_delta_vs_p3c": None if p3c_mean is None else mean_acc - p3c_mean,
        },
        "target": {
            "accuracy": args.target_acc,
            "gap": mean_acc - args.target_acc,
        },
        "seed_metrics": results,
    }
    dump_json(final, out / "final_summary.json")

    print("\n" + "=" * 148)
    print("B-CELL P4-0 — FINAL SUMMARY")
    print("=" * 148)
    print(f"Pure-SFT TEST ACC                  : {pure['accuracy']:.9f}")
    print(f"Frozen CDR3-PCLF TEST ACC          : {pclf['accuracy']:.9f}")
    if p3c_mean is not None:
        print(f"P3C mean TEST ACC (reference)      : {p3c_mean:.9f}")
    for r in results:
        print(
            f"Seed {r['seed']:4d} REL ACC                : "
            f"{r['relational_test']['accuracy']:.9f} | "
            f"dPure={r['delta_accuracy_vs_pure']:+.9f} | "
            f"pair_delta={r['delta_pair_accuracy']:+.9f} | "
            f"rescue/harm/net={r['rescue_harm']['rescued_n']}/"
            f"{r['rescue_harm']['harmed_n']}/"
            f"{r['rescue_harm']['net_correct_n']:+d}"
        )
    print("-" * 148)
    print(
        f"3-seed mean REL ACC                : {mean_acc:.9f} ± {accs.std(ddof=1):.9f}\n"
        f"3-seed mean delta vs Pure          : {mean_gain:+.9f} ± {gains.std(ddof=1):.9f}\n"
        f"3-seed mean delta vs PCLF          : {mean_vs_pclf:+.9f}\n"
        f"3-seed mean pairACC delta          : {pair_gains.mean():+.9f}\n"
        f"Positive seeds vs Pure             : {positive}/{len(seeds)}"
    )
    if p3c_mean is not None:
        print(f"3-seed mean delta vs P3C mean      : {mean_acc - p3c_mean:+.9f}")
    print(f"Mean gap to target {args.target_acc:.3f}            : {mean_acc - args.target_acc:+.9f}")
    print(f"VERDICT                            : {verdict}")
    print(f"NEXT STEP                          : {next_step}")
    print(f"Output                             : {out}")
    print("=" * 148)


if __name__ == "__main__":
    main()
