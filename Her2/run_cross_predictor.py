#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Cross-predictor transfer for HER2 binding.

The frozen seed-matched LMF evidence from the final RetriAntibody pipeline
is applied to ESM2-650M, AbLang-H, and AntiBERTy predictions:

    z_final = logit(p_predictor) + e_LMF

The fusion weight is fixed at alpha=1. No model training, retrieval
rebuilding, LMF retraining, or predictor-specific retuning is performed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from datasets import load_from_disk
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


# =============================================================================
# Frozen defaults
# =============================================================================

DEFAULT_DATA_PATH = Path(
    "/data1/gpj/AIDD/unifyllm/QAs/"
    "stage2_sft_her2_fullseq_retrieval_v1"
)

DEFAULT_BASELINE_ROOT = Path(
    "/data1/gpj/AIDD/unifyllm/analysis/"
    "her2_independent_baselines_final"
)

DEFAULT_LMF_ROOT = Path(
    "/data1/gpj/AIDD/unifyllm/analysis/"
    "her2_final_3seed_v1/"
    "stage_final_frozen_test_v1"
)

DEFAULT_OUTPUT_ROOT = Path(
    "/data1/gpj/AIDD/unifyllm/analysis/"
    "her2_multibackbone_lmf_transfer_v1"
)

SEEDS = (42, 888, 2026)
MODELS = ("esm2", "ablang", "antiberty")
DISPLAY = {
    "esm2": "ESM2-650M",
    "ablang": "AbLang-H",
    "antiberty": "AntiBERTy",
}

EXPECTED_TEST_N = 3242

FROZEN_ALPHA = 1.0
EPS = 1e-6


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="HER2 frozen LMF multi-backbone transfer audit.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--stage",
        choices=["preflight", "evaluate", "summarize", "all"],
        default="preflight",
    )
    p.add_argument("--data_path", type=Path, default=DEFAULT_DATA_PATH)
    p.add_argument("--baseline_root", type=Path, default=DEFAULT_BASELINE_ROOT)
    p.add_argument("--lmf_root", type=Path, default=DEFAULT_LMF_ROOT)
    p.add_argument("--output_root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument(
        "--models",
        default="esm2,ablang,antiberty",
        help="Comma-separated subset of esm2,ablang,antiberty.",
    )
    p.add_argument(
        "--seeds",
        default="42,888,2026",
        help="Comma-separated seeds.",
    )
    return p.parse_args()


# =============================================================================
# Utilities
# =============================================================================

def parse_models(text: str) -> List[str]:
    xs = [x.strip().lower() for x in str(text).split(",") if x.strip()]
    if not xs:
        raise ValueError("No models requested.")
    bad = [x for x in xs if x not in MODELS]
    if bad:
        raise ValueError(f"Unknown model(s): {bad}")
    if len(xs) != len(set(xs)):
        raise ValueError(f"Duplicate model(s): {xs}")
    return xs


def parse_seeds(text: str) -> List[int]:
    xs = [int(x.strip()) for x in str(text).split(",") if x.strip()]
    if not xs:
        raise ValueError("No seeds requested.")
    if len(xs) != len(set(xs)):
        raise ValueError(f"Duplicate seeds: {xs}")
    bad = [x for x in xs if x not in SEEDS]
    if bad:
        raise ValueError(f"Expected seeds from {SEEDS}; got unexpected {bad}")
    return xs


def normalize_seq(x) -> str:
    s = "".join(str(x).split()).upper()
    if not s:
        raise ValueError("Empty sequence.")
    return s


def logit_np(p):
    p = np.asarray(p, dtype=np.float64)
    p = np.clip(p, EPS, 1.0 - EPS)
    return np.log(p) - np.log1p(-p)


def sigmoid_np(z):
    z = np.asarray(z, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def sample_sd(x: Sequence[float]) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.std(x, ddof=1)) if len(x) > 1 else 0.0


def dump_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)

    def cv(v):
        if isinstance(v, dict):
            return {str(k): cv(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [cv(x) for x in v]
        if isinstance(v, Path):
            return str(v)
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.integer):
            return int(v)
        if isinstance(v, np.floating):
            return float(v) if np.isfinite(v) else None
        if isinstance(v, np.bool_):
            return bool(v)
        return v

    with open(path, "w", encoding="utf-8") as f:
        json.dump(cv(obj), f, indent=2, ensure_ascii=False)


def ordered_hash(labels, sequences) -> str:
    h = hashlib.sha256()
    for i, (y, s) in enumerate(zip(labels, sequences)):
        h.update(f"{i}\t{int(y)}\t{normalize_seq(s)}\n".encode("utf-8"))
    return h.hexdigest()


# =============================================================================
# Metrics
# =============================================================================

def ranking_metrics(y, p) -> Dict[str, float]:
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
    }


def threshold_metrics(y, p, threshold: float) -> Dict[str, float]:
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    pred = (p >= float(threshold)).astype(np.int64)

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
    }


# =============================================================================
# Canonical TEST
# =============================================================================

def infer_label_column(split):
    for name in ("label", "labels", "target", "y"):
        if name in split.column_names:
            return name
    raise RuntimeError(
        f"Could not find binary label column in TEST columns: {split.column_names}"
    )


def load_canonical_test(data_path: Path):
    ds = load_from_disk(str(data_path))
    if "test" not in ds:
        raise RuntimeError(f"Dataset has no test split: {list(ds.keys())}")

    te = ds["test"]

    if len(te) != EXPECTED_TEST_N:
        raise RuntimeError(
            f"Unexpected TEST N={len(te)}; expected {EXPECTED_TEST_N}"
        )

    if "sequence" not in te.column_names:
        raise RuntimeError(
            f"Canonical TEST has no sequence column: {te.column_names}"
        )

    label_col = infer_label_column(te)

    seq = [normalize_seq(x) for x in te["sequence"]]
    y = np.asarray([int(x) for x in te[label_col]], dtype=np.int64)

    if not np.all(np.isin(y, [0, 1])):
        raise RuntimeError("Canonical TEST labels are not binary 0/1.")

    return {
        "n": len(te),
        "sequence": seq,
        "label": y,
        "ordered_sha256": ordered_hash(y, seq),
        "columns": list(te.column_names),
    }


# =============================================================================
# Existing artifacts
# =============================================================================

def baseline_prediction_path(root: Path, model: str, seed: int) -> Path:
    return root / model / f"seed{seed}" / "test_predictions.csv"


def baseline_metrics_path(root: Path, model: str, seed: int) -> Path:
    return root / model / f"seed{seed}" / "metrics.json"


def lmf_prediction_path(root: Path, seed: int) -> Path:
    return root / f"seed_{seed}" / "test_predictions.csv"


def lmf_summary_path(root: Path, seed: int) -> Path:
    return root / f"seed_{seed}" / "seed_test_summary.json"


def load_baseline_predictions(path: Path, canonical):
    if not path.is_file():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = {"index", "label", "prob", "sequence"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"{path}: missing {sorted(missing)}")

    if len(df) != canonical["n"]:
        raise RuntimeError(
            f"{path}: N={len(df)} != canonical N={canonical['n']}"
        )

    idx = df["index"].to_numpy(dtype=np.int64)
    expected_idx = np.arange(canonical["n"], dtype=np.int64)
    if not np.array_equal(idx, expected_idx):
        raise RuntimeError(f"{path}: row index/order drift.")

    y = df["label"].to_numpy(dtype=np.int64)
    p = df["prob"].to_numpy(dtype=np.float64)
    seq = [normalize_seq(x) for x in df["sequence"]]

    if not np.array_equal(y, canonical["label"]):
        bad = np.flatnonzero(y != canonical["label"])
        raise RuntimeError(
            f"{path}: label mismatch at {len(bad)} rows; "
            f"first={bad[:10].tolist()}"
        )

    if seq != canonical["sequence"]:
        bad = [i for i, (a, b) in enumerate(zip(seq, canonical["sequence"])) if a != b]
        raise RuntimeError(
            f"{path}: sequence mismatch at {len(bad)} rows; first={bad[:10]}"
        )

    if np.any(~np.isfinite(p)) or np.any((p < 0.0) | (p > 1.0)):
        raise RuntimeError(f"{path}: invalid probabilities.")

    return df, y, p


def load_frozen_lmf(path: Path, canonical):
    if not path.is_file():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = {
        "row_index",
        "label",
        "lmf_full_prob",
        "lmf_evidence",
        "pure_sft_prob",
        "puresft_plus_lmf_alpha1_prob",
    }
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"{path}: missing {sorted(missing)}")

    if len(df) != canonical["n"]:
        raise RuntimeError(
            f"{path}: N={len(df)} != canonical N={canonical['n']}"
        )

    idx = df["row_index"].to_numpy(dtype=np.int64)
    expected_idx = np.arange(canonical["n"], dtype=np.int64)
    if not np.array_equal(idx, expected_idx):
        raise RuntimeError(f"{path}: row_index/order drift.")

    y = df["label"].to_numpy(dtype=np.int64)
    evidence = df["lmf_evidence"].to_numpy(dtype=np.float64)

    if not np.array_equal(y, canonical["label"]):
        bad = np.flatnonzero(y != canonical["label"])
        raise RuntimeError(
            f"{path}: LMF label mismatch at {len(bad)} rows; "
            f"first={bad[:10].tolist()}"
        )

    if np.any(~np.isfinite(evidence)):
        raise RuntimeError(f"{path}: non-finite lmf_evidence.")

    # Algebraic reproduction guard for the already-frozen canonical pipeline.
    p_sft = df["pure_sft_prob"].to_numpy(dtype=np.float64)
    p_saved = df["puresft_plus_lmf_alpha1_prob"].to_numpy(dtype=np.float64)
    p_rebuilt = sigmoid_np(logit_np(p_sft) + FROZEN_ALPHA * evidence)

    max_abs = float(np.max(np.abs(p_saved - p_rebuilt)))
    if max_abs > 5e-6:
        raise RuntimeError(
            f"{path}: frozen fusion algebra reproduction failed; "
            f"max_abs_diff={max_abs:.8g}"
        )

    return df, evidence, max_abs


def load_baseline_threshold(metrics_path: Path) -> float:
    if not metrics_path.is_file():
        raise FileNotFoundError(metrics_path)

    with open(metrics_path, "r", encoding="utf-8") as f:
        x = json.load(f)

    if "threshold" not in x:
        raise RuntimeError(f"{metrics_path}: missing frozen validation threshold.")

    t = float(x["threshold"])
    if not np.isfinite(t) or not (0.0 <= t <= 1.0):
        raise RuntimeError(f"{metrics_path}: invalid threshold={t}")
    return t


# =============================================================================
# Preflight
# =============================================================================

def run_preflight(args):
    models = parse_models(args.models)
    seeds = parse_seeds(args.seeds)

    canonical = load_canonical_test(args.data_path)

    print("=" * 126)
    print("HER2 FROZEN LMF MULTI-BACKBONE TRANSFER — PREFLIGHT")
    print("=" * 126)
    print(f"Canonical TEST       : {args.data_path}")
    print(f"TEST N               : {canonical['n']:,}")
    print(f"Baseline root        : {args.baseline_root}")
    print(f"Frozen LMF root      : {args.lmf_root}")
    print(f"Models               : {models}")
    print(f"Seeds                : {seeds}")
    print(f"Frozen alpha         : {FROZEN_ALPHA}")
    print("Training             : NONE")
    print("Retrieval rebuilding : NONE")
    print("TEST tuning          : NONE")
    print("-" * 126)

    # All baseline prediction artifacts.
    baseline_hashes = []
    for model in models:
        for seed in seeds:
            pp = baseline_prediction_path(args.baseline_root, model, seed)
            mp = baseline_metrics_path(args.baseline_root, model, seed)
            _, y, p = load_baseline_predictions(pp, canonical)
            t = load_baseline_threshold(mp)

            auc = roc_auc_score(y, p)
            baseline_hashes.append(canonical["ordered_sha256"])

            print(
                f"PASS  {DISPLAY[model]:12s} seed={seed:4d} | "
                f"AUC={auc:.6f} | frozen threshold={t:.6f} | {pp}"
            )

    print("-" * 126)

    # Frozen LMF artifacts.
    lmf_evidence = {}
    lmf_label = {}
    lmf_artifact_hashes = []

    for seed in seeds:
        pp = lmf_prediction_path(args.lmf_root, seed)
        sp = lmf_summary_path(args.lmf_root, seed)

        if not sp.is_file():
            raise FileNotFoundError(sp)

        df, evidence, max_abs = load_frozen_lmf(pp, canonical)

        with open(sp, "r", encoding="utf-8") as f:
            summary = json.load(f)

        # Existing final evaluator records this as a hard protocol fact.
        if "fusion" in summary:
            alpha = float(summary["fusion"].get("alpha", FROZEN_ALPHA))
            if abs(alpha - FROZEN_ALPHA) > 1e-12:
                raise RuntimeError(
                    f"seed={seed}: frozen alpha drift: {alpha} != {FROZEN_ALPHA}"
                )

        lmf_evidence[seed] = evidence
        lmf_label[seed] = df["label"].to_numpy(dtype=np.int64)
        lmf_artifact_hashes.append(
            hashlib.sha256(
                np.asarray(evidence, dtype=np.float64).tobytes()
            ).hexdigest()
        )

        print(
            f"PASS  frozen LMF seed={seed:4d} | "
            f"evidence mean={np.mean(evidence):+.6f} "
            f"sd={np.std(evidence, ddof=1):.6f} | "
            f"fusion rebuild max_abs={max_abs:.3e}"
        )

    # Labels/order must be identical across LMF seeds.
    ref_y = lmf_label[seeds[0]]
    for seed in seeds[1:]:
        if not np.array_equal(ref_y, lmf_label[seed]):
            raise RuntimeError(f"LMF TEST label/order drift across seed {seed}.")

    print("-" * 126)
    print("PREFLIGHT PASS")
    print(
        "Within each seed, the identical frozen LMF evidence will be applied "
        "to ESM2 / AbLang-H / AntiBERTy."
    )
    print("=" * 126)

    dump_json(
        {
            "status": "PASS",
            "canonical_test": {
                "n": canonical["n"],
                "ordered_sha256": canonical["ordered_sha256"],
                "columns": canonical["columns"],
            },
            "models": models,
            "seeds": seeds,
            "protocol": {
                "alpha": FROZEN_ALPHA,
                "fusion": "sigmoid(logit(p_alt) + e_LMF)",
                "seed_matching": (
                    "seed-s frozen LMF evidence is shared across all "
                    "alternative predictors with seed s"
                ),
                "training": False,
                "retrieval_rebuilding": False,
                "predictor_specific_tuning": False,
                "test_tuning": False,
            },
            "lmf_evidence_sha256_by_seed": {
                str(seed): h
                for seed, h in zip(seeds, lmf_artifact_hashes)
            },
        },
        args.output_root / "preflight.json",
    )


# =============================================================================
# Evaluation
# =============================================================================

def run_one(args, model: str, seed: int, canonical):
    base_path = baseline_prediction_path(args.baseline_root, model, seed)
    metrics_path = baseline_metrics_path(args.baseline_root, model, seed)
    lmf_path = lmf_prediction_path(args.lmf_root, seed)

    _, y, p_base = load_baseline_predictions(base_path, canonical)
    _, evidence, _ = load_frozen_lmf(lmf_path, canonical)
    frozen_threshold = load_baseline_threshold(metrics_path)

    z_base = logit_np(p_base)
    p_fused = sigmoid_np(z_base + FROZEN_ALPHA * evidence)

    base_rank = ranking_metrics(y, p_base)
    fused_rank = ranking_metrics(y, p_fused)

    base_thr = threshold_metrics(y, p_base, frozen_threshold)
    fused_thr_same = threshold_metrics(y, p_fused, frozen_threshold)

    base_05 = threshold_metrics(y, p_base, 0.5)
    fused_05 = threshold_metrics(y, p_fused, 0.5)

    pred_base_thr = (p_base >= frozen_threshold).astype(np.int64)
    pred_fused_thr = (p_fused >= frozen_threshold).astype(np.int64)
    base_correct_thr = pred_base_thr == y
    fused_correct_thr = pred_fused_thr == y

    rescued_thr = (~base_correct_thr) & fused_correct_thr
    harmed_thr = base_correct_thr & (~fused_correct_thr)

    result = {
        "model": model,
        "display_name": DISPLAY[model],
        "seed": seed,
        "protocol": {
            "alpha": FROZEN_ALPHA,
            "fusion": "sigmoid(logit(p_alt) + e_LMF)",
            "lmf_seed": seed,
            "baseline_seed": seed,
            "training": False,
            "retrieval_rebuilding": False,
            "retuning": False,
        },
        "ranking": {
            "base": base_rank,
            "plus_lmf": fused_rank,
            "delta": {
                k: float(fused_rank[k] - base_rank[k])
                for k in base_rank
            },
        },
        "original_frozen_threshold_audit": {
            "threshold": frozen_threshold,
            "base": base_thr,
            "plus_lmf": fused_thr_same,
            "delta": {
                k: float(fused_thr_same[k] - base_thr[k])
                for k in ("accuracy", "f1", "mcc", "precision", "recall")
            },
            "rescued_n": int(rescued_thr.sum()),
            "harmed_n": int(harmed_thr.sum()),
            "net_corrected_n": int(rescued_thr.sum() - harmed_thr.sum()),
        },
        "threshold_0p5_audit": {
            "base": base_05,
            "plus_lmf": fused_05,
            "delta": {
                k: float(fused_05[k] - base_05[k])
                for k in ("accuracy", "f1", "mcc", "precision", "recall")
            },
        },
    }

    out_dir = args.output_root / model / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    dump_json(result, out_dir / "result.json")

    # Save per-sample aligned audit.
    out_df = pd.DataFrame(
        {
            "index": np.arange(len(y), dtype=np.int64),
            "label": y,
            "baseline_prob": p_base,
            "lmf_evidence": evidence,
            "plus_lmf_prob": p_fused,
            "frozen_baseline_threshold": np.full(len(y), frozen_threshold),
            "baseline_pred_frozen_thr": pred_base_thr,
            "plus_lmf_pred_frozen_thr": pred_fused_thr,
            "rescued_frozen_thr": rescued_thr.astype(np.int8),
            "harmed_frozen_thr": harmed_thr.astype(np.int8),
        }
    )
    out_df.to_csv(out_dir / "test_predictions_plus_frozen_lmf.csv", index=False)

    print(
        f"{DISPLAY[model]:12s} seed={seed:4d} | "
        f"AUC {base_rank['roc_auc']:.6f} -> {fused_rank['roc_auc']:.6f} | "
        f"Δ={result['ranking']['delta']['roc_auc']:+.6f} | "
        f"PR Δ={result['ranking']['delta']['pr_auc']:+.6f} | "
        f"rescue/harm@frozen_thr="
        f"{result['original_frozen_threshold_audit']['rescued_n']}/"
        f"{result['original_frozen_threshold_audit']['harmed_n']}"
    )

    return result


def run_evaluate(args):
    models = parse_models(args.models)
    seeds = parse_seeds(args.seeds)
    canonical = load_canonical_test(args.data_path)

    print("=" * 132)
    print("HER2 FROZEN LMF MULTI-BACKBONE TRANSFER")
    print("=" * 132)
    print(
        "Seed-matched LMF evidence is shared across ESM2 / AbLang-H / AntiBERTy; "
        "alpha=1; zero retuning."
    )
    print("=" * 132)

    all_results = []
    for seed in seeds:
        for model in models:
            all_results.append(
                run_one(args, model, seed, canonical)
            )

    dump_json(
        {
            "experiment": "her2_multibackbone_lmf_transfer_v1",
            "models": models,
            "seeds": seeds,
            "primary_endpoint": "TEST ROC-AUC",
            "protocol": {
                "alpha": FROZEN_ALPHA,
                "fusion": "sigmoid(logit(p_alt) + e_LMF)",
                "test_tuning": False,
                "predictor_specific_retuning": False,
            },
            "results": all_results,
        },
        args.output_root / "all_results.json",
    )


# =============================================================================
# Summary
# =============================================================================

def run_summarize(args):
    models = parse_models(args.models)
    seeds = parse_seeds(args.seeds)

    rows = []
    payload = {
        "experiment": "her2_multibackbone_lmf_transfer_v1",
        "primary_endpoint": "TEST ROC-AUC",
        "models": {},
        "seeds": seeds,
        "protocol": {
            "alpha": FROZEN_ALPHA,
            "fusion": "sigmoid(logit(p_alt) + e_LMF)",
            "zero_retuning": True,
        },
    }

    print("=" * 148)
    print("HER2 FROZEN LMF MULTI-BACKBONE TRANSFER — 3-SEED SUMMARY")
    print("=" * 148)
    print(
        f"{'Predictor':14s} | "
        f"{'Base AUC':>20s} | "
        f"{'+LMF AUC':>20s} | "
        f"{'Delta AUC':>20s} | "
        f"{'Positive':>8s} | "
        f"{'Base PR':>20s} | "
        f"{'+LMF PR':>20s}"
    )
    print("-" * 148)

    for model in models:
        results = []
        for seed in seeds:
            p = args.output_root / model / f"seed{seed}" / "result.json"
            if not p.is_file():
                raise FileNotFoundError(
                    f"Missing {p}; run --stage evaluate first."
                )
            with open(p, "r", encoding="utf-8") as f:
                results.append(json.load(f))

        base_auc = [x["ranking"]["base"]["roc_auc"] for x in results]
        fused_auc = [x["ranking"]["plus_lmf"]["roc_auc"] for x in results]
        delta_auc = [x["ranking"]["delta"]["roc_auc"] for x in results]

        base_pr = [x["ranking"]["base"]["pr_auc"] for x in results]
        fused_pr = [x["ranking"]["plus_lmf"]["pr_auc"] for x in results]
        delta_pr = [x["ranking"]["delta"]["pr_auc"] for x in results]

        positives_auc = int(np.sum(np.asarray(delta_auc) > 0))
        positives_pr = int(np.sum(np.asarray(delta_pr) > 0))

        rescues = [
            x["original_frozen_threshold_audit"]["rescued_n"]
            for x in results
        ]
        harms = [
            x["original_frozen_threshold_audit"]["harmed_n"]
            for x in results
        ]

        s = {
            "display_name": DISPLAY[model],
            "roc_auc": {
                "base_mean": float(np.mean(base_auc)),
                "base_sd": sample_sd(base_auc),
                "plus_lmf_mean": float(np.mean(fused_auc)),
                "plus_lmf_sd": sample_sd(fused_auc),
                "delta_mean": float(np.mean(delta_auc)),
                "delta_sd": sample_sd(delta_auc),
                "positive_seeds": positives_auc,
                "per_seed_delta": {
                    str(seed): float(v)
                    for seed, v in zip(seeds, delta_auc)
                },
            },
            "pr_auc": {
                "base_mean": float(np.mean(base_pr)),
                "base_sd": sample_sd(base_pr),
                "plus_lmf_mean": float(np.mean(fused_pr)),
                "plus_lmf_sd": sample_sd(fused_pr),
                "delta_mean": float(np.mean(delta_pr)),
                "delta_sd": sample_sd(delta_pr),
                "positive_seeds": positives_pr,
                "per_seed_delta": {
                    str(seed): float(v)
                    for seed, v in zip(seeds, delta_pr)
                },
            },
            "frozen_threshold_audit": {
                "rescued_mean": float(np.mean(rescues)),
                "harmed_mean": float(np.mean(harms)),
                "net_mean": float(np.mean(np.asarray(rescues) - np.asarray(harms))),
            },
        }

        payload["models"][model] = s

        rows.append(
            {
                "model": model,
                "display_name": DISPLAY[model],
                "base_auc_mean": s["roc_auc"]["base_mean"],
                "base_auc_sd": s["roc_auc"]["base_sd"],
                "plus_lmf_auc_mean": s["roc_auc"]["plus_lmf_mean"],
                "plus_lmf_auc_sd": s["roc_auc"]["plus_lmf_sd"],
                "delta_auc_mean": s["roc_auc"]["delta_mean"],
                "delta_auc_sd": s["roc_auc"]["delta_sd"],
                "positive_auc_seeds": positives_auc,
                "base_pr_mean": s["pr_auc"]["base_mean"],
                "base_pr_sd": s["pr_auc"]["base_sd"],
                "plus_lmf_pr_mean": s["pr_auc"]["plus_lmf_mean"],
                "plus_lmf_pr_sd": s["pr_auc"]["plus_lmf_sd"],
                "delta_pr_mean": s["pr_auc"]["delta_mean"],
                "delta_pr_sd": s["pr_auc"]["delta_sd"],
                "positive_pr_seeds": positives_pr,
                "rescued_mean_at_original_threshold": s["frozen_threshold_audit"]["rescued_mean"],
                "harmed_mean_at_original_threshold": s["frozen_threshold_audit"]["harmed_mean"],
            }
        )

        print(
            f"{DISPLAY[model]:14s} | "
            f"{np.mean(base_auc):.6f} ± {sample_sd(base_auc):.6f} | "
            f"{np.mean(fused_auc):.6f} ± {sample_sd(fused_auc):.6f} | "
            f"{np.mean(delta_auc):+.6f} ± {sample_sd(delta_auc):.6f} | "
            f"{positives_auc}/{len(seeds):<5d} | "
            f"{np.mean(base_pr):.6f} ± {sample_sd(base_pr):.6f} | "
            f"{np.mean(fused_pr):.6f} ± {sample_sd(fused_pr):.6f}"
        )

    print("=" * 148)

    all_auc_positive = all(
        payload["models"][m]["roc_auc"]["delta_mean"] > 0
        for m in models
    )
    all_seed_auc_positive = all(
        payload["models"][m]["roc_auc"]["positive_seeds"] == len(seeds)
        for m in models
    )

    payload["claim_audit"] = {
        "all_predictor_mean_auc_deltas_positive": all_auc_positive,
        "all_predictor_seed_auc_deltas_positive": all_seed_auc_positive,
        "supported_if_positive": (
            "The same frozen HER2 LMF evidence provided complementary gains "
            "across multiple alternative predictor backbones."
        ),
        "cross_task_supported_if_combined_with_bcell_and_paratope": (
            "Frozen retrieval components provided complementary gains across "
            "multiple predictor backbones and residue-, variant-, and "
            "sequence-level prediction settings."
        ),
        "not_supported": (
            "RetriAntibody is backbone-independent/model-agnostic."
        ),
    }

    args.output_root.mkdir(parents=True, exist_ok=True)

    summary_csv = args.output_root / "summary.csv"
    pd.DataFrame(rows).to_csv(summary_csv, index=False)
    dump_json(payload, args.output_root / "summary.json")

    print(f"Saved: {summary_csv}")
    print(f"Saved: {args.output_root / 'summary.json'}")


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()

    args.data_path = args.data_path.expanduser().resolve()
    args.baseline_root = args.baseline_root.expanduser().resolve()
    args.lmf_root = args.lmf_root.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()

    print(
        f"[FROZEN] alpha={FROZEN_ALPHA:g} | "
        "fusion=sigmoid(logit(p_alt)+e_LMF) | "
        "training=NONE | tuning=NONE"
    )

    if args.stage in ("preflight", "all"):
        run_preflight(args)

    if args.stage in ("evaluate", "all"):
        run_evaluate(args)

    if args.stage in ("summarize", "all"):
        run_summarize(args)


if __name__ == "__main__":
    main()
