#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
evaluate_bcell_independent_multibackbone_transfer.py
====================================================

Scientific question
-------------------
Does the SAME frozen B-cell whole-sequence retrieval component provide
complementary gains across predictors based on different pretrained
representations?

Frozen retrieval component
--------------------------
TRAIN-only full-sequence memory
    -> whole-sequence Levenshtein distance
    -> strict nearest-distance set
    -> d* <= 6
    -> nearest-neighbor labels unanimous
    -> hard override of predictor class

Critical controls
-----------------
- same frozen independent split for every predictor
- same TRAIN-only memory for every predictor
- same retrieval decisions for every predictor and seed
- same d* <= 6 gate
- same unanimity rule
- NO backbone-specific tuning
- NO neural training
- TEST is never used for threshold selection

Predictors
----------
Standalone reproducible baselines:
    ESM2-650M
    AbLang-H
    AntiBERTy

Optional anchor:
    Protein-LLM reference predictor

Expected existing prediction artifacts
--------------------------------------
Standalone:
  trained_models/reproducible_baselines/bcell_independent_v1/
      esm2/seed42/final_test_predictions.csv
      ablang/seed42/final_test_predictions.csv
      antiberty/seed42/final_test_predictions.csv
      ...

Reference predictor:
  trained_models/SFT/sft_bcell_independent_highcap_v3/
      seed42/final_test_predictions.csv
      ...

Stages
------
1) Preflight:
    python evaluate_bcell_independent_multibackbone_transfer.py --stage preflight

2) Build the frozen retrieval cache once:
    python evaluate_bcell_independent_multibackbone_transfer.py --stage cache

3) Evaluate all predictors/seeds:
    python evaluate_bcell_independent_multibackbone_transfer.py --stage evaluate

4) Summarize:
    python evaluate_bcell_independent_multibackbone_transfer.py --stage summarize

5) Everything:
    python evaluate_bcell_independent_multibackbone_transfer.py --stage all

No GPU is required.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from datasets import load_from_disk
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
)

try:
    from rapidfuzz import process
    from rapidfuzz.distance import Levenshtein
except Exception as e:
    raise RuntimeError(
        "RapidFuzz is required. It is already used by the existing B-cell "
        "retrieval scripts; run this script in the same environment.\n"
        f"Original import error: {e}"
    ) from e


# =============================================================================
# Frozen defaults
# =============================================================================

ROOT = Path("/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM")

DEFAULT_DATA_PATH = (
    ROOT
    / "QAs"
    / "stage2_sft_bcell_independent_final_3split"
    / "fold_0"
)

DEFAULT_BASELINE_ROOT = (
    ROOT
    / "trained_models"
    / "reproducible_baselines"
    / "bcell_independent_v1"
)

DEFAULT_REFERENCE_ROOT = (
    ROOT
    / "trained_models"
    / "SFT"
    / "sft_bcell_independent_highcap_v3"
)

DEFAULT_OUTPUT_DIR = (
    ROOT
    / "analysis"
    / "bcell_independent_multibackbone_transfer_v1"
)

SEEDS = (42, 888, 2026)

MODEL_DIRS = {
    "esm2": "esm2",
    "ablang": "ablang",
    "antiberty": "antiberty",
    "reference": None,
}

MODEL_DISPLAY = {
    "esm2": "ESM2-650M",
    "ablang": "AbLang-H",
    "antiberty": "AntiBERTy",
    "reference": "Protein-LLM reference",
}

EXPECTED_COUNTS = {
    "train": 50657,
    "validation": 5629,
    "test": 3737,
}

NUM_CLASSES = 6

# Frozen whole-sequence memory rule from the final B-cell retrieval component.
DEFAULT_MAX_DISTANCE = 6


# =============================================================================
# Utility
# =============================================================================

def parse_csv_list(text: str) -> List[str]:
    return [x.strip() for x in str(text).split(",") if x.strip()]


def parse_int_list(text: str) -> List[int]:
    return [int(x.strip()) for x in str(text).split(",") if x.strip()]


def normalize_sequence(seq: str) -> str:
    seq = "".join(str(seq).split()).upper()
    if not seq:
        raise ValueError("Encountered empty sequence.")
    return seq


def json_dump(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def sample_sd(values: List[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return float(np.std(np.asarray(values, dtype=np.float64), ddof=1))


def sha256_texts(values: List[str]) -> str:
    h = hashlib.sha256()
    for x in values:
        h.update(str(x).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def metrics_from_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }


# =============================================================================
# Arguments
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Frozen multi-backbone B-cell retrieval-transfer audit.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    p.add_argument(
        "--stage",
        choices=["preflight", "cache", "evaluate", "summarize", "all"],
        default="all",
    )

    p.add_argument("--data_path", type=Path, default=DEFAULT_DATA_PATH)
    p.add_argument("--baseline_root", type=Path, default=DEFAULT_BASELINE_ROOT)
    p.add_argument("--reference_root", type=Path, default=DEFAULT_REFERENCE_ROOT)
    p.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)

    p.add_argument(
        "--models",
        type=str,
        default="esm2,ablang,antiberty,reference",
        help="Comma-separated subset of: esm2,ablang,antiberty,reference",
    )

    p.add_argument(
        "--seeds",
        type=str,
        default="42,888,2026",
    )

    p.add_argument(
        "--max_distance",
        type=int,
        default=DEFAULT_MAX_DISTANCE,
        help="Frozen Levenshtein gate d* <= max_distance.",
    )

    p.add_argument(
        "--workers",
        type=int,
        default=-1,
        help="RapidFuzz cdist workers; -1 uses all CPU cores.",
    )

    p.add_argument(
        "--query_batch_size",
        type=int,
        default=128,
        help="Number of same-length test queries processed per cdist batch.",
    )

    p.add_argument(
        "--force_rebuild_cache",
        action="store_true",
    )

    p.add_argument(
        "--antiberty_expected_after",
        type=float,
        default=0.3421,
        help="Published/current-paper AntiBERTy+retrieval mean ACC; audit only.",
    )

    p.add_argument(
        "--antiberty_tolerance",
        type=float,
        default=0.0015,
        help="Warning tolerance for reproducing the current AntiBERTy transfer result.",
    )

    return p.parse_args()


# =============================================================================
# Data
# =============================================================================

def load_frozen_data(data_path: Path):
    ds = load_from_disk(str(data_path))

    for split, expected in EXPECTED_COUNTS.items():
        if split not in ds:
            raise RuntimeError(f"Missing split {split!r} in {data_path}")
        if len(ds[split]) != expected:
            raise RuntimeError(
                f"Unexpected {split} size: {len(ds[split])}; expected {expected}"
            )

    def unpack(split):
        rows = ds[split]
        seq = [normalize_sequence(x) for x in rows["sequence"]]
        labels = np.asarray(rows["label"], dtype=np.int64)

        if "sample_id" in rows.column_names:
            ids = [str(x) for x in rows["sample_id"]]
        else:
            ids = [f"{split}_{i}" for i in range(len(rows))]

        return seq, labels, ids

    train_seq, train_y, train_ids = unpack("train")
    val_seq, val_y, val_ids = unpack("validation")
    test_seq, test_y, test_ids = unpack("test")

    if not np.all((0 <= train_y) & (train_y < NUM_CLASSES)):
        raise RuntimeError("TRAIN labels are not in 0..5.")
    if not np.all((0 <= test_y) & (test_y < NUM_CLASSES)):
        raise RuntimeError("TEST labels are not in 0..5.")

    if len(set(test_ids)) != len(test_ids):
        raise RuntimeError("Duplicate TEST sample_id values detected.")

    return {
        "train_seq": train_seq,
        "train_y": train_y,
        "train_ids": train_ids,
        "val_seq": val_seq,
        "val_y": val_y,
        "val_ids": val_ids,
        "test_seq": test_seq,
        "test_y": test_y,
        "test_ids": test_ids,
    }


# =============================================================================
# Existing prediction artifacts
# =============================================================================

def prediction_path(
    model_key: str,
    seed: int,
    baseline_root: Path,
    reference_root: Path,
) -> Path:
    if model_key == "reference":
        return (
            reference_root
            / f"seed{seed}"
            / "final_test_predictions.csv"
        )

    return (
        baseline_root
        / MODEL_DIRS[model_key]
        / f"seed{seed}"
        / "final_test_predictions.csv"
    )


def read_prediction_csv(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)

    rows = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        required = {"sample_id", "label", "prediction"}
        missing = required - set(r.fieldnames or [])
        if missing:
            raise RuntimeError(f"{path}: missing columns {sorted(missing)}")

        for row in r:
            rows.append(
                {
                    "sample_id": str(row["sample_id"]),
                    "label": int(row["label"]),
                    "prediction": int(row["prediction"]),
                    **{
                        f"prob_{c}": float(row[f"prob_{c}"])
                        for c in range(NUM_CLASSES)
                        if f"prob_{c}" in row
                    },
                }
            )

    return rows


def align_predictions_to_test(rows, test_ids, test_y):
    by_id = {}
    for row in rows:
        sid = row["sample_id"]
        if sid in by_id:
            raise RuntimeError(f"Duplicate prediction sample_id: {sid}")
        by_id[sid] = row

    missing = [sid for sid in test_ids if sid not in by_id]
    extra = [sid for sid in by_id if sid not in set(test_ids)]

    if missing:
        raise RuntimeError(
            f"Prediction file missing {len(missing)} TEST samples; first={missing[:3]}"
        )
    if extra:
        raise RuntimeError(
            f"Prediction file has {len(extra)} unexpected samples; first={extra[:3]}"
        )

    pred = np.asarray([by_id[sid]["prediction"] for sid in test_ids], dtype=np.int64)
    labels = np.asarray([by_id[sid]["label"] for sid in test_ids], dtype=np.int64)

    if not np.array_equal(labels, test_y):
        idx = np.where(labels != test_y)[0]
        raise RuntimeError(
            f"Prediction labels disagree with frozen TEST dataset at {len(idx)} rows; "
            f"first indices={idx[:5].tolist()}"
        )

    probs = None
    if all(all(f"prob_{c}" in by_id[sid] for c in range(NUM_CLASSES)) for sid in test_ids):
        probs = np.asarray(
            [
                [by_id[sid][f"prob_{c}"] for c in range(NUM_CLASSES)]
                for sid in test_ids
            ],
            dtype=np.float64,
        )

    return pred, probs


# =============================================================================
# Frozen retrieval cache
# =============================================================================

def cache_paths(output_dir: Path):
    return (
        output_dir / "frozen_retrieval_cache.npz",
        output_dir / "frozen_retrieval_cache_meta.json",
    )


def build_retrieval_cache(args, data):
    cache_npz, cache_meta = cache_paths(args.output_dir)

    if cache_npz.is_file() and cache_meta.is_file() and not args.force_rebuild_cache:
        print(f"[cache] Reusing existing cache: {cache_npz}")
        return

    train_seq = data["train_seq"]
    train_y = data["train_y"]
    test_seq = data["test_seq"]
    test_y = data["test_y"]
    test_ids = data["test_ids"]

    max_d = int(args.max_distance)
    if max_d < 0:
        raise ValueError("--max_distance must be >= 0")

    print("=" * 110)
    print("BUILD FROZEN RETRIEVAL CACHE")
    print("=" * 110)
    print(f"TRAIN memory   : {len(train_seq):,}")
    print(f"TEST queries   : {len(test_seq):,}")
    print(f"Levenshtein    : strict nearest-distance set")
    print(f"Frozen gate    : d* <= {max_d} AND nearest labels unanimous")
    print(f"Workers        : {args.workers}")
    print(f"Query batch    : {args.query_batch_size}")
    print("=" * 110)

    # Group TRAIN rows by sequence length.
    train_by_len: Dict[int, List[int]] = defaultdict(list)
    for i, s in enumerate(train_seq):
        train_by_len[len(s)].append(i)

    # Group TEST rows by sequence length.
    test_by_len: Dict[int, List[int]] = defaultdict(list)
    for i, s in enumerate(test_seq):
        test_by_len[len(s)].append(i)

    n_test = len(test_seq)

    min_distance = np.full(n_test, max_d + 1, dtype=np.int16)
    nearest_count = np.zeros(n_test, dtype=np.int32)
    unanimous = np.zeros(n_test, dtype=np.bool_)
    memory_label = np.full(n_test, -1, dtype=np.int16)
    gate_active = np.zeros(n_test, dtype=np.bool_)

    sorted_lengths = sorted(test_by_len)

    for li, qlen in enumerate(sorted_lengths, 1):
        q_indices_all = test_by_len[qlen]

        candidate_indices = []
        for L in range(qlen - max_d, qlen + max_d + 1):
            candidate_indices.extend(train_by_len.get(L, []))

        if not candidate_indices:
            print(
                f"[cache] length={qlen}: queries={len(q_indices_all)} "
                f"candidates=0 -> no active retrieval"
            )
            continue

        cand_idx = np.asarray(candidate_indices, dtype=np.int64)
        cand_seq = [train_seq[i] for i in candidate_indices]
        cand_y = train_y[cand_idx]

        print(
            f"[cache] length={qlen:3d} "
            f"queries={len(q_indices_all):4d} "
            f"candidates={len(candidate_indices):6d} "
            f"({li}/{len(sorted_lengths)})"
        )

        for start in range(0, len(q_indices_all), args.query_batch_size):
            q_idx = q_indices_all[start:start + args.query_batch_size]
            q_seq = [test_seq[i] for i in q_idx]

            # For a distance scorer, values > score_cutoff are returned above the cutoff
            # and therefore never activate the frozen d*<=max_d gate.
            dmat = process.cdist(
                q_seq,
                cand_seq,
                scorer=Levenshtein.distance,
                score_cutoff=max_d,
                dtype=np.int16,
                workers=args.workers,
            )

            dmat = np.asarray(dmat)

            for local_i, global_i in enumerate(q_idx):
                row = dmat[local_i]
                dstar = int(row.min())

                if dstar > max_d:
                    continue

                mask = (row == dstar)
                labels = cand_y[mask]

                if labels.size == 0:
                    raise RuntimeError(
                        f"Internal error: d*={dstar} but no nearest candidates."
                    )

                min_distance[global_i] = dstar
                nearest_count[global_i] = int(labels.size)

                u = bool(np.all(labels == labels[0]))
                unanimous[global_i] = u

                if u:
                    memory_label[global_i] = int(labels[0])
                    gate_active[global_i] = True

    # Scientific sanity checks.
    if np.any(gate_active & (min_distance > max_d)):
        raise RuntimeError("Gate active for query with distance above frozen threshold.")
    if np.any(gate_active & (~unanimous)):
        raise RuntimeError("Gate active for non-unanimous nearest set.")
    if np.any(gate_active & (memory_label < 0)):
        raise RuntimeError("Gate active without memory label.")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        cache_npz,
        sample_id=np.asarray(test_ids, dtype=str),
        y_true=test_y.astype(np.int16),
        min_distance=min_distance,
        nearest_count=nearest_count,
        unanimous=unanimous,
        memory_label=memory_label,
        gate_active=gate_active,
    )

    active = int(gate_active.sum())
    memory_correct = int(
        np.sum(gate_active & (memory_label.astype(np.int64) == test_y))
    )

    meta = {
        "experiment": "bcell_independent_multibackbone_transfer_v1",
        "retrieval_component": {
            "memory": "TRAIN only",
            "relation": "whole-sequence Levenshtein distance",
            "selection": "strict nearest-distance set",
            "max_distance": max_d,
            "consumer": "override only if nearest labels unanimous",
            "backbone_specific_tuning": False,
            "test_tuning": False,
        },
        "data": {
            "data_path": str(args.data_path),
            "train_n": len(train_seq),
            "validation_n": len(data["val_seq"]),
            "test_n": len(test_seq),
            "train_sequence_sha256": sha256_texts(train_seq),
            "test_sequence_sha256": sha256_texts(test_seq),
            "test_sample_id_sha256": sha256_texts(test_ids),
        },
        "cache": {
            "active_n": active,
            "coverage": active / n_test,
            "memory_correct_active_n": memory_correct,
            "memory_accuracy_on_active": (
                memory_correct / active if active else None
            ),
        },
    }

    json_dump(meta, cache_meta)

    print("\nCACHE COMPLETE")
    print(f"Saved : {cache_npz}")
    print(f"Active: {active}/{n_test} ({active/n_test:.3%})")
    if active:
        print(f"Memory ACC on active queries: {memory_correct/active:.6f}")


def load_retrieval_cache(args, data):
    cache_npz, cache_meta = cache_paths(args.output_dir)

    if not cache_npz.is_file() or not cache_meta.is_file():
        raise FileNotFoundError(
            "Frozen retrieval cache missing. Run --stage cache first."
        )

    z = np.load(cache_npz, allow_pickle=False)

    cache_ids = [str(x) for x in z["sample_id"].tolist()]
    if cache_ids != data["test_ids"]:
        raise RuntimeError(
            "Frozen retrieval cache TEST sample order does not match current dataset."
        )

    if not np.array_equal(z["y_true"].astype(np.int64), data["test_y"]):
        raise RuntimeError("Frozen retrieval cache labels do not match TEST dataset.")

    return {
        "sample_id": cache_ids,
        "y_true": z["y_true"].astype(np.int64),
        "min_distance": z["min_distance"].astype(np.int64),
        "nearest_count": z["nearest_count"].astype(np.int64),
        "unanimous": z["unanimous"].astype(bool),
        "memory_label": z["memory_label"].astype(np.int64),
        "gate_active": z["gate_active"].astype(bool),
    }


# =============================================================================
# Predictor transfer evaluation
# =============================================================================

def evaluate_one(
    model_key: str,
    seed: int,
    args,
    data,
    cache,
):
    path = prediction_path(
        model_key,
        seed,
        args.baseline_root,
        args.reference_root,
    )

    rows = read_prediction_csv(path)
    base_pred, probs = align_predictions_to_test(
        rows,
        data["test_ids"],
        data["test_y"],
    )

    y = data["test_y"]
    active = cache["gate_active"]
    mem = cache["memory_label"]

    final_pred = base_pred.copy()
    final_pred[active] = mem[active]

    base_metrics = metrics_from_predictions(y, base_pred)
    final_metrics = metrics_from_predictions(y, final_pred)

    base_correct = (base_pred == y)
    final_correct = (final_pred == y)

    rescued = (~base_correct) & final_correct
    harmed = base_correct & (~final_correct)
    changed = (final_pred != base_pred)

    audit = {
        "test_n": int(len(y)),
        "gate_active_n": int(active.sum()),
        "gate_coverage": float(active.mean()),
        "prediction_changed_n": int(changed.sum()),
        "prediction_changed_fraction": float(changed.mean()),
        "rescued_n": int(rescued.sum()),
        "harmed_n": int(harmed.sum()),
        "net_corrected_n": int(rescued.sum() - harmed.sum()),
        "delta_accuracy_from_counts": float(
            (rescued.sum() - harmed.sum()) / len(y)
        ),
        "memory_correct_on_active_n": int(
            np.sum(active & (mem == y))
        ),
        "memory_accuracy_on_active": float(
            np.mean(mem[active] == y[active])
        ) if np.any(active) else None,
    }

    delta = {
        k: float(final_metrics[k] - base_metrics[k])
        for k in base_metrics
    }

    result = {
        "model_key": model_key,
        "model": MODEL_DISPLAY[model_key],
        "seed": seed,
        "prediction_file": str(path),
        "base_metrics": base_metrics,
        "retrieval_metrics": final_metrics,
        "delta": delta,
        "audit": audit,
    }

    out_dir = args.output_dir / model_key / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    json_dump(result, out_dir / "result.json")

    out_csv = out_dir / "corrected_test_predictions.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "sample_id",
            "label",
            "baseline_prediction",
            "gate_active",
            "min_distance",
            "nearest_count",
            "memory_label",
            "final_prediction",
            "changed",
            "rescued",
            "harmed",
        ] + [f"prob_{c}" for c in range(NUM_CLASSES)]

        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()

        for i, sid in enumerate(data["test_ids"]):
            row = {
                "sample_id": sid,
                "label": int(y[i]),
                "baseline_prediction": int(base_pred[i]),
                "gate_active": int(active[i]),
                "min_distance": int(cache["min_distance"][i]),
                "nearest_count": int(cache["nearest_count"][i]),
                "memory_label": int(mem[i]),
                "final_prediction": int(final_pred[i]),
                "changed": int(changed[i]),
                "rescued": int(rescued[i]),
                "harmed": int(harmed[i]),
            }

            if probs is not None:
                for c in range(NUM_CLASSES):
                    row[f"prob_{c}"] = float(probs[i, c])
            else:
                for c in range(NUM_CLASSES):
                    row[f"prob_{c}"] = ""

            w.writerow(row)

    print(
        f"{MODEL_DISPLAY[model_key]:24s} seed={seed:4d} | "
        f"ACC {base_metrics['accuracy']:.6f} -> "
        f"{final_metrics['accuracy']:.6f} | "
        f"Δ={delta['accuracy']:+.6f} | "
        f"rescue={audit['rescued_n']:3d} harm={audit['harmed_n']:3d}"
    )

    return result


# =============================================================================
# Preflight
# =============================================================================

def run_preflight(args):
    models = parse_csv_list(args.models)
    seeds = parse_int_list(args.seeds)

    unknown = [m for m in models if m not in MODEL_DIRS]
    if unknown:
        raise ValueError(f"Unknown model(s): {unknown}")

    data = load_frozen_data(args.data_path)

    print("=" * 110)
    print("B-CELL INDEPENDENT MULTI-BACKBONE TRANSFER — PREFLIGHT")
    print("=" * 110)
    print(f"Data             : {args.data_path}")
    print(f"TRAIN / VAL / TEST: "
          f"{len(data['train_seq'])} / {len(data['val_seq'])} / {len(data['test_seq'])}")
    print(f"Frozen d* gate   : <= {args.max_distance}")
    print(f"Models           : {models}")
    print(f"Seeds            : {seeds}")
    print("-" * 110)

    missing = []
    for model in models:
        for seed in seeds:
            p = prediction_path(
                model,
                seed,
                args.baseline_root,
                args.reference_root,
            )
            ok = p.is_file()
            print(f"{'PASS' if ok else 'MISS'}  {model:10s} seed={seed}: {p}")
            if not ok:
                missing.append(str(p))

    print("-" * 110)

    if missing:
        print(f"Missing prediction files: {len(missing)}")
        raise FileNotFoundError("\n".join(missing))

    # Validate every file against TEST sample IDs and labels now.
    for model in models:
        for seed in seeds:
            rows = read_prediction_csv(
                prediction_path(
                    model,
                    seed,
                    args.baseline_root,
                    args.reference_root,
                )
            )
            align_predictions_to_test(
                rows,
                data["test_ids"],
                data["test_y"],
            )

    print("Prediction alignment: PASS")
    print("No training required.")
    print("=" * 110)


# =============================================================================
# Evaluate
# =============================================================================

def run_evaluate(args):
    models = parse_csv_list(args.models)
    seeds = parse_int_list(args.seeds)

    data = load_frozen_data(args.data_path)
    cache = load_retrieval_cache(args, data)

    print("=" * 110)
    print("FROZEN MULTI-BACKBONE TRANSFER EVALUATION")
    print("=" * 110)
    print(
        "Same retrieval cache / same gate / same memory label for every model and seed."
    )
    print("=" * 110)

    all_results = []

    for model in models:
        for seed in seeds:
            all_results.append(
                evaluate_one(
                    model,
                    seed,
                    args,
                    data,
                    cache,
                )
            )

    json_dump(
        {
            "experiment": "bcell_independent_multibackbone_transfer_v1",
            "models": models,
            "seeds": seeds,
            "max_distance": args.max_distance,
            "results": all_results,
        },
        args.output_dir / "all_seed_results.json",
    )


# =============================================================================
# Summarize
# =============================================================================

def run_summarize(args):
    models = parse_csv_list(args.models)
    seeds = parse_int_list(args.seeds)

    rows = []
    payload = {
        "experiment": "bcell_independent_multibackbone_transfer_v1",
        "primary_metric": "accuracy",
        "seeds": seeds,
        "frozen_retrieval": {
            "whole_sequence_relation": "Levenshtein",
            "selection": "strict nearest-distance set",
            "max_distance": args.max_distance,
            "unanimity_required": True,
            "backbone_specific_retuning": False,
        },
        "models": {},
    }

    print("=" * 132)
    print("B-CELL INDEPENDENT MULTI-BACKBONE TRANSFER — SUMMARY")
    print("=" * 132)
    print(
        f"{'Predictor':24s} | {'Base ACC':>18s} | {'+Retrieval ACC':>18s} | "
        f"{'Delta':>18s} | {'Positive':>8s} | {'Rescue/Harm':>14s}"
    )
    print("-" * 132)

    for model in models:
        results = []

        for seed in seeds:
            path = args.output_dir / model / f"seed{seed}" / "result.json"
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing {path}; run --stage evaluate first."
                )
            with open(path, "r", encoding="utf-8") as f:
                results.append(json.load(f))

        base_acc = [x["base_metrics"]["accuracy"] for x in results]
        retr_acc = [x["retrieval_metrics"]["accuracy"] for x in results]
        deltas = [x["delta"]["accuracy"] for x in results]

        base_mean, base_sd = float(np.mean(base_acc)), sample_sd(base_acc)
        retr_mean, retr_sd = float(np.mean(retr_acc)), sample_sd(retr_acc)
        delta_mean, delta_sd = float(np.mean(deltas)), sample_sd(deltas)

        positive = sum(x > 0 for x in deltas)
        zero = sum(abs(x) < 1e-15 for x in deltas)
        negative = sum(x < 0 for x in deltas)

        rescued = [x["audit"]["rescued_n"] for x in results]
        harmed = [x["audit"]["harmed_n"] for x in results]

        model_summary = {
            "display_name": MODEL_DISPLAY[model],
            "base_accuracy": {
                "mean": base_mean,
                "sd": base_sd,
                "per_seed": dict(zip(map(str, seeds), base_acc)),
            },
            "retrieval_accuracy": {
                "mean": retr_mean,
                "sd": retr_sd,
                "per_seed": dict(zip(map(str, seeds), retr_acc)),
            },
            "delta_accuracy": {
                "mean": delta_mean,
                "sd": delta_sd,
                "per_seed": dict(zip(map(str, seeds), deltas)),
            },
            "direction": {
                "positive": positive,
                "zero": zero,
                "negative": negative,
            },
            "rescue_harm": {
                "rescued_per_seed": dict(zip(map(str, seeds), rescued)),
                "harmed_per_seed": dict(zip(map(str, seeds), harmed)),
            },
        }

        payload["models"][model] = model_summary

        rows.append({
            "model": model,
            "display_name": MODEL_DISPLAY[model],
            "base_acc_mean": base_mean,
            "base_acc_sd": base_sd,
            "retrieval_acc_mean": retr_mean,
            "retrieval_acc_sd": retr_sd,
            "delta_acc_mean": delta_mean,
            "delta_acc_sd": delta_sd,
            "positive_seeds": positive,
            "zero_seeds": zero,
            "negative_seeds": negative,
            "rescued_mean": float(np.mean(rescued)),
            "harmed_mean": float(np.mean(harmed)),
        })

        print(
            f"{MODEL_DISPLAY[model]:24s} | "
            f"{base_mean:.6f} ± {base_sd:.6f} | "
            f"{retr_mean:.6f} ± {retr_sd:.6f} | "
            f"{delta_mean:+.6f} ± {delta_sd:.6f} | "
            f"{positive}/{len(seeds):<5d} | "
            f"{np.mean(rescued):5.1f}/{np.mean(harmed):5.1f}"
        )

    print("=" * 132)

    # Cross-backbone claim audit.
    alternative_models = [m for m in ("esm2", "ablang", "antiberty") if m in payload["models"]]
    if alternative_models:
        alt_positive_all = all(
            payload["models"][m]["delta_accuracy"]["mean"] > 0
            for m in alternative_models
        )
        alt_all_seeds_positive = all(
            payload["models"][m]["direction"]["positive"] == len(seeds)
            for m in alternative_models
        )
    else:
        alt_positive_all = False
        alt_all_seeds_positive = False

    payload["claim_audit"] = {
        "alternative_predictors_evaluated": alternative_models,
        "all_alternative_predictor_mean_deltas_positive": alt_positive_all,
        "all_alternative_predictor_seed_deltas_positive": alt_all_seeds_positive,
        "allowed_claim_if_all_positive": (
            "The same frozen retrieval component improved multiple alternative predictors, "
            "indicating that its benefit is not specific to the main reference predictor."
        ),
        "disallowed_claim": (
            "RetriAntibody is backbone-independent / model-agnostic."
        ),
    }

    # AntiBERTy regression check against the currently reported transfer result.
    if "antiberty" in payload["models"]:
        observed = payload["models"]["antiberty"]["retrieval_accuracy"]["mean"]
        diff = abs(observed - float(args.antiberty_expected_after))
        status = "PASS" if diff <= args.antiberty_tolerance else "WARN"
        payload["antiberty_regression_check"] = {
            "expected_mean": float(args.antiberty_expected_after),
            "observed_mean": observed,
            "absolute_difference": diff,
            "tolerance": float(args.antiberty_tolerance),
            "status": status,
        }
        print(
            f"AntiBERTy regression check: {status} | "
            f"observed={observed:.6f}, expected≈{args.antiberty_expected_after:.6f}, "
            f"|diff|={diff:.6f}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    with open(
        args.output_dir / "summary.csv",
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        fieldnames = list(rows[0].keys()) if rows else []
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if fieldnames:
            w.writeheader()
            w.writerows(rows)

    json_dump(payload, args.output_dir / "summary.json")

    print(f"Saved: {args.output_dir / 'summary.csv'}")
    print(f"Saved: {args.output_dir / 'summary.json'}")


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()
    args.data_path = args.data_path.expanduser().resolve()
    args.baseline_root = args.baseline_root.expanduser().resolve()
    args.reference_root = args.reference_root.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()

    if args.stage in ("preflight", "all"):
        run_preflight(args)

    if args.stage in ("cache", "all"):
        data = load_frozen_data(args.data_path)
        build_retrieval_cache(args, data)

    if args.stage in ("evaluate", "all"):
        run_evaluate(args)

    if args.stage in ("summarize", "all"):
        run_summarize(args)


if __name__ == "__main__":
    main()
