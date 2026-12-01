#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Cross-predictor transfer for paratope prediction.

The frozen residue-level retrieval evidence used by RetriAntibody is applied
to ESM2-650M, AbLang-H, and AntiBERTy predictions on the external test set.

The same fold-specific retrieval memory, representation, K, temperature,
and fusion weight are used for all predictors. No predictor-specific
retrieval retraining or retuning is performed.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from datasets import Dataset, load_from_disk
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)


# =============================================================================
# Frozen defaults
# =============================================================================

ROOT = Path("/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM")

DEFAULT_BASELINE_DATA_ROOT = (
    ROOT
    / "QAs"
    / "atue_paratope_reproducible_baselines_v2"
)

DEFAULT_CANONICAL_SFT_DATA_ROOT = (
    ROOT
    / "QAs"
    / "stage2_sft_paratope_10holdout_seed888_clean"
)

DEFAULT_REFERENCE_MODEL_ROOT = (
    ROOT
    / "trained_models"
    / "SFT"
    / "sft_paratope_clean_seed888"
)

DEFAULT_REPRO_BASE = (
    ROOT
    / "trained_models"
    / "reproducible_baselines"
)

DEFAULT_OUTPUT_ROOT = (
    ROOT
    / "analysis"
    / "paratope_external_multibackbone_transfer_v1"
)

DEFAULT_QWEN = Path(
    "/HARD-DATA/GPJ/LLMModels/models/Qwen/Qwen3-0.6B"
)

DEFAULT_ESM = Path(
    "/HARD-DATA/GPJ/LLMModels/models/facebook/esm2_t33_650M_UR50D"
)

DEFAULT_MLP = Path(
    "/HARD-DATA/GPJ/AIDD_4_immune/ImuneLLM_V1/"
    "trained_models/Pretrain/pretrained717/stage1_projector_weights.pt"
)

# Exact frozen Paratope residue-memory protocol.
K_RES = 32
TEMPERATURE = 0.07
ALPHA = 0.5
FIXED_THRESHOLD = 0.5

FOLDS = tuple(range(10))
MODELS = ("esm2", "ablang", "antiberty")

DISPLAY = {
    "esm2": "ESM2-650M",
    "ablang": "AbLang-H",
    "antiberty": "AntiBERTy",
}

# Current manuscript/reference values, used ONLY as regression diagnostics.
EXPECTED_BASE_AUC = {
    "esm2": 0.7403877451,
    "ablang": 0.7205,
    "antiberty": 0.7142,
}

EXPECTED_EXTERNAL_CDRS = 1188
EXPECTED_TRAIN_CDRS = 1495
EXPECTED_VALID_CDRS = 167


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Frozen Paratope external multi-backbone retrieval-transfer audit.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    p.add_argument(
        "--stage",
        choices=["preflight", "cache", "evaluate", "summarize", "all"],
        default="preflight",
    )
    p.add_argument(
        "--folds",
        default="0,1,2,3,4,5,6,7,8,9",
        help="Comma-separated folds for cache construction/evaluation.",
    )
    p.add_argument(
        "--models",
        default="esm2,ablang,antiberty",
        help="Comma-separated subset of esm2,ablang,antiberty.",
    )

    p.add_argument("--baseline_data_root", type=Path, default=DEFAULT_BASELINE_DATA_ROOT)
    p.add_argument("--canonical_sft_data_root", type=Path, default=DEFAULT_CANONICAL_SFT_DATA_ROOT)
    p.add_argument("--reference_model_root", type=Path, default=DEFAULT_REFERENCE_MODEL_ROOT)
    p.add_argument("--repro_base", type=Path, default=DEFAULT_REPRO_BASE)
    p.add_argument("--output_root", type=Path, default=DEFAULT_OUTPUT_ROOT)

    # Optional explicit baseline roots.
    p.add_argument("--esm2_root", type=Path, default=None)
    p.add_argument("--ablang_root", type=Path, default=None)
    p.add_argument("--antiberty_root", type=Path, default=None)

    # Existing RetriAntibody Paratope helper implementation.
    p.add_argument(
        "--rag_script",
        type=Path,
        default=None,
        help="Path to infer_paratope_testtime_rag.py; auto-discovered if omitted.",
    )

    p.add_argument("--qwen_path", type=Path, default=DEFAULT_QWEN)
    p.add_argument("--esm_path", type=Path, default=DEFAULT_ESM)
    p.add_argument("--mlp_ckpt", type=Path, default=DEFAULT_MLP)

    # Must match frozen Paratope SFT.
    p.add_argument("--lora_r", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)

    p.add_argument("--device", default="cuda:0")
    p.add_argument("--embed_batch_size", type=int, default=256)
    p.add_argument("--query_batch_size", type=int, default=512)

    p.add_argument(
        "--force_rebuild_cache",
        action="store_true",
    )

    p.add_argument(
        "--base_auc_tolerance",
        type=float,
        default=0.003,
        help=(
            "Diagnostic tolerance for baseline aggregate AUC reproduction. "
            "No scientific parameter is changed if this warns."
        ),
    )

    return p.parse_args()


# =============================================================================
# Basic helpers
# =============================================================================

def parse_ints(text: str) -> List[int]:
    out = [int(x.strip()) for x in str(text).split(",") if x.strip()]
    if not out:
        raise ValueError("No folds requested.")
    if len(set(out)) != len(out):
        raise ValueError(f"Duplicate folds: {out}")
    if any(x not in FOLDS for x in out):
        raise ValueError(f"Folds must be 0..9; got {out}")
    return out


def parse_models(text: str) -> List[str]:
    out = [x.strip().lower() for x in str(text).split(",") if x.strip()]
    if not out:
        raise ValueError("No models requested.")
    bad = [x for x in out if x not in MODELS]
    if bad:
        raise ValueError(f"Unknown model(s): {bad}")
    if len(set(out)) != len(out):
        raise ValueError(f"Duplicate models: {out}")
    return out


def read_jsonl(path: Path) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception as e:
                raise RuntimeError(f"Bad JSON {path}:{line_no}: {e}") from e
    return rows


def dump_json(obj, path: Path):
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
        if isinstance(x, np.integer):
            return int(x)
        if isinstance(x, np.floating):
            return float(x) if np.isfinite(x) else None
        if isinstance(x, np.bool_):
            return bool(x)
        return x

    with open(path, "w", encoding="utf-8") as f:
        json.dump(cv(obj), f, indent=2, ensure_ascii=False)


def sample_sd(values: Sequence[float]) -> float:
    x = np.asarray(values, dtype=np.float64)
    return float(np.std(x, ddof=1)) if len(x) > 1 else 0.0


def logit_np(p):
    p = np.asarray(p, dtype=np.float64)
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p) - np.log1p(-p)


def sigmoid_np(z):
    z = np.asarray(z, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def metrics(y, p) -> Dict[str, float]:
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    pred = (p >= FIXED_THRESHOLD).astype(np.int64)

    return {
        "ROC_AUC": float(roc_auc_score(y, p)),
        "PR_AUC": float(average_precision_score(y, p)),
        "MCC": float(matthews_corrcoef(y, pred)),
        "F1": float(f1_score(y, pred, zero_division=0)),
        "ACC": float(accuracy_score(y, pred)),
    }


def hash_records(values: Iterable[str]) -> str:
    h = hashlib.sha256()
    for v in values:
        h.update(str(v).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


# =============================================================================
# Paratope row normalization / protocol audits
# =============================================================================

def normalize_baseline_row(row: dict, where: str) -> dict:
    required = {
        "sample_id",
        "sequence",
        "cdr_sequence",
        "cdr_start",
        "cdr_end",
        "cdr_label",
        "token_labels",
        "cdr_type",
    }
    missing = required - set(row)
    if missing:
        raise RuntimeError(f"{where}: missing fields {sorted(missing)}")

    seq = "".join(str(row["sequence"]).split()).upper()
    cdr = "".join(str(row["cdr_sequence"]).split()).upper()
    start = int(row["cdr_start"])
    end = int(row["cdr_end"])
    cdr_label = [int(x) for x in row["cdr_label"]]
    token_labels = [int(x) for x in row["token_labels"]]

    if not (0 <= start < end <= len(seq)):
        raise RuntimeError(f"{where}: invalid CDR span [{start},{end}) / len={len(seq)}")
    if seq[start:end] != cdr:
        raise RuntimeError(f"{where}: full-sequence/CDR span mismatch")
    if len(cdr) != len(cdr_label):
        raise RuntimeError(f"{where}: CDR/label length mismatch")
    if len(token_labels) != len(seq):
        raise RuntimeError(f"{where}: token_labels/full sequence mismatch")
    if token_labels[start:end] != cdr_label:
        raise RuntimeError(f"{where}: token_labels CDR slice != cdr_label")
    if any(x not in (0, 1) for x in cdr_label):
        raise RuntimeError(f"{where}: non-binary CDR label")

    return {
        **row,
        "sample_id": str(row["sample_id"]),
        "sequence": seq,
        "cdr_sequence": cdr,
        "cdr_start": start,
        "cdr_end": end,
        "cdr_label": cdr_label,
        "token_labels": token_labels,
        "cdr_type": str(row["cdr_type"]),
    }


def load_fold_jsonl(data_root: Path, fold: int):
    fold_dir = data_root / f"fold_{fold}"
    paths = {
        "train": fold_dir / "train.jsonl",
        "valid": fold_dir / "valid.jsonl",
        "external": fold_dir / "external.jsonl",
    }
    for p in paths.values():
        if not p.is_file():
            raise FileNotFoundError(p)

    out = {}
    for split, path in paths.items():
        rows = [
            normalize_baseline_row(r, f"fold{fold}/{split}[{i}]")
            for i, r in enumerate(read_jsonl(path))
        ]
        out[split] = rows

    if len(out["train"]) != EXPECTED_TRAIN_CDRS:
        raise RuntimeError(
            f"fold{fold}: expected {EXPECTED_TRAIN_CDRS} TRAIN CDRs, "
            f"found {len(out['train'])}"
        )
    if len(out["valid"]) != EXPECTED_VALID_CDRS:
        raise RuntimeError(
            f"fold{fold}: expected {EXPECTED_VALID_CDRS} VALID CDRs, "
            f"found {len(out['valid'])}"
        )
    if len(out["external"]) != EXPECTED_EXTERNAL_CDRS:
        raise RuntimeError(
            f"fold{fold}: expected {EXPECTED_EXTERNAL_CDRS} EXTERNAL CDRs, "
            f"found {len(out['external'])}"
        )

    return out


def to_cdr_dataset(rows: Sequence[dict]) -> Dataset:
    """
    Construct the exact input shape required by the existing Paratope
    residue-embedding helper: one CDR sequence and one binary label per residue.
    """
    return Dataset.from_dict(
        {
            "sample_id": [str(r["sample_id"]) for r in rows],
            "sequence": [r["cdr_sequence"] for r in rows],
            "label": [r["cdr_label"] for r in rows],
            "cdr_type": [str(r["cdr_type"]) for r in rows],
        }
    )


def residue_keys(rows: Sequence[dict]) -> Tuple[List[str], np.ndarray, List[str]]:
    keys = []
    labels = []
    aas = []

    for r in rows:
        sid = str(r["sample_id"])
        cdr = r["cdr_sequence"]
        lab = r["cdr_label"]

        for offset, (aa, y) in enumerate(zip(cdr, lab)):
            keys.append(f"{sid}::{offset}")
            labels.append(int(y))
            aas.append(str(aa))

    if len(set(keys)) != len(keys):
        dup = [k for k, c in Counter(keys).items() if c > 1][:10]
        raise RuntimeError(f"Duplicate external residue keys: {dup}")

    return keys, np.asarray(labels, dtype=np.int64), aas


def canonical_train_signature(ds_split) -> Counter:
    if "sequence" not in ds_split.column_names or "label" not in ds_split.column_names:
        raise RuntimeError(
            f"Canonical SFT dataset missing sequence/label columns: {ds_split.column_names}"
        )

    c = Counter()
    for seq, lab in zip(ds_split["sequence"], ds_split["label"]):
        s = "".join(str(seq).split()).upper()
        y = tuple(int(x) for x in lab)
        c[(s, y)] += 1
    return c


def baseline_train_signature(rows: Sequence[dict]) -> Counter:
    c = Counter()
    for r in rows:
        c[(r["cdr_sequence"], tuple(r["cdr_label"]))] += 1
    return c


def audit_canonical_train_match(
    canonical_root: Path,
    fold: int,
    baseline_train_rows: Sequence[dict],
):
    fold_path = canonical_root / f"fold_{fold}"
    if not fold_path.exists():
        raise FileNotFoundError(fold_path)

    ds = load_from_disk(str(fold_path))
    if "train" not in ds:
        raise RuntimeError(f"{fold_path}: missing train split")

    a = canonical_train_signature(ds["train"])
    b = baseline_train_signature(baseline_train_rows)

    if a != b:
        only_a = list((a - b).items())[:3]
        only_b = list((b - a).items())[:3]
        raise RuntimeError(
            f"fold{fold}: baseline TRAIN CDR population does not exactly match "
            f"canonical SFT TRAIN.\n"
            f"canonical-only examples={only_a}\n"
            f"baseline-only examples={only_b}"
        )

    return {
        "canonical_n": int(sum(a.values())),
        "baseline_n": int(sum(b.values())),
        "unique_signature_n": int(len(a)),
        "exact_multiset_match": True,
    }


# =============================================================================
# Baseline root discovery
# =============================================================================

MODEL_TOKENS = {
    "esm2": ("paratope", "esm"),
    "ablang": ("paratope", "ablang"),
    "antiberty": ("paratope", "antiberty"),
}


def root_has_all_predictions(root: Path) -> bool:
    return (
        root.is_dir()
        and all(
            (root / f"fold_{fold}" / "external_predictions.csv").is_file()
            for fold in FOLDS
        )
    )


def discover_model_root(
    model: str,
    explicit: Optional[Path],
    repro_base: Path,
) -> Path:
    if explicit is not None:
        explicit = explicit.expanduser().resolve()
        if not root_has_all_predictions(explicit):
            raise FileNotFoundError(
                f"Explicit {model} root does not contain all 10 "
                f"fold_X/external_predictions.csv files:\n{explicit}"
            )
        return explicit

    # Strong likely names first.
    likely = {
        "esm2": [
            repro_base / "paratope_esm2_v2",
            repro_base / "paratope_esm2_external_v2",
            repro_base / "paratope_esm2",
        ],
        "ablang": [
            repro_base / "paratope_ablang_v2",
            repro_base / "paratope_ablang_h_v2",
            repro_base / "paratope_ablang",
        ],
        "antiberty": [
            repro_base / "paratope_antiberty_v2",
            repro_base / "paratope_antiberty",
        ],
    }[model]

    good = [p.resolve() for p in likely if root_has_all_predictions(p)]
    if len(good) == 1:
        return good[0]

    # General discovery among immediate child directories.
    candidates = []
    if repro_base.is_dir():
        tokens = MODEL_TOKENS[model]
        for p in sorted(repro_base.iterdir()):
            name = p.name.lower()
            if all(tok in name for tok in tokens) and root_has_all_predictions(p):
                candidates.append(p.resolve())

    # Merge / deduplicate.
    all_good = []
    seen = set()
    for p in good + candidates:
        s = str(p)
        if s not in seen:
            seen.add(s)
            all_good.append(p)

    if len(all_good) == 1:
        return all_good[0]

    if not all_good:
        raise FileNotFoundError(
            f"Could not auto-discover a complete {model} Paratope baseline root "
            f"under:\n  {repro_base}\n"
            f"Pass --{model}_root explicitly."
        )

    raise RuntimeError(
        f"Multiple candidate roots found for {model}; choose explicitly with "
        f"--{model}_root:\n" + "\n".join(f"  {x}" for x in all_good)
    )


def resolve_model_roots(args, models: Sequence[str]) -> Dict[str, Path]:
    explicit = {
        "esm2": args.esm2_root,
        "ablang": args.ablang_root,
        "antiberty": args.antiberty_root,
    }
    return {
        m: discover_model_root(m, explicit[m], args.repro_base)
        for m in models
    }


# =============================================================================
# Baseline prediction loading / strict residue alignment
# =============================================================================

def read_external_predictions(path: Path) -> List[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)

    rows = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        fields = set(r.fieldnames or [])

        required = {"sample_id", "cdr_offset", "label", "prob"}
        missing = required - fields
        if missing:
            raise RuntimeError(
                f"{path}: missing required residue prediction columns "
                f"{sorted(missing)}; found={sorted(fields)}"
            )

        for i, row in enumerate(r):
            rec = {
                "sample_id": str(row["sample_id"]),
                "cdr_offset": int(row["cdr_offset"]),
                "label": int(row["label"]),
                "prob": float(row["prob"]),
            }
            if "aa" in row and row["aa"] not in (None, ""):
                rec["aa"] = str(row["aa"])
            rows.append(rec)

    return rows


def align_baseline_predictions(
    prediction_rows: Sequence[dict],
    expected_keys: Sequence[str],
    expected_y: np.ndarray,
    expected_aa: Sequence[str],
    where: str,
):
    by_key = {}

    for row in prediction_rows:
        key = f"{row['sample_id']}::{int(row['cdr_offset'])}"
        if key in by_key:
            raise RuntimeError(f"{where}: duplicate residue prediction key {key}")
        by_key[key] = row

    expected_set = set(expected_keys)
    missing = [k for k in expected_keys if k not in by_key]
    extra = [k for k in by_key if k not in expected_set]

    if missing:
        raise RuntimeError(
            f"{where}: missing {len(missing)} expected external residues; "
            f"first={missing[:5]}"
        )
    if extra:
        raise RuntimeError(
            f"{where}: contains {len(extra)} unexpected residues; "
            f"first={extra[:5]}"
        )

    y = np.asarray([by_key[k]["label"] for k in expected_keys], dtype=np.int64)
    p = np.asarray([by_key[k]["prob"] for k in expected_keys], dtype=np.float64)

    if not np.array_equal(y, expected_y):
        idx = np.flatnonzero(y != expected_y)
        raise RuntimeError(
            f"{where}: labels disagree with external JSONL at {len(idx)} residues; "
            f"first indices={idx[:10].tolist()}"
        )

    # AA check where prediction file contains it.
    for i, k in enumerate(expected_keys):
        if "aa" in by_key[k]:
            got = str(by_key[k]["aa"]).upper()
            exp = str(expected_aa[i]).upper()
            if got != exp:
                raise RuntimeError(
                    f"{where}: amino-acid mismatch at {k}: pred={got}, expected={exp}"
                )

    if np.any(~np.isfinite(p)) or np.any((p < 0.0) | (p > 1.0)):
        raise RuntimeError(f"{where}: invalid probabilities")

    return p


# =============================================================================
# Existing RAG helper import
# =============================================================================

def discover_rag_script(explicit: Optional[Path]) -> Path:
    if explicit is not None:
        p = explicit.expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(p)
        return p

    here = Path(__file__).resolve().parent
    candidates = [
        here / "infer_paratope_testtime_rag.py",
        ROOT / "scripts" / "infer_paratope_testtime_rag.py",
        ROOT / "scripts" / "seed888" / "infer_paratope_testtime_rag.py",
        ROOT / "scripts" / "Paratope" / "infer_paratope_testtime_rag.py",
        ROOT / "scripts" / "paratope" / "infer_paratope_testtime_rag.py",
    ]

    hits = [p.resolve() for p in candidates if p.is_file()]
    if not hits:
        raise FileNotFoundError(
            "Could not find infer_paratope_testtime_rag.py. "
            "Pass --rag_script explicitly."
        )

    return hits[0]


def load_rag_module(path: Path):
    path = path.resolve()
    sys.path.insert(0, str(path.parent))

    spec = importlib.util.spec_from_file_location(
        "paratope_rag_frozen_impl",
        str(path),
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    required = [
        "load_model",
        "extract_residue_embeddings",
        "retrieve_probability",
    ]
    missing = [x for x in required if not hasattr(module, x)]
    if missing:
        raise RuntimeError(
            f"{path}: missing required frozen helper(s): {missing}"
        )

    return module


# =============================================================================
# Preflight
# =============================================================================

def run_preflight(args):
    folds = parse_ints(args.folds)
    models = parse_models(args.models)

    args.baseline_data_root = args.baseline_data_root.expanduser().resolve()
    args.canonical_sft_data_root = args.canonical_sft_data_root.expanduser().resolve()
    args.reference_model_root = args.reference_model_root.expanduser().resolve()
    args.repro_base = args.repro_base.expanduser().resolve()

    model_roots = resolve_model_roots(args, models)
    rag_script = discover_rag_script(args.rag_script)

    print("=" * 130)
    print("PARATOPE EXTERNAL MULTI-BACKBONE TRANSFER — PREFLIGHT")
    print("=" * 130)
    print(f"Baseline data root    : {args.baseline_data_root}")
    print(f"Canonical SFT root    : {args.canonical_sft_data_root}")
    print(f"Reference model root  : {args.reference_model_root}")
    print(f"Frozen RAG helper     : {rag_script}")
    print(f"Folds                 : {folds}")
    print(f"Models                : {models}")
    print(f"Frozen retrieval      : Top-{K_RES}, T={TEMPERATURE}, alpha={ALPHA}")
    print("-" * 130)

    for model in models:
        print(f"{DISPLAY[model]:20s}: {model_roots[model]}")

    print("-" * 130)

    external_signature = None

    for fold in folds:
        data = load_fold_jsonl(args.baseline_data_root, fold)

        # Exact training-population guard.
        audit = audit_canonical_train_match(
            args.canonical_sft_data_root,
            fold,
            data["train"],
        )

        # Frozen Protein-LLM checkpoint needed only to build retrieval evidence.
        ckpt = (
            args.reference_model_root
            / f"fold_{fold}"
            / f"pure_sft_clean_fold{fold}"
            / "pytorch_model.bin"
        )
        if not ckpt.is_file():
            raise FileNotFoundError(ckpt)

        keys, y, aa = residue_keys(data["external"])

        # External set must be identical across folds.
        sig = hash_records(
            f"{k}|{int(yy)}|{a}"
            for k, yy, a in zip(keys, y, aa)
        )
        if external_signature is None:
            external_signature = sig
        elif sig != external_signature:
            raise RuntimeError(
                f"fold{fold}: external population/order differs from fold0"
            )

        n_res = len(keys)

        for model in models:
            pred_path = (
                model_roots[model]
                / f"fold_{fold}"
                / "external_predictions.csv"
            )
            pred_rows = read_external_predictions(pred_path)
            _ = align_baseline_predictions(
                pred_rows,
                keys,
                y,
                aa,
                where=f"{model}/fold{fold}",
            )

        print(
            f"fold {fold}: PASS | "
            f"TRAIN canonical={audit['canonical_n']} exact | "
            f"external CDRs={len(data['external'])} | "
            f"external residues={n_res:,} | "
            f"{len(models)} predictor files aligned"
        )

    print("-" * 130)
    print("PREFLIGHT PASS")
    print("No external labels are used for retrieval/fusion parameter selection.")
    print("=" * 130)

    dump_json(
        {
            "status": "PASS",
            "folds": folds,
            "models": models,
            "model_roots": model_roots,
            "rag_script": rag_script,
            "retrieval": {
                "K": K_RES,
                "temperature": TEMPERATURE,
                "alpha": ALPHA,
                "retrieval_representation": (
                    "fold-specific task-adapted ESM from the frozen "
                    "Protein-LLM reference predictor"
                ),
                "backbone_specific_retuning": False,
                "external_tuning": False,
            },
            "external_signature": external_signature,
        },
        args.output_root / "preflight.json",
    )


# =============================================================================
# Retrieval cache construction
# =============================================================================

def make_model_args(args, fold: int):
    return SimpleNamespace(
        qwen_path=str(args.qwen_path),
        esm_path=str(args.esm_path),
        mlp_ckpt=str(args.mlp_ckpt),
        lora_r=int(args.lora_r),
        lora_dropout=float(args.lora_dropout),
        model_base_dir=str(args.reference_model_root),
        fold_idx=int(fold),
        device=str(args.device),
    )


def cache_file(args, fold: int) -> Path:
    return (
        args.output_root
        / f"fold_{fold}"
        / "frozen_external_residue_rag_evidence.npz"
    )


def cache_meta_file(args, fold: int) -> Path:
    return (
        args.output_root
        / f"fold_{fold}"
        / "frozen_external_residue_rag_evidence_meta.json"
    )


def build_fold_cache(args, fold: int, rag):
    import torch
    from transformers import AutoTokenizer

    out_npz = cache_file(args, fold)
    out_meta = cache_meta_file(args, fold)
    out_npz.parent.mkdir(parents=True, exist_ok=True)

    if out_npz.is_file() and out_meta.is_file() and not args.force_rebuild_cache:
        print(f"[fold {fold}] cache exists -> REUSE: {out_npz}")
        return

    data = load_fold_jsonl(args.baseline_data_root, fold)

    # Guard: retrieval memory is exactly the canonical ATUE fold TRAIN.
    train_audit = audit_canonical_train_match(
        args.canonical_sft_data_root,
        fold,
        data["train"],
    )

    train_ds = to_cdr_dataset(data["train"])
    external_ds = to_cdr_dataset(data["external"])

    ext_keys, ext_y, ext_aa = residue_keys(data["external"])

    print("\n" + "=" * 130)
    print(f"PARATOPE FROZEN EXTERNAL RETRIEVAL CACHE | fold={fold}")
    print("=" * 130)
    print(f"TRAIN CDR memory      : {len(train_ds):,}")
    print(f"External CDR queries  : {len(external_ds):,}")
    print(f"External residues     : {len(ext_y):,}")
    print(f"Retrieval             : Top-{K_RES}, cosine, T={TEMPERATURE}")
    print(f"Fusion alpha          : {ALPHA} (not used while constructing cache)")
    print(f"Reference checkpoint  : fold-specific frozen Protein-LLM")
    print(f"External tuning       : NONE")
    print("=" * 130)

    device = torch.device(args.device)

    qwen_tokenizer = AutoTokenizer.from_pretrained(
        str(args.qwen_path),
        trust_remote_code=True,
    )
    if qwen_tokenizer.pad_token is None:
        qwen_tokenizer.pad_token = qwen_tokenizer.eos_token

    esm_tokenizer = AutoTokenizer.from_pretrained(str(args.esm_path))

    neg_ids = qwen_tokenizer.encode("0", add_special_tokens=False)
    pos_ids = qwen_tokenizer.encode("1", add_special_tokens=False)

    if len(neg_ids) != 1 or len(pos_ids) != 1:
        raise RuntimeError(
            f"Expected single-token Qwen labels 0/1; got {neg_ids}/{pos_ids}"
        )

    model_args = make_model_args(args, fold)

    model = rag.load_model(
        model_args,
        qwen_tokenizer,
        neg_ids[0],
        pos_ids[0],
    )

    print("[1/3] Encoding canonical TRAIN residue memory...")
    train_emb, train_labels = rag.extract_residue_embeddings(
        model=model,
        dataset=train_ds,
        esm_tokenizer=esm_tokenizer,
        device=device,
        batch_size=int(args.embed_batch_size),
        retrieval_space="esm",
    )

    print("[2/3] Encoding external query residues...")
    ext_emb, ext_labels_t = rag.extract_residue_embeddings(
        model=model,
        dataset=external_ds,
        esm_tokenizer=esm_tokenizer,
        device=device,
        batch_size=int(args.embed_batch_size),
        retrieval_space="esm",
    )

    ext_labels = ext_labels_t.cpu().numpy().astype(np.int64)

    if not np.array_equal(ext_labels, ext_y):
        idx = np.flatnonzero(ext_labels != ext_y)
        raise RuntimeError(
            f"fold{fold}: frozen ESM external residue labels/order mismatch at "
            f"{len(idx)} positions; first={idx[:10].tolist()}"
        )

    print("[3/3] Frozen Top-32 residue retrieval...")
    retrieval_prob_t, top1_similarity_t = rag.retrieve_probability(
        train_embeddings=train_emb,
        train_labels=train_labels,
        query_embeddings=ext_emb,
        device=device,
        k=K_RES,
        temperature=TEMPERATURE,
        query_batch_size=int(args.query_batch_size),
    )

    retrieval_prob = (
        retrieval_prob_t.cpu().numpy()
        if hasattr(retrieval_prob_t, "cpu")
        else np.asarray(retrieval_prob_t)
    ).astype(np.float64)

    top1_similarity = (
        top1_similarity_t.cpu().numpy()
        if hasattr(top1_similarity_t, "cpu")
        else np.asarray(top1_similarity_t)
    ).astype(np.float64)

    train_y = train_labels.cpu().numpy().astype(np.int64)
    train_prior = float(np.mean(train_y))

    retrieval_evidence = (
        logit_np(retrieval_prob)
        - float(logit_np(np.asarray([train_prior]))[0])
    )

    if len(retrieval_evidence) != len(ext_keys):
        raise RuntimeError(
            f"fold{fold}: evidence length={len(retrieval_evidence)} != "
            f"external residues={len(ext_keys)}"
        )

    np.savez_compressed(
        out_npz,
        residue_key=np.asarray(ext_keys, dtype=str),
        y_true=ext_y.astype(np.int8),
        aa=np.asarray(ext_aa, dtype=str),
        retrieval_prob=retrieval_prob.astype(np.float32),
        retrieval_evidence=retrieval_evidence.astype(np.float32),
        top1_similarity=top1_similarity.astype(np.float32),
        train_prior=np.asarray(train_prior, dtype=np.float64),
    )

    retrieval_metrics = metrics(ext_y, retrieval_prob)

    dump_json(
        {
            "fold": fold,
            "protocol": {
                "memory": "ATUE fold TRAIN CDR residues only",
                "retrieval_model": (
                    "fold-specific frozen task-adapted ESM from Protein-LLM "
                    "reference predictor"
                ),
                "K": K_RES,
                "temperature": TEMPERATURE,
                "alpha_for_later_fusion": ALPHA,
                "external_tuning": False,
                "alternative_predictor_used_to_build_retrieval": False,
            },
            "train_audit": train_audit,
            "counts": {
                "train_cdrs": len(data["train"]),
                "external_cdrs": len(data["external"]),
                "train_residues": int(len(train_y)),
                "external_residues": int(len(ext_y)),
            },
            "train_prior": train_prior,
            "retrieval_only_metrics": retrieval_metrics,
            "top1_similarity": {
                "mean": float(np.mean(top1_similarity)),
                "median": float(np.median(top1_similarity)),
            },
            "external_residue_key_sha256": hash_records(ext_keys),
        },
        out_meta,
    )

    print(
        f"[fold {fold}] cache saved | "
        f"retrieval-only AUC={retrieval_metrics['ROC_AUC']:.6f} | "
        f"prior={train_prior:.6f}"
    )

    del model, train_emb, train_labels, ext_emb, ext_labels_t
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_cache(args):
    folds = parse_ints(args.folds)
    args.reference_model_root = args.reference_model_root.expanduser().resolve()
    args.baseline_data_root = args.baseline_data_root.expanduser().resolve()
    args.canonical_sft_data_root = args.canonical_sft_data_root.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()

    rag_script = discover_rag_script(args.rag_script)
    rag = load_rag_module(rag_script)

    for fold in folds:
        build_fold_cache(args, fold, rag)


# =============================================================================
# Transfer evaluation
# =============================================================================

def load_fold_cache(args, fold: int, expected_keys, expected_y, expected_aa):
    path = cache_file(args, fold)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing fold{fold} retrieval cache:\n{path}\n"
            f"Run --stage cache first."
        )

    z = np.load(path, allow_pickle=False)

    keys = [str(x) for x in z["residue_key"].tolist()]
    y = z["y_true"].astype(np.int64)
    aa = [str(x) for x in z["aa"].tolist()]
    evidence = z["retrieval_evidence"].astype(np.float64)

    if keys != list(expected_keys):
        raise RuntimeError(f"fold{fold}: cache residue-key order drift")
    if not np.array_equal(y, expected_y):
        raise RuntimeError(f"fold{fold}: cache label drift")
    if aa != list(expected_aa):
        raise RuntimeError(f"fold{fold}: cache amino-acid order drift")
    if np.any(~np.isfinite(evidence)):
        raise RuntimeError(f"fold{fold}: non-finite retrieval evidence")

    return evidence


def evaluate_one_fold_model(
    args,
    fold: int,
    model: str,
    model_root: Path,
):
    data = load_fold_jsonl(args.baseline_data_root, fold)
    keys, y, aa = residue_keys(data["external"])

    evidence = load_fold_cache(args, fold, keys, y, aa)

    pred_path = (
        model_root
        / f"fold_{fold}"
        / "external_predictions.csv"
    )

    pred_rows = read_external_predictions(pred_path)
    base_prob = align_baseline_predictions(
        pred_rows,
        keys,
        y,
        aa,
        where=f"{model}/fold{fold}",
    )

    # For a binary softmax classifier, logit(prob_positive) equals
    # logit_positive - logit_negative. Therefore the same frozen additive
    # evidence can be applied on the log-odds scale without needing raw logits.
    base_logit = logit_np(base_prob)
    fused_logit = base_logit + ALPHA * evidence
    fused_prob = sigmoid_np(fused_logit)

    base_m = metrics(y, base_prob)
    fused_m = metrics(y, fused_prob)

    base_pred = (base_prob >= FIXED_THRESHOLD)
    fused_pred = (fused_prob >= FIXED_THRESHOLD)
    truth = y.astype(bool)

    rescued = (~base_pred & truth) | (base_pred & ~truth)
    rescued &= (fused_pred == truth)

    harmed = (base_pred == truth) & (fused_pred != truth)

    # Simpler correctness masks, retained as a guard.
    base_correct = (base_pred.astype(np.int64) == y)
    fused_correct = (fused_pred.astype(np.int64) == y)
    rescued2 = (~base_correct) & fused_correct
    harmed2 = base_correct & (~fused_correct)
    if not np.array_equal(rescued, rescued2) or not np.array_equal(harmed, harmed2):
        raise RuntimeError("Internal rescue/harm mask inconsistency")

    result = {
        "fold": fold,
        "model": model,
        "display_name": DISPLAY[model],
        "prediction_file": str(pred_path),
        "protocol": {
            "same_retrieval_evidence_for_all_predictors_in_fold": True,
            "alpha": ALPHA,
            "K": K_RES,
            "temperature": TEMPERATURE,
            "alternative_backbone_specific_tuning": False,
            "external_tuning": False,
        },
        "base_metrics": base_m,
        "retrieval_metrics": fused_m,
        "delta": {
            k: float(fused_m[k] - base_m[k])
            for k in base_m
        },
        "threshold_audit": {
            "threshold": FIXED_THRESHOLD,
            "rescued_n": int(np.sum(rescued2)),
            "harmed_n": int(np.sum(harmed2)),
            "net_corrected_n": int(np.sum(rescued2) - np.sum(harmed2)),
            "prediction_changed_n": int(np.sum(base_pred != fused_pred)),
        },
    }

    out_dir = args.output_root / f"fold_{fold}" / model
    out_dir.mkdir(parents=True, exist_ok=True)
    dump_json(result, out_dir / "result.json")

    # Save aligned residue-level outputs for reproducibility.
    out_csv = out_dir / "external_predictions_with_frozen_retrieval.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        fields = [
            "residue_key",
            "label",
            "aa",
            "baseline_prob",
            "retrieval_evidence",
            "fused_prob",
            "baseline_pred_0p5",
            "fused_pred_0p5",
            "rescued",
            "harmed",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()

        for i in range(len(y)):
            w.writerow(
                {
                    "residue_key": keys[i],
                    "label": int(y[i]),
                    "aa": aa[i],
                    "baseline_prob": float(base_prob[i]),
                    "retrieval_evidence": float(evidence[i]),
                    "fused_prob": float(fused_prob[i]),
                    "baseline_pred_0p5": int(base_pred[i]),
                    "fused_pred_0p5": int(fused_pred[i]),
                    "rescued": int(rescued2[i]),
                    "harmed": int(harmed2[i]),
                }
            )

    print(
        f"{DISPLAY[model]:12s} fold={fold} | "
        f"AUC {base_m['ROC_AUC']:.6f} -> {fused_m['ROC_AUC']:.6f} | "
        f"Δ={result['delta']['ROC_AUC']:+.6f} | "
        f"PR Δ={result['delta']['PR_AUC']:+.6f} | "
        f"rescue/harm={result['threshold_audit']['rescued_n']}/"
        f"{result['threshold_audit']['harmed_n']}"
    )

    return result


def run_evaluate(args):
    folds = parse_ints(args.folds)
    models = parse_models(args.models)

    args.baseline_data_root = args.baseline_data_root.expanduser().resolve()
    args.repro_base = args.repro_base.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()

    model_roots = resolve_model_roots(args, models)

    print("=" * 130)
    print("PARATOPE EXTERNAL FROZEN MULTI-BACKBONE TRANSFER")
    print("=" * 130)
    print(
        "Same fold-specific retrieval evidence / same alpha / no backbone-specific retuning."
    )
    print("=" * 130)

    all_results = []

    for fold in folds:
        for model in models:
            all_results.append(
                evaluate_one_fold_model(
                    args,
                    fold,
                    model,
                    model_roots[model],
                )
            )

    dump_json(
        {
            "experiment": "paratope_external_multibackbone_transfer_v1",
            "folds": folds,
            "models": models,
            "model_roots": model_roots,
            "frozen_retrieval": {
                "K": K_RES,
                "temperature": TEMPERATURE,
                "alpha": ALPHA,
            },
            "results": all_results,
        },
        args.output_root / "all_fold_results.json",
    )


# =============================================================================
# Summary
# =============================================================================

def run_summarize(args):
    folds = parse_ints(args.folds)
    models = parse_models(args.models)

    rows = []
    payload = {
        "experiment": "paratope_external_multibackbone_transfer_v1",
        "primary_metric": "ROC_AUC",
        "folds": folds,
        "frozen_retrieval": {
            "K": K_RES,
            "temperature": TEMPERATURE,
            "alpha": ALPHA,
            "backbone_specific_retuning": False,
            "external_tuning": False,
        },
        "models": {},
    }

    print("=" * 150)
    print("PARATOPE EXTERNAL MULTI-BACKBONE TRANSFER — 10-FOLD SUMMARY")
    print("=" * 150)
    print(
        f"{'Predictor':14s} | "
        f"{'Base AUC':>20s} | "
        f"{'+Retrieval AUC':>20s} | "
        f"{'Delta AUC':>20s} | "
        f"{'Positive':>8s} | "
        f"{'Base PR':>20s} | "
        f"{'+Retrieval PR':>20s}"
    )
    print("-" * 150)

    for model in models:
        results = []

        for fold in folds:
            path = args.output_root / f"fold_{fold}" / model / "result.json"
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing {path}; run --stage evaluate first."
                )
            with open(path, "r", encoding="utf-8") as f:
                results.append(json.load(f))

        base_auc = [x["base_metrics"]["ROC_AUC"] for x in results]
        fused_auc = [x["retrieval_metrics"]["ROC_AUC"] for x in results]
        delta_auc = [x["delta"]["ROC_AUC"] for x in results]

        base_pr = [x["base_metrics"]["PR_AUC"] for x in results]
        fused_pr = [x["retrieval_metrics"]["PR_AUC"] for x in results]
        delta_pr = [x["delta"]["PR_AUC"] for x in results]

        base_mcc = [x["base_metrics"]["MCC"] for x in results]
        fused_mcc = [x["retrieval_metrics"]["MCC"] for x in results]

        base_f1 = [x["base_metrics"]["F1"] for x in results]
        fused_f1 = [x["retrieval_metrics"]["F1"] for x in results]

        positive = int(np.sum(np.asarray(delta_auc) > 0))
        negative = int(np.sum(np.asarray(delta_auc) < 0))
        ties = int(len(delta_auc) - positive - negative)

        rescues = [x["threshold_audit"]["rescued_n"] for x in results]
        harms = [x["threshold_audit"]["harmed_n"] for x in results]

        model_summary = {
            "display_name": DISPLAY[model],
            "ROC_AUC": {
                "base_mean": float(np.mean(base_auc)),
                "base_sd": sample_sd(base_auc),
                "retrieval_mean": float(np.mean(fused_auc)),
                "retrieval_sd": sample_sd(fused_auc),
                "delta_mean": float(np.mean(delta_auc)),
                "delta_sd": sample_sd(delta_auc),
                "positive_folds": positive,
                "negative_folds": negative,
                "ties": ties,
                "per_fold_delta": {
                    str(f): float(d)
                    for f, d in zip(folds, delta_auc)
                },
            },
            "PR_AUC": {
                "base_mean": float(np.mean(base_pr)),
                "base_sd": sample_sd(base_pr),
                "retrieval_mean": float(np.mean(fused_pr)),
                "retrieval_sd": sample_sd(fused_pr),
                "delta_mean": float(np.mean(delta_pr)),
                "delta_sd": sample_sd(delta_pr),
            },
            "MCC": {
                "base_mean": float(np.mean(base_mcc)),
                "base_sd": sample_sd(base_mcc),
                "retrieval_mean": float(np.mean(fused_mcc)),
                "retrieval_sd": sample_sd(fused_mcc),
            },
            "F1": {
                "base_mean": float(np.mean(base_f1)),
                "base_sd": sample_sd(base_f1),
                "retrieval_mean": float(np.mean(fused_f1)),
                "retrieval_sd": sample_sd(fused_f1),
            },
            "rescue_harm": {
                "rescued_mean": float(np.mean(rescues)),
                "harmed_mean": float(np.mean(harms)),
            },
        }

        payload["models"][model] = model_summary

        rows.append(
            {
                "model": model,
                "display_name": DISPLAY[model],
                "base_auc_mean": model_summary["ROC_AUC"]["base_mean"],
                "base_auc_sd": model_summary["ROC_AUC"]["base_sd"],
                "retrieval_auc_mean": model_summary["ROC_AUC"]["retrieval_mean"],
                "retrieval_auc_sd": model_summary["ROC_AUC"]["retrieval_sd"],
                "delta_auc_mean": model_summary["ROC_AUC"]["delta_mean"],
                "delta_auc_sd": model_summary["ROC_AUC"]["delta_sd"],
                "positive_folds": positive,
                "negative_folds": negative,
                "ties": ties,
                "base_pr_mean": model_summary["PR_AUC"]["base_mean"],
                "base_pr_sd": model_summary["PR_AUC"]["base_sd"],
                "retrieval_pr_mean": model_summary["PR_AUC"]["retrieval_mean"],
                "retrieval_pr_sd": model_summary["PR_AUC"]["retrieval_sd"],
                "delta_pr_mean": model_summary["PR_AUC"]["delta_mean"],
                "delta_pr_sd": model_summary["PR_AUC"]["delta_sd"],
                "base_mcc_mean": model_summary["MCC"]["base_mean"],
                "retrieval_mcc_mean": model_summary["MCC"]["retrieval_mean"],
                "base_f1_mean": model_summary["F1"]["base_mean"],
                "retrieval_f1_mean": model_summary["F1"]["retrieval_mean"],
                "rescued_mean": model_summary["rescue_harm"]["rescued_mean"],
                "harmed_mean": model_summary["rescue_harm"]["harmed_mean"],
            }
        )

        print(
            f"{DISPLAY[model]:14s} | "
            f"{np.mean(base_auc):.6f} ± {sample_sd(base_auc):.6f} | "
            f"{np.mean(fused_auc):.6f} ± {sample_sd(fused_auc):.6f} | "
            f"{np.mean(delta_auc):+.6f} ± {sample_sd(delta_auc):.6f} | "
            f"{positive}/{len(folds):<5d} | "
            f"{np.mean(base_pr):.6f} ± {sample_sd(base_pr):.6f} | "
            f"{np.mean(fused_pr):.6f} ± {sample_sd(fused_pr):.6f}"
        )

    print("=" * 150)

    # Regression check: make sure we are evaluating the same reproduced baselines
    # currently used by the manuscript.
    regression = {}
    for model in models:
        observed = payload["models"][model]["ROC_AUC"]["base_mean"]
        expected = EXPECTED_BASE_AUC[model]
        diff = abs(observed - expected)
        status = "PASS" if diff <= args.base_auc_tolerance else "WARN"
        regression[model] = {
            "observed": observed,
            "expected_reference": expected,
            "absolute_difference": diff,
            "tolerance": args.base_auc_tolerance,
            "status": status,
        }
        print(
            f"{DISPLAY[model]:14s} baseline regression: {status} | "
            f"observed={observed:.6f}, expected≈{expected:.6f}, diff={diff:.6f}"
        )

    payload["baseline_regression_check"] = regression

    all_mean_positive = all(
        payload["models"][m]["ROC_AUC"]["delta_mean"] > 0
        for m in models
    )
    all_folds_positive = all(
        payload["models"][m]["ROC_AUC"]["positive_folds"] == len(folds)
        for m in models
    )

    payload["claim_audit"] = {
        "all_predictor_mean_auc_deltas_positive": all_mean_positive,
        "all_predictor_fold_auc_deltas_positive": all_folds_positive,
        "allowed_if_supported": (
            "The same frozen Paratope retrieval component provided "
            "complementary gains across predictors based on different "
            "pretrained representations."
        ),
        "stronger_cross_task_claim_if_combined_with_bcell": (
            "Across sequence-level B-cell maturation and residue-level "
            "paratope prediction, frozen retrieval components provided "
            "complementary gains across multiple predictor backbones."
        ),
        "disallowed": (
            "RetriAntibody is backbone-independent/model-agnostic."
        ),
    }

    args.output_root.mkdir(parents=True, exist_ok=True)

    summary_csv = args.output_root / "summary.csv"
    with open(summary_csv, "w", encoding="utf-8", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    dump_json(payload, args.output_root / "summary.json")

    print(f"Saved: {summary_csv}")
    print(f"Saved: {args.output_root / 'summary.json'}")


# =============================================================================
# Main
# =============================================================================

def normalize_paths(args):
    for name in (
        "baseline_data_root",
        "canonical_sft_data_root",
        "reference_model_root",
        "repro_base",
        "output_root",
        "qwen_path",
        "esm_path",
        "mlp_ckpt",
    ):
        value = getattr(args, name)
        setattr(args, name, Path(value).expanduser().resolve())

    for name in ("esm2_root", "ablang_root", "antiberty_root", "rag_script"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, Path(value).expanduser().resolve())


def main():
    args = parse_args()
    normalize_paths(args)

    # Scientific constants are intentionally not exposed as tunable CLI options.
    print(
        f"[FROZEN] K={K_RES}, T={TEMPERATURE}, alpha={ALPHA}, "
        f"threshold={FIXED_THRESHOLD}"
    )

    if args.stage in ("preflight", "all"):
        run_preflight(args)

    if args.stage in ("cache", "all"):
        run_cache(args)

    if args.stage in ("evaluate", "all"):
        run_evaluate(args)

    if args.stage in ("summarize", "all"):
        run_summarize(args)


if __name__ == "__main__":
    main()
