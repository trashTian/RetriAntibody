#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Final HER2 evaluation.

This script evaluates the frozen HER2 prediction configurations on the
predefined held-out test partition:

    Reference predictor
    ICL
    Prediction fusion
    ICL + prediction fusion

The reference, ICL, and LMF components are fixed before test evaluation.
Prediction fusion uses prior-centered LMF log-odds evidence with alpha=1.

No model training, hyperparameter search, or test-set tuning is performed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from datasets import load_from_disk
from transformers import AutoTokenizer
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
# Frozen constants
# =============================================================================

SEEDS_DEFAULT = (42, 888, 2026)

DEFAULT_DATA_PATH = (
    "/data1/gpj/AIDD/unifyllm/QAs/"
    "stage2_sft_her2_fullseq_retrieval_v1"
)
HERE = Path(__file__).resolve().parent

DEFAULT_TRAIN_SCRIPT = HERE / "reference.py"
DEFAULT_H1_SCRIPT = HERE / "train_icl.py"
DEFAULT_H2_SCRIPT = HERE / "train_lmf.py"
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
DEFAULT_H0_DIR = (
    "/data1/gpj/AIDD/unifyllm/analysis/her2_final_3seed_v1/"
    "stage_h05_puresft_frozen_cache"
)

DEFAULT_OUTPUT_DIR = (
    "/data1/gpj/AIDD/unifyllm/analysis/her2_final_3seed_v1/"
    "stage_final_frozen_test_v1"
)

DEFAULT_CHECKPOINTS = {
    42: (
        "/data1/gpj/AIDD/unifyllm/trained_models/sft/"
        "her2_discriminative_sft_v1_921/"
        "her2_fullseq_native01_binaryce_esm650M_qwen0.6B_seed42/"
        "checkpoint-710/pytorch_model.bin"
    ),
    888: (
        "/data1/gpj/AIDD/unifyllm/trained_models/sft/"
        "her2_discriminative_sft_v1_921/"
        "her2_fullseq_native01_binaryce_esm650M_qwen0.6B_seed888/"
        "checkpoint-700/pytorch_model.bin"
    ),
    2026: (
        "/data1/gpj/AIDD/unifyllm/trained_models/sft/"
        "her2_discriminative_sft_v1_921/"
        "her2_fullseq_native01_binaryce_esm650M_qwen0.6B_seed2026/"
        "checkpoint-730/pytorch_model.bin"
    ),
}

# H1 frozen protocol.
H1_K = 2
H1_EXCLUDE_EXACT_CDR3 = True

# H2 frozen protocol. These are NOT CLI-searchable on purpose.
H2_CANDIDATE_POOL = 256
H2_K = 64
H2_TEMPERATURE = 1.0
H2_BETA_POS = 0.5
H2_BETA_EXACT = 1.0
H2_BETA_ESM = 0.5
H2_PRIOR_STRENGTH = 0.5
H2_AA_RATE_PRIOR_STRENGTH = 2.0
H2_WT_CDR3 = "WGGDGFYAMD"
H2_HIDDEN_DIM = 128
H2_NUM_HEADS = 4
H2_NUM_LAYERS = 2
H2_FF_DIM = 256
H2_DROPOUT = 0.10

FIXED_ALPHA = 1.0
EPS = 1e-12

METHOD_ORDER = [
    "pure_sft",
    "independent_k2_icl",
    "puresft_plus_lmf_alpha1",
    "icl_plus_lmf_alpha1",
]


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Final frozen HER2 TEST evaluator (H0/H1/H2/H3 main table)"
    )
    p.add_argument(
        "--stage",
        choices=["preflight", "test", "worker", "aggregate"],
        default="preflight",
    )
    p.add_argument("--seeds", default="42,888,2026")
    p.add_argument("--devices", default="0,1,2")
    p.add_argument("--sequential", action="store_true")

    p.add_argument("--data_path", default=DEFAULT_DATA_PATH)
    p.add_argument("--test_split", default="test")
    p.add_argument("--train_script", default=DEFAULT_TRAIN_SCRIPT)
    p.add_argument("--qwen_path", default=DEFAULT_QWEN_PATH)
    p.add_argument("--esm_path", default=DEFAULT_ESM_PATH)
    p.add_argument("--mlp_ckpt", default=DEFAULT_PROJECTOR)

    p.add_argument("--h0_dir", default=DEFAULT_H0_DIR)
    p.add_argument("--h1_dir", default=DEFAULT_H1_DIR)
    p.add_argument("--h2_dir", default=DEFAULT_H2_DIR)
    p.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)

    p.add_argument(
        "--h0_script",
        default=None,
        help="Default: sibling prepare_her2_3seed_puresft_frozen_cache_v1.py",
    )
    p.add_argument(
        "--h1_script",
        default=None,
        help="Default: sibling run_her2_h1_3seed_independent_k2_icl_v1.py",
    )
    p.add_argument(
        "--h2_script",
        default=None,
        help="Default: sibling run_her2_h2_3seed_independent_lmf_v1.py",
    )

    p.add_argument("--checkpoint_42", default=DEFAULT_CHECKPOINTS[42])
    p.add_argument("--checkpoint_888", default=DEFAULT_CHECKPOINTS[888])
    p.add_argument("--checkpoint_2026", default=DEFAULT_CHECKPOINTS[2026])

    # Runtime-only knobs; they do not change the scientific protocol.
    p.add_argument("--h0_eval_batch_size", type=int, default=32)
    p.add_argument("--h0_embedding_batch_size", type=int, default=32)
    p.add_argument("--h1_eval_batch_size", type=int, default=4)
    p.add_argument("--h2_eval_batch_size", type=int, default=1024)
    p.add_argument("--retrieval_query_batch_size", type=int, default=64)
    p.add_argument("--candidate_build_block", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--max_seq_length", type=int, default=256)

    p.add_argument("--overwrite", action="store_true")

    # Internal worker arguments.
    p.add_argument("--worker_seed", type=int, default=None)
    p.add_argument("--worker_checkpoint", default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--shared_test_candidates", default=None)

    return p.parse_args()


# =============================================================================
# Generic helpers
# =============================================================================

def parse_ints(x: str) -> List[int]:
    vals = [int(v.strip()) for v in str(x).split(",") if v.strip()]
    if not vals:
        raise ValueError("No seeds supplied")
    if len(set(vals)) != len(vals):
        raise ValueError(f"Duplicate seeds: {vals}")
    return vals


def parse_strs(x: str) -> List[str]:
    vals = [v.strip() for v in str(x).split(",") if v.strip()]
    if not vals:
        raise ValueError("No devices supplied")
    return vals


def dump_json(obj, path: Path):
    path = Path(path)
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
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating,)):
            return float(v)
        return v

    with open(path, "w", encoding="utf-8") as f:
        json.dump(cv(obj), f, indent=2, ensure_ascii=False)


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def sigmoid_np(z):
    z = np.clip(np.asarray(z, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def safe_logit_np(p):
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


def import_module_from_path(path: Path, module_name: str):
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sibling_or_explicit(explicit: str | None, filename: str) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    return Path(__file__).resolve().with_name(filename)


def script_paths(args):
    return {
        "h0": sibling_or_explicit(
            args.h0_script, "prepare_her2_3seed_puresft_frozen_cache_v1.py"
        ),
        "h1": sibling_or_explicit(
            args.h1_script, "run_her2_h1_3seed_independent_k2_icl_v1.py"
        ),
        "h2": sibling_or_explicit(
            args.h2_script, "run_her2_h2_3seed_independent_lmf_v1.py"
        ),
    }


def checkpoint_for_seed(args, seed: int) -> str:
    value = getattr(args, f"checkpoint_{seed}", None)
    if value is None:
        raise ValueError(f"No checkpoint CLI field available for seed {seed}")
    return str(value)


def find_model_file(path: Path) -> Path:
    path = Path(path).expanduser().resolve()
    if path.is_file():
        return path
    for name in ("pytorch_model.bin", "model.safetensors"):
        p = path / name
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Could not find pytorch_model.bin/model.safetensors under {path}"
    )


def load_state_file(path: Path) -> Dict[str, torch.Tensor]:
    path = find_model_file(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(state, dict):
        for wrapper in ("state_dict", "model"):
            if wrapper in state and isinstance(state[wrapper], dict):
                state = state[wrapper]
                break
    if not isinstance(state, dict):
        raise TypeError(f"Unexpected state object from {path}: {type(state)}")
    cleaned = {}
    for k, v in state.items():
        while k.startswith("module."):
            k = k[len("module."):]
        cleaned[k] = v
    return cleaned


def assert_close(name: str, actual: float, expected: float, tol: float = 1e-12):
    if not math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=tol):
        raise RuntimeError(
            f"Frozen protocol mismatch: {name}={actual}, expected={expected}"
        )


def validate_test_contract(test_hf):
    required = {
        "sequence", "label", "sample_id", "cdr_sequence", "cdr_start", "cdr_end"
    }
    missing = required - set(test_hf.column_names)
    if missing:
        raise RuntimeError(f"TEST missing required fields: {sorted(missing)}")
    y = np.asarray(test_hf["label"], dtype=np.int64)
    bad = np.setdiff1d(np.unique(y), np.asarray([0, 1], dtype=np.int64))
    if len(bad):
        raise RuntimeError(f"TEST has non-binary labels: {bad.tolist()}")
    for i in range(len(test_hf)):
        row = test_hf[i]
        seq = str(row["sequence"])
        cdr = str(row["cdr_sequence"]).strip().upper()
        s, e = int(row["cdr_start"]), int(row["cdr_end"])
        if not (0 <= s < e <= len(seq)):
            raise RuntimeError(f"TEST[{i}] invalid CDR span [{s},{e})")
        if str(seq[s:e]).strip().upper() != cdr:
            raise RuntimeError(f"TEST[{i}] CDR span mismatch")
        if len(cdr) != 10:
            raise RuntimeError(f"TEST[{i}] expected 10-aa CDR-H3, got {len(cdr)}")


def ordered_key_hash(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    for r in df.itertuples(index=False):
        h.update(
            f"{r.sample_id}\t{int(r.label)}\t{str(r.cdr3).strip().upper()}\n".encode(
                "utf-8"
            )
        )
    return h.hexdigest()


# =============================================================================
# Preflight: MUST NOT touch TEST
# =============================================================================

def run_preflight(args, write_output=True):
    seeds = parse_ints(args.seeds)
    paths = script_paths(args)
    for name, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(
                f"Missing {name.upper()} source script: {p}. "
                "Put the frozen source scripts beside this evaluator or pass an explicit path."
            )

    data_path = Path(args.data_path).expanduser().resolve()
    h0_dir = Path(args.h0_dir).expanduser().resolve()
    h1_dir = Path(args.h1_dir).expanduser().resolve()
    h2_dir = Path(args.h2_dir).expanduser().resolve()
    for p in (data_path, h0_dir, h1_dir, h2_dir):
        if not p.exists():
            raise FileNotFoundError(p)

    # Deliberately access TRAIN/VALIDATION only in preflight.
    ds = load_from_disk(str(data_path))
    if "train" not in ds or "validation" not in ds:
        raise RuntimeError("Dataset must contain train and validation")
    _ = ds["train"]
    _ = ds["validation"]

    ref_train = None
    rows = []
    for seed in seeds:
        h0_seed = h0_dir / f"seed_{seed}"
        h1_seed = h1_dir / f"seed_{seed}"
        h2_seed = h2_dir / f"seed_{seed}"

        needed = [
            h0_seed / "train_manifest.csv",
            h0_seed / "train_retrieval_embeddings.npy",
            h0_seed / "validation_predictions.csv",
            h1_seed / "experiment_summary.json",
            h1_seed / "best_model",
            h2_seed / "seed_summary.json",
            h2_seed / "lmf_feature_layout.json",
            h2_seed / "variant_lmf_full" / "model_state.pt",
            h2_seed / "variant_lmf_full" / "scaler.npz",
        ]
        missing = [str(p) for p in needed if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"Frozen artifacts incomplete for seed {seed}:\n" + "\n".join(missing)
            )

        # H0 checkpoint existence.
        ckpt = Path(checkpoint_for_seed(args, seed)).expanduser().resolve()
        if not ckpt.exists():
            raise FileNotFoundError(ckpt)

        tr = pd.read_csv(h0_seed / "train_manifest.csv")
        key_cols = ["sample_id", "label", "cdr3"]
        tr_cmp = tr[key_cols].copy()
        tr_cmp["sample_id"] = tr_cmp["sample_id"].astype(str)
        tr_cmp["cdr3"] = tr_cmp["cdr3"].astype(str).str.strip().str.upper()
        tr_cmp["label"] = tr_cmp["label"].astype(int)
        if ref_train is None:
            ref_train = tr_cmp.reset_index(drop=True)
        elif not ref_train.equals(tr_cmp.reset_index(drop=True)):
            raise RuntimeError(f"TRAIN manifest differs across seeds; seed={seed}")

        h1_summary = load_json(h1_seed / "experiment_summary.json")
        arch = h1_summary.get("architecture", {})
        if int(arch.get("K", -1)) != H1_K:
            raise RuntimeError(f"seed {seed}: H1 K drifted from {H1_K}")
        if not bool(arch.get("one_positive_one_negative", False)):
            raise RuntimeError(f"seed {seed}: H1 is not frozen balanced K=2")
        if bool(arch.get("query_label_used_for_retrieval", True)):
            raise RuntimeError(f"seed {seed}: H1 query-label leakage flag is True")
        if bool(arch.get("pure_sft_loaded_into_stage2", True)):
            raise RuntimeError(f"seed {seed}: H1 Stage-II unexpectedly loads Pure-SFT")
        _ = find_model_file(h1_seed / "best_model")

        h2_summary = load_json(h2_seed / "seed_summary.json")
        retr = h2_summary.get("retrieval", {})
        assert_close("H2 candidate_pool", retr.get("candidate_pool", -1), H2_CANDIDATE_POOL)
        assert_close("H2 k", retr.get("k", -1), H2_K)
        assert_close("H2 temperature", retr.get("temperature", float("nan")), H2_TEMPERATURE)
        assert_close("H2 beta_pos", retr.get("beta_pos", float("nan")), H2_BETA_POS)
        assert_close("H2 beta_exact", retr.get("beta_exact", float("nan")), H2_BETA_EXACT)
        assert_close("H2 beta_esm", retr.get("beta_esm", float("nan")), H2_BETA_ESM)
        assert_close(
            "H2 prior_strength", retr.get("prior_strength", float("nan")), H2_PRIOR_STRENGTH
        )
        assert_close("H2 fixed_alpha", h2_summary.get("fixed_alpha", float("nan")), FIXED_ALPHA)
        if "lmf_full" not in h2_summary.get("variant_selection", {}):
            raise RuntimeError(f"seed {seed}: missing frozen lmf_full selection")

        rows.append({
            "seed": seed,
            "h0_checkpoint": str(ckpt),
            "h1_best_model": str((h1_seed / "best_model").resolve()),
            "h2_lmf_model": str((h2_seed / "variant_lmf_full" / "model_state.pt").resolve()),
            "h2_train_prior": float(h2_summary["train_prior"]),
            "h1_validation_auc": float(h1_summary["validation_metrics"]["roc_auc"]),
            "h2_fusion_validation_auc": float(h2_summary["fusion_validation_metrics"]["roc_auc"]),
        })

    out = {
        "protocol": "HER2 final frozen TEST v1 preflight",
        "seeds": seeds,
        "data_path": str(data_path),
        "h0_dir": str(h0_dir),
        "h1_dir": str(h1_dir),
        "h2_dir": str(h2_dir),
        "source_scripts": {k: str(v) for k, v in paths.items()},
        "frozen": {
            "h1_k": H1_K,
            "h1_exact_cdr3_exclusion": H1_EXCLUDE_EXACT_CDR3,
            "h2_candidate_pool": H2_CANDIDATE_POOL,
            "h2_k": H2_K,
            "h2_temperature": H2_TEMPERATURE,
            "h2_beta_pos": H2_BETA_POS,
            "h2_beta_exact": H2_BETA_EXACT,
            "h2_beta_esm": H2_BETA_ESM,
            "h2_prior_strength": H2_PRIOR_STRENGTH,
            "h2_aa_rate_prior_strength": H2_AA_RATE_PRIOR_STRENGTH,
            "h2_wt_cdr3": H2_WT_CDR3,
            "fusion_alpha": FIXED_ALPHA,
            "threshold": 0.5,
        },
        "per_seed": rows,
        "test_read": False,
    }

    if write_output:
        outdir = Path(args.output_dir).expanduser().resolve()
        outdir.mkdir(parents=True, exist_ok=True)
        dump_json(out, outdir / "preflight_summary.json")

    print("=" * 118)
    print("HER2 FINAL TEST — PREFLIGHT PASSED")
    print("=" * 118)
    print(f"seeds       : {seeds}")
    print(f"H1 K        : {H1_K} (1 positive + 1 negative; TRAIN only)")
    print(f"H2          : candidate_pool={H2_CANDIDATE_POOL}, K={H2_K}, alpha={FIXED_ALPHA:g}")
    print("TEST        : NOT READ")
    print("selection   : FROZEN; no TEST-dependent tuning is implemented")
    print("=" * 118)
    return out


# =============================================================================
# TEST shared candidate preparation (TEST is opened here, and only here+worker)
# =============================================================================

def prepare_test_shared_candidates(args, h0_mod, h2_mod):
    outdir = Path(args.output_dir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    cand_path = outdir / "shared_test_candidates_v1.npz"
    manifest_path = outdir / "test_manifest.csv"
    audit_path = outdir / "shared_test_candidate_audit.json"

    ds = load_from_disk(str(Path(args.data_path).expanduser().resolve()))
    if args.test_split not in ds:
        raise RuntimeError(
            f"Dataset has no TEST split named '{args.test_split}'. Available={list(ds.keys())}"
        )
    test_hf = ds[args.test_split]
    validate_test_contract(test_hf)
    test_manifest = h0_mod.build_manifest(test_hf)
    test_manifest.to_csv(manifest_path, index=False)

    ref_seed = parse_ints(args.seeds)[0]
    train_manifest = pd.read_csv(
        Path(args.h0_dir).expanduser().resolve()
        / f"seed_{ref_seed}"
        / "train_manifest.csv"
    )
    train_manifest["cdr3"] = train_manifest["cdr3"].astype(str).str.strip().str.upper()
    test_manifest["cdr3"] = test_manifest["cdr3"].astype(str).str.strip().str.upper()

    bank_seqs = train_manifest["cdr3"].tolist()
    test_seqs = test_manifest["cdr3"].tolist()
    bank_codes = h2_mod.encode_sequences(bank_seqs)
    test_codes = h2_mod.encode_sequences(test_seqs)
    wt_code = h2_mod.encode_sequences([H2_WT_CDR3])[0]

    test_cand = h2_mod.build_candidate_split(
        query_codes=test_codes,
        bank_codes=bank_codes,
        wt_code=wt_code,
        candidate_pool=H2_CANDIDATE_POOL,
        block_size=int(args.candidate_build_block),
        split_name="test",
    )
    np.savez_compressed(
        cand_path,
        test_candidate_idx=test_cand["candidate_idx"],
        test_hamming=test_cand["hamming"],
        test_pos_jaccard=test_cand["pos_jaccard"],
        test_exact_jaccard=test_cand["exact_jaccard"],
        test_min_hamming=test_cand["min_hamming"],
        test_exact_train_count=test_cand["exact_train_count"],
    )

    audit = {
        "n_test": int(len(test_manifest)),
        "test_key_sha256": ordered_key_hash(
            test_manifest[["sample_id", "label", "cdr3"]]
        ),
        "candidate_pool": H2_CANDIDATE_POOL,
        "exact_cdr3_exclusion": True,
        "min_hamming_mean": float(np.mean(test_cand["min_hamming"])),
        "min_hamming_median": float(np.median(test_cand["min_hamming"])),
        "min_hamming_max": int(np.max(test_cand["min_hamming"])),
        "queries_with_exact_train_match_before_exclusion": int(
            np.sum(test_cand["exact_train_count"] > 0)
        ),
        "test_read": True,
        "note": "Final confirmatory TEST evaluation; no selection uses TEST labels.",
    }
    dump_json(audit, audit_path)

    print("=" * 118)
    print("HER2 FINAL TEST — SHARED TEST CANDIDATES READY")
    print("=" * 118)
    print(f"TEST N             : {len(test_manifest):,}")
    print(
        "min-Hamming mean/median/max: "
        f"{audit['min_hamming_mean']:.3f} / "
        f"{audit['min_hamming_median']:.3f} / {audit['min_hamming_max']}"
    )
    print(f"saved              : {cand_path}")
    print("=" * 118)
    return cand_path


# =============================================================================
# H0 inference / test embeddings
# =============================================================================

def run_h0_test(args, seed, checkpoint, device, test_hf, h0_mod):
    train_module, _ = h0_mod.import_training_module(args.train_script)

    qwen_tok = AutoTokenizer.from_pretrained(
        args.qwen_path, trust_remote_code=True
    )
    if qwen_tok.pad_token is None:
        qwen_tok.pad_token = qwen_tok.eos_token
    esm_tok = AutoTokenizer.from_pretrained(args.esm_path)

    neg_ids = qwen_tok.encode("0", add_special_tokens=False)
    pos_ids = qwen_tok.encode("1", add_special_tokens=False)
    if len(neg_ids) != 1 or len(pos_ids) != 1:
        raise RuntimeError("Native Qwen labels '0'/'1' must each be one token")
    neg_id, pos_id = int(neg_ids[0]), int(pos_ids[0])

    checkpoint_file = h0_mod.resolve_checkpoint_file(checkpoint)
    metadata_path = h0_mod.find_upward(checkpoint_file, "run_metadata.json")
    meta = h0_mod.load_json_optional(metadata_path)
    state = h0_mod.load_checkpoint_state(checkpoint_file)
    recon_cli = SimpleNamespace(
        qwen_path=args.qwen_path,
        esm_path=args.esm_path,
        mlp_ckpt=args.mlp_ckpt,
        fallback_esm_lora_alpha=128,
        fallback_qwen_lora_alpha=128,
    )
    model_args, reconstruction = h0_mod.reconstruct_model_args(recon_cli, meta, state)
    model = train_module.HER2DiscriminativeModel(
        model_args, qwen_tok, neg_id, pos_id
    )
    h0_mod.load_lightweight_state(model, checkpoint_file, state)
    del state
    model.to(device)
    model.eval()

    pred = h0_mod.predict_validation_exact(
        model=model,
        hf_split=test_hf,
        train_module=train_module,
        qwen_tokenizer=qwen_tok,
        esm_tokenizer=esm_tok,
        max_seq_length=int(args.max_seq_length),
        batch_size=int(args.h0_eval_batch_size),
        num_workers=int(args.num_workers),
        device=device,
    )
    _, test_emb = h0_mod.extract_retrieval_embeddings(
        model=model,
        hf_split=test_hf,
        split_name="test",
        esm_tokenizer=esm_tok,
        max_seq_length=int(args.max_seq_length),
        batch_size=int(args.h0_embedding_batch_size),
        num_workers=int(args.num_workers),
        device=device,
    )

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return pred, test_emb, qwen_tok, esm_tok, reconstruction


# =============================================================================
# H1 frozen checkpoint inference
# =============================================================================

@torch.inference_mode()
def predict_h1(model, dataset, collator, device, batch_size, num_workers):
    loader = DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=(device.type == "cuda"),
        collate_fn=collator,
    )
    zs, ys = [], []
    model.eval()
    for step, batch in enumerate(loader, start=1):
        labels = batch.pop("labels").numpy().astype(np.int64)
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        out = model(**batch, labels=None)
        z = out["logits"].detach().float().cpu().numpy().reshape(-1)
        zs.append(z)
        ys.append(labels)
        if step % 20 == 0 or step == len(loader):
            done = min(step * int(batch_size), len(dataset))
            print(f"[H1 TEST] {done:,}/{len(dataset):,}", flush=True)
    return np.concatenate(zs).astype(np.float32), np.concatenate(ys).astype(np.int64)


def run_h1_test(
    args,
    seed,
    device,
    ds,
    test_hf,
    test_manifest,
    test_emb,
    qwen_tok,
    esm_tok,
    h1_mod,
):
    h0_seed = Path(args.h0_dir).expanduser().resolve() / f"seed_{seed}"
    h1_seed = Path(args.h1_dir).expanduser().resolve() / f"seed_{seed}"

    train_manifest = pd.read_csv(h0_seed / "train_manifest.csv")
    train_emb = np.load(h0_seed / "train_retrieval_embeddings.npy").astype(np.float32)

    pairs = h1_mod.build_pairs_for_split(
        seed=seed,
        split_name="test",
        query_manifest=test_manifest,
        query_emb=test_emb,
        train_manifest=train_manifest,
        train_emb=train_emb,
        exclude_exact_cdr3=True,
    )
    pair_audit = h1_mod.audit_pairs(
        pairs,
        "test",
        train_manifest,
        test_manifest,
    )

    summary = load_json(h1_seed / "experiment_summary.json")
    arch = summary["architecture"]
    model_args = SimpleNamespace(
        qwen_path=args.qwen_path,
        esm_path=args.esm_path,
        mlp_ckpt=args.mlp_ckpt,
        esm_lora_r=int(arch["esm_lora_r"]),
        esm_lora_alpha=int(arch["esm_lora_alpha"]),
        esm_lora_dropout=float(arch["esm_lora_dropout"]),
        qwen_lora_r=int(arch["qwen_lora_r"]),
        qwen_lora_alpha=int(arch["qwen_lora_alpha"]),
        qwen_lora_dropout=float(arch["qwen_lora_dropout"]),
        use_dora=bool(arch["use_dora"]),
        freeze_norms=bool(arch["freeze_norms"]),
        freeze_embed_lm_head=bool(arch["freeze_embed_lm_head"]),
    )

    neg_ids = qwen_tok.encode("0", add_special_tokens=False)
    pos_ids = qwen_tok.encode("1", add_special_tokens=False)
    neg_id, pos_id = int(neg_ids[0]), int(pos_ids[0])

    test_set = h1_mod.HER2K2ICLDataset(
        query_hf=test_hf,
        train_hf=ds["train"],
        pairs=pairs,
        qwen_tokenizer=qwen_tok,
        esm_tokenizer=esm_tok,
        neg_token_id=neg_id,
        pos_token_id=pos_id,
        max_seq_length=int(args.max_seq_length),
    )
    collator = h1_mod.K2ICLCollator(
        qwen_pad_id=qwen_tok.pad_token_id,
        esm_pad_id=esm_tok.pad_token_id,
    )

    model = h1_mod.HER2IndependentK2ICLModel(
        args=model_args,
        neg_token_id=neg_id,
        pos_token_id=pos_id,
    )
    state = load_state_file(h1_seed / "best_model")
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(
            f"seed {seed}: unexpected H1 checkpoint keys:\n"
            + "\n".join(incompatible.unexpected_keys[:50])
        )
    del state
    model.to(device)
    model.eval()

    z, y = predict_h1(
        model, test_set, collator, device,
        args.h1_eval_batch_size, args.num_workers,
    )
    expected_y = np.asarray(test_hf["label"], dtype=np.int64)
    if not np.array_equal(y, expected_y):
        raise RuntimeError(f"seed {seed}: H1 TEST label order mismatch")

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return z, sigmoid_np(z), pairs, pair_audit


# =============================================================================
# H2 frozen LMF inference
# =============================================================================

def run_h2_test(
    args,
    seed,
    device,
    test_manifest,
    test_emb,
    shared_candidates,
    h2_mod,
):
    h0_seed = Path(args.h0_dir).expanduser().resolve() / f"seed_{seed}"
    h2_seed = Path(args.h2_dir).expanduser().resolve() / f"seed_{seed}"

    train_manifest = pd.read_csv(h0_seed / "train_manifest.csv")
    train_manifest["cdr3"] = train_manifest["cdr3"].astype(str).str.strip().str.upper()
    train_manifest["label"] = train_manifest["label"].astype(int)
    train_emb = np.load(h0_seed / "train_retrieval_embeddings.npy").astype(np.float32)

    bank_sequences = train_manifest["cdr3"].to_numpy()
    bank_labels = train_manifest["label"].to_numpy(dtype=np.int64)
    test_sequences = test_manifest["cdr3"].astype(str).str.strip().str.upper().to_numpy()
    train_prior = float(bank_labels.mean())

    esmcos = h2_mod.candidate_cosine_gpu(
        bank_emb=train_emb,
        query_emb=test_emb,
        candidate_idx=shared_candidates["test_candidate_idx"],
        device=device,
        query_batch_size=int(args.retrieval_query_batch_size),
        split_name="test",
    )
    retr_args = SimpleNamespace(
        temperature=H2_TEMPERATURE,
        beta_pos=H2_BETA_POS,
        beta_exact=H2_BETA_EXACT,
        beta_esm=H2_BETA_ESM,
        k=H2_K,
        prior_strength=H2_PRIOR_STRENGTH,
    )
    graph = h2_mod.finalize_topk_graph(
        candidate_idx=shared_candidates["test_candidate_idx"],
        hamming=shared_candidates["test_hamming"],
        posj=shared_candidates["test_pos_jaccard"],
        exactj=shared_candidates["test_exact_jaccard"],
        esmcos=esmcos,
        bank_labels=bank_labels,
        train_prior=train_prior,
        args=retr_args,
    )

    X_test, layout = h2_mod.build_lmf_tensor(
        query_sequences=test_sequences,
        graph=graph,
        bank_sequences=bank_sequences,
        bank_labels=bank_labels,
        train_prior=train_prior,
        aa_rate_prior_strength=H2_AA_RATE_PRIOR_STRENGTH,
    )
    saved_layout = load_json(h2_seed / "lmf_feature_layout.json")
    if layout != saved_layout:
        raise RuntimeError(
            f"seed {seed}: TEST LMF layout differs from frozen H2 layout\n"
            f"current={layout}\nsaved={saved_layout}"
        )

    scaler = np.load(h2_seed / "variant_lmf_full" / "scaler.npz")
    mu = scaler["mu"].astype(np.float32)
    sd = scaler["sd"].astype(np.float32)
    X_scaled = h2_mod.apply_scaler(X_test, mu, sd, layout)
    X_scaled = h2_mod.apply_variant_mask(X_scaled, "lmf_full", layout)

    model_args = SimpleNamespace(
        hidden_dim=H2_HIDDEN_DIM,
        num_heads=H2_NUM_HEADS,
        num_layers=H2_NUM_LAYERS,
        ff_dim=H2_FF_DIM,
        dropout=H2_DROPOUT,
    )
    model = h2_mod.make_model(model_args, X_scaled.shape[-1]).to(device)
    state = torch.load(
        h2_seed / "variant_lmf_full" / "model_state.pt",
        map_location="cpu",
        weights_only=False,
    )
    model.load_state_dict(state, strict=True)
    del state

    z_lmf = h2_mod.predict_logits(
        model, X_scaled, device, int(args.h2_eval_batch_size)
    ).astype(np.float32)
    p_lmf = sigmoid_np(z_lmf)
    evidence = safe_logit_np(p_lmf) - float(safe_logit_np(train_prior))

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return p_lmf, evidence, graph, train_prior


# =============================================================================
# Per-seed TEST worker
# =============================================================================

def run_worker(args):
    if args.worker_seed is None or args.worker_checkpoint is None:
        raise ValueError("worker mode requires --worker_seed and --worker_checkpoint")
    if args.shared_test_candidates is None:
        raise ValueError("worker mode requires --shared_test_candidates")

    seed = int(args.worker_seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.cuda.set_device(device)

    outdir = Path(args.output_dir).expanduser().resolve()
    seed_dir = outdir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    done_marker = seed_dir / "seed_test_summary.json"
    if done_marker.exists() and not args.overwrite:
        print(f"[seed {seed}] completed TEST artifact exists; reusing {done_marker}")
        return

    paths = script_paths(args)
    h0_mod = import_module_from_path(paths["h0"], f"her2_h0_final_seed_{seed}")
    h1_mod = import_module_from_path(paths["h1"], f"her2_h1_final_seed_{seed}")
    h2_mod = import_module_from_path(paths["h2"], f"her2_h2_final_seed_{seed}")

    ds = load_from_disk(str(Path(args.data_path).expanduser().resolve()))
    if args.test_split not in ds:
        raise RuntimeError(f"Missing TEST split '{args.test_split}'")
    test_hf = ds[args.test_split]
    validate_test_contract(test_hf)
    test_manifest = h0_mod.build_manifest(test_hf)

    shared_npz = np.load(args.shared_test_candidates, allow_pickle=False)
    shared = {k: shared_npz[k] for k in shared_npz.files}
    if shared["test_candidate_idx"].shape[0] != len(test_hf):
        raise RuntimeError(f"seed {seed}: shared TEST candidate row mismatch")

    print("=" * 118)
    print(f"HER2 FINAL FROZEN TEST | seed={seed}")
    print("=" * 118)
    print(f"device      : {device}")
    print(f"TEST N      : {len(test_hf):,}")
    print("H1          : frozen K=2, TRAIN-only, exact CDR-H3 excluded")
    print("H2          : frozen candidate_pool=256, K=64, lmf_full")
    print("fusion      : alpha=1; no search")
    print("=" * 118)

    # H0: exact Pure-SFT prediction + seed-specific adapted ESM TEST embeddings.
    h0_pred, test_emb, qwen_tok, esm_tok, h0_reconstruction = run_h0_test(
        args=args,
        seed=seed,
        checkpoint=args.worker_checkpoint,
        device=device,
        test_hf=test_hf,
        h0_mod=h0_mod,
    )
    y = h0_pred["label"].astype(np.int64)
    z_sft = h0_pred["logit_diff"].astype(np.float64)
    p_sft = h0_pred["pred_prob"].astype(np.float64)

    np.save(seed_dir / "test_retrieval_embeddings.npy", test_emb.astype(np.float32))
    test_manifest.to_csv(seed_dir / "test_manifest.csv", index=False)

    # H1 frozen ICL.
    z_icl, p_icl, pairs, pair_audit = run_h1_test(
        args=args,
        seed=seed,
        device=device,
        ds=ds,
        test_hf=test_hf,
        test_manifest=test_manifest,
        test_emb=test_emb,
        qwen_tok=qwen_tok,
        esm_tok=esm_tok,
        h1_mod=h1_mod,
    )
    pairs.to_csv(seed_dir / "test_pairs.csv", index=False)
    dump_json(pair_audit, seed_dir / "test_pair_audit.json")

    # Free tokenizer references only after H1 has finished.
    del qwen_tok, esm_tok

    # H2 frozen LMF.
    p_lmf, e_lmf, graph, train_prior = run_h2_test(
        args=args,
        seed=seed,
        device=device,
        test_manifest=test_manifest,
        test_emb=test_emb,
        shared_candidates=shared,
        h2_mod=h2_mod,
    )
    h2_mod.save_graph(seed_dir / "test_retrieval_graph.npz", graph)

    p_sft_lmf = sigmoid_np(z_sft + FIXED_ALPHA * e_lmf)
    p_icl_lmf = sigmoid_np(z_icl.astype(np.float64) + FIXED_ALPHA * e_lmf)

    # Final per-sample TEST artifact.
    pred_df = pd.DataFrame({
        "row_index": np.arange(len(test_hf), dtype=np.int64),
        "sample_id": test_manifest["sample_id"].astype(str),
        "cdr3": test_manifest["cdr3"].astype(str),
        "label": y,
        "pure_sft_logit": z_sft,
        "pure_sft_prob": p_sft,
        "icl_logit_diff": z_icl,
        "icl_prob": p_icl,
        "lmf_full_prob": p_lmf,
        "lmf_evidence": e_lmf,
        "puresft_plus_lmf_alpha1_prob": p_sft_lmf,
        "icl_plus_lmf_alpha1_prob": p_icl_lmf,
        "demo1_sample_id": pairs["demo1_sample_id"].astype(str),
        "demo1_label": pairs["demo1_label"].astype(int),
        "demo1_hamming": pairs["demo1_hamming"].astype(int),
        "demo1_cosine": pairs["demo1_cosine"].astype(float),
        "demo2_sample_id": pairs["demo2_sample_id"].astype(str),
        "demo2_label": pairs["demo2_label"].astype(int),
        "demo2_hamming": pairs["demo2_hamming"].astype(int),
        "demo2_cosine": pairs["demo2_cosine"].astype(float),
    })
    pred_df.to_csv(seed_dir / "test_predictions.csv", index=False)

    methods = {
        "pure_sft": p_sft,
        "independent_k2_icl": p_icl,
        "puresft_plus_lmf_alpha1": p_sft_lmf,
        "icl_plus_lmf_alpha1": p_icl_lmf,
    }
    rows = []
    for method in METHOD_ORDER:
        rows.append({"seed": seed, "method": method, **evaluate_binary(y, methods[method])})
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(seed_dir / "test_metrics.csv", index=False)

    # Internal algebraic audits: these are protocol audits, not selection.
    audit = {
        "seed": seed,
        "n_test": int(len(test_hf)),
        "test_key_sha256": ordered_key_hash(
            test_manifest[["sample_id", "label", "cdr3"]]
        ),
        "train_prior": float(train_prior),
        "h0_reconstruction": h0_reconstruction,
        "h1_pair_audit": pair_audit,
        "h2_test_mean_topk_hamming": float(graph["mean_hamming_topk"].mean()),
        "fusion": {
            "alpha": FIXED_ALPHA,
            "puresft_plus_lmf_formula": "sigmoid(z_sft + e_lmf)",
            "icl_plus_lmf_formula": "sigmoid(z_icl + e_lmf)",
        },
        "metrics": rows,
        "test_read": True,
        "selection_on_test": False,
    }
    dump_json(audit, done_marker)

    print("\n" + "=" * 118)
    print(f"HER2 FINAL TEST — SEED {seed} COMPLETE")
    print("=" * 118)
    print(
        per_seed[["method", "roc_auc", "pr_auc", "mcc_05", "f1_05"]]
        .to_string(index=False, float_format=lambda x: f"{x:.6f}")
    )
    print("=" * 118)


# =============================================================================
# Aggregate final TEST main table
# =============================================================================

def aggregate_method_metrics(per_seed_df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "roc_auc", "pr_auc", "mcc_05", "f1_05",
        "accuracy_05", "precision_05", "recall_05",
    ]
    rows = []
    for method in METHOD_ORDER:
        sub = per_seed_df[per_seed_df["method"] == method].copy()
        if len(sub) == 0:
            raise RuntimeError(f"Missing TEST metrics for method={method}")
        row = {"method": method, "n_seeds": int(len(sub))}
        for metric in metrics:
            vals = sub[metric].to_numpy(dtype=np.float64)
            row[f"{metric}_mean"] = float(vals.mean())
            row[f"{metric}_sd_sample"] = (
                float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            )
        rows.append(row)
    return pd.DataFrame(rows)


def build_main_table(per_seed_df: pd.DataFrame, aggregate: pd.DataFrame, seeds: Sequence[int]):
    rows = []
    for method in METHOD_ORDER:
        a = aggregate[aggregate["method"] == method].iloc[0]
        row = {"method": method}
        for seed in seeds:
            s = per_seed_df[
                (per_seed_df["method"] == method) & (per_seed_df["seed"] == seed)
            ]
            if len(s) != 1:
                raise RuntimeError(f"Expected one TEST row for {method}, seed={seed}")
            r = s.iloc[0]
            row[f"seed_{seed}_roc_auc"] = float(r["roc_auc"])
            row[f"seed_{seed}_pr_auc"] = float(r["pr_auc"])
            row[f"seed_{seed}_mcc_05"] = float(r["mcc_05"])
            row[f"seed_{seed}_f1_05"] = float(r["f1_05"])
        for metric in ("roc_auc", "pr_auc", "mcc_05", "f1_05"):
            row[f"{metric}_mean"] = float(a[f"{metric}_mean"])
            row[f"{metric}_sd_sample"] = float(a[f"{metric}_sd_sample"])
        rows.append(row)
    return pd.DataFrame(rows)


def build_paired_deltas(per_seed_df: pd.DataFrame, seeds: Sequence[int]):
    comparisons = [
        ("independent_k2_icl", "pure_sft"),
        ("puresft_plus_lmf_alpha1", "pure_sft"),
        ("icl_plus_lmf_alpha1", "pure_sft"),
        ("icl_plus_lmf_alpha1", "independent_k2_icl"),
        ("icl_plus_lmf_alpha1", "puresft_plus_lmf_alpha1"),
    ]
    metrics = ["roc_auc", "pr_auc", "mcc_05", "f1_05"]
    keyed = {
        (int(r.seed), str(r.method)): r
        for r in per_seed_df.itertuples(index=False)
    }
    rows = []
    for new, ref in comparisons:
        for metric in metrics:
            vals = []
            row = {
                "comparison": f"{new}_minus_{ref}",
                "new_method": new,
                "reference_method": ref,
                "metric": metric,
            }
            for seed in seeds:
                d = float(
                    getattr(keyed[(seed, new)], metric)
                    - getattr(keyed[(seed, ref)], metric)
                )
                row[f"seed_{seed}"] = d
                vals.append(d)
            arr = np.asarray(vals, dtype=np.float64)
            row["mean_delta"] = float(arr.mean())
            row["sd_sample"] = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
            rows.append(row)
    return pd.DataFrame(rows)


def run_aggregate(args):
    seeds = parse_ints(args.seeds)
    outdir = Path(args.output_dir).expanduser().resolve()
    rows = []
    test_hashes = []
    for seed in seeds:
        seed_dir = outdir / f"seed_{seed}"
        metrics_path = seed_dir / "test_metrics.csv"
        summary_path = seed_dir / "seed_test_summary.json"
        if not metrics_path.exists() or not summary_path.exists():
            raise FileNotFoundError(
                f"seed {seed} TEST worker incomplete: {metrics_path} / {summary_path}"
            )
        df = pd.read_csv(metrics_path)
        if len(df) != len(METHOD_ORDER):
            raise RuntimeError(f"seed {seed}: unexpected number of TEST methods")
        rows.append(df)
        test_hashes.append(load_json(summary_path)["test_key_sha256"])

    if len(set(test_hashes)) != 1:
        raise RuntimeError(f"TEST row/key hashes differ across seeds: {test_hashes}")

    per_seed = pd.concat(rows, ignore_index=True)
    per_seed["seed"] = per_seed["seed"].astype(int)
    per_seed["method"] = pd.Categorical(
        per_seed["method"], categories=METHOD_ORDER, ordered=True
    )
    per_seed = per_seed.sort_values(["seed", "method"]).reset_index(drop=True)
    per_seed["method"] = per_seed["method"].astype(str)
    per_seed.to_csv(outdir / "per_seed_test_metrics.csv", index=False)

    aggregate = aggregate_method_metrics(per_seed)
    aggregate.to_csv(outdir / "aggregate_test_metrics.csv", index=False)

    main_table = build_main_table(per_seed, aggregate, seeds)
    main_table.to_csv(outdir / "test_main_table.csv", index=False)

    deltas = build_paired_deltas(per_seed, seeds)
    deltas.to_csv(outdir / "paired_test_seed_deltas.csv", index=False)

    summary = {
        "protocol": {
            "name": "HER2 final frozen TEST v1",
            "methods": METHOD_ORDER,
            "seeds": seeds,
            "fusion_alpha": FIXED_ALPHA,
            "threshold": 0.5,
            "test_dependent_selection": False,
            "test_read": True,
        },
        "aggregate_test_metrics": aggregate.to_dict(orient="records"),
        "paired_seed_deltas": deltas.to_dict(orient="records"),
        "test_key_sha256": test_hashes[0],
    }
    dump_json(summary, outdir / "final_test_summary.json")

    print("\n" + "=" * 132)
    print("HER2 FINAL FROZEN TEST — MAIN TABLE")
    print("=" * 132)
    show_cols = ["seed", "method", "roc_auc", "pr_auc", "mcc_05", "f1_05"]
    print(per_seed[show_cols].to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print("\n" + "-" * 132)
    print("3-SEED AGGREGATE")
    print("-" * 132)
    for r in aggregate.itertuples(index=False):
        print(
            f"{r.method:30s} "
            f"AUC {r.roc_auc_mean:.6f} ± {r.roc_auc_sd_sample:.6f}  "
            f"PR {r.pr_auc_mean:.6f} ± {r.pr_auc_sd_sample:.6f}  "
            f"MCC {r.mcc_05_mean:.6f} ± {r.mcc_05_sd_sample:.6f}  "
            f"F1 {r.f1_05_mean:.6f} ± {r.f1_05_sd_sample:.6f}"
        )

    print("\n" + "-" * 132)
    print("KEY PAIRED TEST DELTAS")
    print("-" * 132)
    for comparison in [
        "independent_k2_icl_minus_pure_sft",
        "puresft_plus_lmf_alpha1_minus_pure_sft",
        "icl_plus_lmf_alpha1_minus_pure_sft",
        "icl_plus_lmf_alpha1_minus_puresft_plus_lmf_alpha1",
    ]:
        sub = deltas[deltas["comparison"] == comparison]
        print(comparison)
        for metric in ["roc_auc", "pr_auc", "mcc_05", "f1_05"]:
            rr = sub[sub["metric"] == metric].iloc[0]
            print(
                f"  {metric:8s} {rr['mean_delta']:+.6f} ± {rr['sd_sample']:.6f}"
            )

    print("=" * 132)
    print(f"output: {outdir}")
    print("FINAL TEST COMPLETE — protocol frozen; do not retune from these results.")
    print("=" * 132)


# =============================================================================
# Master TEST launcher
# =============================================================================

def worker_command(args, seed: int, checkpoint: str, shared_path: Path):
    paths = script_paths(args)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--stage", "worker",
        "--worker_seed", str(seed),
        "--worker_checkpoint", str(checkpoint),
        "--shared_test_candidates", str(shared_path),
        "--device", "cuda:0",
        "--seeds", args.seeds,
        "--data_path", str(args.data_path),
        "--test_split", str(args.test_split),
        "--train_script", str(args.train_script),
        "--qwen_path", str(args.qwen_path),
        "--esm_path", str(args.esm_path),
        "--mlp_ckpt", str(args.mlp_ckpt),
        "--h0_dir", str(args.h0_dir),
        "--h1_dir", str(args.h1_dir),
        "--h2_dir", str(args.h2_dir),
        "--output_dir", str(args.output_dir),
        "--h0_script", str(paths["h0"]),
        "--h1_script", str(paths["h1"]),
        "--h2_script", str(paths["h2"]),
        "--h0_eval_batch_size", str(args.h0_eval_batch_size),
        "--h0_embedding_batch_size", str(args.h0_embedding_batch_size),
        "--h1_eval_batch_size", str(args.h1_eval_batch_size),
        "--h2_eval_batch_size", str(args.h2_eval_batch_size),
        "--retrieval_query_batch_size", str(args.retrieval_query_batch_size),
        "--candidate_build_block", str(args.candidate_build_block),
        "--num_workers", str(args.num_workers),
        "--max_seq_length", str(args.max_seq_length),
    ]
    # Keep all checkpoint fields present so parse_args is identical in workers.
    for s in SEEDS_DEFAULT:
        cmd += [f"--checkpoint_{s}", str(getattr(args, f"checkpoint_{s}"))]
    if args.overwrite:
        cmd.append("--overwrite")
    return cmd


def tail_file(path: Path, n=80):
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n:])
    except Exception as e:
        return f"<could not read log: {e}>"


def run_test_master(args):
    # Preflight repeats before TEST is opened.
    run_preflight(args, write_output=True)

    seeds = parse_ints(args.seeds)
    devices = parse_strs(args.devices)
    if len(devices) < len(seeds) and not args.sequential:
        raise ValueError(
            f"Need at least {len(seeds)} devices for parallel run; got {devices}. "
            "Use --sequential to reuse devices."
        )

    outdir = Path(args.output_dir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    final_marker = outdir / "final_test_summary.json"
    if final_marker.exists() and not args.overwrite:
        raise RuntimeError(
            f"Final TEST is already complete: {final_marker}. "
            "Do not rerun/retune from TEST. Use --overwrite only if you intentionally "
            "need an exact reproducibility rerun of the frozen protocol."
        )
    if final_marker.exists() and args.overwrite:
        final_marker.unlink()

    paths = script_paths(args)
    h0_mod = import_module_from_path(paths["h0"], "her2_h0_final_master")
    h2_mod = import_module_from_path(paths["h2"], "her2_h2_final_master")

    # TEST is first opened here, after all preflight checks have passed.
    shared_path = prepare_test_shared_candidates(args, h0_mod, h2_mod)

    print("\n" + "=" * 118)
    print("HER2 FINAL FROZEN TEST — MASTER LAUNCHER")
    print("=" * 118)
    print(f"seeds      : {seeds}")
    print(f"devices    : {devices}")
    print(f"parallel   : {not args.sequential}")
    print(f"output     : {outdir}")
    print("selection  : NONE; all protocol choices frozen before TEST")
    print("=" * 118)

    if args.sequential:
        for i, seed in enumerate(seeds):
            dev = devices[i % len(devices)]
            seed_dir = outdir / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            log_path = seed_dir / "worker.log"
            if (seed_dir / "seed_test_summary.json").exists() and not args.overwrite:
                print(f"[reuse] seed={seed} already complete")
                continue
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(dev)
            cmd = worker_command(args, seed, checkpoint_for_seed(args, seed), shared_path)
            print(f"[run] seed={seed} -> physical GPU {dev} | log={log_path}")
            with open(log_path, "w", encoding="utf-8") as log:
                rc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            if rc != 0:
                raise RuntimeError(
                    f"seed={seed} failed exit={rc}; tail:\n{tail_file(log_path)}"
                )
            print(f"[done] seed={seed} on GPU {dev}")
    else:
        procs = []
        for seed, dev in zip(seeds, devices):
            seed_dir = outdir / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            log_path = seed_dir / "worker.log"
            if (seed_dir / "seed_test_summary.json").exists() and not args.overwrite:
                print(f"[reuse] seed={seed} already complete")
                continue
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(dev)
            cmd = worker_command(args, seed, checkpoint_for_seed(args, seed), shared_path)
            log = open(log_path, "w", encoding="utf-8")
            proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            procs.append((seed, dev, proc, log, log_path))
            print(
                f"[launch] seed={seed} -> physical GPU {dev} | pid={proc.pid} | log={log_path}"
            )

        failures = []
        for seed, dev, proc, log, log_path in procs:
            rc = proc.wait()
            log.close()
            if rc != 0:
                failures.append((seed, rc, log_path))
            else:
                print(f"[done] seed={seed} on GPU {dev}")
        if failures:
            msg = []
            for seed, rc, log_path in failures:
                msg.append(
                    f"\n[FAILED] seed={seed} exit={rc}; tail of {log_path}:\n"
                    + tail_file(log_path)
                )
            raise RuntimeError("\n".join(msg))

    run_aggregate(args)


# =============================================================================
# Entry point
# =============================================================================

def main():
    args = parse_args()
    if args.stage == "preflight":
        run_preflight(args, write_output=True)
    elif args.stage == "test":
        run_test_master(args)
    elif args.stage == "worker":
        run_worker(args)
    elif args.stage == "aggregate":
        run_aggregate(args)
    else:
        raise ValueError(args.stage)


if __name__ == "__main__":
    main()
