#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
audit_bcell_cdr3_aware_retrieval_feasibility_v1_2_robust.py
===================================================

TRAIN-only / honest-OOF feasibility audit for mechanism-guided B-cell retrieval.

FROZEN SCIENTIFIC HYPOTHESIS
----------------------------
Mechanism discovery is CLOSED. Cross-fold exact ablation established that the
canonical positive PCLF signal is predominantly CDR-H3-centered.

The next falsifiable question is:

    If CDR-H3 is the effective biological information unit, does retrieving
    class-conditional neighbors IN CDR-H3 space produce a better local
    discriminative field than the current global adapted-ESM retrieval?

This script does NOT touch Fold0 TEST labels and does NOT train a new model.

PRIMARY COMPARISON
------------------
All three retrievers use:
    - the SAME Fold0 TRAIN memory;
    - exact full-sequence-group exclusion;
    - class-conditional K=8 unique neighbors;
    - the SAME PCLF mathematics;
    - the SAME CDR3-only position mask;
    - M=12, prior=2, coverage=.5, minJS=1e-4, LLR clip=4;
    - the SAME honest OOF Pure-SFT top1/top2 candidate pair.

Only the RETRIEVAL REPRESENTATION changes:

1) GLOBAL_ESM
   Existing Fold0 retained task-adapted ESM mean embedding.

2) CDR3_ESM   [PRIMARY]
   Mean of the SAME task-adapted ESM residue hidden states, but only over
   physical residues mapped by ANARCI/IMGT to CDR3.

3) CDR3_SEQ   [NON-NEURAL CONTROL]
   Fixed 20 normalized CDR3 positional bins x 20 amino-acid one-hot features,
   plus normalized CDR3 length. No fitted parameters.

WHY TRAIN-ONLY / OOF
--------------------
Queries are Fold0 TRAIN rows, but their candidate top1/top2 classes come ONLY
from cross-fitted OOF Pure-SFT probabilities produced by other holdout models.
The query's exact full-sequence group is excluded from every retrieval bank.

Primary evaluation subset:
    OOF covered AND true label in OOF Pure-SFT top2.

This makes pair-evidence direction evaluable without using Fold0 TEST for
method choice.

PRIMARY ENDPOINT
----------------
For each query q with OOF candidates (c1,c2), the CDR3-restricted field R12(q)
supports c1 when positive and c2 when negative.

Primary metric:
    pairACC_all = fraction whose field-supported candidate equals truth,
                  with exact zero evidence deterministically tied to c1.

Primary predeclared GO gate for CDR3_ESM vs GLOBAL_ESM:
    delta pairACC >= +0.005
    AND exact-sequence-cluster bootstrap 95% CI lower bound > 0.

CDR3_SEQ is a control and does not enter the primary GO gate.

Secondary metrics:
    - informative pairACC
    - informative fraction
    - mean selected positions
    - OOF top2 corrected accuracy with frozen alpha=3
      (log probability differences preserve the binary log-odds scale)

IMPORTANT
---------
This is a RETRIEVAL feasibility audit, not another mechanism-discovery search.
Do NOT tune K/M/alpha/region/GO threshold after seeing this output.

DEPENDENCIES / EXISTING ARTIFACTS
---------------------------------
Fold0 data:
  .../QAs/stage2_sft_bcell_10holdout_seed888_clean/fold_0/

Retained adapted-ESM cache:
  .../analysis/bcell_highcap_retained_cache_v1/fold_0/cache/train.merged.npz

Honest OOF artifact:
  .../analysis/bcell_crossfitted_episodic_icl_v1/fold_0/
      episodic_context_v1.npz

IMGT numbering:
  .../analysis/bcell_imgt_region_mapping_v1/fold_0/
      imgt_numbering_cache_anarci.pkl.gz

Fold0 retained HighCap checkpoint:
  .../trained_models/SFT/sft_bcell_native_highcap_v3_seed888/fold_0/
      native0to5_r128_dora_norm_fold0/{checkpoint-*/pytorch_model.bin | ...}

RUN
---
CUDA_VISIBLE_DEVICES=0 \
python audit_bcell_cdr3_aware_retrieval_feasibility_v1_2_robust.py

Stages are resumable:
    --stage extract     # create CDR3-ESM embeddings only
    --stage audit       # use existing embeddings, run retrieval + PCLF
    --stage all         # default

OUTPUT
------
.../analysis/bcell_cdr3_aware_retrieval_feasibility_v1/fold_0/

    cdr3_esm_train_embeddings.npy
    cdr3_esm_extraction_meta.json
    cdr3_seq_train_features.npy
    audit_query_indices.npy

    retrieval_GLOBAL_ESM.npz
    retrieval_CDR3_ESM.npz
    retrieval_CDR3_SEQ.npz

    pair_evidence_arrays.npz
    retriever_summary.csv
    bootstrap_primary.csv
    per_boundary_summary.csv
    summary.json
"""

from __future__ import annotations

import argparse
import csv
import gc
import gzip
import json
import math
import os
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np


# =============================================================================
# Environment compatibility: broken sklearn/pandas ABI guard
# =============================================================================

def install_transformers_sklearn_shim_if_needed():
    """
    Some recent transformers versions import sklearn.metrics.roc_curve from
    generation.candidate_generator even though this script never uses sklearn.

    In the current immunellm environment sklearn -> pandas fails because pandas
    was compiled against a different NumPy ABI.  We must NOT repair/upgrade the
    environment for this audit.

    If sklearn imports normally, do nothing.
    If it fails, install a tiny in-process sklearn.metrics shim containing only
    roc_curve.  The placeholder MUST never be called by this script; it exists
    solely to let transformers import its ESM classes without traversing the
    broken pandas binary.
    """
    import importlib.machinery
    import sys
    import types

    try:
        from sklearn.metrics import roc_curve as _unused_roc_curve  # noqa: F401
        return False
    except Exception as e:
        # Remove half-imported modules left by the failed sklearn/pandas import.
        for name in list(sys.modules):
            if name == "sklearn" or name.startswith("sklearn."):
                sys.modules.pop(name, None)
            if name == "pandas" or name.startswith("pandas."):
                sys.modules.pop(name, None)

        sklearn_mod = types.ModuleType("sklearn")
        metrics_mod = types.ModuleType("sklearn.metrics")

        sklearn_mod.__path__ = []
        sklearn_mod.__package__ = "sklearn"
        sklearn_mod.__spec__ = importlib.machinery.ModuleSpec(
            "sklearn", loader=None, is_package=True
        )

        metrics_mod.__package__ = "sklearn"
        metrics_mod.__spec__ = importlib.machinery.ModuleSpec(
            "sklearn.metrics", loader=None, is_package=False
        )

        def _roc_curve_placeholder(*args, **kwargs):
            raise RuntimeError(
                "transformers unexpectedly called sklearn.metrics.roc_curve. "
                "This CDR3 retrieval audit does not use sklearn; the local shim "
                "exists only to bypass the environment's pandas/NumPy ABI error."
            )

        metrics_mod.roc_curve = _roc_curve_placeholder
        sklearn_mod.metrics = metrics_mod

        sys.modules["sklearn"] = sklearn_mod
        sys.modules["sklearn.metrics"] = metrics_mod

        print(
            "[env] sklearn/pandas import is ABI-broken; installed an in-process "
            "transformers-only sklearn.metrics shim. No sklearn computation "
            "will be used.",
            flush=True,
        )
        print(f"[env] original sklearn import error: {type(e).__name__}: {e}", flush=True)
        return True


# =============================================================================
# Frozen constants
# =============================================================================

NUM_CLASSES = 6
AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AA20)}
X_IDX = len(AA20)
GAP_IDX = len(AA20) + 1
N_SYMBOLS = len(AA20) + 2
EPS = 1e-12

FROZEN_K = 8
FROZEN_M = 12
FROZEN_ALPHA = 3.0
FROZEN_PRIOR = 2.0
FROZEN_MIN_COVERAGE = 0.50
FROZEN_MIN_JS = 1e-4
FROZEN_MIN_SELECTED = 2
FROZEN_LLR_CLIP = 4.0
FROZEN_EVIDENCE_CLIP = 4.0

FROZEN_MATCH = 2.0
FROZEN_MISMATCH = -1.0
FROZEN_GAP_OPEN = -6.0
FROZEN_GAP_EXTEND = -0.5

PRIMARY_MIN_DELTA_PAIRACC = 0.005

LABEL_NAMES = {
    0: "Immature B cell",
    1: "Transitional B cell",
    2: "Mature B cell",
    3: "Plasmacytes PC",
    4: "Memory IgD-",
    5: "Memory IgD+",
}

DEFAULT_DATA_BASE = (
    "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/QAs/"
    "stage2_sft_bcell_10holdout_seed888_clean"
)
DEFAULT_RETAINED_BASE = (
    "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/analysis/"
    "bcell_highcap_retained_cache_v1"
)
DEFAULT_OOF = (
    "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/analysis/"
    "bcell_crossfitted_episodic_icl_v1/fold_0/episodic_context_v1.npz"
)
DEFAULT_IMGT = (
    "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/analysis/"
    "bcell_imgt_region_mapping_v1/fold_0/imgt_numbering_cache_anarci.pkl.gz"
)
DEFAULT_SFT_BASE = (
    "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/trained_models/SFT/"
    "sft_bcell_native_highcap_v3_seed888"
)
DEFAULT_ESM = (
    "/HARD-DATA/GPJ/LLMModels/models/facebook/esm2_t33_650M_UR50D"
)
DEFAULT_OUT = (
    "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/analysis/"
    "bcell_cdr3_aware_retrieval_feasibility_v1"
)


# =============================================================================
# CLI / serialization
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Fold0 TRAIN-only CDR3-aware retrieval feasibility audit."
    )
    p.add_argument("--stage", choices=["extract", "audit", "all"], default="all")
    p.add_argument("--fold_idx", type=int, default=0)
    p.add_argument("--seed", type=int, default=888)

    p.add_argument("--data_base_dir", default=DEFAULT_DATA_BASE)
    p.add_argument("--retained_cache_base_dir", default=DEFAULT_RETAINED_BASE)
    p.add_argument("--oof_artifact", default=DEFAULT_OOF)
    p.add_argument("--imgt_numbering_cache", default=DEFAULT_IMGT)
    p.add_argument("--sft_output_base_dir", default=DEFAULT_SFT_BASE)
    p.add_argument("--state_file", default=None)
    p.add_argument("--esm_path", default=DEFAULT_ESM)
    p.add_argument("--output_base_dir", default=DEFAULT_OUT)

    # Frozen HighCap ESM PEFT architecture.
    p.add_argument("--esm_lora_r", type=int, default=128)
    p.add_argument("--esm_lora_alpha", type=int, default=256)
    p.add_argument("--esm_lora_dropout", type=float, default=0.0)

    # Extraction.
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--extract_batch_size", type=int, default=16)
    p.add_argument("--max_seq_length", type=int, default=512)
    p.add_argument("--repro_probe_n", type=int, default=64)
    p.add_argument("--min_global_embedding_cosine", type=float, default=0.999)

    # Retrieval.
    p.add_argument("--query_chunk", type=int, default=256)
    p.add_argument("--train_chunk", type=int, default=8192)
    p.add_argument("--reuse_retrieval", action=argparse.BooleanOptionalAction, default=True)

    # Optional deterministic compute cap. 0 = all primary queries.
    p.add_argument("--max_audit_queries", type=int, default=0)

    # Bootstrap.
    p.add_argument("--bootstrap_repeats", type=int, default=5000)
    p.add_argument("--bootstrap_seed", type=int, default=888)

    # Fixed primary gate.
    p.add_argument("--primary_min_delta_pairacc", type=float, default=PRIMARY_MIN_DELTA_PAIRACC)

    return p.parse_args()


def normalize_seq(x):
    return "".join(str(x).strip().upper().split())


def save_json(obj, path):
    def cv(x):
        if isinstance(x, dict):
            return {str(k): cv(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [cv(v) for v in x]
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.integer):
            return int(x)
        if isinstance(x, np.floating):
            return None if not np.isfinite(x) else float(x)
        if isinstance(x, float) and not math.isfinite(x):
            return None
        if isinstance(x, Path):
            return str(x)
        return x

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cv(obj), f, indent=2, ensure_ascii=False)


def save_csv(rows, path):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# =============================================================================
# pandas/datasets-free Fold0 TRAIN reader
# =============================================================================

def read_arrow_split(split_dir):
    import pyarrow as pa
    import pyarrow.ipc as ipc

    split_dir = Path(split_dir)
    files = sorted(split_dir.glob("*.arrow"))
    if not files:
        files = sorted(split_dir.glob("**/*.arrow"))
    if not files:
        raise FileNotFoundError(f"No Arrow files under {split_dir}")

    tables = []
    for ap in files:
        src = pa.memory_map(str(ap), "r")
        try:
            tab = ipc.open_stream(src).read_all()
        except Exception:
            try:
                src.close()
            except Exception:
                pass
            src = pa.memory_map(str(ap), "r")
            tab = ipc.open_file(src).read_all()
        tables.append(tab)
        try:
            src.close()
        except Exception:
            pass

    table = tables[0] if len(tables) == 1 else pa.concat_tables(
        tables, promote_options="default"
    )

    need = {"sequence", "label"}
    miss = need - set(table.column_names)
    if miss:
        raise RuntimeError(
            f"{split_dir} missing {sorted(miss)}; available={table.column_names}"
        )

    seqs = [normalize_seq(x) for x in table.column("sequence").to_pylist()]
    labels = np.asarray(table.column("label").to_pylist(), dtype=np.int64)
    return seqs, labels


def load_numbering(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with gzip.open(path, "rb") as f:
        payload = pickle.load(f)
    mapping = payload.get("mapping")
    if not isinstance(mapping, dict):
        raise RuntimeError(f"Malformed IMGT numbering cache: {path}")
    return mapping


def cdr3_positions(seq, numbering):
    """
    Return physical 0-based raw-sequence positions mapped to IMGT CDR3.

    Defensive rules:
      - require an existing numbering record;
      - keep only integer positions inside the raw sequence;
      - de-duplicate positions;
      - never infer/impute a missing CDR3.
    """
    rec = numbering.get(seq)
    if rec is None:
        return np.zeros(0, dtype=np.int64)
    mp = rec.get("residue_map", {})
    pos = sorted({
        int(p)
        for p, info in mp.items()
        if (
            str(info.get("region", "")) == "CDR3"
            and 0 <= int(p) < len(seq)
        )
    })
    return np.asarray(pos, dtype=np.int64)


def cdr3_string(seq, numbering):
    pos = cdr3_positions(seq, numbering)
    return "".join(seq[int(p)] for p in pos if 0 <= int(p) < len(seq))


# =============================================================================
# Data / OOF protocol
# =============================================================================

def load_protocol_inputs(args):
    if int(args.fold_idx) != 0:
        raise ValueError("v1 is intentionally Fold0 TRAIN-only.")

    fold_dir = Path(args.data_base_dir) / "fold_0"
    train_seqs, y_train = read_arrow_split(fold_dir / "train")

    retained = (
        Path(args.retained_cache_base_dir)
        / "fold_0"
        / "cache"
        / "train.merged.npz"
    )
    if not retained.is_file():
        raise FileNotFoundError(retained)

    with np.load(retained) as z:
        if "label" not in z.files or "embedding" not in z.files:
            raise RuntimeError(
                f"{retained} must contain label/embedding; available={z.files}"
            )
        y_cache = np.asarray(z["label"], dtype=np.int64)
        global_emb = np.asarray(z["embedding"], dtype=np.float32)

    if not np.array_equal(y_cache, y_train):
        raise RuntimeError("Fold0 TRAIN retained-cache label order mismatch.")
    if len(global_emb) != len(train_seqs):
        raise RuntimeError("Fold0 TRAIN embedding count mismatch.")

    oof_path = Path(args.oof_artifact)
    if not oof_path.is_file():
        raise FileNotFoundError(
            f"Missing honest OOF artifact: {oof_path}\n"
            "Run prepare_bcell_crossfitted_episodic_icl_v1.py first."
        )

    with np.load(oof_path) as z:
        needed = ["oof_mean_probs", "oof_count", "oof_covered"]
        miss = [k for k in needed if k not in z.files]
        if miss:
            raise RuntimeError(
                f"{oof_path} missing {miss}; available={z.files}"
            )
        oof_probs = np.asarray(z["oof_mean_probs"], dtype=np.float64)
        oof_count = np.asarray(z["oof_count"], dtype=np.int64)
        covered = np.asarray(z["oof_covered"], dtype=bool)

    if oof_probs.shape != (len(train_seqs), NUM_CLASSES):
        raise RuntimeError(
            f"Unexpected OOF probability shape {oof_probs.shape}; "
            f"expected {(len(train_seqs), NUM_CLASSES)}"
        )

    numbering = load_numbering(args.imgt_numbering_cache)
    missing = [s for s in set(train_seqs) if s not in numbering]
    if missing:
        raise RuntimeError(
            f"IMGT cache misses {len(missing)} unique Fold0 TRAIN sequences. "
            "Rebuild audit_bcell_imgt_region_mapping_v1 first."
        )

    # Honest OOF top2.
    order = np.argsort(-oof_probs, axis=1, kind="mergesort")
    c1 = order[:, 0].astype(np.int64)
    c2 = order[:, 1].astype(np.int64)
    truth_in_top2 = (y_train == c1) | (y_train == c2)

    primary = covered & truth_in_top2

    # Exclude queries with unusable CDR3 numbering.
    has_cdr3 = np.asarray(
        [len(cdr3_positions(s, numbering)) >= 2 for s in train_seqs],
        dtype=bool,
    )
    primary &= has_cdr3

    query_idx = np.flatnonzero(primary)

    # Optional deterministic cap by stable exact-sequence hash surrogate:
    # lexicographic (sequence, row index), no labels/performance involved.
    if int(args.max_audit_queries) > 0 and len(query_idx) > int(args.max_audit_queries):
        query_idx = np.asarray(
            sorted(
                query_idx.tolist(),
                key=lambda i: (train_seqs[int(i)], int(i)),
            )[: int(args.max_audit_queries)],
            dtype=np.int64,
        )

    if len(query_idx) == 0:
        raise RuntimeError("No honest OOF top2-truth CDR3 queries available.")

    return {
        "train_seqs": train_seqs,
        "y_train": y_train,
        "global_emb": global_emb,
        "oof_probs": oof_probs,
        "oof_count": oof_count,
        "oof_covered": covered,
        "c1": c1,
        "c2": c2,
        "query_idx": query_idx,
        "numbering": numbering,
        "retained_path": retained,
        "oof_path": oof_path,
    }


# =============================================================================
# Frozen CDR3-valid memory eligibility
# =============================================================================

def build_cdr3_valid_memory_mask(data, out_dir):
    """
    A TRAIN row is eligible to serve as retrieval memory iff its existing
    ANARCI/IMGT mapping contains >=2 physical CDR3 residues.

    IMPORTANT:
    The SAME eligibility mask is used for GLOBAL_ESM, CDR3_ESM and CDR3_SEQ.
    This prevents a memory-set confound: only the retrieval representation
    changes across the three methods.
    """
    seqs = data["train_seqs"]
    y = data["y_train"]
    numbering = data["numbering"]

    valid = np.asarray(
        [len(cdr3_positions(s, numbering)) >= FROZEN_MIN_SELECTED for s in seqs],
        dtype=bool,
    )

    path = Path(out_dir) / "cdr3_valid_memory_mask.npy"
    np.save(path, valid.astype(np.uint8))

    rows = []
    for c in range(NUM_CLASSES):
        m = y == c
        rows.append({
            "class": c,
            "class_name": LABEL_NAMES[c],
            "n_total": int(np.sum(m)),
            "n_cdr3_valid": int(np.sum(m & valid)),
            "n_cdr3_invalid": int(np.sum(m & ~valid)),
            "valid_fraction": float(np.mean(valid[m])) if np.any(m) else float("nan"),
        })
    save_csv(rows, Path(out_dir) / "cdr3_memory_eligibility_by_class.csv")

    print(
        f"[CDR3 memory] valid={int(valid.sum()):,}/{len(valid):,} "
        f"({float(valid.mean()):.4%}); "
        f"invalid={int((~valid).sum()):,}",
        flush=True,
    )
    for r in rows:
        print(
            f"  class {r['class']} {r['class_name']:24s}: "
            f"valid={r['n_cdr3_valid']:,}/{r['n_total']:,} "
            f"invalid={r['n_cdr3_invalid']:,}",
            flush=True,
        )

    # Every primary query was already required to have a valid CDR3.
    q = np.asarray(data["query_idx"], dtype=np.int64)
    if not np.all(valid[q]):
        bad = q[~valid[q]][:20]
        raise RuntimeError(
            "Primary query set unexpectedly contains CDR3-invalid rows: "
            f"{bad.tolist()}"
        )

    return valid, path


# =============================================================================
# Direct reconstruction of ONLY the task-adapted ESM branch
# =============================================================================

def resolve_state_file(args):
    if args.state_file:
        p = Path(args.state_file).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(p)
        return p

    model_dir = (
        Path(args.sft_output_base_dir)
        / "fold_0"
        / "native0to5_r128_dora_norm_fold0"
    )

    cands = []
    for d in sorted(model_dir.glob("checkpoint-*")):
        if not d.is_dir():
            continue
        for name in ("pytorch_model.bin", "model.safetensors"):
            p = d / name
            if p.is_file():
                cands.append(p)

    if len(cands) == 1:
        return cands[0].resolve()
    if len(cands) > 1:
        raise RuntimeError(
            "Multiple retained checkpoint states found; pass --state_file:\n"
            + "\n".join(str(x) for x in cands)
        )

    roots = [
        model_dir / n
        for n in ("pytorch_model.bin", "model.safetensors")
        if (model_dir / n).is_file()
    ]
    if len(roots) == 1:
        return roots[0].resolve()

    raise RuntimeError(
        f"Could not resolve unique Fold0 retained state under {model_dir}; "
        "pass --state_file explicitly."
    )


def load_checkpoint_state(path):
    import torch

    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(str(path), map_location="cpu", weights_only=False)

    if isinstance(state, dict):
        for wrap in ("state_dict", "model"):
            if wrap in state and isinstance(state[wrap], dict):
                state = state[wrap]
                break
    if not isinstance(state, dict):
        raise TypeError(f"Unexpected checkpoint type: {type(state)}")

    cleaned = {}
    for k, v in state.items():
        if k.startswith("module."):
            k = k[len("module."):]
        cleaned[k] = v
    return cleaned


def extract_esm_substate(full_state):
    """
    Extract keys belonging to model.esm and strip the outer `esm.` prefix.
    Supports common wrapper prefixes conservatively.
    """
    out = {}
    for k, v in full_state.items():
        kk = k
        if kk.startswith("esm."):
            out[kk[len("esm."):]] = v
            continue

        # Rare wrapper forms: model.esm.*, base.esm.*
        marker = ".esm."
        if marker in kk:
            head, tail = kk.split(marker, 1)
            if head in ("model", "base", "module", "base_model", "wrapped_model"):
                out[tail] = v

    if not out:
        raise RuntimeError(
            "No ESM tensors found in retained checkpoint. "
            "Expected keys beginning with 'esm.'."
        )
    return out


def make_norms_trainable(model):
    import torch.nn as nn
    for m in model.modules():
        if isinstance(m, nn.LayerNorm):
            for p in m.parameters(recurse=False):
                p.requires_grad = True


def build_adapted_esm(args, device):
    import torch

    # Avoid transformers AutoModel -> generation -> sklearn -> broken pandas.
    install_transformers_sklearn_shim_if_needed()
    from transformers.models.esm.modeling_esm import EsmModel

    # PEFT may itself import transformers auto modules, so the shim must already
    # exist before importing PEFT.
    from peft import LoraConfig, get_peft_model

    print("[CDR3-ESM] constructing ESM2-650M PEFT skeleton...", flush=True)
    base = EsmModel.from_pretrained(
        args.esm_path,
        torch_dtype=torch.bfloat16,
    )

    for p in base.parameters():
        p.requires_grad = False

    cfg = LoraConfig(
        r=int(args.esm_lora_r),
        lora_alpha=int(args.esm_lora_alpha),
        lora_dropout=float(args.esm_lora_dropout),
        bias="none",
        target_modules=r".*\.(query|key|value|dense)",
        use_dora=True,
    )
    esm = get_peft_model(base, cfg)
    make_norms_trainable(esm)

    if hasattr(esm, "pooler") and esm.pooler is not None:
        for p in esm.pooler.parameters():
            p.requires_grad = False
    if hasattr(esm, "contact_head") and esm.contact_head is not None:
        for p in esm.contact_head.parameters():
            p.requires_grad = False

    state_path = resolve_state_file(args)
    print(f"[CDR3-ESM] loading retained checkpoint ESM tensors: {state_path}", flush=True)
    full_state = load_checkpoint_state(state_path)
    esm_state = extract_esm_substate(full_state)

    target = esm.state_dict()
    compatible = {}
    bad_shape = []
    absent = []

    for k, v in esm_state.items():
        if k not in target:
            absent.append(k)
            continue
        if tuple(v.shape) != tuple(target[k].shape):
            bad_shape.append((k, tuple(v.shape), tuple(target[k].shape)))
            continue
        compatible[k] = v

    if bad_shape:
        raise RuntimeError(
            "ESM checkpoint shape mismatch:\n"
            + "\n".join(
                f"{k}: ckpt={a}, model={b}"
                for k, a, b in bad_shape[:50]
            )
        )

    # We require every PEFT/LayerNorm adapted tensor from the checkpoint to
    # find its exact target. Base-model extras may vary by serialization.
    adapted_source = [
        k for k in esm_state
        if (
            "lora_" in k.lower()
            or "magnitude" in k.lower()
            or "layernorm" in k.lower()
            or "layer_norm" in k.lower()
        )
    ]
    missing_adapted = [k for k in adapted_source if k not in compatible]
    if missing_adapted:
        raise RuntimeError(
            "Adapted ESM tensors from checkpoint do not match PEFT skeleton:\n"
            + "\n".join(missing_adapted[:80])
        )

    result = esm.load_state_dict(compatible, strict=False)
    unexpected = list(getattr(result, "unexpected_keys", []))
    if unexpected:
        raise RuntimeError(
            "Unexpected ESM keys during load:\n"
            + "\n".join(unexpected[:80])
        )

    for p in esm.parameters():
        p.requires_grad = False
    esm.eval().to(device)

    audit = {
        "checkpoint": str(state_path),
        "checkpoint_esm_tensor_count": len(esm_state),
        "compatible_tensor_count": len(compatible),
        "adapted_tensor_count": len(adapted_source),
        "checkpoint_keys_not_in_target_count": len(absent),
        "checkpoint_keys_not_in_target_sample": absent[:20],
    }
    return esm, audit


def mean_global_residue(hidden, attn):
    import torch
    mask = attn.bool().clone()
    B, T = mask.shape
    mask[:, 0] = False
    lengths = attn.long().sum(dim=1)
    rows = torch.arange(B, device=attn.device)
    eos = torch.clamp(lengths - 1, min=0)
    mask[rows, eos] = False
    denom = mask.sum(dim=1, keepdim=True).clamp_min(1)
    return (
        (hidden.float() * mask.unsqueeze(-1).float()).sum(dim=1)
        / denom.float()
    )


def _existing_embedding_completion_mask(arr, valid_mask, chunk=2048):
    """
    Infer completed rows from an existing partial .npy cache.
    A valid completed embedding must be finite and have non-zero magnitude.
    Invalid-memory rows are never considered pending.
    """
    n = arr.shape[0]
    done = ~np.asarray(valid_mask, dtype=bool).copy()

    for st in range(0, n, int(chunk)):
        en = min(st + int(chunk), n)
        vm = valid_mask[st:en]
        if not np.any(vm):
            continue

        x = np.asarray(arr[st:en], dtype=np.float32)
        finite = np.all(np.isfinite(x), axis=1)
        nonzero = np.max(np.abs(x), axis=1) > 1e-8
        local_done = finite & nonzero & vm
        done[st:en] |= local_done

    return done


def _global_embedding_reproduction_probe(
    args,
    data,
    esm,
    tok,
    device,
    valid_mask,
):
    """
    Dedicated post-extraction reproduction guard.

    This runs even when the CDR3 cache was resumed, so the guard does not depend
    on which rows happened to be recomputed in the current process.
    """
    import torch

    valid_idx = np.flatnonzero(valid_mask)
    if len(valid_idx) == 0:
        raise RuntimeError("No CDR3-valid TRAIN rows exist.")

    nprobe = min(int(args.repro_probe_n), len(valid_idx))
    take = np.linspace(
        0, len(valid_idx) - 1, num=nprobe, dtype=np.int64
    )
    probe_rows = valid_idx[take]

    cosines = []
    bs = min(int(args.extract_batch_size), 32)

    with torch.inference_mode():
        for st in range(0, len(probe_rows), bs):
            rows = probe_rows[st:st + bs]
            seqs = [data["train_seqs"][int(i)] for i in rows]

            enc = tok(
                seqs,
                padding=True,
                truncation=True,
                max_length=int(args.max_seq_length),
                return_tensors="pt",
            )
            ids = enc["input_ids"].to(device, non_blocking=True)
            mask = enc["attention_mask"].to(device, non_blocking=True)

            token_lengths = mask.sum(dim=1).cpu().numpy().astype(int)
            for bi, s in enumerate(seqs):
                if token_lengths[bi] != len(s) + 2:
                    raise RuntimeError(
                        "ESM token/raw length mismatch during reproduction probe: "
                        f"row={int(rows[bi])}, raw={len(s)}, "
                        f"tokens={token_lengths[bi]}"
                    )

            with torch.autocast(
                device_type="cuda" if device.type == "cuda" else "cpu",
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda"),
            ):
                hidden = esm(
                    input_ids=ids,
                    attention_mask=mask,
                ).last_hidden_state

            pooled = mean_global_residue(hidden, mask).float().cpu().numpy()

            for bi, row in enumerate(rows):
                a = pooled[bi].astype(np.float32, copy=False)
                b = np.asarray(
                    data["global_emb"][int(row)], dtype=np.float32
                )
                den = max(
                    float(np.linalg.norm(a) * np.linalg.norm(b)),
                    1e-12,
                )
                cosines.append(float(np.dot(a, b) / den))

    min_cos = float(np.min(cosines))
    mean_cos = float(np.mean(cosines))

    if (
        not np.isfinite(min_cos)
        or min_cos < float(args.min_global_embedding_cosine)
    ):
        raise RuntimeError(
            "Direct ESM reconstruction does not reproduce retained global "
            f"embedding geometry: min probe cosine={min_cos:.6f} < "
            f"{args.min_global_embedding_cosine:.6f}. "
            "Do not use the CDR3 embedding cache."
        )

    return {
        "probe_n": len(cosines),
        "cosine_min": min_cos,
        "cosine_mean": mean_cos,
    }


def extract_cdr3_esm_embeddings(args, data, out_dir, valid_memory_mask):
    import torch

    install_transformers_sklearn_shim_if_needed()
    from transformers.models.esm.tokenization_esm import EsmTokenizer

    out_path = Path(out_dir) / "cdr3_esm_train_embeddings.npy"
    meta_path = Path(out_dir) / "cdr3_esm_extraction_meta.json"

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    seqs = data["train_seqs"]
    numbering = data["numbering"]
    n = len(seqs)
    valid_memory_mask = np.asarray(valid_memory_mask, dtype=bool)

    if len(valid_memory_mask) != n:
        raise RuntimeError("CDR3-valid memory mask length mismatch.")

    # If a finished cache + metadata exists and protocol agrees, reuse it.
    if out_path.is_file() and meta_path.is_file():
        arr0 = np.load(out_path, mmap_mode="r")
        if arr0.shape == (n, 1280):
            with open(meta_path, "r", encoding="utf-8") as f:
                old_meta = json.load(f)
            if (
                int(old_meta.get("n", -1)) == n
                and int(old_meta.get("n_cdr3_valid_memory", -1))
                == int(valid_memory_mask.sum())
                and bool(old_meta.get("complete", False))
            ):
                print(f"[CDR3-ESM] reusing complete cache: {out_path}")
                return out_path

    tok = EsmTokenizer.from_pretrained(args.esm_path)
    esm, load_audit = build_adapted_esm(args, device)

    hidden_size = int(getattr(esm.config, "hidden_size", 1280))
    if hidden_size != 1280:
        raise RuntimeError(f"Unexpected ESM hidden size: {hidden_size}")

    # Resume an interrupted partial cache if shape/dtype are compatible.
    resumed = False
    if out_path.is_file():
        try:
            arr = np.load(out_path, mmap_mode="r+")
            if arr.shape != (n, hidden_size) or arr.dtype != np.float16:
                del arr
                raise ValueError("shape/dtype mismatch")
            resumed = True
        except Exception:
            out_path.unlink(missing_ok=True)
            arr = np.lib.format.open_memmap(
                out_path,
                mode="w+",
                dtype=np.float16,
                shape=(n, hidden_size),
            )
    else:
        arr = np.lib.format.open_memmap(
            out_path,
            mode="w+",
            dtype=np.float16,
            shape=(n, hidden_size),
        )

    # Invalid CDR3 memory rows receive a sentinel zero vector and are excluded
    # from ALL three retriever banks. They are never imputed.
    arr[~valid_memory_mask] = 0.0
    arr.flush()

    done = _existing_embedding_completion_mask(
        arr,
        valid_memory_mask,
    )
    pending = np.flatnonzero(valid_memory_mask & ~done)

    print(
        f"[CDR3-ESM] cache mode={'RESUME' if resumed else 'NEW'} | "
        f"valid memory={int(valid_memory_mask.sum()):,} | "
        f"already complete={int(np.sum(done & valid_memory_mask)):,} | "
        f"pending={len(pending):,} | "
        f"invalid excluded={int((~valid_memory_mask).sum()):,}",
        flush=True,
    )

    bs = int(args.extract_batch_size)
    processed = 0

    with torch.inference_mode():
        for st in range(0, len(pending), bs):
            rows = pending[st:st + bs]
            batch_seq = [seqs[int(i)] for i in rows]

            enc = tok(
                batch_seq,
                padding=True,
                truncation=True,
                max_length=int(args.max_seq_length),
                return_tensors="pt",
            )
            ids = enc["input_ids"].to(device, non_blocking=True)
            mask = enc["attention_mask"].to(device, non_blocking=True)

            token_lengths = mask.sum(dim=1).cpu().numpy().astype(int)
            for bi, s in enumerate(batch_seq):
                row = int(rows[bi])
                if token_lengths[bi] != len(s) + 2:
                    raise RuntimeError(
                        f"ESM token/raw length mismatch row={row}: "
                        f"raw={len(s)}, tokens={token_lengths[bi]}. "
                        "Increase --max_seq_length or inspect tokenizer."
                    )

            with torch.autocast(
                device_type="cuda" if device.type == "cuda" else "cpu",
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda"),
            ):
                hidden = esm(
                    input_ids=ids,
                    attention_mask=mask,
                ).last_hidden_state

            cdr_pool = []
            for bi, s in enumerate(batch_seq):
                row = int(rows[bi])
                pos = cdr3_positions(s, numbering)

                # This should be impossible because pending rows came from the
                # frozen valid-memory mask; keep the guard for cache integrity.
                if len(pos) < FROZEN_MIN_SELECTED:
                    raise RuntimeError(
                        "CDR3-valid memory mask drifted during extraction: "
                        f"row={row}, cdr3_positions={len(pos)}"
                    )

                ti = torch.as_tensor(
                    pos + 1,
                    dtype=torch.long,
                    device=device,
                )
                cdr_pool.append(
                    hidden[bi].index_select(0, ti).float().mean(dim=0)
                )

            cdr_pool = torch.stack(cdr_pool, dim=0)
            arr[rows] = cdr_pool.cpu().to(torch.float16).numpy()

            processed += len(rows)

            # Flush often enough to make future interruption safely resumable.
            if processed % 1024 < bs or processed == len(pending):
                arr.flush()
                total_done = (
                    int(np.sum(done & valid_memory_mask)) + processed
                )
                print(
                    f"[CDR3-ESM] valid rows complete "
                    f"{total_done:,}/{int(valid_memory_mask.sum()):,} | "
                    f"this run={processed:,}/{len(pending):,}",
                    flush=True,
                )

    arr.flush()

    # Full completion audit, chunked to avoid loading the entire ~200 MB cache.
    final_done = _existing_embedding_completion_mask(
        arr,
        valid_memory_mask,
    )
    missing_valid = np.flatnonzero(valid_memory_mask & ~final_done)
    if len(missing_valid):
        raise RuntimeError(
            f"CDR3 embedding cache incomplete for {len(missing_valid)} valid "
            f"memory rows; first={missing_valid[:20].tolist()}"
        )

    # Dedicated reconstruction guard independent of resume state.
    repro = _global_embedding_reproduction_probe(
        args=args,
        data=data,
        esm=esm,
        tok=tok,
        device=device,
        valid_mask=valid_memory_mask,
    )

    print(
        f"[CDR3-ESM] global reproduction probe: "
        f"n={repro['probe_n']}, "
        f"cos_min={repro['cosine_min']:.6f}, "
        f"cos_mean={repro['cosine_mean']:.6f}",
        flush=True,
    )

    meta = {
        "complete": True,
        "n": n,
        "n_cdr3_valid_memory": int(valid_memory_mask.sum()),
        "n_cdr3_invalid_excluded": int((~valid_memory_mask).sum()),
        "hidden_size": hidden_size,
        "dtype": "float16",
        "pool": (
            "mean task-adapted ESM last hidden over existing "
            "ANARCI/IMGT CDR3 physical residues"
        ),
        "invalid_memory_policy": (
            "no imputation; zero sentinel in embedding cache; excluded from "
            "GLOBAL_ESM/CDR3_ESM/CDR3_SEQ retrieval banks equally"
        ),
        "resume_supported": True,
        "resumed_existing_partial_cache": bool(resumed),
        "rows_computed_this_run": int(processed),
        "global_embedding_reproduction_probe_n": repro["probe_n"],
        "global_embedding_probe_cosine_min": repro["cosine_min"],
        "global_embedding_probe_cosine_mean": repro["cosine_mean"],
        "minimum_required_cosine": float(
            args.min_global_embedding_cosine
        ),
        "model_load_audit": load_audit,
    }
    save_json(meta, meta_path)

    del esm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return out_path


# =============================================================================
# Fixed non-neural CDR3 sequence feature
# =============================================================================

def make_cdr3_seq_features(data, out_dir, bins=20):
    out_path = Path(out_dir) / "cdr3_seq_train_features.npy"
    if out_path.is_file():
        x = np.load(out_path, mmap_mode="r")
        if x.shape == (len(data["train_seqs"]), bins * 20 + 1):
            print(f"[CDR3-SEQ] reusing: {out_path}")
            return out_path

    seqs = data["train_seqs"]
    numbering = data["numbering"]
    d = bins * 20 + 1
    arr = np.lib.format.open_memmap(
        out_path,
        mode="w+",
        dtype=np.float32,
        shape=(len(seqs), d),
    )
    arr[:] = 0

    for i, s in enumerate(seqs):
        c = cdr3_string(s, numbering)
        L = len(c)
        if L < 1:
            continue

        counts = np.zeros(bins, dtype=np.float32)
        for j, aa in enumerate(c):
            if L == 1:
                b = bins // 2
            else:
                b = int(round(j * (bins - 1) / (L - 1)))
            ai = AA_TO_IDX.get(aa)
            if ai is not None:
                arr[i, b * 20 + ai] += 1.0
                counts[b] += 1.0

        for b in range(bins):
            if counts[b] > 0:
                arr[i, b * 20:(b + 1) * 20] /= counts[b]

        # Fixed, bounded length feature. 30 is a scale, not fitted.
        arr[i, -1] = min(L, 30) / 30.0

    arr.flush()
    return out_path


# =============================================================================
# Exact sequence groups / class banks
# =============================================================================

def build_sequence_groups(seqs):
    seq_to_gid = {}
    gid_seq = []
    row_gid = np.empty(len(seqs), dtype=np.int64)
    for i, s in enumerate(seqs):
        g = seq_to_gid.get(s)
        if g is None:
            g = len(gid_seq)
            seq_to_gid[s] = g
            gid_seq.append(s)
        row_gid[i] = int(g)
    return row_gid, gid_seq


def build_class_unique_banks(seqs, labels, row_gid, eligible_memory_mask):
    """
    One real TRAIN row per (exact sequence group, class), restricted to the
    frozen CDR3-valid memory universe.

    The SAME banks are used by GLOBAL_ESM, CDR3_ESM and CDR3_SEQ so the only
    experimental variable is retrieval representation.
    """
    eligible_memory_mask = np.asarray(eligible_memory_mask, dtype=bool)
    if len(eligible_memory_mask) != len(seqs):
        raise RuntimeError("eligible_memory_mask length mismatch.")

    banks = {}
    for c in range(NUM_CLASSES):
        seen = set()
        rows = []
        cand = np.flatnonzero((labels == c) & eligible_memory_mask)
        for i in cand:
            g = int(row_gid[int(i)])
            if g in seen:
                continue
            seen.add(g)
            rows.append(int(i))
        banks[c] = np.asarray(rows, dtype=np.int64)

        if len(banks[c]) <= FROZEN_K:
            raise RuntimeError(
                f"CDR3-valid unique memory bank for class {c} has only "
                f"{len(banks[c])} rows; need > K={FROZEN_K}."
            )

    return banks


# =============================================================================
# Exact class-conditional cosine retrieval
# =============================================================================

def l2norm_rows(x):
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(n, 1e-12, None)


def retrieve_topk_for_candidates(
    name,
    emb,
    query_rows,
    c1,
    c2,
    row_gid,
    class_banks,
    eligible_memory_mask,
    args,
    out_path,
):
    """
    Exact chunked cosine top-K within each candidate class bank.
    Exact query sequence group is masked BEFORE top-K.
    """
    import torch

    out_path = Path(out_path)
    if args.reuse_retrieval and out_path.is_file():
        with np.load(out_path) as z:
            needed = [
                "query_rows", "c1", "c2", "neighbor_idx", "neighbor_sim",
                "eligible_memory_mask",
            ]
            miss = [k for k in needed if k not in z.files]
            if not miss:
                qr = np.asarray(z["query_rows"], dtype=np.int64)
                em = np.asarray(z["eligible_memory_mask"], dtype=bool)
                if (
                    np.array_equal(qr, query_rows)
                    and np.array_equal(
                        em,
                        np.asarray(eligible_memory_mask, dtype=bool),
                    )
                ):
                    print(f"[{name}] reusing retrieval: {out_path}")
                    return {
                        "neighbor_idx": np.asarray(
                            z["neighbor_idx"], dtype=np.int64
                        ),
                        "neighbor_sim": np.asarray(
                            z["neighbor_sim"], dtype=np.float32
                        ),
                    }

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    Q = len(query_rows)
    neigh = np.full((Q, 2, FROZEN_K), -1, dtype=np.int64)
    sims = np.full((Q, 2, FROZEN_K), -np.inf, dtype=np.float32)

    # Normalize once. float32 CPU array; query/train chunks move to GPU.
    emb_norm = l2norm_rows(emb)

    for c in range(NUM_CLASSES):
        # Which query/rank slots need this class?
        slots = []
        for rank, cc in enumerate((c1, c2)):
            pos = np.flatnonzero(cc == c)
            for p in pos.tolist():
                slots.append((int(p), int(rank)))

        if not slots:
            continue

        qpos = np.asarray([s[0] for s in slots], dtype=np.int64)
        ranks = np.asarray([s[1] for s in slots], dtype=np.int64)
        qrows = query_rows[qpos]

        bank_rows = class_banks[c]
        if len(bank_rows) <= FROZEN_K:
            raise RuntimeError(
                f"Class {c} bank too small: {len(bank_rows)}"
            )

        bank_gid = row_gid[bank_rows]
        K = FROZEN_K

        print(
            f"[{name}] class {c} {LABEL_NAMES[c]} | "
            f"query-slots={len(qrows):,}, bank={len(bank_rows):,}",
            flush=True,
        )

        for qs in range(0, len(qrows), int(args.query_chunk)):
            qe = min(qs + int(args.query_chunk), len(qrows))
            qr = qrows[qs:qe]
            q = torch.from_numpy(
                emb_norm[qr]
            ).to(device=device, dtype=torch.float16)

            bsz = len(qr)
            best_v = torch.full(
                (bsz, K),
                -float("inf"),
                device=device,
                dtype=torch.float32,
            )
            best_i = torch.full(
                (bsz, K),
                -1,
                device=device,
                dtype=torch.long,
            )
            qg = torch.from_numpy(
                row_gid[qr]
            ).to(device=device, dtype=torch.long)

            for ts in range(0, len(bank_rows), int(args.train_chunk)):
                te = min(ts + int(args.train_chunk), len(bank_rows))
                br = bank_rows[ts:te]
                t = torch.from_numpy(
                    emb_norm[br]
                ).to(device=device, dtype=torch.float16)

                score = torch.matmul(q, t.T).float()

                bg = torch.from_numpy(
                    bank_gid[ts:te]
                ).to(device=device, dtype=torch.long)
                score.masked_fill_(
                    qg[:, None] == bg[None, :],
                    -float("inf"),
                )

                kk = min(K, score.shape[1])
                sv, si = torch.topk(
                    score, k=kk, dim=1, largest=True, sorted=True
                )
                gi = torch.from_numpy(
                    br
                ).to(device=device, dtype=torch.long)[si]

                cand_v = torch.cat([best_v, sv], dim=1)
                cand_i = torch.cat([best_i, gi], dim=1)
                best_v, choose = torch.topk(
                    cand_v, k=K, dim=1, largest=True, sorted=True
                )
                best_i = torch.gather(cand_i, 1, choose)

            bv = best_v.cpu().numpy()
            bi = best_i.cpu().numpy()

            if np.any(bi < 0) or np.any(~np.isfinite(bv)):
                raise RuntimeError(
                    f"{name} class {c}: insufficient non-exact neighbors."
                )

            for local in range(qe - qs):
                p = int(qpos[qs + local])
                r = int(ranks[qs + local])
                neigh[p, r] = bi[local]
                sims[p, r] = bv[local]

            if qe % 4096 < int(args.query_chunk) or qe == len(qrows):
                print(
                    f"[{name}] class {c}: {qe:,}/{len(qrows):,}",
                    flush=True,
                )

    # Integrity.
    for qi in range(Q):
        for r in range(2):
            idx = neigh[qi, r]
            cls = int(c1[qi] if r == 0 else c2[qi])
            if not np.all(data_global_for_integrity["y_train"][idx] == cls):
                raise RuntimeError(
                    f"{name}: class-conditional label failure at query {qi}, rank {r}"
                )
            if np.any(row_gid[idx] == row_gid[query_rows[qi]]):
                raise RuntimeError(
                    f"{name}: exact sequence group leaked at query {qi}, rank {r}"
                )
            if not np.all(
                np.asarray(eligible_memory_mask, dtype=bool)[idx]
            ):
                raise RuntimeError(
                    f"{name}: CDR3-invalid memory row leaked at "
                    f"query {qi}, rank {r}"
                )
            if len(set(data_global_for_integrity["train_seqs"][int(j)] for j in idx)) != K:
                raise RuntimeError(
                    f"{name}: duplicate exact neighbor sequence at query {qi}, rank {r}"
                )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        query_rows=query_rows.astype(np.int32),
        c1=c1.astype(np.int8),
        c2=c2.astype(np.int8),
        neighbor_idx=neigh.astype(np.int32),
        neighbor_sim=sims.astype(np.float32),
        eligible_memory_mask=np.asarray(
            eligible_memory_mask, dtype=np.uint8
        ),
    )
    return {"neighbor_idx": neigh, "neighbor_sim": sims}


# module-level integrity context set in main before retrieval
data_global_for_integrity = {}


# =============================================================================
# Frozen PCLF field, restricted to query CDR3 positions
# =============================================================================

def aa_index(a):
    return AA_TO_IDX.get(str(a).upper(), X_IDX)


def build_aligner():
    from Bio.Align import PairwiseAligner
    a = PairwiseAligner()
    a.mode = "global"
    a.match_score = FROZEN_MATCH
    a.mismatch_score = FROZEN_MISMATCH
    a.open_gap_score = FROZEN_GAP_OPEN
    a.extend_gap_score = FROZEN_GAP_EXTEND
    return a


def map_neighbor_to_query(query_seq, neighbor_seq, aligner):
    out = np.full(len(query_seq), GAP_IDX, dtype=np.int16)
    aln = aligner.align(query_seq, neighbor_seq)[0]
    coords = np.asarray(aln.coordinates)

    for s in range(coords.shape[1] - 1):
        q0, q1 = int(coords[0, s]), int(coords[0, s + 1])
        n0, n1 = int(coords[1, s]), int(coords[1, s + 1])
        dq, dn = q1 - q0, n1 - n0

        if dq > 0 and dn > 0:
            L = min(dq, dn)
            for t in range(L):
                out[q0 + t] = aa_index(neighbor_seq[n0 + t])
        elif dq > 0 and dn == 0:
            pass
    return out


def cohort_counts(mapped, L):
    counts = np.zeros((L, N_SYMBOLS), dtype=np.float64)
    if mapped.size == 0:
        return counts
    rows = np.arange(L)
    for i in range(mapped.shape[0]):
        counts[rows, mapped[i]] += 1.0
    return counts


def js_divergence_rows(p, q):
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0)
    q = np.clip(np.asarray(q, dtype=np.float64), EPS, 1.0)
    m = 0.5 * (p + q)
    return (
        0.5 * np.sum(p * np.log(p / m), axis=1)
        + 0.5 * np.sum(q * np.log(q / m), axis=1)
    )


def cdr3_pclf_evidence(query_seq, mapped1, mapped2, cdr3_pos):
    L = len(query_seq)
    k1 = int(mapped1.shape[0])
    k2 = int(mapped2.shape[0])
    if k1 < 2 or k2 < 2 or len(cdr3_pos) < 2:
        return 0.0, 0

    cnt1 = cohort_counts(mapped1, L)
    cnt2 = cohort_counts(mapped2, L)
    pooled = cnt1 + cnt2
    pooled_prob = pooled / np.clip(
        pooled.sum(axis=1, keepdims=True), EPS, None
    )

    p1 = (cnt1 + FROZEN_PRIOR * pooled_prob) / (
        float(k1) + FROZEN_PRIOR
    )
    p2 = (cnt2 + FROZEN_PRIOR * pooled_prob) / (
        float(k2) + FROZEN_PRIOR
    )

    nongap1 = 1.0 - cnt1[:, GAP_IDX] / max(float(k1), 1.0)
    nongap2 = 1.0 - cnt2[:, GAP_IDX] / max(float(k2), 1.0)
    coverage = np.minimum(nongap1, nongap2)

    js = js_divergence_rows(p1, p2)
    qidx = np.asarray([aa_index(a) for a in query_seq], dtype=np.int64)
    rr = np.arange(L)
    llr = (
        np.log(np.clip(p1[rr, qidx], EPS, None))
        - np.log(np.clip(p2[rr, qidx], EPS, None))
    )
    llr = np.clip(llr, -FROZEN_LLR_CLIP, FROZEN_LLR_CLIP)

    weight = js * coverage
    valid = (
        (coverage >= FROZEN_MIN_COVERAGE)
        & (js >= FROZEN_MIN_JS)
        & (qidx != X_IDX)
        & np.isfinite(llr)
        & np.isfinite(weight)
    )

    region_mask = np.zeros(L, dtype=bool)
    region_mask[np.asarray(cdr3_pos, dtype=np.int64)] = True
    valid &= region_mask

    valid_idx = np.where(valid)[0]
    if len(valid_idx) < FROZEN_MIN_SELECTED:
        return 0.0, 0

    ranked = valid_idx[np.argsort(-weight[valid_idx])]
    ranked = ranked[:FROZEN_M]
    if len(ranked) < FROZEN_MIN_SELECTED:
        return 0.0, 0

    w = weight[ranked]
    r = llr[ranked]
    den = float(np.sum(w))
    if den <= 0 or not np.isfinite(den):
        return 0.0, 0

    ev = float(np.sum(w * r) / den)
    ev = float(np.clip(
        ev, -FROZEN_EVIDENCE_CLIP, FROZEN_EVIDENCE_CLIP
    ))
    return ev, int(len(ranked))


def compute_pair_fields(name, retrieval, data, query_rows, c1, c2, out_dir):
    cache = Path(out_dir) / f"field_v2_cdr3valid_{name}.npz"
    if cache.is_file():
        with np.load(cache) as z:
            qr = np.asarray(z["query_rows"], dtype=np.int64)
            if np.array_equal(qr, query_rows):
                print(f"[{name}] reusing field cache: {cache}")
                return {
                    "evidence": np.asarray(z["evidence"], dtype=np.float64),
                    "used": np.asarray(z["used"], dtype=np.int64),
                }

    seqs = data["train_seqs"]
    numbering = data["numbering"]
    neigh = retrieval["neighbor_idx"]

    Q = len(query_rows)
    evidence = np.zeros(Q, dtype=np.float64)
    used = np.zeros(Q, dtype=np.int16)

    aligner = build_aligner()

    for qi, row in enumerate(query_rows):
        row = int(row)
        q = seqs[row]
        pos = cdr3_positions(q, numbering)

        idx1 = neigh[qi, 0]
        idx2 = neigh[qi, 1]

        mapped1 = np.stack(
            [map_neighbor_to_query(q, seqs[int(j)], aligner) for j in idx1],
            axis=0,
        )
        mapped2 = np.stack(
            [map_neighbor_to_query(q, seqs[int(j)], aligner) for j in idx2],
            axis=0,
        )

        evidence[qi], used[qi] = cdr3_pclf_evidence(
            q, mapped1, mapped2, pos
        )

        if (qi + 1) % 500 == 0 or qi + 1 == Q:
            print(
                f"[{name} field] {qi+1:,}/{Q:,} | "
                f"informative={np.mean(np.abs(evidence[:qi+1]) > 1e-12):.4f}",
                flush=True,
            )

    np.savez_compressed(
        cache,
        query_rows=query_rows.astype(np.int32),
        c1=c1.astype(np.int8),
        c2=c2.astype(np.int8),
        evidence=evidence.astype(np.float32),
        used=used.astype(np.int16),
    )
    return {"evidence": evidence, "used": used}


# =============================================================================
# Metrics / bootstrap
# =============================================================================

def evaluate_retriever(name, field, data, query_rows, c1, c2):
    y = data["y_train"][query_rows]
    probs = data["oof_probs"][query_rows]

    e = np.asarray(field["evidence"], dtype=np.float64)
    used = np.asarray(field["used"], dtype=np.int64)

    # Field-only pair decision; zero evidence ties to OOF higher-ranked c1.
    field_pred = np.where(e >= 0.0, c1, c2).astype(np.int64)
    pair_correct = field_pred == y

    informative = np.abs(e) > 1e-12
    inf_acc = (
        float(np.mean(pair_correct[informative]))
        if np.any(informative)
        else float("nan")
    )

    # OOF top1 baseline on the already truth-in-top2 subset.
    base_pred = c1.copy()
    base_acc = float(np.mean(base_pred == y))

    # log(mean OOF prob) pair margin; differences are log odds.
    p1 = np.clip(probs[np.arange(len(y)), c1], 1e-12, 1.0)
    p2 = np.clip(probs[np.arange(len(y)), c2], 1e-12, 1.0)
    base_margin = np.log(p1) - np.log(p2)
    corrected_margin = base_margin + FROZEN_ALPHA * e
    corrected_pred = np.where(
        corrected_margin >= 0.0, c1, c2
    ).astype(np.int64)
    corrected_acc = float(np.mean(corrected_pred == y))

    return {
        "name": name,
        "n": len(y),
        "pairacc_all": float(np.mean(pair_correct)),
        "pairacc_informative": inf_acc,
        "informative_fraction": float(np.mean(informative)),
        "mean_abs_evidence": float(np.mean(np.abs(e))),
        "mean_selected_positions": float(np.mean(used)),
        "oof_top1_accuracy_on_truth_top2": base_acc,
        "oof_plus_field_alpha3_accuracy": corrected_acc,
        "oof_plus_field_gain": corrected_acc - base_acc,
        "pair_correct": pair_correct,
        "corrected_pred": corrected_pred,
        "field_pred": field_pred,
    }


def exact_sequence_cluster_bootstrap(
    seqs,
    query_rows,
    a_correct,
    b_correct,
    repeats,
    seed,
):
    """
    Paired bootstrap of (a-b) pairACC by exact query-sequence cluster.
    """
    groups = defaultdict(list)
    for local_i, row in enumerate(query_rows):
        groups[seqs[int(row)]].append(local_i)
    clusters = [
        np.asarray(v, dtype=np.int64)
        for v in groups.values()
    ]

    rng = np.random.default_rng(int(seed))
    diffs = np.empty(int(repeats), dtype=np.float64)

    for b in range(int(repeats)):
        choose = rng.integers(0, len(clusters), size=len(clusters))
        idx = np.concatenate([clusters[int(j)] for j in choose])
        diffs[b] = (
            np.mean(a_correct[idx])
            - np.mean(b_correct[idx])
        )

    point = float(np.mean(a_correct) - np.mean(b_correct))
    return {
        "n_rows": len(query_rows),
        "n_exact_sequence_clusters": len(clusters),
        "point_delta_pairacc": point,
        "bootstrap_mean": float(np.mean(diffs)),
        "ci95_low": float(np.quantile(diffs, 0.025)),
        "ci95_high": float(np.quantile(diffs, 0.975)),
        "prob_delta_gt_0": float(np.mean(diffs > 0)),
    }


def per_boundary_summary(results, data, query_rows, c1, c2):
    y = data["y_train"][query_rows]
    pairs = [tuple(sorted((int(a), int(b)))) for a, b in zip(c1, c2)]

    rows = []
    unique_pairs = sorted(set(pairs))

    for pair in unique_pairs:
        mask = np.asarray([p == pair for p in pairs], dtype=bool)
        if not np.any(mask):
            continue

        row = {
            "pair": f"{pair[0]}-{pair[1]}",
            "class_a": pair[0],
            "class_a_name": LABEL_NAMES[pair[0]],
            "class_b": pair[1],
            "class_b_name": LABEL_NAMES[pair[1]],
            "n": int(mask.sum()),
        }

        for name, r in results.items():
            row[f"{name}_pairacc"] = float(
                np.mean(r["pair_correct"][mask])
            )
            row[f"{name}_corrected_acc"] = float(
                np.mean(r["corrected_pred"][mask] == y[mask])
            )

        rows.append(row)
    return rows


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()
    np.random.seed(int(args.seed))

    out_dir = Path(args.output_base_dir) / "fold_0"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 144)
    print("B-CELL CDR3-AWARE RETRIEVAL — TRAIN-ONLY HONEST-OOF FEASIBILITY v1.2 ROBUST")
    print("=" * 144)
    print("Mechanism discovery              : FROZEN / CLOSED")
    print("Query split                      : Fold0 TRAIN only")
    print("Candidate top2                   : honest cross-fitted OOF Pure-SFT")
    print("Memory                           : Fold0 TRAIN labels/sequences")
    print("Exact query sequence group       : excluded before retrieval")
    print("PCLF field                       : SAME frozen math; CDR3 positions only")
    print("Retrieval K / field M / alpha    : 8 / 12 / 3")
    print("Retrievers                       : GLOBAL_ESM / CDR3_ESM / CDR3_SEQ")
    print(
        f"Primary GO                       : CDR3_ESM-GLOBAL pairACC >= "
        f"{args.primary_min_delta_pairacc:.4f} AND cluster-bootstrap CI95 low > 0"
    )
    print("Fold0 TEST                       : NOT USED")
    print("=" * 144)

    # Fail fast on the local ML import stack before reading/allocating large
    # artifacts.  This deliberately does not instantiate the 650M model yet.
    if args.stage in ("extract", "all"):
        install_transformers_sklearn_shim_if_needed()
        try:
            from transformers.models.esm.tokenization_esm import EsmTokenizer as _ET  # noqa: F401
            from transformers.models.esm.modeling_esm import EsmModel as _EM  # noqa: F401
            from peft import LoraConfig as _LC  # noqa: F401
            print("[env] direct ESM transformers + PEFT import preflight: OK", flush=True)
        except Exception as e:
            raise RuntimeError(
                "Direct ESM/PEFT import preflight failed after installing the "
                "sklearn ABI shim. This is an environment import problem, not "
                "a retrieval/PCLF result."
            ) from e

    data = load_protocol_inputs(args)

    valid_memory_mask, valid_memory_mask_path = (
        build_cdr3_valid_memory_mask(data, out_dir)
    )

    global data_global_for_integrity
    data_global_for_integrity = {
        "y_train": data["y_train"],
        "train_seqs": data["train_seqs"],
    }

    query_rows = data["query_idx"]
    c1 = data["c1"][query_rows]
    c2 = data["c2"][query_rows]

    np.save(out_dir / "audit_query_indices.npy", query_rows)

    print(
        f"\nTRAIN rows                       : {len(data['train_seqs']):,}"
    )
    print(
        f"OOF covered                      : {int(data['oof_covered'].sum()):,}"
    )
    print(
        f"Primary OOF truth-in-top2 CDR3   : {len(query_rows):,}"
    )

    # ------------------------------------------------------------------
    # Stage 1: CDR3 embeddings + fixed sequence features
    # ------------------------------------------------------------------
    cdr3_esm_path = out_dir / "cdr3_esm_train_embeddings.npy"
    cdr3_seq_path = out_dir / "cdr3_seq_train_features.npy"

    if args.stage in ("extract", "all"):
        extract_cdr3_esm_embeddings(
            args, data, out_dir, valid_memory_mask
        )
        make_cdr3_seq_features(data, out_dir)

    if args.stage == "extract":
        print("\nExtraction complete.")
        return

    if not cdr3_esm_path.is_file():
        raise FileNotFoundError(
            f"{cdr3_esm_path}\nRun with --stage extract or --stage all first."
        )
    if not cdr3_seq_path.is_file():
        make_cdr3_seq_features(data, out_dir)

    cdr3_esm = np.load(cdr3_esm_path, mmap_mode="r")
    cdr3_seq = np.load(cdr3_seq_path, mmap_mode="r")

    if cdr3_esm.shape[0] != len(data["train_seqs"]):
        raise RuntimeError("CDR3-ESM cache row count mismatch.")
    if cdr3_seq.shape[0] != len(data["train_seqs"]):
        raise RuntimeError("CDR3-SEQ cache row count mismatch.")

    row_gid, _ = build_sequence_groups(data["train_seqs"])
    class_banks = build_class_unique_banks(
        data["train_seqs"],
        data["y_train"],
        row_gid,
        valid_memory_mask,
    )

    print("\nUnique class memory banks:")
    for c in range(NUM_CLASSES):
        print(
            f"  {c} {LABEL_NAMES[c]:24s}: {len(class_banks[c]):,}"
        )

    # ------------------------------------------------------------------
    # Stage 2: only retrieval representation changes
    # ------------------------------------------------------------------
    representations = {
        "GLOBAL_ESM": data["global_emb"],
        "CDR3_ESM": cdr3_esm,
        "CDR3_SEQ": cdr3_seq,
    }

    retrievals = {}
    fields = {}
    results = {}

    for name, emb in representations.items():
        print("\n" + "-" * 144)
        print(f"[{name}]")

        retrievals[name] = retrieve_topk_for_candidates(
            name=name,
            emb=emb,
            query_rows=query_rows,
            c1=c1,
            c2=c2,
            row_gid=row_gid,
            class_banks=class_banks,
            eligible_memory_mask=valid_memory_mask,
            args=args,
            out_path=out_dir / f"retrieval_v2_cdr3valid_{name}.npz",
        )

        fields[name] = compute_pair_fields(
            name=name,
            retrieval=retrievals[name],
            data=data,
            query_rows=query_rows,
            c1=c1,
            c2=c2,
            out_dir=out_dir,
        )

        results[name] = evaluate_retriever(
            name=name,
            field=fields[name],
            data=data,
            query_rows=query_rows,
            c1=c1,
            c2=c2,
        )

        r = results[name]
        print(
            f"[{name}] pairACC={r['pairacc_all']:.6f} | "
            f"informative_pairACC={r['pairacc_informative']:.6f} | "
            f"coverage={r['informative_fraction']:.4f} | "
            f"OOF+field={r['oof_plus_field_alpha3_accuracy']:.6f} "
            f"(delta={r['oof_plus_field_gain']:+.6f})"
        )

    # ------------------------------------------------------------------
    # Primary paired bootstrap
    # ------------------------------------------------------------------
    boot = exact_sequence_cluster_bootstrap(
        seqs=data["train_seqs"],
        query_rows=query_rows,
        a_correct=results["CDR3_ESM"]["pair_correct"],
        b_correct=results["GLOBAL_ESM"]["pair_correct"],
        repeats=args.bootstrap_repeats,
        seed=args.bootstrap_seed,
    )

    seq_boot = exact_sequence_cluster_bootstrap(
        seqs=data["train_seqs"],
        query_rows=query_rows,
        a_correct=results["CDR3_SEQ"]["pair_correct"],
        b_correct=results["GLOBAL_ESM"]["pair_correct"],
        repeats=args.bootstrap_repeats,
        seed=args.bootstrap_seed + 1,
    )

    primary_delta = (
        results["CDR3_ESM"]["pairacc_all"]
        - results["GLOBAL_ESM"]["pairacc_all"]
    )
    primary_go = bool(
        primary_delta >= float(args.primary_min_delta_pairacc)
        and float(boot["ci95_low"]) > 0.0
    )

    verdict = (
        "GO_FREEZE_CDR3_ESM_RETRIEVAL_AND_CONFIRM_ON_TEST_CROSSFOLDS"
        if primary_go
        else "NO_GO_CDR3_ESM_RETRIEVAL_DO_NOT_TUNE"
    )

    # ------------------------------------------------------------------
    # Outputs
    # ------------------------------------------------------------------
    summary_rows = []
    for name in ("GLOBAL_ESM", "CDR3_ESM", "CDR3_SEQ"):
        r = results[name]
        summary_rows.append({
            "retriever": name,
            "n": r["n"],
            "pairacc_all": r["pairacc_all"],
            "pairacc_informative": r["pairacc_informative"],
            "informative_fraction": r["informative_fraction"],
            "mean_abs_evidence": r["mean_abs_evidence"],
            "mean_selected_positions": r["mean_selected_positions"],
            "oof_top1_accuracy_on_truth_top2": (
                r["oof_top1_accuracy_on_truth_top2"]
            ),
            "oof_plus_field_alpha3_accuracy": (
                r["oof_plus_field_alpha3_accuracy"]
            ),
            "oof_plus_field_gain": r["oof_plus_field_gain"],
        })
    save_csv(summary_rows, out_dir / "retriever_summary.csv")

    boot_rows = [
        {
            "comparison": "CDR3_ESM - GLOBAL_ESM",
            **boot,
        },
        {
            "comparison": "CDR3_SEQ - GLOBAL_ESM",
            **seq_boot,
        },
    ]
    save_csv(boot_rows, out_dir / "bootstrap_primary.csv")

    boundary_rows = per_boundary_summary(
        results=results,
        data=data,
        query_rows=query_rows,
        c1=c1,
        c2=c2,
    )
    save_csv(boundary_rows, out_dir / "per_boundary_summary.csv")

    np.savez_compressed(
        out_dir / "pair_evidence_arrays.npz",
        query_rows=query_rows.astype(np.int32),
        labels=data["y_train"][query_rows].astype(np.int8),
        c1=c1.astype(np.int8),
        c2=c2.astype(np.int8),
        global_evidence=fields["GLOBAL_ESM"]["evidence"].astype(np.float32),
        cdr3_esm_evidence=fields["CDR3_ESM"]["evidence"].astype(np.float32),
        cdr3_seq_evidence=fields["CDR3_SEQ"]["evidence"].astype(np.float32),
        global_used=fields["GLOBAL_ESM"]["used"].astype(np.int8),
        cdr3_esm_used=fields["CDR3_ESM"]["used"].astype(np.int8),
        cdr3_seq_used=fields["CDR3_SEQ"]["used"].astype(np.int8),
    )

    summary = {
        "experiment": "bcell_cdr3_aware_retrieval_feasibility_v1_2_robust",
        "fold": 0,
        "scope": (
            "TRAIN-only retrieval feasibility; candidate boundaries from honest "
            "cross-fitted OOF Pure-SFT; Fold0 TEST not used."
        ),
        "frozen_protocol": {
            "retrieval_K": FROZEN_K,
            "field_M": FROZEN_M,
            "alpha_secondary": FROZEN_ALPHA,
            "field_region": "IMGT CDR3 only",
            "prior": FROZEN_PRIOR,
            "min_coverage": FROZEN_MIN_COVERAGE,
            "min_js": FROZEN_MIN_JS,
            "llr_clip": FROZEN_LLR_CLIP,
            "exact_sequence_group_excluded": True,
            "memory_eligibility": (
                "same CDR3-valid (>=2 mapped residues) TRAIN memory universe "
                "for all three retrievers"
            ),
            "invalid_cdr3_memory_imputation": False,
            "candidate_pair": "honest OOF Pure-SFT top1/top2",
            "primary_subset": "OOF covered AND truth in top2 AND valid CDR3",
        },
        "retrievers": {
            name: {
                k: v
                for k, v in results[name].items()
                if k not in (
                    "pair_correct",
                    "corrected_pred",
                    "field_pred",
                )
            }
            for name in results
        },
        "primary_comparison": {
            "comparison": "CDR3_ESM - GLOBAL_ESM",
            "delta_pairacc": primary_delta,
            "minimum_delta_gate": float(args.primary_min_delta_pairacc),
            "bootstrap": boot,
            "GO": primary_go,
            "verdict": verdict,
        },
        "non_neural_control": {
            "comparison": "CDR3_SEQ - GLOBAL_ESM",
            "delta_pairacc": (
                results["CDR3_SEQ"]["pairacc_all"]
                - results["GLOBAL_ESM"]["pairacc_all"]
            ),
            "bootstrap": seq_boot,
        },
        "inputs": {
            "retained_train_cache": data["retained_path"],
            "honest_oof_artifact": data["oof_path"],
            "imgt_numbering_cache": args.imgt_numbering_cache,
            "cdr3_esm_embedding_cache": cdr3_esm_path,
            "cdr3_seq_feature_cache": cdr3_seq_path,
            "cdr3_valid_memory_mask": valid_memory_mask_path,
        },
    }
    save_json(summary, out_dir / "summary.json")

    print("\n" + "=" * 144)
    print("CDR3-AWARE RETRIEVAL FEASIBILITY — FINAL SUMMARY")
    print("=" * 144)
    for name in ("GLOBAL_ESM", "CDR3_ESM", "CDR3_SEQ"):
        r = results[name]
        print(
            f"{name:12s} | pairACC={r['pairacc_all']:.6f} | "
            f"inf_pairACC={r['pairacc_informative']:.6f} | "
            f"coverage={r['informative_fraction']:.4f} | "
            f"OOF+field={r['oof_plus_field_alpha3_accuracy']:.6f} "
            f"delta={r['oof_plus_field_gain']:+.6f}"
        )

    print("-" * 144)
    print(
        f"PRIMARY Δ pairACC (CDR3_ESM - GLOBAL): "
        f"{primary_delta:+.6f}"
    )
    print(
        f"Cluster bootstrap 95% CI                 : "
        f"[{boot['ci95_low']:+.6f}, {boot['ci95_high']:+.6f}]"
    )
    print(
        f"Predeclared minimum delta                : "
        f"+{args.primary_min_delta_pairacc:.6f}"
    )
    print(f"VERDICT                                  : {verdict}")
    print(f"Output                                   : {out_dir}")
    print("=" * 144)


if __name__ == "__main__":
    main()
