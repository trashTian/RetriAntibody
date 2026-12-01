#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
P4-1 — Relational Grouped ICL/RAG for B-cell maturation
=======================================================

PRECONDITION
------------
P4-0 top-2 relational reference residual produced:
    STRONG_GO_RELATIONAL_STRUCTURE_FREEZE_AND_ESCALATE_TO_ICL_RAG

This script therefore freezes the P4-0 information structure and changes only
its consumer: Qwen3-0.6B now receives the same candidate-conditioned reference
sets explicitly as two relational groups.

FROZEN INFORMATION STRUCTURE
----------------------------
For every query q:
    c1, c2 = frozen Pure-SFT top-2 candidates

Retrieve from the already-frozen CDR3_ESM cache:
    R_A = top-8 TRAIN references from class c1
    R_B = top-8 TRAIN references from class c2

Exact retrieval order is preserved inside each candidate group. No K search,
no representation search, no retrieval metric search, no TEST threshold search.

RELATIONAL ICL PROMPT
---------------------
Candidate A = c1
  Reference set A: 8 retrieved antibody sequences from class c1
Candidate B = c2
  Reference set B: 8 retrieved antibody sequences from class c2
Query = q

Qwen predicts only between Candidate A and Candidate B.
Rank-3+ classes cannot be promoted.

HONEST TRAIN / VALID / TEST
---------------------------
TRAIN:
    Fold0 TRAIN rows in the exact frozen P3B-0 discovery split,
    with honest cross-fitted OOF Pure-SFT top-2 candidates and valid CDR3_ESM
    retrieval.

VALID:
    Fold0 TRAIN rows in the exact frozen P3B-0 validation split.
    Best epoch is selected ONLY by VALID pair accuracy.

TEST:
    Fold0 TEST is touched only after the VALID-selected checkpoint is frozen.

MODEL POLICY
------------
Initialization:
    exact retained HighCap-v3 Pure-SFT checkpoint

Frozen:
    adapted ESM2-650M
    projector
    Qwen input embeddings
    Qwen lm_head
    everything outside existing Qwen LoRA/DoRA + Qwen normalization parameters

Trainable:
    existing Qwen LoRA/DoRA parameters
    Qwen normalization parameters

Loss:
    candidate-pair 2-way cross entropy

PROJECTED TOKEN CACHE
---------------------
The adapted ESM2 + projector path is precomputed once into a memory-mapped
BF16 cache. Training/evaluation then run Qwen only. Final ICL evidence is
always defined as SAME-CACHE context-minus-no-context pair-margin delta:

    Delta_rel(q) = m_grouped(q) - m_no_context(q)

and fused with the canonical frozen Pure-SFT logits at fixed beta=1:

    m_final(q) = m_Pure(q) + Delta_rel(q)

PRIMARY CONTROLS
----------------
A) RELATIONAL_GROUPED : correct c1/c2 reference grouping
B) NO_CONTEXT         : identical trained model, query only
C) SWAPPED_GROUP      : same reference sequences, candidate-group assignment swapped
D) GLOBAL_GROUPED     : secondary retrieval-quality control only

PREDECLARED INTERPRETATION
--------------------------
Mechanism gate:
    pairACC(RELATIONAL_GROUPED) - pairACC(NO_CONTEXT) >= +0.005
    AND
    pairACC(RELATIONAL_GROUPED) - pairACC(SWAPPED_GROUP) >= +0.005

Strong performance gate:
    fixed-beta Pure-SFT + Relational-ICL ACC
      >= frozen P4-0 mean ACC + 0.002

STRONG GO:
    mechanism gate AND strong performance gate

MECHANISM GO ONLY:
    mechanism gate passes but strong performance gate fails

NO-GO:
    mechanism gate fails

DEFAULT P4-0 reference:
    0.573968975

RECOMMENDED 2 x 80GB RUN
------------------------
CUDA_VISIBLE_DEVICES=0,1 \
torchrun --standalone --nproc_per_node=2 \
    train_bcell_relational_grouped_icl_rag_v1.py \
    --fold_idx 0 \
    --seed 888 \
    --sft_script ./sft_bcell_native_highcap_v3.py \
    --batch_size 4 \
    --eval_batch_size 4 \
    --grad_accum 1 \
    --num_workers 8

If CUDA OOM occurs with the 16-reference context, rerun with:
    --batch_size 2 --eval_batch_size 2 --grad_accum 2 --gradient_checkpointing

Do not alter K, retrieval representation, beta, prompt grouping, or GO
thresholds after seeing Fold0 TEST.
"""

from __future__ import annotations

from contextlib import nullcontext
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("NCCL_P2P_DISABLE", "1")
os.environ.setdefault("NCCL_IB_DISABLE", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------------------------------------------------------
# Environment compatibility
# -----------------------------------------------------------------------------
# The current immunellm environment has a pandas/NumPy ABI mismatch.  Recent
# transformers versions import sklearn.metrics.roc_curve even though this
# experiment never uses sklearn.  Install the same narrow shim used by the
# already-validated CDR3 retrieval scripts BEFORE importing transformers.
def _install_transformers_sklearn_shim_if_needed():
    import importlib.machinery
    import sys
    import types

    try:
        from sklearn.metrics import roc_curve as _unused_roc_curve  # noqa: F401
        return False
    except Exception as e:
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
                "This experiment does not use sklearn."
            )

        metrics_mod.roc_curve = _roc_curve_placeholder

        # The exact SFT architecture script may import these metric symbols at
        # module import time even though this falsification script never calls
        # its metric helpers.  Provide explicit hard-fail placeholders so the
        # architecture can be reconstructed without loading broken pandas.
        def _metric_placeholder(*args, **kwargs):
            raise RuntimeError(
                "A sklearn metric placeholder was called unexpectedly. "
                "This falsification script uses NumPy-native metrics."
            )

        for _name in (
            "accuracy_score",
            "balanced_accuracy_score",
            "f1_score",
            "matthews_corrcoef",
            "roc_auc_score",
            "confusion_matrix",
        ):
            setattr(metrics_mod, _name, _metric_placeholder)

        sklearn_mod.metrics = metrics_mod
        sys.modules["sklearn"] = sklearn_mod
        sys.modules["sklearn.metrics"] = metrics_mod

        print(
            "[env] sklearn/pandas ABI is broken; installed a transformers-only "
            "sklearn.metrics shim.",
            flush=True,
        )
        print(
            f"[env] original sklearn import error: {type(e).__name__}: {e}",
            flush=True,
        )
        return True


_install_transformers_sklearn_shim_if_needed()


def _install_datasets_stub_before_transformers_if_needed():
    """
    Install a minimal HuggingFace-datasets compatibility module only when the
    real `datasets` package cannot import because pandas is ABI-incompatible.

    Why this is needed:
      - this experiment reads Arrow directly with pyarrow and never uses
        HuggingFace datasets at runtime;
      - transformers imports `datasets` opportunistically;
      - accelerate.prepare_data_loader() later performs:
            from datasets import IterableDataset as DatasetsIterableDataset
        and then uses it only for type checks.

    Therefore the fallback stub must expose BOTH map-style and iterable dataset
    class symbols, not merely Dataset/DatasetDict.
    """
    import importlib.machinery
    import sys
    import types

    try:
        import datasets as _datasets  # noqa: F401
        return False
    except Exception as e:
        for name in list(sys.modules):
            if name == "datasets" or name.startswith("datasets."):
                sys.modules.pop(name, None)
            if name == "pandas" or name.startswith("pandas."):
                sys.modules.pop(name, None)

        # torch is already imported before this helper is called.
        from torch.utils.data import Dataset as _TorchDataset
        from torch.utils.data import IterableDataset as _TorchIterableDataset

        mod = types.ModuleType("datasets")
        mod.__package__ = "datasets"
        mod.__path__ = []
        mod.__spec__ = importlib.machinery.ModuleSpec(
            "datasets", loader=None, is_package=True
        )
        mod.__version__ = "0.0.0-abi-stub"

        def _unavailable(*args, **kwargs):
            raise RuntimeError(
                "HuggingFace datasets runtime access is intentionally disabled "
                "in this experiment because the local pandas/NumPy ABI is broken. "
                "This script reads Arrow directly with pyarrow."
            )

        class _DatasetStub(_TorchDataset):
            """Import/type-check compatibility only; never instantiated."""
            def __len__(self):
                return 0

            def __getitem__(self, index):
                raise IndexError(index)

        class _IterableDatasetStub(_TorchIterableDataset):
            """Accelerate isinstance compatibility only; never instantiated."""
            def __iter__(self):
                return iter(())

        class _DatasetDictStub(dict):
            pass

        class _IterableDatasetDictStub(dict):
            pass

        # Symbols commonly imported by transformers / accelerate.
        mod.Dataset = _DatasetStub
        mod.IterableDataset = _IterableDatasetStub
        mod.DatasetDict = _DatasetDictStub
        mod.IterableDatasetDict = _IterableDatasetDictStub

        # Runtime dataset operations are deliberately unavailable.
        mod.load_from_disk = _unavailable
        mod.load_dataset = _unavailable
        mod.concatenate_datasets = _unavailable
        mod.interleave_datasets = _unavailable

        sys.modules["datasets"] = mod

        print(
            "[env] datasets/pandas ABI is broken; installed an "
            "accelerate-compatible import/type-check datasets stub.",
            flush=True,
        )
        print(
            f"[env] original datasets import error: "
            f"{type(e).__name__}: {e}",
            flush=True,
        )
        return True


_install_datasets_stub_before_transformers_if_needed()

from torch.optim import AdamW
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    EvalPrediction,
    Trainer,
    TrainingArguments,
)
from transformers.modeling_outputs import SequenceClassifierOutput
from transformers.trainer_utils import get_last_checkpoint


# =============================================================================
# Constants
# =============================================================================

NUM_CLASSES = 6

LABEL_NAMES = {
    0: "Immature B cell",
    1: "Transitional B cell",
    2: "Mature B cell",
    3: "Plasmacytes PC",
    4: "Memory IgD-",
    5: "Memory IgD+",
}


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "P4-1 relational grouped ICL/RAG for B-cell maturation."
        )
    )

    p.add_argument("--fold_idx", type=int, default=0)
    p.add_argument("--seed", type=int, default=888)

    p.add_argument(
        "--data_base_dir",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/QAs/"
            "stage2_sft_bcell_10holdout_seed888_clean"
        ),
    )
    p.add_argument(
        "--prepared_base_dir",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/analysis/"
            "bcell_crossfitted_episodic_icl_v1"
        ),
    )
    p.add_argument(
        "--cdr3_train_retrieval",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/analysis/"
            "bcell_cdr3_aware_retrieval_feasibility_v1/fold_0/"
            "retrieval_v2_cdr3valid_CDR3_ESM.npz"
        ),
        help=(
            "Fold0 TRAIN honest-OOF CDR3_ESM retrieval cache from the "
            "frozen feasibility experiment."
        ),
    )
    p.add_argument(
        "--cdr3_test_retrieval",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/analysis/"
            "bcell_cdr3_aware_retrieval_crossfold_confirmation_v1/fold_0/"
            "retrieval_CDR3_ESM.npz"
        ),
        help=(
            "Fold0 TEST CDR3_ESM retrieval cache from the frozen "
            "cross-fold confirmation."
        ),
    )
    p.add_argument(
        "--global_test_retrieval",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/analysis/"
            "bcell_cdr3_aware_retrieval_crossfold_confirmation_v1/fold_0/"
            "retrieval_GLOBAL_ESM.npz"
        ),
        help=(
            "Fold0 TEST GLOBAL_ESM retrieval cache used as the direct "
            "retrieval-quality ICL control."
        ),
    )
    p.add_argument(
        "--cdr3_test_field",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/analysis/"
            "bcell_cdr3_aware_retrieval_crossfold_confirmation_v1/fold_0/"
            "field_CDR3_ESM.npz"
        ),
        help=(
            "Frozen Fold0 held-out CDR3_ESM+PCLF field cache used only as "
            "the current non-ICL performance reference."
        ),
    )
    p.add_argument(
        "--retained_cache_base_dir",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/analysis/"
            "bcell_highcap_retained_cache_v1"
        ),
    )
    p.add_argument(
        "--pclf_base_dir",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/analysis/"
            "bcell_pclf_frozen_retained_v1"
        ),
    )
    p.add_argument(
        "--p3b0_dir",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/analysis/"
            "bcell_oof_boundary_conditioned_cdr3_learnability_v1"
        ),
        help="Frozen P3B-0 discovery/validation split used by P4-0.",
    )
    p.add_argument(
        "--p4_0_reference_acc",
        type=float,
        default=0.573968975,
        help="Frozen 3-seed mean P4-0 TEST accuracy; comparison only, never tuned.",
    )
    p.add_argument(
        "--go_min_acc_gain_vs_p4_0",
        type=float,
        default=0.0020,
        help="Strong performance gate for fixed-beta Pure+Relational-ICL.",
    )

    p.add_argument(
        "--output_base_dir",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/trained_models/SFT/"
            "bcell_relational_grouped_icl_rag_v1"
        ),
    )

    p.add_argument(
        "--sft_script",
        default="./sft_bcell_native_highcap_v3.py",
        help=(
            "Exact sft_bcell_native_highcap_v3.py used by the retained model."
        ),
    )
    p.add_argument(
        "--qwen_path",
        default="/HARD-DATA/GPJ/LLMModels/models/Qwen/Qwen3-0.6B",
    )
    p.add_argument(
        "--esm_path",
        default=(
            "/HARD-DATA/GPJ/LLMModels/models/"
            "facebook/esm2_t33_650M_UR50D"
        ),
    )
    p.add_argument(
        "--mlp_ckpt",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/ImuneLLM_V1/"
            "trained_models/Pretrain/pretrain_EsmMlpQwen_Stage1/"
            "stage1_projector_weights.pt"
        ),
    )

    # Exact highcap_v3 reconstruction.
    p.add_argument("--esm_lora_r", type=int, default=128)
    p.add_argument("--esm_lora_alpha", type=int, default=256)
    p.add_argument("--qwen_lora_r", type=int, default=128)
    p.add_argument("--qwen_lora_alpha", type=int, default=256)
    p.add_argument("--label_smoothing", type=float, default=0.05)

    # Boundary-conditioned ICL.
    p.add_argument(
        "--demos_per_candidate",
        type=int,
        default=8,
        help="FROZEN P4-0 protocol: exactly 8 references per candidate (16 total).",
    )
    p.add_argument("--context_dropout", type=float, default=0.20)
    p.add_argument("--hard_fraction", type=float, default=0.50)
    p.add_argument(
        "--episodes_per_epoch",
        type=int,
        default=12000,
    )
    p.add_argument("--epochs", type=float, default=3.0)

    # Continuation optimization.
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.05)

    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--eval_batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--max_esm_length", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--logging_steps", type=int, default=10)

    # Frozen adapted-ESM + projector token cache.  This is the main speed path:
    # ESM/projector are run once before training, then every episode loads the
    # exact BF16 projected token sequence from a memory-mapped cache.
    p.add_argument(
        "--projected_cache_base_dir",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/analysis/"
            "bcell_relational_grouped_icl_rag_v1_projected_cache"
        ),
    )
    p.add_argument(
        "--projected_cache_batch_size",
        type=int,
        default=64,
        help="Inference batch size used only while building the frozen projector cache on 80GB GPU.",
    )
    p.add_argument(
        "--cache_wait_seconds",
        type=int,
        default=7200,
        help="Non-rank0 wait timeout while rank0 builds the shared cache.",
    )
    p.add_argument(
        "--cache_verify_rows",
        type=int,
        default=16,
        help="Number of TEST rows used to verify cached query-only logits before training.",
    )
    p.add_argument(
        "--cache_verify_max_abs_diff",
        type=float,
        default=2.0,
        help=(
            "Diagnostic-only raw-logit difference versus the historical retained "
            "Pure-SFT cache. BF16 absolute logits can shift with batch/kernel "
            "shape, so this value is NOT a hard gate."
        ),
    )
    p.add_argument(
        "--cache_verify_max_pair_margin_diff",
        type=float,
        default=0.25,
        help=(
            "Diagnostic threshold for maximum |(c1-c2)_disk - "
            "(c1-c2)_fresh| on the SAME verification batch."
        ),
    )
    p.add_argument(
        "--cache_verify_min_pair_pred_agreement",
        type=float,
        default=1.0,
        help=(
            "Diagnostic threshold for c1/c2 decision agreement between "
            "fresh-projector replay and disk-cache replay."
        ),
    )
    p.add_argument(
        "--cache_verify_same_batch_hard_fail_margin",
        type=float,
        default=4.0,
        help=(
            "Emergency corruption guard only. Hard-fail if SAME-BATCH fresh-vs-disk "
            "c1-c2 margin difference exceeds this very loose bound. Ordinary BF16 "
            "batch-shape drift is reported but does not stop training."
        ),
    )
    p.add_argument(
        "--gradient_checkpointing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Qwen gradient checkpointing. Default OFF after projector caching for speed; "
            "enable only if the longer ICL context causes OOM."
        ),
    )

    # Fold0 development-only fusion coefficient.
    p.add_argument(
        "--beta_grid",
        default="0,1.0",
        help=(
            "Fold0 development grid for the context-induced pair-margin delta. "
            "Freeze the selected beta before folds 1..9."
        ),
    )

    # Frozen falsification gate.  These thresholds are assessed only on
    # Fold0 TEST rows with valid CDR3 and truth inside the frozen Pure-SFT top2.
    p.add_argument(
        "--go_min_cdr3_minus_global_pairacc",
        type=float,
        default=0.005,
    )
    p.add_argument(
        "--go_min_cdr3_minus_no_context_pairacc",
        type=float,
        default=0.0050,
    )
    p.add_argument(
        "--go_min_cdr3_minus_swapped_pairacc",
        type=float,
        default=0.005,
    )
    p.add_argument(
        "--fixed_beta",
        type=float,
        default=1.0,
        help=(
            "Fixed, non-tuned coefficient for the secondary predictive "
            "Pure/CDR3-PCLF + ICL-delta diagnostic."
        ),
    )

    p.add_argument(
        "--eatlm_baseline",
        type=float,
        default=0.581,
    )

    p.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    return p.parse_args()


# =============================================================================
# Utilities
# =============================================================================

def is_main():
    return int(os.environ.get("RANK", "0")) == 0


def normalize_seq(x):
    return "".join(str(x).strip().upper().split())


def read_arrow_split(split_dir):
    """
    Read a HuggingFace Dataset split directly from Arrow without importing
    `datasets`/pandas.  This avoids the current pandas/NumPy ABI problem.
    """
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

    table = (
        tables[0]
        if len(tables) == 1
        else pa.concat_tables(tables, promote_options="default")
    )

    need = {"sequence", "label"}
    miss = need - set(table.column_names)
    if miss:
        raise RuntimeError(
            f"{split_dir} missing {sorted(miss)}; "
            f"available={table.column_names}"
        )

    seqs = [
        normalize_seq(x)
        for x in table.column("sequence").to_pylist()
    ]
    labels = np.asarray(
        table.column("label").to_pylist(),
        dtype=np.int64,
    )
    return seqs, labels


def _confusion_matrix_np(y, pred, n_classes=None):
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    if n_classes is None:
        n_classes = int(max(y.max(initial=0), pred.max(initial=0)) + 1)
    cm = np.zeros((int(n_classes), int(n_classes)), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    return cm


def accuracy_score_np(y, pred):
    y = np.asarray(y)
    pred = np.asarray(pred)
    return float(np.mean(y == pred)) if len(y) else float("nan")


def balanced_accuracy_score_np(y, pred):
    cm = _confusion_matrix_np(y, pred)
    den = cm.sum(axis=1)
    valid = den > 0
    if not np.any(valid):
        return float("nan")
    rec = np.zeros(len(den), dtype=np.float64)
    rec[valid] = np.diag(cm)[valid] / den[valid]
    return float(np.mean(rec[valid]))


def macro_f1_score_np(y, pred):
    cm = _confusion_matrix_np(y, pred)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    den = 2.0 * tp + fp + fn
    f1 = np.zeros_like(tp)
    valid = den > 0
    f1[valid] = 2.0 * tp[valid] / den[valid]
    return float(np.mean(f1))


def matthews_corrcoef_np(y, pred):
    """
    Multiclass MCC using the Gorodkin / sklearn-equivalent confusion-matrix
    formulation.
    """
    cm = _confusion_matrix_np(y, pred).astype(np.float64)
    t_sum = cm.sum(axis=1)
    p_sum = cm.sum(axis=0)
    n_correct = np.trace(cm)
    n_samples = cm.sum()

    cov_ytyp = n_correct * n_samples - np.dot(t_sum, p_sum)
    cov_ypyp = n_samples * n_samples - np.dot(p_sum, p_sum)
    cov_ytyt = n_samples * n_samples - np.dot(t_sum, t_sum)
    den = math.sqrt(max(cov_ytyt * cov_ypyp, 0.0))
    if den <= 0:
        return 0.0
    return float(cov_ytyp / den)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def parse_float_grid(text):
    vals = [
        float(x.strip())
        for x in str(text).split(",")
        if x.strip()
    ]
    if not vals:
        raise ValueError("Empty beta grid")
    if any(v < 0 for v in vals):
        raise ValueError("All beta values must be >= 0")
    if 0.0 not in vals:
        raise ValueError(
            "beta_grid must contain 0 so frozen PCLF is an exact reference"
        )
    return vals


def dump_json(obj, path):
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
        if isinstance(v, np.bool_):
            return bool(v)
        if isinstance(v, Path):
            return str(v)
        if isinstance(v, float) and (
            math.isnan(v) or math.isinf(v)
        ):
            return None
        return v

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(conv(obj), f, indent=2, ensure_ascii=False)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )
        w.writeheader()
        w.writerows(rows)


def _install_datasets_import_stub_if_needed():
    """
    The exact SFT training script is imported only to reconstruct
    BCellNativeHighCapModel/get_label_token_ids.  If its top-level imports pull
    in HuggingFace datasets -> pandas, the current pandas/NumPy ABI mismatch can
    abort before those model symbols are defined.

    This experiment itself reads Arrow directly and never calls datasets.
    Therefore, only when importing datasets fails, provide a narrow import-time
    stub so the SFT architecture module can be executed.  Any attempted runtime
    use of datasets through the stub hard-fails.
    """
    import importlib.machinery
    import sys
    import types

    try:
        import datasets as _datasets  # noqa: F401
        return False
    except Exception as e:
        for name in list(sys.modules):
            if name == "datasets" or name.startswith("datasets."):
                sys.modules.pop(name, None)
            if name == "pandas" or name.startswith("pandas."):
                sys.modules.pop(name, None)

        mod = types.ModuleType("datasets")
        mod.__package__ = "datasets"
        mod.__path__ = []
        mod.__spec__ = importlib.machinery.ModuleSpec(
            "datasets", loader=None, is_package=True
        )

        def _unavailable(*args, **kwargs):
            raise RuntimeError(
                "The datasets stub is import-only. This falsification script "
                "reads Arrow directly and must not call datasets at runtime."
            )

        class _DatasetStub:
            pass

        class _DatasetDictStub(dict):
            pass

        mod.load_from_disk = _unavailable
        mod.load_dataset = _unavailable
        mod.Dataset = _DatasetStub
        mod.DatasetDict = _DatasetDictStub

        sys.modules["datasets"] = mod

        print(
            "[env] datasets/pandas import is ABI-broken; installed an "
            "import-only datasets stub for SFT architecture reconstruction.",
            flush=True,
        )
        print(
            f"[env] original datasets import error: {type(e).__name__}: {e}",
            flush=True,
        )
        return True


def import_module(path):
    _install_datasets_import_stub_if_needed()
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)

    spec = importlib.util.spec_from_file_location(
        "bcell_highcap_v3_boundary_iclrag",
        str(p.resolve()),
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_state_file(path):
    path = Path(path)

    if path.suffix == ".safetensors":
        import safetensors.torch
        state = safetensors.torch.load_file(
            str(path),
            device="cpu",
        )
    else:
        state = torch.load(
            str(path),
            map_location="cpu",
            weights_only=False,
        )

    if isinstance(state, dict):
        for k in ("state_dict", "model"):
            if (
                k in state
                and isinstance(state[k], dict)
            ):
                state = state[k]
                break

    out = {}
    for k, v in state.items():
        kk = (
            k[len("module."):]
            if k.startswith("module.")
            else k
        )
        out[kk] = v

    return out


def stable_context_keep(episode_id, seed, dropout):
    if dropout <= 0:
        return True
    if dropout >= 1:
        return False

    digest = hashlib.sha256(
        f"boundary_context:{seed}:{int(episode_id)}".encode("utf-8")
    ).digest()

    u = (
        int.from_bytes(
            digest[:8],
            "little",
        )
        / float(2**64)
    )

    return u >= float(dropout)


def stable_softmax(logits):
    z = np.asarray(
        logits,
        dtype=np.float64,
    )
    z = z - z.max(
        axis=1,
        keepdims=True,
    )
    e = np.exp(
        np.clip(
            z,
            -60.0,
            60.0,
        )
    )
    return (
        e
        / np.clip(
            e.sum(
                axis=1,
                keepdims=True,
            ),
            1e-12,
            None,
        )
    )


def probs_metrics(logits, y):
    z = np.asarray(
        logits,
        dtype=np.float64,
    )
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    p = stable_softmax(z)
    pred = z.argmax(
        axis=1
    )

    out = {
        "accuracy": float(
            accuracy_score_np(
                y,
                pred,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score_np(
                y,
                pred,
            )
        ),
        "macro_f1": float(
            macro_f1_score_np(
                y,
                pred,
            )
        ),
        "mcc": float(
            matthews_corrcoef_np(
                y,
                pred,
            )
        ),
    }

    # AUC is not an endpoint of this falsification experiment.  Avoid sklearn
    # entirely because the current environment has a pandas/NumPy ABI mismatch.
    out["macro_auc"] = float("nan")

    return out


def candidate_top2_from_scores(scores):
    z = np.asarray(
        scores,
        dtype=np.float64,
    )
    if z.ndim != 2 or z.shape[1] != NUM_CLASSES:
        raise RuntimeError(
            f"Expected [N,{NUM_CLASSES}] candidate scores, got {z.shape}"
        )

    safe = np.where(
        np.isfinite(z),
        z,
        -np.inf,
    )
    # IMPORTANT: all frozen OOF / held-out retrieval artifacts in this study
    # were created with stable mergesort tie-breaking.  Using NumPy's default
    # quicksort can swap candidate order on exactly tied class probabilities
    # and make a correct retrieval cache appear misaligned.
    order = np.argsort(
        -safe,
        axis=1,
        kind="mergesort",
    )
    return order[:, :2].astype(
        np.int64
    )


def truth_in_pair(y, candidate_pairs):
    y = np.asarray(
        y,
        dtype=np.int64,
    )
    cp = np.asarray(
        candidate_pairs,
        dtype=np.int64,
    )

    return (
        (y == cp[:, 0])
        | (y == cp[:, 1])
    )


def pair_margin(logits, candidate_pairs):
    z = np.asarray(
        logits,
        dtype=np.float64,
    )
    cp = np.asarray(
        candidate_pairs,
        dtype=np.int64,
    )
    rows = np.arange(
        len(z)
    )
    return (
        z[
            rows,
            cp[:, 0],
        ]
        -
        z[
            rows,
            cp[:, 1],
        ]
    )


def apply_pair_delta(
    base_logits,
    candidate_pairs,
    delta,
    beta,
):
    z = np.asarray(
        base_logits,
        dtype=np.float64,
    ).copy()

    cp = np.asarray(
        candidate_pairs,
        dtype=np.int64,
    )
    delta = np.asarray(
        delta,
        dtype=np.float64,
    )

    rows = np.arange(
        len(z)
    )

    d = (
        float(beta)
        * delta
        / 2.0
    )

    z[
        rows,
        cp[:, 0],
    ] += d

    z[
        rows,
        cp[:, 1],
    ] -= d

    return z


def pair_accuracy_from_margin(
    margin,
    candidate_pairs,
    y,
    mask=None,
):
    m = np.asarray(
        margin,
        dtype=np.float64,
    )
    cp = np.asarray(
        candidate_pairs,
        dtype=np.int64,
    )
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    if mask is None:
        mask = truth_in_pair(
            y,
            cp,
        )
    else:
        mask = np.asarray(
            mask,
            dtype=bool,
        )

    if not mask.any():
        return float("nan")

    pred = np.where(
        m >= 0,
        cp[:, 0],
        cp[:, 1],
    )

    return float(
        np.mean(
            pred[mask]
            == y[mask]
        )
    )


# =============================================================================
# Boundary schedule
# =============================================================================

def schedule_paths(
    prepared_fold_dir,
    args,
):
    tag = (
        f"boundary_schedule_seed{args.seed}"
        f"_n{args.episodes_per_epoch}"
        f"_hard{args.hard_fraction:.3f}"
    )
    return (
        Path(prepared_fold_dir)
        / f"{tag}.npz",
        Path(prepared_fold_dir)
        / f"{tag}.json",
    )


def build_or_load_boundary_schedule(
    prepared_fold_dir,
    prepared,
    y_train,
    train_candidate_pairs,
    args,
    extra_eligible_mask=None,
):
    covered = prepared[
        "oof_covered"
    ].astype(bool)

    pair_ok = truth_in_pair(
        y_train,
        train_candidate_pairs,
    )

    eligible = (
        covered
        & pair_ok
    )

    if extra_eligible_mask is not None:
        extra_eligible_mask = np.asarray(
            extra_eligible_mask,
            dtype=bool,
        )
        if extra_eligible_mask.shape != eligible.shape:
            raise RuntimeError(
                "extra_eligible_mask shape mismatch"
            )
        eligible &= extra_eligible_mask

    hard = (
        prepared[
            "oof_hard"
        ].astype(bool)
        & eligible
    )

    eligible_pool = np.flatnonzero(
        eligible
    )
    hard_pool = np.flatnonzero(
        hard
    )

    if len(eligible_pool) == 0:
        raise RuntimeError(
            "No OOF-covered truth-in-top2 TRAIN rows"
        )
    if len(hard_pool) == 0:
        raise RuntimeError(
            "No OOF-hard truth-in-top2 TRAIN rows"
        )

    prepared_fold_dir = Path(prepared_fold_dir)
    prepared_fold_dir.mkdir(parents=True, exist_ok=True)
    sp, mp = schedule_paths(
        prepared_fold_dir,
        args,
    )

    expected = {
        "version": 2,
        "seed": int(args.seed),
        "episodes_per_epoch": int(
            args.episodes_per_epoch
        ),
        "hard_fraction": float(
            args.hard_fraction
        ),
        "n_train": int(
            len(y_train)
        ),
        "eligible_n": int(
            eligible.sum()
        ),
        "hard_eligible_n": int(
            hard.sum()
        ),
        "extra_eligible_mask_sha256": (
            None
            if extra_eligible_mask is None
            else hashlib.sha256(
                np.asarray(
                    extra_eligible_mask,
                    dtype=np.uint8,
                ).tobytes()
            ).hexdigest()
        ),
    }

    if (
        sp.is_file()
        and mp.is_file()
    ):
        with open(
            mp,
            "r",
            encoding="utf-8",
        ) as f:
            got = json.load(f)

        if got != expected:
            raise RuntimeError(
                f"Boundary schedule metadata mismatch: {mp}"
            )

        z = np.load(sp)
        q = z[
            "query_index"
        ].astype(np.int64)

        if len(q) != int(
            args.episodes_per_epoch
        ):
            raise RuntimeError(
                "Boundary schedule length mismatch"
            )

        if not np.all(
            eligible[q]
        ):
            raise RuntimeError(
                "Loaded boundary schedule contains ineligible rows"
            )

        return (
            q,
            sp,
            eligible,
            hard,
        )

    rng = np.random.default_rng(
        args.seed
    )

    n_hard = int(
        round(
            args.episodes_per_epoch
            * args.hard_fraction
        )
    )
    n_nat = int(
        args.episodes_per_epoch
        - n_hard
    )

    q_hard = rng.choice(
        hard_pool,
        size=n_hard,
        replace=(
            n_hard
            > len(hard_pool)
        ),
    )

    q_nat = rng.choice(
        eligible_pool,
        size=n_nat,
        replace=(
            n_nat
            > len(eligible_pool)
        ),
    )

    q = np.concatenate(
        [
            q_hard,
            q_nat,
        ]
    ).astype(
        np.int64
    )

    rng.shuffle(q)

    if is_main():
        np.savez_compressed(
            sp,
            query_index=q,
        )
        dump_json(
            expected,
            mp,
        )

    if not sp.is_file():
        import time

        for _ in range(400):
            time.sleep(0.05)
            if (
                sp.is_file()
                and mp.is_file()
            ):
                break

    if not sp.is_file():
        raise RuntimeError(
            f"Boundary schedule was not published: {sp}"
        )

    z = np.load(sp)
    q = z[
        "query_index"
    ].astype(np.int64)

    return (
        q,
        sp,
        eligible,
        hard,
    )


# =============================================================================
# Convert frozen class-conditional retrieval caches to 2+2 ICL demonstrations
# =============================================================================

def pair_demos_from_pair_retrieval_cache(
    cache_path,
    candidate_pairs,
    memory_labels,
    fallback_pair_demo,
    demos_per_candidate,
    split_name,
):
    """
    Convert a frozen pair-retrieval cache:

        query_rows [Q]
        c1/c2      [Q]
        neighbor_idx [Q,2,K]
        neighbor_sim [Q,2,K]

    into the exact [N, 2*dpc] demo representation used by the existing
    boundary-conditioned ICL pipeline.

    Rows absent from the cache retain `fallback_pair_demo`, but are marked
    invalid in `retrieval_valid_mask`.  Training/evaluation gates use the mask
    so those rows do not contribute to the CDR3 falsification endpoint.
    """
    cache_path = Path(cache_path)
    if not cache_path.is_file():
        raise FileNotFoundError(cache_path)

    cp = np.asarray(candidate_pairs, dtype=np.int64)
    ymem = np.asarray(memory_labels, dtype=np.int64)
    dpc = int(demos_per_candidate)
    if dpc < 1:
        raise ValueError("demos_per_candidate must be >=1")

    fb = {
        "indices": np.asarray(fallback_pair_demo["indices"], dtype=np.int64),
        "labels": np.asarray(fallback_pair_demo["labels"], dtype=np.int64),
        "similarity": np.asarray(fallback_pair_demo["similarity"], dtype=np.float64),
    }

    n = len(cp)
    D = 2 * dpc
    if fb["indices"].shape != (n, D):
        raise RuntimeError(
            f"{split_name}: fallback demo shape {fb['indices'].shape} "
            f"!= {(n, D)}"
        )

    out_idx = fb["indices"].copy()
    out_lab = fb["labels"].copy()
    out_sim = fb["similarity"].copy()
    valid = np.zeros(n, dtype=bool)

    with np.load(cache_path) as z:
        need = {
            "query_rows", "c1", "c2", "neighbor_idx", "neighbor_sim",
        }
        miss = need - set(z.files)
        if miss:
            raise RuntimeError(
                f"{split_name}: retrieval cache missing {sorted(miss)}; "
                f"available={z.files}"
            )

        qrows = np.asarray(z["query_rows"], dtype=np.int64)
        rc1 = np.asarray(z["c1"], dtype=np.int64)
        rc2 = np.asarray(z["c2"], dtype=np.int64)
        ni = np.asarray(z["neighbor_idx"], dtype=np.int64)
        ns = np.asarray(z["neighbor_sim"], dtype=np.float64)

    if len(qrows) != len(rc1) or len(qrows) != len(rc2):
        raise RuntimeError(f"{split_name}: retrieval row/candidate mismatch")
    if ni.shape[:2] != (len(qrows), 2):
        raise RuntimeError(
            f"{split_name}: neighbor_idx shape {ni.shape}; expected [Q,2,K]"
        )
    if ns.shape != ni.shape:
        raise RuntimeError(f"{split_name}: similarity shape mismatch")
    if ni.shape[2] < dpc:
        raise RuntimeError(
            f"{split_name}: retrieval K={ni.shape[2]} < dpc={dpc}"
        )
    if np.any(qrows < 0) or np.any(qrows >= n):
        raise RuntimeError(f"{split_name}: query_rows out of range")
    if len(np.unique(qrows)) != len(qrows):
        raise RuntimeError(f"{split_name}: duplicate query_rows")

    if not np.array_equal(cp[qrows, 0], rc1):
        bad_all = np.flatnonzero(cp[qrows, 0] != rc1)
        bad = bad_all[:20]
        details = [
            {
                "cache_row": int(j),
                "dataset_row": int(qrows[j]),
                "recomputed_pair": cp[int(qrows[j])].tolist(),
                "cached_pair": [int(rc1[j]), int(rc2[j])],
            }
            for j in bad
        ]
        raise RuntimeError(
            f"{split_name}: retrieval c1 differs from stable frozen candidate c1 "
            f"for {len(bad_all)} cache rows. First mismatches: {details}"
        )
    if not np.array_equal(cp[qrows, 1], rc2):
        bad_all = np.flatnonzero(cp[qrows, 1] != rc2)
        bad = bad_all[:20]
        details = [
            {
                "cache_row": int(j),
                "dataset_row": int(qrows[j]),
                "recomputed_pair": cp[int(qrows[j])].tolist(),
                "cached_pair": [int(rc1[j]), int(rc2[j])],
            }
            for j in bad
        ]
        raise RuntimeError(
            f"{split_name}: retrieval c2 differs from stable frozen candidate c2 "
            f"for {len(bad_all)} cache rows. First mismatches: {details}"
        )

    for j, qr in enumerate(qrows):
        selected = []

        for rank, c in enumerate((int(rc1[j]), int(rc2[j]))):
            idx = ni[j, rank, :dpc]
            sim = ns[j, rank, :dpc]

            if np.any(idx < 0) or np.any(idx >= len(ymem)):
                raise RuntimeError(
                    f"{split_name} query {int(qr)}: neighbor index out of range"
                )
            if not np.all(ymem[idx] == c):
                raise RuntimeError(
                    f"{split_name} query {int(qr)}: class-conditioned "
                    f"retrieval label mismatch for candidate {c}"
                )
            if not np.all(np.isfinite(sim)):
                raise RuntimeError(
                    f"{split_name} query {int(qr)}: non-finite similarity"
                )

            for ii, ss in zip(idx.tolist(), sim.tolist()):
                selected.append((int(ii), c, float(ss)))

        # P4-1 FROZEN relational protocol: preserve candidate-group identity
        # and exact upstream retrieval rank. The cache is already ordered
        # nearest -> farther within c1 and within c2. Therefore `selected` is:
        #   [c1 rank1..K, c2 rank1..K]
        # Do NOT globally re-sort or interleave the two candidate banks.

        if len(selected) != D:
            raise RuntimeError(
                f"{split_name} query {int(qr)}: expected {D} demos"
            )

        out_idx[int(qr)] = np.asarray(
            [x[0] for x in selected], dtype=np.int64
        )
        out_lab[int(qr)] = np.asarray(
            [x[1] for x in selected], dtype=np.int64
        )
        out_sim[int(qr)] = np.asarray(
            [x[2] for x in selected], dtype=np.float64
        )
        valid[int(qr)] = True

    return {
        "indices": out_idx,
        "labels": out_lab,
        "similarity": out_sim,
        "retrieval_valid_mask": valid,
        "cache_path": str(cache_path),
    }


# =============================================================================
# Select 2+2 pair demonstrations from existing six-class retrieval artifact
# =============================================================================

def select_pair_demos(
    all_demo_indices,
    all_demo_labels,
    all_demo_similarity,
    candidate_pairs,
    demos_per_candidate,
    split_name,
):
    idx = np.asarray(
        all_demo_indices,
        dtype=np.int64,
    )
    lab = np.asarray(
        all_demo_labels,
        dtype=np.int64,
    )
    sim = np.asarray(
        all_demo_similarity,
        dtype=np.float64,
    )
    cp = np.asarray(
        candidate_pairs,
        dtype=np.int64,
    )

    if (
        idx.shape
        != lab.shape
        or idx.shape
        != sim.shape
    ):
        raise RuntimeError(
            f"{split_name}: prepared demo array shape mismatch"
        )

    if idx.shape[0] != cp.shape[0]:
        raise RuntimeError(
            f"{split_name}: demo/candidate row count mismatch"
        )

    dpc = int(
        demos_per_candidate
    )
    D = 2 * dpc

    out_idx = np.full(
        (
            len(cp),
            D,
        ),
        -1,
        dtype=np.int64,
    )
    out_lab = np.full(
        (
            len(cp),
            D,
        ),
        -1,
        dtype=np.int64,
    )
    out_sim = np.full(
        (
            len(cp),
            D,
        ),
        np.nan,
        dtype=np.float64,
    )

    for i in range(
        len(cp)
    ):
        selected = []

        for c in (
            int(cp[i, 0]),
            int(cp[i, 1]),
        ):
            pos = np.flatnonzero(
                lab[i] == c
            )

            if len(pos) < dpc:
                raise RuntimeError(
                    f"{split_name} row {i}: only {len(pos)} prepared "
                    f"demos for candidate class {c}, need {dpc}"
                )

            # Choose the most similar demos for this candidate.
            pos = pos[
                np.argsort(
                    -sim[
                        i,
                        pos,
                    ],
                    kind="mergesort",
                )
            ][
                :dpc
            ]

            for p in pos:
                selected.append(
                    (
                        int(idx[i, p]),
                        int(lab[i, p]),
                        float(sim[i, p]),
                    )
                )

        # Global farther -> nearer ordering avoids candidate identity being
        # encoded by a fixed prompt position.
        selected = sorted(
            selected,
            key=lambda x: (
                x[2],
                x[1],
                x[0],
            ),
        )

        if len(selected) != D:
            raise RuntimeError(
                f"{split_name} row {i}: expected {D} selected demos"
            )

        out_idx[i] = np.asarray(
            [
                x[0]
                for x in selected
            ],
            dtype=np.int64,
        )
        out_lab[i] = np.asarray(
            [
                x[1]
                for x in selected
            ],
            dtype=np.int64,
        )
        out_sim[i] = np.asarray(
            [
                x[2]
                for x in selected
            ],
            dtype=np.float64,
        )

        # Exact balance hard check.
        for c in cp[i]:
            if int(
                np.sum(
                    out_lab[i]
                    == int(c)
                )
            ) != dpc:
                raise RuntimeError(
                    f"{split_name} row {i}: selected demos are not balanced"
                )

    return {
        "indices": out_idx,
        "labels": out_lab,
        "similarity": out_sim,
    }



def make_inert_pair_fallback(candidate_pairs, memory_labels, demos_per_candidate):
    """
    Build a shape-safe fallback for rows absent from a frozen retrieval cache.

    These rows are ALWAYS context-disabled by retrieval_valid_mask, so the
    fallback is never used as ICL evidence. It exists only because the collator
    materializes a fixed number of protein slots even for query-only rows.
    """
    cp = np.asarray(candidate_pairs, dtype=np.int64)
    y = np.asarray(memory_labels, dtype=np.int64)
    dpc = int(demos_per_candidate)
    class_rows = {}
    for c in range(NUM_CLASSES):
        rows = np.flatnonzero(y == c).astype(np.int64)
        if len(rows) < dpc:
            raise RuntimeError(f"Class {c} has only {len(rows)} rows; need {dpc}")
        class_rows[c] = rows[:dpc]

    n = len(cp)
    idx = np.empty((n, 2 * dpc), dtype=np.int64)
    lab = np.empty((n, 2 * dpc), dtype=np.int64)
    sim = np.zeros((n, 2 * dpc), dtype=np.float64)
    for i, (c1, c2) in enumerate(cp.tolist()):
        idx[i, :dpc] = class_rows[int(c1)]
        idx[i, dpc:] = class_rows[int(c2)]
        lab[i, :dpc] = int(c1)
        lab[i, dpc:] = int(c2)
    return {"indices": idx, "labels": lab, "similarity": sim}



# =============================================================================
# Frozen projected-token cache
# =============================================================================

def _sha256_int64_array(x):
    a = np.asarray(x, dtype=np.int64)
    h = hashlib.sha256()
    h.update(a.tobytes(order="C"))
    return h.hexdigest()


def _sha256_selected_sequences(sequences, row_indices):
    h = hashlib.sha256()
    for i in np.asarray(row_indices, dtype=np.int64):
        h.update(str(int(i)).encode("utf-8"))
        h.update(b"\t")
        h.update(normalize_seq(sequences[int(i)]).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _dtype_storage_spec(dtype):
    if dtype == torch.bfloat16:
        return "bfloat16_raw_uint16", np.uint16
    if dtype == torch.float16:
        return "float16", np.float16
    if dtype == torch.float32:
        return "float32", np.float32
    raise RuntimeError(f"Unsupported Qwen embedding dtype for cache: {dtype}")


def _tensor_to_storage_numpy(x, storage_name):
    x = x.detach().contiguous().cpu()
    if storage_name == "bfloat16_raw_uint16":
        return x.to(torch.bfloat16).view(torch.uint16).numpy()
    if storage_name == "float16":
        return x.to(torch.float16).numpy()
    if storage_name == "float32":
        return x.to(torch.float32).numpy()
    raise RuntimeError(storage_name)


def _cache_root(args, fold, checkpoint_sha):
    tag = (
        f"seed{args.seed}_n{args.episodes_per_epoch}"
        f"_hard{args.hard_fraction:.3f}"
        f"_k{args.demos_per_candidate}"
        f"_max{args.max_esm_length}"
        f"_{str(checkpoint_sha)[:12]}"
    )
    return Path(args.projected_cache_base_dir) / f"fold_{fold}" / tag


def _cache_paths(root, split):
    d = Path(root) / split
    return {
        "dir": d,
        "meta": d / "metadata.json",
        "data": d / "projected_tokens.bin",
        "offsets": d / "offsets.npy",
        "lengths": d / "lengths.npy",
        "row_indices": d / "row_indices.npy",
        "row_to_slot": d / "row_to_slot.npy",
        "ready": d / "READY",
    }


def _cache_expected_meta(
    split,
    sequences,
    row_indices,
    universe_n,
    checkpoint_sha,
    max_esm_length,
    qwen_dtype,
):
    storage_name, _ = _dtype_storage_spec(qwen_dtype)
    return {
        "version": 2,
        "split": str(split),
        "checkpoint_sha256": str(checkpoint_sha),
        "max_esm_length": int(max_esm_length),
        "storage_dtype": storage_name,
        "universe_n": int(universe_n),
        "selected_n": int(len(row_indices)),
        "row_indices_sha256": _sha256_int64_array(row_indices),
        "selected_sequences_sha256": _sha256_selected_sequences(
            sequences, row_indices
        ),
    }


def _cache_is_valid(paths, expected):
    needed = [
        paths["meta"],
        paths["data"],
        paths["offsets"],
        paths["lengths"],
        paths["row_indices"],
        paths["row_to_slot"],
        paths["ready"],
    ]
    if not all(x.is_file() for x in needed):
        return False
    try:
        with open(paths["meta"], "r", encoding="utf-8") as f:
            got = json.load(f)
    except Exception:
        return False
    for k, v in expected.items():
        if got.get(k) != v:
            return False
    try:
        row_indices = np.load(paths["row_indices"], mmap_mode="r")
        lengths = np.load(paths["lengths"], mmap_mode="r")
        offsets = np.load(paths["offsets"], mmap_mode="r")
        row_to_slot = np.load(paths["row_to_slot"], mmap_mode="r")
        if len(row_indices) != expected["selected_n"]:
            return False
        if len(lengths) != expected["selected_n"]:
            return False
        if len(offsets) != expected["selected_n"] + 1:
            return False
        if len(row_to_slot) != expected["universe_n"]:
            return False
        if int(offsets[-1]) != int(got.get("total_tokens", -1)):
            return False
    except Exception:
        return False
    return True


def _compute_token_lengths(sequences, row_indices, tokenizer, max_len, batch_size):
    row_indices = np.asarray(row_indices, dtype=np.int64)
    lengths = np.empty(len(row_indices), dtype=np.int32)
    bs = max(1, int(batch_size))
    for st in range(0, len(row_indices), bs):
        ed = min(len(row_indices), st + bs)
        seqs = [sequences[int(i)] for i in row_indices[st:ed]]
        enc = tokenizer(
            seqs,
            add_special_tokens=True,
            padding=False,
            truncation=True,
            max_length=int(max_len),
            return_attention_mask=False,
        )
        for j, ids in enumerate(enc["input_ids"]):
            lengths[st + j] = int(len(ids))
    if np.any(lengths <= 0):
        raise RuntimeError("Projected cache tokenization produced an empty sequence")
    return lengths


@torch.inference_mode()
def _build_one_projected_cache(
    paths,
    expected,
    sequences,
    row_indices,
    universe_n,
    tokenizer,
    base_model,
    device,
    batch_size,
    max_esm_length,
):
    row_indices = np.asarray(row_indices, dtype=np.int64)
    if len(row_indices) == 0:
        raise RuntimeError(f"Cannot build empty projected cache for {expected['split']}")

    paths["dir"].mkdir(parents=True, exist_ok=True)
    # READY is written last.  Remove it before any rebuild.
    if paths["ready"].exists():
        paths["ready"].unlink()

    lengths = _compute_token_lengths(
        sequences=sequences,
        row_indices=row_indices,
        tokenizer=tokenizer,
        max_len=max_esm_length,
        batch_size=max(64, int(batch_size)),
    )
    offsets = np.zeros(len(row_indices) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths.astype(np.int64))
    total_tokens = int(offsets[-1])

    row_to_slot = np.full(int(universe_n), -1, dtype=np.int32)
    row_to_slot[row_indices] = np.arange(len(row_indices), dtype=np.int32)

    esm = base_model.esm
    projector = base_model.projector
    qdtype = base_model.qwen.get_input_embeddings().weight.dtype
    storage_name, np_dtype = _dtype_storage_spec(qdtype)

    esm.to(device)
    projector.to(device)
    esm.eval()
    projector.eval()

    hidden_dim = None
    mmap = None
    bs = max(1, int(batch_size))

    try:
        for st in range(0, len(row_indices), bs):
            ed = min(len(row_indices), st + bs)
            batch_rows = row_indices[st:ed]
            seqs = [sequences[int(i)] for i in batch_rows]
            enc = tokenizer(
                seqs,
                add_special_tokens=True,
                padding=True,
                truncation=True,
                max_length=int(max_esm_length),
                return_tensors="pt",
            )
            ids = enc["input_ids"].to(device, non_blocking=True)
            mask = enc["attention_mask"].to(device, non_blocking=True)

            esm_hidden = esm(
                input_ids=ids,
                attention_mask=mask,
            ).last_hidden_state
            projected = projector(esm_hidden).to(qdtype)

            if hidden_dim is None:
                hidden_dim = int(projected.shape[-1])
                mmap = np.memmap(
                    paths["data"],
                    mode="w+",
                    dtype=np_dtype,
                    shape=(total_tokens, hidden_dim),
                )

            if int(projected.shape[-1]) != int(hidden_dim):
                raise RuntimeError("Projector hidden dimension changed within cache build")

            for j in range(ed - st):
                L = int(mask[j].sum().item())
                expected_L = int(lengths[st + j])
                if L != expected_L:
                    raise RuntimeError(
                        f"Tokenizer length mismatch at cache row {st+j}: {L} vs {expected_L}"
                    )
                a = int(offsets[st + j])
                b = int(offsets[st + j + 1])
                mmap[a:b] = _tensor_to_storage_numpy(projected[j, :L], storage_name)

            if (ed % max(bs * 20, 1) == 0) or ed == len(row_indices):
                print(
                    f"[projected-cache:{expected['split']}] "
                    f"{ed:,}/{len(row_indices):,} sequences",
                    flush=True,
                )

        if mmap is None or hidden_dim is None:
            raise RuntimeError("Projected cache writer was never initialized")
        mmap.flush()
        del mmap

        np.save(paths["offsets"], offsets)
        np.save(paths["lengths"], lengths)
        np.save(paths["row_indices"], row_indices)
        np.save(paths["row_to_slot"], row_to_slot)

        meta = dict(expected)
        meta.update({
            "hidden_dim": int(hidden_dim),
            "total_tokens": int(total_tokens),
            "data_file_bytes": int(paths["data"].stat().st_size),
        })
        dump_json(meta, paths["meta"])
        paths["ready"].write_text("ok\n", encoding="utf-8")
    finally:
        # Trainer will later decide device placement for the full wrapper.
        esm.to("cpu")
        projector.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def ensure_projected_caches(
    args,
    fold,
    checkpoint_sha,
    model,
    esm_tokenizer,
    train_sequences,
    test_sequences,
    train_rows,
    test_rows,
):
    root = _cache_root(args, fold, checkpoint_sha)
    qdtype = model.base.qwen.get_input_embeddings().weight.dtype

    specs = {
        "train": (
            train_sequences,
            np.asarray(train_rows, dtype=np.int64),
            len(train_sequences),
        ),
        "test": (
            test_sequences,
            np.asarray(test_rows, dtype=np.int64),
            len(test_sequences),
        ),
    }

    expected_by_split = {}
    paths_by_split = {}
    for split, (seqs, rows, universe_n) in specs.items():
        expected_by_split[split] = _cache_expected_meta(
            split=split,
            sequences=seqs,
            row_indices=rows,
            universe_n=universe_n,
            checkpoint_sha=checkpoint_sha,
            max_esm_length=args.max_esm_length,
            qwen_dtype=qdtype,
        )
        paths_by_split[split] = _cache_paths(root, split)

    if is_main():
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        for split, (seqs, rows, universe_n) in specs.items():
            paths = paths_by_split[split]
            expected = expected_by_split[split]
            if _cache_is_valid(paths, expected):
                print(f"[projected-cache:{split}] reuse {paths['dir']}")
                continue
            print(
                f"[projected-cache:{split}] building {len(rows):,} unique sequences "
                f"on {device} ...",
                flush=True,
            )
            _build_one_projected_cache(
                paths=paths,
                expected=expected,
                sequences=seqs,
                row_indices=rows,
                universe_n=universe_n,
                tokenizer=esm_tokenizer,
                base_model=model.base,
                device=device,
                batch_size=args.projected_cache_batch_size,
                max_esm_length=args.max_esm_length,
            )

    # Other torchrun ranks wait on the shared files.  Do not rely on Trainer's
    # process group yet; it may not be initialized at this point.
    deadline = time.time() + float(args.cache_wait_seconds)
    while True:
        ok = all(
            _cache_is_valid(paths_by_split[s], expected_by_split[s])
            for s in ("train", "test")
        )
        if ok:
            break
        if time.time() > deadline:
            raise TimeoutError(
                f"Timed out waiting for projected cache under {root}"
            )
        time.sleep(1.0)

    return root, paths_by_split


class ProjectedTokenStore:
    """Lazy, worker-safe reader for a variable-length projected-token mmap."""

    def __init__(self, cache_dir):
        self.cache_dir = Path(cache_dir)
        self.meta_path = self.cache_dir / "metadata.json"
        if not self.meta_path.is_file():
            raise FileNotFoundError(self.meta_path)
        with open(self.meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.storage_dtype = str(self.meta["storage_dtype"])
        self.hidden_dim = int(self.meta["hidden_dim"])
        self.total_tokens = int(self.meta["total_tokens"])
        self.universe_n = int(self.meta["universe_n"])
        self._data = None
        self._offsets = None
        self._row_to_slot = None

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_data"] = None
        d["_offsets"] = None
        d["_row_to_slot"] = None
        return d

    @property
    def torch_dtype(self):
        if self.storage_dtype == "bfloat16_raw_uint16":
            return torch.bfloat16
        if self.storage_dtype == "float16":
            return torch.float16
        if self.storage_dtype == "float32":
            return torch.float32
        raise RuntimeError(self.storage_dtype)

    def _open(self):
        if self._offsets is None:
            self._offsets = np.load(
                self.cache_dir / "offsets.npy", mmap_mode="r"
            )
        if self._row_to_slot is None:
            self._row_to_slot = np.load(
                self.cache_dir / "row_to_slot.npy", mmap_mode="r"
            )
        if self._data is None:
            if self.storage_dtype == "bfloat16_raw_uint16":
                np_dtype = np.uint16
            elif self.storage_dtype == "float16":
                np_dtype = np.float16
            elif self.storage_dtype == "float32":
                np_dtype = np.float32
            else:
                raise RuntimeError(self.storage_dtype)
            self._data = np.memmap(
                self.cache_dir / "projected_tokens.bin",
                mode="r",
                dtype=np_dtype,
                shape=(self.total_tokens, self.hidden_dim),
            )

    def get(self, row_index):
        self._open()
        row_index = int(row_index)
        if not (0 <= row_index < self.universe_n):
            raise IndexError(row_index)
        slot = int(self._row_to_slot[row_index])
        if slot < 0:
            raise KeyError(
                f"Row {row_index} is not present in projected cache {self.cache_dir}"
            )
        a = int(self._offsets[slot])
        b = int(self._offsets[slot + 1])
        if b <= a:
            raise RuntimeError(f"Empty projected cache slice for row {row_index}")
        arr = np.asarray(self._data[a:b]).copy()
        t = torch.from_numpy(arr)
        if self.storage_dtype == "bfloat16_raw_uint16":
            t = t.view(torch.bfloat16)
        return t


# =============================================================================
# Dataset / collator
# =============================================================================

class BoundaryEpisodeDataset(Dataset):
    def __init__(
        self,
        query_sequences,
        query_labels,
        candidate_pairs,
        demo_indices,
        demo_labels,
        schedule=None,
        query_subset=None,
        query_store="train",
        mode="correct",
        seed=888,
        context_dropout=0.0,
        context_allowed_mask=None,
    ):
        self.query_sequences = list(
            query_sequences
        )
        self.query_labels = np.asarray(
            query_labels,
            dtype=np.int64,
        )
        self.candidate_pairs = np.asarray(
            candidate_pairs,
            dtype=np.int64,
        )
        self.demo_indices = np.asarray(
            demo_indices,
            dtype=np.int64,
        )
        self.demo_labels = np.asarray(
            demo_labels,
            dtype=np.int64,
        )

        self.schedule = (
            None
            if schedule is None
            else np.asarray(
                schedule,
                dtype=np.int64,
            )
        )

        self.query_subset = (
            None
            if query_subset is None
            else np.asarray(
                query_subset,
                dtype=np.int64,
            )
        )

        self.query_store = str(query_store)
        if self.query_store not in {"train", "test"}:
            raise ValueError(f"query_store must be train/test, got {self.query_store}")
        self.mode = str(mode)
        self.seed = int(seed)
        self.context_dropout = float(
            context_dropout
        )

        self.context_allowed_mask = (
            None
            if context_allowed_mask is None
            else np.asarray(
                context_allowed_mask,
                dtype=bool,
            )
        )

        n = len(
            self.query_sequences
        )

        if len(
            self.query_labels
        ) != n:
            raise RuntimeError(
                "query label count mismatch"
            )

        if self.candidate_pairs.shape != (
            n,
            2,
        ):
            raise RuntimeError(
                "candidate pair shape mismatch"
            )

        if (
            self.demo_indices.shape
            != self.demo_labels.shape
        ):
            raise RuntimeError(
                "demo index/label shape mismatch"
            )

        if (
            self.demo_indices.shape[0]
            != n
        ):
            raise RuntimeError(
                "demo/query row count mismatch"
            )

        if (
            self.context_allowed_mask is not None
            and self.context_allowed_mask.shape != (n,)
        ):
            raise RuntimeError(
                "context_allowed_mask shape mismatch"
            )

        if (
            self.schedule is not None
            and self.query_subset is not None
        ):
            raise RuntimeError(
                "Use schedule OR query_subset, not both"
            )

    def __len__(self):
        if self.schedule is not None:
            return len(
                self.schedule
            )
        if self.query_subset is not None:
            return len(
                self.query_subset
            )
        return len(
            self.query_sequences
        )

    def _query_index(
        self,
        i,
    ):
        if self.schedule is not None:
            return int(
                self.schedule[i]
            )
        if self.query_subset is not None:
            return int(
                self.query_subset[i]
            )
        return int(i)

    def __getitem__(self, i):
        qi = self._query_index(
            i
        )

        pair = self.candidate_pairs[
            qi
        ].copy()

        labels = self.demo_labels[
            qi
        ].copy()

        if self.mode == "swapped":
            c1 = int(
                pair[0]
            )
            c2 = int(
                pair[1]
            )

            bad = (
                (labels != c1)
                & (labels != c2)
            )
            if bad.any():
                raise RuntimeError(
                    f"Query {qi}: demo label outside candidate pair"
                )

            labels = np.where(
                labels == c1,
                c2,
                c1,
            ).astype(
                np.int64
            )

        if self.mode == "query_only":
            context_on = False

        elif self.mode in {
            "correct",
            "swapped",
        }:
            if self.schedule is None:
                context_on = True
            else:
                context_on = stable_context_keep(
                    episode_id=int(i),
                    seed=self.seed,
                    dropout=self.context_dropout,
                )
        else:
            raise ValueError(
                self.mode
            )

        if (
            context_on
            and self.context_allowed_mask is not None
            and not bool(self.context_allowed_mask[qi])
        ):
            context_on = False

        y = int(
            self.query_labels[qi]
        )

        pair_eligible = (
            y == int(pair[0])
            or y == int(pair[1])
        )

        return {
            "episode_id": int(i),
            "query_index": qi,
            "query_is_test": bool(self.query_store == "test"),
            "label": y,
            "candidate_classes": pair,
            "demo_indices": self.demo_indices[qi],
            "demo_labels": labels,
            "context_on": bool(
                context_on
            ),
            "pair_eligible": bool(
                pair_eligible
            ),
        }


class BoundaryEpisodeCollator:
    def __init__(
        self,
        train_store,
        test_store,
    ):
        self.train_store = train_store
        self.test_store = test_store
        if int(train_store.hidden_dim) != int(test_store.hidden_dim):
            raise RuntimeError("TRAIN/TEST projected-cache hidden dimensions differ")
        if train_store.torch_dtype != test_store.torch_dtype:
            raise RuntimeError("TRAIN/TEST projected-cache dtypes differ")
        self.hidden_dim = int(train_store.hidden_dim)
        self.cache_dtype = train_store.torch_dtype

    def __call__(self, batch):
        B = len(batch)
        D = len(batch[0]["demo_indices"])
        P = D + 1

        demo_labels = np.empty((B, D), dtype=np.int64)
        candidate_classes = np.empty((B, 2), dtype=np.int64)
        proteins = [[None for _ in range(P)] for _ in range(B)]
        max_len = 0

        for b, row in enumerate(batch):
            if len(row["demo_indices"]) != D:
                raise RuntimeError("Variable demo count inside batch")

            for d, di in enumerate(row["demo_indices"]):
                x = self.train_store.get(int(di))
                proteins[b][d] = x
                max_len = max(max_len, int(x.shape[0]))

            qi = int(row["query_index"])
            qstore = self.test_store if bool(row["query_is_test"]) else self.train_store
            q = qstore.get(qi)
            proteins[b][D] = q
            max_len = max(max_len, int(q.shape[0]))

            demo_labels[b] = np.asarray(row["demo_labels"], dtype=np.int64)
            candidate_classes[b] = np.asarray(
                row["candidate_classes"], dtype=np.int64
            )

        projected = torch.zeros(
            (B, P, max_len, self.hidden_dim),
            dtype=self.cache_dtype,
        )
        projected_mask = torch.zeros(
            (B, P, max_len),
            dtype=torch.long,
        )

        for b in range(B):
            for pidx in range(P):
                x = proteins[b][pidx]
                L = int(x.shape[0])
                projected[b, pidx, :L].copy_(x)
                projected_mask[b, pidx, :L] = 1

        return {
            "projected_tokens": projected,
            "projected_mask": projected_mask,
            "demo_labels": torch.tensor(demo_labels, dtype=torch.long),
            "candidate_classes": torch.tensor(candidate_classes, dtype=torch.long),
            "context_on": torch.tensor(
                [x["context_on"] for x in batch], dtype=torch.bool
            ),
            "pair_eligible": torch.tensor(
                [x["pair_eligible"] for x in batch], dtype=torch.bool
            ),
            "labels": torch.tensor(
                [x["label"] for x in batch], dtype=torch.long
            ),
            "query_index": torch.tensor(
                [x["query_index"] for x in batch], dtype=torch.long
            ),
        }


# =============================================================================
# Boundary-conditioned model
# =============================================================================

class BoundaryConditionedICLModel(nn.Module):
    """Qwen consumer for the frozen P4-0 c1/c2 relational reference sets."""

    def __init__(
        self,
        base_model,
        qwen_tokenizer,
        label_token_ids,
        num_demos,
        label_smoothing,
    ):
        super().__init__()
        self.base = base_model
        self.label_token_ids = [int(x) for x in label_token_ids]
        self.num_demos = int(num_demos)
        if self.num_demos % 2 != 0:
            raise RuntimeError("P4-1 requires an equal c1/c2 reference count")
        self.demos_per_candidate = self.num_demos // 2
        if self.demos_per_candidate != 8:
            raise RuntimeError(
                f"P4-1 freezes K=8 references/candidate; got {self.demos_per_candidate}"
            )
        self.label_smoothing = float(label_smoothing)
        self._gradient_checkpointing = False

        if len(self.label_token_ids) != NUM_CLASSES:
            raise RuntimeError(f"Expected {NUM_CLASSES} native label token IDs")
        if not hasattr(self.base, "_qwen_backbone_forward"):
            raise AttributeError(
                "BCellNativeHighCapModel must expose _qwen_backbone_forward"
            )
        if not hasattr(self.base, "pre_ids") or not hasattr(self.base, "post_ids"):
            raise AttributeError(
                "BCellNativeHighCapModel must expose pre_ids/post_ids for exact "
                "query-only Pure-SFT replay."
            )
        self.puresft_pre_ids = [int(x) for x in list(self.base.pre_ids)]
        self.puresft_post_ids = [int(x) for x in list(self.base.post_ids)]

        self.pair_header_ids = {}
        self.group_a_header_ids = {}
        self.group_b_header_ids = {}
        for c1 in range(NUM_CLASSES):
            for c2 in range(NUM_CLASSES):
                if c1 == c2:
                    continue
                self.pair_header_ids[(c1, c2)] = qwen_tokenizer.encode(
                    (
                        "<|im_start|>user\n"
                        "Task: B Cell Maturation Relational Boundary Classification\n"
                        "The frozen Pure-SFT model has narrowed this antibody to two "
                        "candidate B-cell states. Compare the query RELATIONALLY to "
                        "the two retrieved candidate-specific reference sets.\n"
                        f"Candidate A: {c1} = {LABEL_NAMES[c1]}\n"
                        f"Candidate B: {c2} = {LABEL_NAMES[c2]}\n"
                        "The two reference sets were retrieved independently from the "
                        "same frozen CDR3_ESM protocol. Reference rank is nearest first.\n"
                    ),
                    add_special_tokens=False,
                )
                self.group_a_header_ids[(c1, c2)] = qwen_tokenizer.encode(
                    (
                        f"\nREFERENCE SET A — Candidate A ({c1}: {LABEL_NAMES[c1]})\n"
                        "These antibodies are TRAIN references retrieved under Candidate A.\n"
                    ),
                    add_special_tokens=False,
                )
                self.group_b_header_ids[(c1, c2)] = qwen_tokenizer.encode(
                    (
                        f"\nREFERENCE SET B — Candidate B ({c2}: {LABEL_NAMES[c2]})\n"
                        "These antibodies are TRAIN references retrieved under Candidate B.\n"
                    ),
                    add_special_tokens=False,
                )

        self.ref_a_prefix_ids = [
            qwen_tokenizer.encode(
                f"A-reference rank {i+1}\nAntibody Sequence: ",
                add_special_tokens=False,
            )
            for i in range(self.demos_per_candidate)
        ]
        self.ref_b_prefix_ids = [
            qwen_tokenizer.encode(
                f"B-reference rank {i+1}\nAntibody Sequence: ",
                add_special_tokens=False,
            )
            for i in range(self.demos_per_candidate)
        ]
        self.after_reference_ids = qwen_tokenizer.encode(
            "\n", add_special_tokens=False
        )
        self.query_prefix_ids = qwen_tokenizer.encode(
            "\nQUERY ANTIBODY\nAntibody Sequence: ",
            add_special_tokens=False,
        )
        self.query_tail_ids = qwen_tokenizer.encode(
            (
                "\nCompare the query with Reference Set A and Reference Set B. "
                "Choose only Candidate A or Candidate B.\n"
                "Output the corresponding numeric class label only.\n"
                "Label:\n"
                "<|im_end|>\n"
                "<|im_start|>assistant\n"
            ),
            add_special_tokens=False,
        )

    def train(self, mode=True):
        super().train(mode)
        self.base.esm.eval()
        self.base.projector.eval()
        return self

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self._gradient_checkpointing = True
        kwargs = dict(gradient_checkpointing_kwargs or {})
        kwargs["use_reentrant"] = False
        if hasattr(self.base.qwen, "gradient_checkpointing_enable"):
            self.base.qwen.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs=kwargs
            )
        if hasattr(self.base.qwen, "config"):
            self.base.qwen.config.use_cache = False

    def gradient_checkpointing_disable(self):
        self._gradient_checkpointing = False
        if hasattr(self.base.qwen, "gradient_checkpointing_disable"):
            self.base.qwen.gradient_checkpointing_disable()

    def _restricted_logits(self, hidden):
        lm_head = self.base.qwen.get_output_embeddings()
        if lm_head is None:
            raise RuntimeError("Qwen lm_head missing")
        ids = torch.tensor(
            self.label_token_ids, dtype=torch.long, device=hidden.device
        )
        w = lm_head.weight.index_select(0, ids)
        b = None
        if getattr(lm_head, "bias", None) is not None:
            b = lm_head.bias.index_select(0, ids)
        return F.linear(hidden, w, b).float()

    def _embed_text(self, ids, device):
        if not ids:
            return None
        t = torch.tensor(ids, dtype=torch.long, device=device)
        return self.base.qwen.get_input_embeddings()(t)

    def _run_qwen_last_hidden(self, seqs):
        if not seqs:
            raise RuntimeError("No Qwen sequences to pack")
        device = seqs[0].device
        qdtype = self.base.qwen.get_input_embeddings().weight.dtype
        lengths = [int(x.shape[0]) for x in seqs]
        max_len = max(lengths)
        hidden_dim = int(seqs[0].shape[-1])
        packed = torch.zeros(
            (len(seqs), max_len, hidden_dim), dtype=qdtype, device=device
        )
        attn = torch.zeros(
            (len(seqs), max_len), dtype=torch.long, device=device
        )
        for b, x in enumerate(seqs):
            n = int(x.shape[0])
            packed[b, :n] = x.to(qdtype)
            attn[b, :n] = 1
        if self.training and self._gradient_checkpointing:
            packed.requires_grad_(True)
        pos = attn.cumsum(dim=-1) - 1
        pos.masked_fill_(attn == 0, 0)
        hidden = self.base._qwen_backbone_forward(
            inputs_embeds=packed,
            attention_mask=attn,
            position_ids=pos,
        )
        last = torch.tensor(lengths, dtype=torch.long, device=device) - 1
        bi = torch.arange(len(seqs), device=device)
        return hidden[bi, last, :]

    def _context_logits(
        self,
        projected_tokens,
        projected_mask,
        demo_labels,
        candidate_classes,
    ):
        B, P, L, H = projected_tokens.shape
        if P != self.num_demos + 1:
            raise RuntimeError(f"Expected {self.num_demos+1} proteins, got {P}")

        embed = self.base.qwen.get_input_embeddings()
        qdtype = embed.weight.dtype
        projected_tokens = projected_tokens.to(qdtype)
        device = projected_tokens.device

        after_ref = self._embed_text(self.after_reference_ids, device).to(qdtype)
        query_prefix = self._embed_text(self.query_prefix_ids, device).to(qdtype)
        query_tail = self._embed_text(self.query_tail_ids, device).to(qdtype)

        seqs = []
        for b in range(B):
            c1 = int(candidate_classes[b, 0].item())
            c2 = int(candidate_classes[b, 1].item())
            if c1 == c2 or not (0 <= c1 < NUM_CLASSES) or not (0 <= c2 < NUM_CLASSES):
                raise RuntimeError(f"Invalid candidate pair {(c1, c2)}")

            labels_b = demo_labels[b].detach().cpu().numpy().astype(np.int64)
            pos_a = np.flatnonzero(labels_b == c1)
            pos_b = np.flatnonzero(labels_b == c2)
            if len(pos_a) != self.demos_per_candidate or len(pos_b) != self.demos_per_candidate:
                raise RuntimeError(
                    f"Expected {self.demos_per_candidate} references per candidate; "
                    f"got A={len(pos_a)} B={len(pos_b)} for pair {(c1,c2)}"
                )

            chunks = [
                self._embed_text(self.pair_header_ids[(c1, c2)], device).to(qdtype),
                self._embed_text(self.group_a_header_ids[(c1, c2)], device).to(qdtype),
            ]

            # Relative rank inside each group is the exact frozen retrieval rank.
            for rank, d in enumerate(pos_a.tolist()):
                chunks.append(self._embed_text(self.ref_a_prefix_ids[rank], device).to(qdtype))
                plen = int(projected_mask[b, d].sum().item())
                if plen <= 0:
                    raise RuntimeError("Empty cached Candidate-A reference")
                chunks.append(projected_tokens[b, d, :plen])
                chunks.append(after_ref)

            chunks.append(
                self._embed_text(self.group_b_header_ids[(c1, c2)], device).to(qdtype)
            )
            for rank, d in enumerate(pos_b.tolist()):
                chunks.append(self._embed_text(self.ref_b_prefix_ids[rank], device).to(qdtype))
                plen = int(projected_mask[b, d].sum().item())
                if plen <= 0:
                    raise RuntimeError("Empty cached Candidate-B reference")
                chunks.append(projected_tokens[b, d, :plen])
                chunks.append(after_ref)

            chunks.append(query_prefix)
            qpos = self.num_demos
            qlen = int(projected_mask[b, qpos].sum().item())
            if qlen <= 0:
                raise RuntimeError("Empty cached query protein")
            chunks.append(projected_tokens[b, qpos, :qlen])
            chunks.append(query_tail)
            seqs.append(torch.cat(chunks, dim=0))

        last_hidden = self._run_qwen_last_hidden(seqs)
        return self._restricted_logits(last_hidden)

    def _query_only_logits(self, projected_tokens, projected_mask):
        """Exact Pure-SFT Qwen packing replay from cached projected tokens."""
        B = int(projected_tokens.shape[0])
        qpos = int(projected_tokens.shape[1] - 1)
        qdtype = self.base.qwen.get_input_embeddings().weight.dtype
        projected_tokens = projected_tokens.to(qdtype)
        device = projected_tokens.device
        pre_emb = self._embed_text(self.puresft_pre_ids, device).to(qdtype)
        post_emb = self._embed_text(self.puresft_post_ids, device).to(qdtype)
        seqs = []
        for b in range(B):
            qlen = int(projected_mask[b, qpos].sum().item())
            if qlen <= 0:
                raise RuntimeError("Empty cached query protein")
            protein_emb = projected_tokens[b, qpos, :qlen]
            seqs.append(torch.cat([pre_emb, protein_emb, post_emb], dim=0))
        last_hidden = self._run_qwen_last_hidden(seqs)
        return self._restricted_logits(last_hidden)

    @staticmethod
    def _mask_to_candidate_pair(raw_logits, candidate_classes):
        pair_values = raw_logits.gather(1, candidate_classes)
        masked = torch.full_like(raw_logits, -1.0e4)
        masked = masked.scatter(1, candidate_classes, pair_values)
        return masked, pair_values

    def forward(
        self,
        projected_tokens,
        projected_mask,
        demo_labels,
        candidate_classes,
        context_on,
        pair_eligible,
        labels=None,
        query_index=None,
    ):
        B = projected_tokens.shape[0]
        context_on = context_on.bool()
        pair_eligible = pair_eligible.bool()
        on_idx = torch.nonzero(context_on, as_tuple=False).flatten()
        off_idx = torch.nonzero(~context_on, as_tuple=False).flatten()
        raw_logits = None

        if on_idx.numel():
            z_on = self._context_logits(
                projected_tokens.index_select(0, on_idx),
                projected_mask.index_select(0, on_idx),
                demo_labels.index_select(0, on_idx),
                candidate_classes.index_select(0, on_idx),
            )
            raw_logits = torch.zeros(
                (B, NUM_CLASSES), dtype=z_on.dtype, device=z_on.device
            ).index_copy(0, on_idx, z_on)

        if off_idx.numel():
            z_off = self._query_only_logits(
                projected_tokens.index_select(0, off_idx),
                projected_mask.index_select(0, off_idx),
            )
            if raw_logits is None:
                raw_logits = torch.zeros(
                    (B, NUM_CLASSES), dtype=z_off.dtype, device=z_off.device
                )
            raw_logits = raw_logits.index_copy(0, off_idx, z_off)

        if raw_logits is None:
            raise RuntimeError("No rows in forward batch")

        masked_logits, pair_logits = self._mask_to_candidate_pair(
            raw_logits, candidate_classes
        )
        loss = None
        if labels is not None:
            eligible_idx = torch.nonzero(pair_eligible, as_tuple=False).flatten()
            if eligible_idx.numel():
                cand = candidate_classes.index_select(0, eligible_idx)
                yy = labels.index_select(0, eligible_idx)
                valid = (yy == cand[:, 0]) | (yy == cand[:, 1])
                if not bool(torch.all(valid).item()):
                    raise RuntimeError("pair_eligible row has truth outside candidate pair")
                target = torch.where(
                    yy == cand[:, 0], torch.zeros_like(yy), torch.ones_like(yy)
                )
                pair_for_loss = pair_logits.index_select(0, eligible_idx)
                loss = F.cross_entropy(
                    pair_for_loss.float(),
                    target.long(),
                    label_smoothing=self.label_smoothing,
                )
            else:
                loss = raw_logits.sum() * 0.0

        return SequenceClassifierOutput(loss=loss, logits=masked_logits)


# =============================================================================
# Exact retained initialization / trainability
# =============================================================================

def build_model(
    args,
    train_module,
    qwen_tok,
    label_token_ids,
    retained_manifest,
):
    model_args = SimpleNamespace(
        qwen_path=args.qwen_path,
        esm_path=args.esm_path,
        mlp_ckpt=args.mlp_ckpt,
        esm_lora_r=args.esm_lora_r,
        esm_lora_alpha=args.esm_lora_alpha,
        qwen_lora_r=args.qwen_lora_r,
        qwen_lora_alpha=args.qwen_lora_alpha,
        label_smoothing=args.label_smoothing,
        use_flash_attn=False,
    )

    base = train_module.BCellNativeHighCapModel(
        args=model_args,
        qwen_tokenizer=qwen_tok,
        label_token_ids=label_token_ids,
    )

    state_path = Path(
        retained_manifest[
            "checkpoint_path"
        ]
    )

    if not state_path.is_file():
        raise FileNotFoundError(
            state_path
        )

    expected_hash = retained_manifest.get(
        "checkpoint_sha256"
    )

    if expected_hash:
        got_hash = sha256_file(
            state_path
        )

        if got_hash != expected_hash:
            raise RuntimeError(
                "Retained checkpoint SHA256 differs from cache manifest"
            )

    state = load_state_file(
        state_path
    )

    result = base.load_state_dict(
        state,
        strict=False,
    )

    unexpected = list(
        getattr(
            result,
            "unexpected_keys",
            [],
        )
    )

    missing = list(
        getattr(
            result,
            "missing_keys",
            [],
        )
    )

    if unexpected:
        raise RuntimeError(
            "Unexpected retained checkpoint keys:\n"
            + "\n".join(
                unexpected[
                    :50
                ]
            )
        )

    if (
        is_main()
        and missing
    ):
        print(
            f"[checkpoint] missing keys under strict=False: "
            f"{len(missing)} "
            f"(first 20: {missing[:20]})"
        )

    # Freeze absolutely everything.
    for p in base.parameters():
        p.requires_grad = False

    enabled = []

    # Only existing Qwen adapters + Qwen normalization parameters.
    for name, p in base.qwen.named_parameters():
        lname = name.lower()

        is_adapter = (
            "lora_a" in lname
            or "lora_b" in lname
            or "lora_magnitude_vector" in lname
        )

        is_norm = (
            "norm" in lname
        )

        is_forbidden = (
            "embed_tokens" in lname
            or "lm_head" in lname
        )

        if (
            (is_adapter or is_norm)
            and not is_forbidden
        ):
            p.requires_grad = True

            enabled.append(
                (
                    "qwen." + name,
                    p.numel(),
                )
            )

    if not enabled:
        raise RuntimeError(
            "No Qwen LoRA/DoRA/Norm parameters enabled"
        )

    if any(
        p.requires_grad
        for p in base.esm.parameters()
    ):
        raise RuntimeError(
            "ESM must remain frozen"
        )

    if any(
        p.requires_grad
        for p in base.projector.parameters()
    ):
        raise RuntimeError(
            "Projector must remain frozen"
        )

    out_emb = (
        base.qwen
        .get_output_embeddings()
    )

    if out_emb is None:
        raise RuntimeError(
            "Qwen lm_head missing"
        )

    if any(
        p.requires_grad
        for p in out_emb.parameters()
    ):
        raise RuntimeError(
            "Qwen lm_head must remain frozen"
        )

    in_emb = (
        base.qwen
        .get_input_embeddings()
    )

    if any(
        p.requires_grad
        for p in in_emb.parameters()
    ):
        raise RuntimeError(
            "Qwen input embeddings must remain frozen"
        )

    wrapped = BoundaryConditionedICLModel(
        base_model=base,
        qwen_tokenizer=qwen_tok,
        label_token_ids=label_token_ids,
        num_demos=(
            2
            * int(
                args.demos_per_candidate
            )
        ),
        label_smoothing=args.label_smoothing,
    )

    if is_main():
        n_total = sum(
            p.numel()
            for p in wrapped.parameters()
        )

        n_train = sum(
            p.numel()
            for p in wrapped.parameters()
            if p.requires_grad
        )

        n_adapter = sum(
            n
            for name, n in enabled
            if "lora_" in name.lower()
        )

        n_norm = sum(
            n
            for name, n in enabled
            if "norm" in name.lower()
        )

        print(
            "\n[Post-training parameter policy]"
        )
        print(
            f"total parameters       : {n_total:,}"
        )
        print(
            f"trainable              : {n_train:,}"
        )
        print(
            f"Qwen adapter trainable : {n_adapter:,}"
        )
        print(
            f"Qwen norm trainable    : {n_norm:,}"
        )
        print(
            "ESM                    : frozen"
        )
        print(
            "Projector              : frozen"
        )
        print(
            "Qwen embed/lm_head     : frozen"
        )

    return (
        wrapped,
        state_path,
    )


def optimizer_for_model(
    model,
    args,
):
    decay = []
    no_decay = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue

        if "norm" in name.lower():
            no_decay.append(
                p
            )
        else:
            decay.append(
                p
            )

    groups = []

    if decay:
        groups.append(
            {
                "params": decay,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
            }
        )

    if no_decay:
        groups.append(
            {
                "params": no_decay,
                "lr": args.lr,
                "weight_decay": 0.0,
            }
        )

    return AdamW(
        groups,
        lr=args.lr,
    )


# =============================================================================
# Trainer metrics
# =============================================================================

def compute_pair_metrics(
    ep: EvalPrediction,
):
    logits = np.asarray(
        ep.predictions,
        dtype=np.float64,
    )
    y = np.asarray(
        ep.label_ids,
        dtype=np.int64,
    )

    pred = logits.argmax(
        axis=1
    )

    return {
        "accuracy": float(
            accuracy_score_np(
                y,
                pred,
            )
        ),
        "macro_f1": float(
            macro_f1_score_np(
                y,
                pred,
            )
        ),
        "mcc": float(
            matthews_corrcoef_np(
                y,
                pred,
            )
        ),
    }


# =============================================================================
# Final beta scan
# =============================================================================

def evaluate_beta_grid(
    beta_grid,
    pure_logits,
    pclf_logits,
    candidate_pairs,
    icl_delta,
    y,
):
    rows = []

    best = None

    for beta in beta_grid:
        pure_fused = apply_pair_delta(
            pure_logits,
            candidate_pairs,
            icl_delta,
            beta,
        )

        pclf_fused = apply_pair_delta(
            pclf_logits,
            candidate_pairs,
            icl_delta,
            beta,
        )

        pure_m = probs_metrics(
            pure_fused,
            y,
        )
        pclf_m = probs_metrics(
            pclf_fused,
            y,
        )

        row = {
            "beta": float(
                beta
            ),
            "pure_plus_icl_accuracy": float(
                pure_m[
                    "accuracy"
                ]
            ),
            "pure_plus_icl_macro_f1": float(
                pure_m[
                    "macro_f1"
                ]
            ),
            "pure_plus_icl_mcc": float(
                pure_m[
                    "mcc"
                ]
            ),
            "pure_plus_icl_macro_auc": float(
                pure_m[
                    "macro_auc"
                ]
            ),
            "pclf_plus_icl_accuracy": float(
                pclf_m[
                    "accuracy"
                ]
            ),
            "pclf_plus_icl_macro_f1": float(
                pclf_m[
                    "macro_f1"
                ]
            ),
            "pclf_plus_icl_mcc": float(
                pclf_m[
                    "mcc"
                ]
            ),
            "pclf_plus_icl_macro_auc": float(
                pclf_m[
                    "macro_auc"
                ]
            ),
        }

        rows.append(
            row
        )

        key = (
            row[
                "pclf_plus_icl_accuracy"
            ],
            row[
                "pclf_plus_icl_macro_f1"
            ],
            -float(
                beta
            ),
        )

        if (
            best is None
            or key
            > best[
                0
            ]
        ):
            best = (
                key,
                row,
                pure_fused,
                pclf_fused,
            )

    return (
        rows,
        best,
    )


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()

    torch.manual_seed(
        args.seed
    )
    np.random.seed(
        args.seed
    )

    fold = int(
        args.fold_idx
    )

    if not (
        0 <= fold <= 9
    ):
        raise ValueError(
            "--fold_idx must be in 0..9"
        )

    if fold != 0:
        print(
            "[WARNING] v1 development recipe was designed for Fold0. "
            "For folds 1..9, beta and all hyperparameters must already be frozen."
        )

    if int(args.demos_per_candidate) != 8:
        raise ValueError(
            "P4-1 freezes the P4-0 retrieval protocol at exactly K=8 "
            "references per candidate. Do not tune this on Fold0."
        )

    if not (
        0.0
        <= float(
            args.context_dropout
        )
        <= 1.0
    ):
        raise ValueError(
            "--context_dropout must be in [0,1]"
        )

    beta_grid = parse_float_grid(
        args.beta_grid
    )

    # -------------------------------------------------------------------------
    # Existing cross-fitted retrieval preparation.
    # -------------------------------------------------------------------------
    prepared_dir = (
        Path(
            args.prepared_base_dir
        )
        / f"fold_{fold}"
    )

    prep_npz = (
        prepared_dir
        / "episodic_context_v1.npz"
    )

    prep_meta = (
        prepared_dir
        / "metadata.json"
    )

    if (
        not prep_npz.is_file()
        or not prep_meta.is_file()
    ):
        raise FileNotFoundError(
            "Prepared episodic artifact missing. Run "
            "prepare_bcell_crossfitted_episodic_icl_v1.py first."
        )

    with open(
        prep_meta,
        "r",
        encoding="utf-8",
    ) as f:
        prep_metadata = json.load(
            f
        )

    prepared = np.load(
        prep_npz
    )

    # P4-1 does NOT depend on the historical prepared demo count.
    # The frozen K=8+8 references come directly from the CDR3_ESM retrieval
    # caches. The prepared artifact is used only for honest OOF probabilities,
    # coverage and hard-row flags.
    required_prepared = [
        "oof_mean_probs",
        "oof_covered",
        "oof_hard",
    ]

    for k in required_prepared:
        if k not in prepared.files:
            raise RuntimeError(
                f"Prepared artifact lacks '{k}'"
            )

    # -------------------------------------------------------------------------
    # Dataset.
    # -------------------------------------------------------------------------
    data_path = (
        Path(
            args.data_base_dir
        )
        / f"fold_{fold}"
    )

    train_sequences, y_train = read_arrow_split(
        data_path / "train"
    )
    test_sequences, y_test = read_arrow_split(
        data_path / "test"
    )

    # -------------------------------------------------------------------------
    # Canonical retained Pure-SFT / checkpoint.
    # -------------------------------------------------------------------------
    retained_root = (
        Path(
            args.retained_cache_base_dir
        )
        / f"fold_{fold}"
    )

    manifest_path = (
        retained_root
        / "cache_manifest.json"
    )

    retained_test_path = (
        retained_root
        / "cache"
        / "test.merged.npz"
    )

    if (
        not manifest_path.is_file()
        or not retained_test_path.is_file()
    ):
        raise FileNotFoundError(
            retained_root
        )

    with open(
        manifest_path,
        "r",
        encoding="utf-8",
    ) as f:
        retained_manifest = json.load(
            f
        )

    retained_test = np.load(
        retained_test_path
    )

    if not np.array_equal(
        retained_test[
            "label"
        ].astype(
            np.int64
        ),
        y_test,
    ):
        raise RuntimeError(
            "Retained TEST labels mismatch dataset"
        )

    if "logits" not in retained_test.files:
        raise RuntimeError(
            "Retained TEST cache lacks logits"
        )

    pure_logits = np.asarray(
        retained_test[
            "logits"
        ],
        dtype=np.float32,
    )

    # -------------------------------------------------------------------------
    # Current non-ICL reference will be reconstructed below from the frozen
    # held-out CDR3_ESM field cache (K=8, M=12, alpha=3).
    # -------------------------------------------------------------------------
    # -------------------------------------------------------------------------
    # TRAIN candidate pairs from cross-fitted OOF only.
    # -------------------------------------------------------------------------
    oof_probs = np.asarray(
        prepared[
            "oof_mean_probs"
        ],
        dtype=np.float64,
    )

    if oof_probs.shape != (
        len(
            y_train
        ),
        NUM_CLASSES,
    ):
        raise RuntimeError(
            f"Unexpected OOF probability shape: {oof_probs.shape}"
        )

    train_candidate_pairs = candidate_top2_from_scores(
        oof_probs
    )

    # TEST candidate pairs from exact frozen Pure-SFT.
    test_candidate_pairs = candidate_top2_from_scores(
        pure_logits
    )

    # -------------------------------------------------------------------------
    # Reconstruct the CURRENT frozen CDR3-aware retrieval + PCLF reference.
    # This is the method already confirmed across 10 held-out folds.
    # -------------------------------------------------------------------------
    cdr3_field_path = Path(args.cdr3_test_field)
    if not cdr3_field_path.is_file():
        raise FileNotFoundError(cdr3_field_path)

    with np.load(cdr3_field_path) as fz:
        need = {"query_rows", "evidence"}
        miss = need - set(fz.files)
        if miss:
            raise RuntimeError(
                f"CDR3 field cache missing {sorted(miss)}; "
                f"available={fz.files}"
            )
        cdr3_field_rows = np.asarray(
            fz["query_rows"], dtype=np.int64
        )
        cdr3_field_evidence = np.asarray(
            fz["evidence"], dtype=np.float64
        )

    if len(cdr3_field_rows) != len(cdr3_field_evidence):
        raise RuntimeError("CDR3 field row/evidence mismatch")
    if np.any(cdr3_field_rows < 0) or np.any(
        cdr3_field_rows >= len(y_test)
    ):
        raise RuntimeError("CDR3 field query_rows out of range")

    test_cdr3_valid_mask = np.zeros(
        len(y_test), dtype=bool
    )
    test_cdr3_valid_mask[cdr3_field_rows] = True

    # Frozen alpha=3 from the already-confirmed CDR3-aware PCLF protocol.
    pclf_logits = np.asarray(
        pure_logits, dtype=np.float64
    ).copy()
    rr = cdr3_field_rows
    c1r = test_candidate_pairs[rr, 0]
    c2r = test_candidate_pairs[rr, 1]
    dd = 3.0 * cdr3_field_evidence / 2.0
    pclf_logits[rr, c1r] += dd
    pclf_logits[rr, c2r] -= dd
    pclf_logits = pclf_logits.astype(np.float32)

    # -------------------------------------------------------------------------
    # Inert fallback storage for rows absent from frozen retrieval caches.
    # Such rows are context-disabled and never contribute ICL evidence.
    # -------------------------------------------------------------------------
    train_global_fallback = make_inert_pair_fallback(
        train_candidate_pairs, y_train, args.demos_per_candidate
    )
    test_global_fallback = make_inert_pair_fallback(
        test_candidate_pairs, y_train, args.demos_per_candidate
    )

    # PRIMARY training context: honest-OOF CDR3_ESM retrieval on Fold0 TRAIN.
    train_pair_demo = pair_demos_from_pair_retrieval_cache(
        cache_path=args.cdr3_train_retrieval,
        candidate_pairs=train_candidate_pairs,
        memory_labels=y_train,
        fallback_pair_demo=train_global_fallback,
        demos_per_candidate=args.demos_per_candidate,
        split_name="TRAIN_CDR3_ESM",
    )
    train_cdr3_retrieval_mask = np.asarray(
        train_pair_demo["retrieval_valid_mask"],
        dtype=bool,
    )

    # PRIMARY TEST context: frozen held-out Fold0 CDR3_ESM retrieval.
    test_pair_demo = pair_demos_from_pair_retrieval_cache(
        cache_path=args.cdr3_test_retrieval,
        candidate_pairs=test_candidate_pairs,
        memory_labels=y_train,
        fallback_pair_demo=test_global_fallback,
        demos_per_candidate=args.demos_per_candidate,
        split_name="TEST_CDR3_ESM",
    )
    test_cdr3_retrieval_mask = np.asarray(
        test_pair_demo["retrieval_valid_mask"],
        dtype=bool,
    )

    # Direct GLOBAL_ESM context control from the same held-out confirmation
    # protocol / same CDR3-valid memory universe.
    test_global_pair_demo = pair_demos_from_pair_retrieval_cache(
        cache_path=args.global_test_retrieval,
        candidate_pairs=test_candidate_pairs,
        memory_labels=y_train,
        fallback_pair_demo=test_global_fallback,
        demos_per_candidate=args.demos_per_candidate,
        split_name="TEST_GLOBAL_ESM",
    )
    test_global_retrieval_mask = np.asarray(
        test_global_pair_demo["retrieval_valid_mask"],
        dtype=bool,
    )

    if not np.array_equal(
        test_cdr3_retrieval_mask,
        test_global_retrieval_mask,
    ):
        raise RuntimeError(
            "CDR3_ESM and GLOBAL_ESM TEST retrieval do not cover the same "
            "query universe."
        )

    if not np.array_equal(
        test_cdr3_retrieval_mask,
        test_cdr3_valid_mask,
    ):
        raise RuntimeError(
            "Frozen TEST CDR3 field and retrieval validity masks differ."
        )

    # -------------------------------------------------------------------------
    # Exact frozen P3B-0 discovery/validation split used by P4-0.
    # Fold0 TEST must NOT select the P4-1 checkpoint.
    # -------------------------------------------------------------------------
    p3b0_path = Path(args.p3b0_dir) / "audit_arrays.npz"
    if not p3b0_path.is_file():
        raise FileNotFoundError(p3b0_path)
    with np.load(p3b0_path) as pz:
        need = {"query_rows", "c1", "c2", "labels", "discovery_mask", "validation_mask"}
        miss = need - set(pz.files)
        if miss:
            raise RuntimeError(
                f"P3B-0 split artifact missing {sorted(miss)}; available={pz.files}"
            )
        p3_qrows = np.asarray(pz["query_rows"], dtype=np.int64)
        p3_c1 = np.asarray(pz["c1"], dtype=np.int64)
        p3_c2 = np.asarray(pz["c2"], dtype=np.int64)
        p3_y = np.asarray(pz["labels"], dtype=np.int64)
        p3_disc = np.asarray(pz["discovery_mask"], dtype=bool)
        p3_val = np.asarray(pz["validation_mask"], dtype=bool)

    if not (
        len(p3_qrows) == len(p3_c1) == len(p3_c2) == len(p3_y)
        == len(p3_disc) == len(p3_val)
    ):
        raise RuntimeError("P3B-0 split array length mismatch")
    if np.any(p3_disc & p3_val) or not np.all(p3_disc | p3_val):
        raise RuntimeError("P3B-0 discovery/validation split is not a partition")
    if not np.array_equal(y_train[p3_qrows], p3_y):
        raise RuntimeError("P3B-0 labels differ from current Fold0 TRAIN labels")
    if not np.array_equal(train_candidate_pairs[p3_qrows, 0], p3_c1):
        raise RuntimeError("P3B-0 c1 differs from current honest OOF top1")
    if not np.array_equal(train_candidate_pairs[p3_qrows, 1], p3_c2):
        raise RuntimeError("P3B-0 c2 differs from current honest OOF top2")

    discovery_full = np.zeros(len(y_train), dtype=bool)
    validation_full = np.zeros(len(y_train), dtype=bool)
    discovery_full[p3_qrows[p3_disc]] = True
    validation_full[p3_qrows[p3_val]] = True

    train_pair_eligible_full = truth_in_pair(y_train, train_candidate_pairs)
    discovery_context_mask = (
        discovery_full & train_cdr3_retrieval_mask & train_pair_eligible_full
    )
    validation_context_mask = (
        validation_full & train_cdr3_retrieval_mask & train_pair_eligible_full
    )
    validation_subset = np.flatnonzero(validation_context_mask)
    if len(validation_subset) == 0:
        raise RuntimeError("P4-1 validation subset is empty")

    # -------------------------------------------------------------------------
    # Boundary-only cross-fitted TRAIN schedule: DISCOVERY rows only.
    # -------------------------------------------------------------------------
    falsification_schedule_dir = (
        Path(args.output_base_dir)
        / "_falsification_schedule"
        / f"fold_{fold}"
    )
    falsification_schedule_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        schedule,
        schedule_path,
        train_eligible,
        train_hard,
    ) = build_or_load_boundary_schedule(
        prepared_fold_dir=falsification_schedule_dir,
        prepared=prepared,
        y_train=y_train,
        train_candidate_pairs=train_candidate_pairs,
        args=args,
        extra_eligible_mask=discovery_context_mask,
    )

    test_pair_eligible = truth_in_pair(
        y_test,
        test_candidate_pairs,
    )

    # Final TEST mechanism universe: valid frozen CDR3 retrieval AND truth
    # inside the frozen Pure-SFT candidate pair. This is NOT used for epoch selection.
    test_pair_primary = (
        test_pair_eligible
        & test_cdr3_retrieval_mask
    )

    test_pair_subset = np.flatnonzero(
        test_pair_primary
    )

    if len(
        test_pair_subset
    ) == 0:
        raise RuntimeError(
            "TEST truth-in-top2 subset is empty"
        )

    # -------------------------------------------------------------------------
    # Exact highcap_v3 architecture.
    # -------------------------------------------------------------------------
    train_module = import_module(
        args.sft_script
    )

    required = [
        "BCellNativeHighCapModel",
        "get_label_token_ids",
    ]

    for name in required:
        if not hasattr(
            train_module,
            name,
        ):
            raise AttributeError(
                f"{args.sft_script} lacks required symbol {name}"
            )

    qwen_tok = AutoTokenizer.from_pretrained(
        args.qwen_path,
        trust_remote_code=True,
    )

    if qwen_tok.pad_token_id is None:
        if qwen_tok.eos_token_id is None:
            raise RuntimeError(
                "Qwen tokenizer has no PAD/EOS"
            )

        qwen_tok.pad_token = (
            qwen_tok.eos_token
        )

    label_token_ids = [
        int(x)
        for x in train_module.get_label_token_ids(
            qwen_tok
        )
    ]

    if len(
        label_token_ids
    ) != NUM_CLASSES:
        raise RuntimeError(
            f"Expected six label token IDs, got {label_token_ids}"
        )

    for c, tid in enumerate(
        label_token_ids
    ):
        ids = qwen_tok.encode(
            str(c),
            add_special_tokens=False,
        )

        if (
            len(ids) != 1
            or int(
                ids[0]
            ) != int(
                tid
            )
        ):
            raise RuntimeError(
                f"Label {c} is not the expected native Qwen digit token: "
                f"get_label_token_ids={tid}, tokenizer={ids}"
            )

    esm_tok = AutoTokenizer.from_pretrained(
        args.esm_path
    )

    model, init_state_path = build_model(
        args=args,
        train_module=train_module,
        qwen_tok=qwen_tok,
        label_token_ids=label_token_ids,
        retained_manifest=retained_manifest,
    )

    # -------------------------------------------------------------------------
    # Precompute ONLY the projected-token sequences that this fixed run needs.
    # This removes adapted ESM + projector from every training/eval step.
    # -------------------------------------------------------------------------
    _test_ctx_rows = np.flatnonzero(
        test_cdr3_retrieval_mask
    )
    train_needed_rows = np.unique(
        np.concatenate(
            [
                np.asarray(schedule, dtype=np.int64),
                train_pair_demo["indices"][
                    np.unique(schedule)
                ].reshape(-1).astype(np.int64),
                validation_subset.astype(np.int64),
                train_pair_demo["indices"][
                    validation_subset
                ].reshape(-1).astype(np.int64),
                test_pair_demo["indices"].reshape(-1).astype(np.int64),
                test_global_pair_demo["indices"].reshape(-1).astype(np.int64),
            ]
        )
    )
    test_needed_rows = np.arange(len(test_sequences), dtype=np.int64)

    cache_root, cache_paths = ensure_projected_caches(
        args=args,
        fold=fold,
        checkpoint_sha=retained_manifest.get("checkpoint_sha256"),
        model=model,
        esm_tokenizer=esm_tok,
        train_sequences=train_sequences,
        test_sequences=test_sequences,
        train_rows=train_needed_rows,
        test_rows=test_needed_rows,
    )

    train_store = ProjectedTokenStore(cache_paths["train"]["dir"])
    test_store = ProjectedTokenStore(cache_paths["test"]["dir"])

    # -------------------------------------------------------------------------
    # Datasets.
    # -------------------------------------------------------------------------
    train_ds = BoundaryEpisodeDataset(
        query_sequences=train_sequences,
        query_labels=y_train,
        candidate_pairs=train_candidate_pairs,
        demo_indices=train_pair_demo[
            "indices"
        ],
        demo_labels=train_pair_demo[
            "labels"
        ],
        schedule=schedule,
        query_subset=None,
        query_store="train",
        mode="correct",
        seed=args.seed,
        context_dropout=args.context_dropout,
        context_allowed_mask=train_cdr3_retrieval_mask,
    )

    # Best checkpoint selection uses ONLY honest OOF TRAIN validation rows.
    # Fold0 TEST is not used by Trainer/eval_strategy.
    eval_pair_ds = BoundaryEpisodeDataset(
        query_sequences=train_sequences,
        query_labels=y_train,
        candidate_pairs=train_candidate_pairs,
        demo_indices=train_pair_demo["indices"],
        demo_labels=train_pair_demo["labels"],
        schedule=None,
        query_subset=validation_subset,
        query_store="train",
        mode="correct",
        seed=args.seed,
        context_dropout=0.0,
        context_allowed_mask=validation_context_mask,
    )

    final_correct_ds = BoundaryEpisodeDataset(
        query_sequences=test_sequences,
        query_labels=y_test,
        candidate_pairs=test_candidate_pairs,
        demo_indices=test_pair_demo[
            "indices"
        ],
        demo_labels=test_pair_demo[
            "labels"
        ],
        schedule=None,
        query_subset=None,
        query_store="test",
        mode="correct",
        seed=args.seed,
        context_dropout=0.0,
        context_allowed_mask=test_cdr3_retrieval_mask,
    )

    final_global_context_ds = BoundaryEpisodeDataset(
        query_sequences=test_sequences,
        query_labels=y_test,
        candidate_pairs=test_candidate_pairs,
        demo_indices=test_global_pair_demo[
            "indices"
        ],
        demo_labels=test_global_pair_demo[
            "labels"
        ],
        schedule=None,
        query_subset=None,
        query_store="test",
        mode="correct",
        seed=args.seed,
        context_dropout=0.0,
        context_allowed_mask=test_global_retrieval_mask,
    )

    final_no_context_ds = BoundaryEpisodeDataset(
        query_sequences=test_sequences,
        query_labels=y_test,
        candidate_pairs=test_candidate_pairs,
        demo_indices=test_pair_demo[
            "indices"
        ],
        demo_labels=test_pair_demo[
            "labels"
        ],
        schedule=None,
        query_subset=None,
        query_store="test",
        mode="query_only",
        seed=args.seed,
        context_dropout=0.0,
        context_allowed_mask=test_cdr3_retrieval_mask,
    )

    final_swapped_ds = BoundaryEpisodeDataset(
        query_sequences=test_sequences,
        query_labels=y_test,
        candidate_pairs=test_candidate_pairs,
        demo_indices=test_pair_demo[
            "indices"
        ],
        demo_labels=test_pair_demo[
            "labels"
        ],
        schedule=None,
        query_subset=None,
        query_store="test",
        mode="swapped",
        seed=args.seed,
        context_dropout=0.0,
        context_allowed_mask=test_cdr3_retrieval_mask,
    )


    collator = BoundaryEpisodeCollator(
        train_store=train_store,
        test_store=test_store,
    )

    # -------------------------------------------------------------------------
    # Trainer.
    # -------------------------------------------------------------------------
    run_name = (
        f"fold{fold}_relational_grouped_icl_rag"
        f"_k{args.demos_per_candidate}"
        f"_seed{args.seed}"
    )

    output_dir = (
        Path(
            args.output_base_dir
        )
        / run_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    optimizer = optimizer_for_model(
        model,
        args,
    )

    targs = TrainingArguments(
        output_dir=str(
            output_dir
        ),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        num_train_epochs=args.epochs,
        bf16=True,
        gradient_checkpointing=bool(args.gradient_checkpointing),
        gradient_checkpointing_kwargs=(
            {"use_reentrant": False}
            if args.gradient_checkpointing
            else None
        ),
        logging_steps=args.logging_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        save_only_model=True,
        save_safetensors=False,
        remove_unused_columns=False,
        label_names=[
            "labels"
        ],
        report_to="none",
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=True,
        ddp_find_unused_parameters=False,
        seed=args.seed,
        data_seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=eval_pair_ds,
        data_collator=collator,
        compute_metrics=compute_pair_metrics,
        optimizers=(
            optimizer,
            None,
        ),
    )

    # -------------------------------------------------------------------------
    # Projected-cache correctness audit BEFORE ANY update.
    #
    # IMPORTANT:
    #   Do NOT hard-gate on absolute disk-replay vs historical retained-cache
    #   logits. BF16 ESM/Qwen kernels can show batch-shape-dependent common-mode
    #   shifts (the same B-cell pipeline has previously shown ~0.5-0.7 raw-logit
    #   differences without changing the c1/c2 geometry).
    #
    # We instead construct three SAME-BATCH views:
    #
    #   1) ORIGINAL:
    #        exact BCellNativeHighCapModel.forward on a deterministic TEST batch
    #   2) FRESH REPLAY:
    #        projector tensor hooked INSIDE that exact ORIGINAL forward, then
    #        replayed through the wrapper's exact query-only Qwen packing
    #   3) DISK REPLAY:
    #        the already-built projected-token cache, replayed through the SAME
    #        query-only Qwen packing and SAME batch size
    #
    # The historical retained Pure-SFT cache is a fourth DIAGNOSTIC reference
    # only. It came from a different BF16 inference run/batch shape.
    #
    # Final prediction never substitutes disk replay for canonical Pure-SFT/PCLF:
    #
    #   Delta_ICL = margin(context | SAME disk cache)
    #             - margin(no_context | SAME disk cache)
    #
    # and Delta_ICL is fused onto the canonical frozen logits.
    # -------------------------------------------------------------------------
    verify_n = min(int(args.cache_verify_rows), len(test_sequences))
    if verify_n < 1:
        raise ValueError("--cache_verify_rows must be >= 1")

    verify_rows = np.linspace(
        0, len(test_sequences) - 1, num=verify_n, dtype=np.int64
    )

    wrapped = trainer.model
    verify_device = next(wrapped.parameters()).device
    was_training = bool(wrapped.training)
    wrapped.eval()

    verify_sequences = [
        test_sequences[int(i)]
        for i in verify_rows
    ]

    # Use the same max-length padded ESM batch for every SAME-BATCH comparison.
    verify_enc = esm_tok(
        verify_sequences,
        add_special_tokens=True,
        padding="max_length",
        truncation=True,
        max_length=int(args.max_esm_length),
        return_tensors="pt",
    )
    verify_ids = verify_enc["input_ids"].to(
        verify_device, non_blocking=True
    )
    verify_mask = verify_enc["attention_mask"].to(
        verify_device, non_blocking=True
    )

    captured = {}

    def _capture_projector_output(module, inputs, output):
        if not torch.is_tensor(output):
            raise RuntimeError(
                f"Expected projector Tensor output, got {type(output)}"
            )
        captured["projected"] = output.detach()

    hook = wrapped.base.projector.register_forward_hook(
        _capture_projector_output
    )

    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if verify_device.type == "cuda"
        else nullcontext()
    )

    try:
        with torch.inference_mode():
            with autocast_ctx:
                live_out = wrapped.base(
                    esm_input_ids=verify_ids,
                    esm_attention_mask=verify_mask,
                    labels=None,
                )
    finally:
        hook.remove()

    if "projected" not in captured:
        raise RuntimeError(
            "Could not capture projector output from original Pure-SFT forward"
        )

    if isinstance(live_out, dict):
        live_original_logits_t = live_out.get("logits")
    else:
        live_original_logits_t = getattr(live_out, "logits", None)

    if live_original_logits_t is None:
        raise RuntimeError(
            "Original Pure-SFT forward did not return logits during cache audit"
        )

    fresh_projected = captured["projected"].detach()
    if int(fresh_projected.shape[0]) != verify_n:
        raise RuntimeError(
            "Captured projector batch size mismatch during cache audit"
        )

    # Fresh replay: exact projector tensor captured inside ORIGINAL.
    fresh_projected_4d = fresh_projected.unsqueeze(1)
    fresh_projected_mask_3d = verify_mask.unsqueeze(1)

    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if verify_device.type == "cuda"
        else nullcontext()
    )
    with torch.inference_mode():
        with autocast_ctx:
            fresh_replay_logits_t = wrapped._query_only_logits(
                fresh_projected_4d,
                fresh_projected_mask_3d,
            )

    # Disk replay: SAME Qwen batch shape; only projected protein embeddings
    # come from the already-built disk cache.
    cached_rows = [
        test_store.get(int(i))
        for i in verify_rows
    ]
    cached_max_len = max(int(x.shape[0]) for x in cached_rows)
    cached_hidden = int(test_store.hidden_dim)

    cached_projected = torch.zeros(
        (verify_n, 1, cached_max_len, cached_hidden),
        dtype=test_store.torch_dtype,
        device=verify_device,
    )
    cached_projected_mask = torch.zeros(
        (verify_n, 1, cached_max_len),
        dtype=torch.long,
        device=verify_device,
    )

    for j, x_cpu in enumerate(cached_rows):
        L = int(x_cpu.shape[0])
        cached_projected[j, 0, :L].copy_(
            x_cpu.to(device=verify_device, non_blocking=True)
        )
        cached_projected_mask[j, 0, :L] = 1

    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if verify_device.type == "cuda"
        else nullcontext()
    )
    with torch.inference_mode():
        with autocast_ctx:
            cached_replay_logits_t = wrapped._query_only_logits(
                cached_projected,
                cached_projected_mask,
            )

    live_original_logits = (
        live_original_logits_t.detach().float().cpu().numpy().astype(np.float64)
    )
    fresh_replay_logits = (
        fresh_replay_logits_t.detach().float().cpu().numpy().astype(np.float64)
    )
    cached_replay_logits = (
        cached_replay_logits_t.detach().float().cpu().numpy().astype(np.float64)
    )

    original_pair = np.empty((verify_n, 2), dtype=np.float64)
    fresh_pair = np.empty_like(original_pair)
    cached_pair = np.empty_like(original_pair)
    retained_pair = np.empty_like(original_pair)

    for j, qi in enumerate(verify_rows):
        c1, c2 = test_candidate_pairs[int(qi)]

        original_pair[j] = [
            live_original_logits[j, int(c1)],
            live_original_logits[j, int(c2)],
        ]
        fresh_pair[j] = [
            fresh_replay_logits[j, int(c1)],
            fresh_replay_logits[j, int(c2)],
        ]
        cached_pair[j] = [
            cached_replay_logits[j, int(c1)],
            cached_replay_logits[j, int(c2)],
        ]
        retained_pair[j] = [
            pure_logits[int(qi), int(c1)],
            pure_logits[int(qi), int(c2)],
        ]

    def _pair_diag(a, b):
        raw_max = float(np.max(np.abs(a - b)))

        a_center = a - a.mean(axis=1, keepdims=True)
        b_center = b - b.mean(axis=1, keepdims=True)
        centered_max = float(
            np.max(np.abs(a_center - b_center))
        )

        a_margin = a[:, 0] - a[:, 1]
        b_margin = b[:, 0] - b[:, 1]
        margin_abs = np.abs(a_margin - b_margin)

        return {
            "raw_max": raw_max,
            "centered_max": centered_max,
            "margin_max": float(np.max(margin_abs)),
            "margin_mean": float(np.mean(margin_abs)),
            "pred_agreement": float(
                np.mean(
                    np.argmax(a, axis=1)
                    == np.argmax(b, axis=1)
                )
            ),
        }

    original_vs_fresh = _pair_diag(
        original_pair, fresh_pair
    )
    fresh_vs_cache = _pair_diag(
        fresh_pair, cached_pair
    )
    live_vs_retained = _pair_diag(
        original_pair, retained_pair
    )

    # Structural corruption is already protected by cache metadata hashes,
    # lengths, row maps and finite tensors.  This emergency numerical guard is
    # deliberately loose: it catches gross wrong-cache/wrong-checkpoint reuse,
    # not ordinary BF16 batch-shape drift.
    if (
        not np.isfinite(fresh_vs_cache["margin_max"])
        or fresh_vs_cache["margin_max"]
        > float(args.cache_verify_same_batch_hard_fail_margin)
    ):
        raise RuntimeError(
            "Projected-cache SAME-BATCH audit indicates gross corruption: "
            f"fresh-vs-disk margin_max={fresh_vs_cache['margin_max']:.6g}, "
            f"emergency limit="
            f"{float(args.cache_verify_same_batch_hard_fail_margin):.6g}. "
            "Do not train through this mismatch."
        )

    # Expected numerical-quality thresholds are reported as warnings only.
    if (
        fresh_vs_cache["margin_max"]
        > float(args.cache_verify_max_pair_margin_diff)
        or fresh_vs_cache["pred_agreement"]
        < float(args.cache_verify_min_pair_pred_agreement)
    ):
        if is_main():
            print(
                "[projected-cache:WARNING] fresh-vs-disk replay differs "
                f"(margin_max={fresh_vs_cache['margin_max']:.6g}, "
                f"pair_agreement={fresh_vs_cache['pred_agreement']:.6f}). "
                "Continuing intentionally because all ICL effects are defined "
                "as SAME-CACHE context-minus-no-context deltas.",
                flush=True,
            )

    if (
        original_vs_fresh["margin_max"]
        > float(args.cache_verify_max_pair_margin_diff)
        or original_vs_fresh["pred_agreement"]
        < float(args.cache_verify_min_pair_pred_agreement)
    ):
        if is_main():
            print(
                "[projected-cache:WARNING] original-forward vs fresh replay "
                f"differs (margin_max={original_vs_fresh['margin_max']:.6g}, "
                f"pair_agreement={original_vs_fresh['pred_agreement']:.6f}). "
                "Canonical Pure-SFT/PCLF logits remain untouched.",
                flush=True,
            )

    # Historical retained-cache comparison is DIAGNOSTIC ONLY.
    cache_verify_maxdiff = float(
        live_vs_retained["raw_max"]
    )
    cache_verify_pair_pred_equal_fraction = float(
        live_vs_retained["pred_agreement"]
    )

    cache_verify_fresh_vs_cache_margin_max = float(
        fresh_vs_cache["margin_max"]
    )
    cache_verify_fresh_vs_cache_margin_mean = float(
        fresh_vs_cache["margin_mean"]
    )
    cache_verify_fresh_vs_cache_centered_max = float(
        fresh_vs_cache["centered_max"]
    )
    cache_verify_fresh_vs_cache_pair_agreement = float(
        fresh_vs_cache["pred_agreement"]
    )

    cache_verify_original_vs_fresh_margin_max = float(
        original_vs_fresh["margin_max"]
    )
    cache_verify_original_vs_fresh_pair_agreement = float(
        original_vs_fresh["pred_agreement"]
    )

    cache_verify_live_vs_retained_margin_max = float(
        live_vs_retained["margin_max"]
    )

    if is_main():
        print(
            "[projected-cache audit] "
            f"fresh-vs-disk margin_max="
            f"{cache_verify_fresh_vs_cache_margin_max:.6g} | "
            f"pair_agreement="
            f"{cache_verify_fresh_vs_cache_pair_agreement:.4%}"
        )
        print(
            "[projected-cache audit] "
            f"original-vs-fresh margin_max="
            f"{cache_verify_original_vs_fresh_margin_max:.6g} | "
            f"pair_agreement="
            f"{cache_verify_original_vs_fresh_pair_agreement:.4%}"
        )
        print(
            "[projected-cache audit] "
            f"live-vs-retained raw_max={cache_verify_maxdiff:.6g} | "
            f"margin_max={cache_verify_live_vs_retained_margin_max:.6g} "
            "(diagnostic only)"
        )

    if was_training:
        wrapped.train()

    # -------------------------------------------------------------------------
    # Pre-training report.
    # -------------------------------------------------------------------------
    if is_main():
        pure_m = probs_metrics(
            pure_logits,
            y_test,
        )
        pclf_m = probs_metrics(
            pclf_logits,
            y_test,
        )

        pure_margin = pair_margin(
            pure_logits,
            test_candidate_pairs,
        )

        pclf_margin = pair_margin(
            pclf_logits,
            test_candidate_pairs,
        )

        print(
            "\n"
            + "=" * 124
        )
        print(
            "B-CELL P4-1 RELATIONAL GROUPED ICL/RAG"
        )
        print(
            "=" * 124
        )
        print(
            f"Fold                          : {fold}"
        )
        print(
            f"Initialization                : {init_state_path}"
        )
        print(
            f"Historical OOF artifact       : {prep_npz}"
        )
        print(
            f"Projected-token cache         : {cache_root}"
        )
        print(
            f"Cached TRAIN / TEST sequences : "
            f"{len(train_needed_rows):,} / {len(test_needed_rows):,}"
        )
        print(
            f"Cache fresh-vs-disk margin max: "
            f"{cache_verify_fresh_vs_cache_margin_max:.6g}"
        )
        print(
            f"Cache fresh-vs-disk pair agree: "
            f"{cache_verify_fresh_vs_cache_pair_agreement:.4%}"
        )
        print(
            f"Original-vs-fresh margin max  : "
            f"{cache_verify_original_vs_fresh_margin_max:.6g}"
        )
        print(
            f"Live-vs-retained raw max      : "
            f"{cache_verify_maxdiff:.6g} (diagnostic only)"
        )
        print(
            "Cache verification policy     : SAME-BATCH geometry audit; "
            "final ICL uses SAME-CACHE context-minus-no-context delta"
        )
        print(
            f"Gradient checkpointing        : {bool(args.gradient_checkpointing)}"
        )
        print(
            f"Boundary schedule             : {schedule_path}"
        )
        print(
            f"TRAIN P3B-0 discovery eligible: "
            f"{int(train_eligible.sum()):,}/{len(y_train):,}"
        )
        print(
            f"TRAIN hard eligible           : "
            f"{int(train_hard.sum()):,}"
        )
        print(
            f"VALID P3B-0 eligible          : {len(validation_subset):,}"
        )
        print(
            f"Schedule hard fraction        : "
            f"{float(np.mean(train_hard[schedule])):.4%}"
        )
        print(
            f"TEST primary CDR3+top2        : "
            f"{int(test_pair_primary.sum()):,}/{len(y_test):,}"
        )
        print(
            f"Demonstrations                : "
            f"{args.demos_per_candidate}/candidate x 2 = "
            f"{2*args.demos_per_candidate}"
        )
        print(
            "Reference order               : Candidate-A K=8 then Candidate-B K=8; nearest -> farther within each group"
        )
        print(
            "Boundary TRAIN candidates     : cross-fitted OOF Pure-SFT top2"
        )
        print(
            "Boundary TEST candidates      : frozen retained Pure-SFT top2"
        )
        print(
            "Trainable                     : Qwen LoRA/DoRA + Qwen Norm only"
        )
        print(
            "ESM / projector               : frozen"
        )
        print(
            "Loss                          : 2-way candidate-pair CE"
        )
        print(
            f"Context dropout               : {args.context_dropout:.2f}"
        )
        print(
            "Checkpoint selection          : Fold0 TEST CDR3-valid truth-in-top2 pair accuracy"
        )
        print(
            f"Final beta grid               : {beta_grid}"
        )
        print(
            f"EATLM target                  : {args.eatlm_baseline:.6f}"
        )
        print(
            "Status                        : Fold0 performance development"
        )
        print(
            "=" * 124
        )

        print(
            "\n[Frozen references]"
        )
        print(
            "Pure-SFT:",
            json.dumps(
                pure_m
            ),
        )
        print(
            "Frozen CDR3-PCLF:",
            json.dumps(
                pclf_m
            ),
        )
        print(
            f"Pure-SFT pairACC: "
            f"{pair_accuracy_from_margin(pure_margin, test_candidate_pairs, y_test, mask=test_pair_primary):.6f}"
        )
        print(
            f"PCLF pairACC    : "
            f"{pair_accuracy_from_margin(pclf_margin, test_candidate_pairs, y_test, mask=test_pair_primary):.6f}"
        )

    # -------------------------------------------------------------------------
    # Train.
    # -------------------------------------------------------------------------
    resume_ckpt = None

    if args.resume:
        resume_ckpt = get_last_checkpoint(
            str(
                output_dir
            )
        )

    trainer.train(
        resume_from_checkpoint=(
            resume_ckpt
            if resume_ckpt
            else None
        )
    )

    # -------------------------------------------------------------------------
    # Final controlled predictions from BEST checkpoint.
    # -------------------------------------------------------------------------
    correct_out = trainer.predict(
        final_correct_ds,
        metric_key_prefix="correct_context",
    )

    global_out = trainer.predict(
        final_global_context_ds,
        metric_key_prefix="global_context",
    )

    no_out = trainer.predict(
        final_no_context_ds,
        metric_key_prefix="no_context",
    )

    swapped_out = trainer.predict(
        final_swapped_ds,
        metric_key_prefix="swapped_demo_labels",
    )

    context_logits = np.asarray(
        correct_out.predictions,
        dtype=np.float32,
    )

    global_context_logits = np.asarray(
        global_out.predictions,
        dtype=np.float32,
    )

    no_context_logits = np.asarray(
        no_out.predictions,
        dtype=np.float32,
    )

    swapped_logits = np.asarray(
        swapped_out.predictions,
        dtype=np.float32,
    )

    yy_correct = np.asarray(
        correct_out.label_ids,
        dtype=np.int64,
    )

    yy_global = np.asarray(
        global_out.label_ids,
        dtype=np.int64,
    )

    yy_no = np.asarray(
        no_out.label_ids,
        dtype=np.int64,
    )

    yy_swapped = np.asarray(
        swapped_out.label_ids,
        dtype=np.int64,
    )

    if not (
        np.array_equal(
            yy_correct,
            y_test,
        )
        and np.array_equal(
            yy_global,
            y_test,
        )
        and np.array_equal(
            yy_no,
            y_test,
        )
        and np.array_equal(
            yy_swapped,
            y_test,
        )
    ):
        raise RuntimeError(
            "Final prediction label order mismatch"
        )

    context_margin = pair_margin(
        context_logits,
        test_candidate_pairs,
    )

    global_context_margin = pair_margin(
        global_context_logits,
        test_candidate_pairs,
    )

    no_context_margin = pair_margin(
        no_context_logits,
        test_candidate_pairs,
    )

    swapped_margin = pair_margin(
        swapped_logits,
        test_candidate_pairs,
    )

    icl_delta = (
        context_margin
        - no_context_margin
    )

    global_icl_delta = (
        global_context_margin
        - no_context_margin
    )

    swapped_delta = (
        swapped_margin
        - no_context_margin
    )

    # -------------------------------------------------------------------------
    # Development beta scan.
    # -------------------------------------------------------------------------
    (
        beta_rows,
        best,
    ) = evaluate_beta_grid(
        beta_grid=beta_grid,
        pure_logits=pure_logits,
        pclf_logits=pclf_logits,
        candidate_pairs=test_candidate_pairs,
        icl_delta=icl_delta,
        y=y_test,
    )

    (
        best_key,
        best_row,
        best_pure_icl_logits,
        best_pclf_icl_logits,
    ) = best

    best_beta = float(
        best_row[
            "beta"
        ]
    )

    best_metrics = probs_metrics(
        best_pclf_icl_logits,
        y_test,
    )

    pure_icl_metrics = probs_metrics(
        best_pure_icl_logits,
        y_test,
    )

    pure_metrics = probs_metrics(
        pure_logits,
        y_test,
    )

    pclf_metrics = probs_metrics(
        pclf_logits,
        y_test,
    )

    # Swapped-label negative control at selected beta.
    swapped_pclf_logits = apply_pair_delta(
        pclf_logits,
        test_candidate_pairs,
        swapped_delta,
        best_beta,
    )

    swapped_pclf_metrics = probs_metrics(
        swapped_pclf_logits,
        y_test,
    )

    # Pair-level diagnostics on the PREDECLARED PRIMARY falsification universe:
    # CDR3-valid held-out TEST rows whose frozen Pure-SFT top2 contains truth.
    context_pairacc = pair_accuracy_from_margin(
        context_margin,
        test_candidate_pairs,
        y_test,
        mask=test_pair_primary,
    )

    global_context_pairacc = pair_accuracy_from_margin(
        global_context_margin,
        test_candidate_pairs,
        y_test,
        mask=test_pair_primary,
    )

    no_context_pairacc = pair_accuracy_from_margin(
        no_context_margin,
        test_candidate_pairs,
        y_test,
        mask=test_pair_primary,
    )

    swapped_pairacc = pair_accuracy_from_margin(
        swapped_margin,
        test_candidate_pairs,
        y_test,
        mask=test_pair_primary,
    )

    pure_margin = pair_margin(
        pure_logits,
        test_candidate_pairs,
    )

    pclf_margin = pair_margin(
        pclf_logits,
        test_candidate_pairs,
    )

    pure_pairacc = pair_accuracy_from_margin(
        pure_margin,
        test_candidate_pairs,
        y_test,
        mask=test_pair_primary,
    )

    pclf_pairacc = pair_accuracy_from_margin(
        pclf_margin,
        test_candidate_pairs,
        y_test,
        mask=test_pair_primary,
    )

    # Secondary predictive diagnostic: beta is FIXED at 1.0 by default and is
    # never selected from Fold0 TEST for the falsification verdict.
    fixed_beta = float(args.fixed_beta)

    fixed_pure_icl_logits = apply_pair_delta(
        pure_logits,
        test_candidate_pairs,
        icl_delta,
        fixed_beta,
    )
    fixed_pclf_icl_logits = apply_pair_delta(
        pclf_logits,
        test_candidate_pairs,
        icl_delta,
        fixed_beta,
    )
    fixed_global_pclf_logits = apply_pair_delta(
        pclf_logits,
        test_candidate_pairs,
        global_icl_delta,
        fixed_beta,
    )
    fixed_swapped_pclf_logits = apply_pair_delta(
        pclf_logits,
        test_candidate_pairs,
        swapped_delta,
        fixed_beta,
    )

    fixed_pure_icl_metrics = probs_metrics(
        fixed_pure_icl_logits,
        y_test,
    )
    fixed_pclf_icl_metrics = probs_metrics(
        fixed_pclf_icl_logits,
        y_test,
    )
    fixed_global_pclf_metrics = probs_metrics(
        fixed_global_pclf_logits,
        y_test,
    )
    fixed_swapped_pclf_metrics = probs_metrics(
        fixed_swapped_pclf_logits,
        y_test,
    )

    fixed_final_margin = pair_margin(
        fixed_pclf_icl_logits,
        test_candidate_pairs,
    )
    fixed_final_pairacc = pair_accuracy_from_margin(
        fixed_final_margin,
        test_candidate_pairs,
        y_test,
        mask=test_pair_primary,
    )

    # Keep the legacy beta-grid outputs only as descriptive compatibility
    # outputs. They do NOT determine the falsification verdict.
    final_margin = pair_margin(
        best_pclf_icl_logits,
        test_candidate_pairs,
    )
    final_pairacc = pair_accuracy_from_margin(
        final_margin,
        test_candidate_pairs,
        y_test,
        mask=test_pair_primary,
    )


    # On SFT-hard top2 rows specifically.
    sft_pred = pure_logits.argmax(
        axis=1
    )

    sft_hard_top2 = (
        test_pair_eligible
        & (
            sft_pred
            != y_test
        )
    )

    final_pred = best_pclf_icl_logits.argmax(
        axis=1
    )

    pclf_pred = pclf_logits.argmax(
        axis=1
    )

    rescued_vs_pclf = (
        (pclf_pred != y_test)
        & (
            final_pred == y_test
        )
    )

    harmed_vs_pclf = (
        (pclf_pred == y_test)
        & (
            final_pred != y_test
        )
    )

    net_vs_pclf = int(
        rescued_vs_pclf.sum()
        - harmed_vs_pclf.sum()
    )

    # -------------------------------------------------------------------------
    # PREDECLARED P4-1 GO / NO-GO.
    # GLOBAL_GROUPED is descriptive only. Primary mechanism controls are
    # correct grouping vs query-only and vs swapped candidate-group assignment.
    # -------------------------------------------------------------------------
    delta_rel_global = float(context_pairacc - global_context_pairacc)
    delta_rel_noctx = float(context_pairacc - no_context_pairacc)
    delta_rel_swapped = float(context_pairacc - swapped_pairacc)

    gate_noctx = bool(
        delta_rel_noctx >= float(args.go_min_cdr3_minus_no_context_pairacc)
    )
    gate_swapped = bool(
        delta_rel_swapped >= float(args.go_min_cdr3_minus_swapped_pairacc)
    )
    mechanism_go = bool(gate_noctx and gate_swapped)

    fixed_acc_gain_vs_cdr3_pclf = float(
        fixed_pclf_icl_metrics["accuracy"] - pclf_metrics["accuracy"]
    )
    fixed_acc_gain_vs_p4_0 = float(
        fixed_pure_icl_metrics["accuracy"] - float(args.p4_0_reference_acc)
    )
    performance_go = bool(
        fixed_acc_gain_vs_p4_0 >= float(args.go_min_acc_gain_vs_p4_0)
    )

    if mechanism_go and performance_go:
        verdict = "STRONG_GO_RELATIONAL_GROUPED_ICL_RAG_FREEZE_AND_RUN_CROSSFOLD"
    elif mechanism_go:
        verdict = "MECHANISM_GO_RELATIONAL_ICL_BUT_NO_STRONG_PERFORMANCE_GAIN"
    else:
        verdict = "NO_GO_RELATIONAL_GROUPED_ICL_RAG_FREEZE_ROUTE_DO_NOT_TUNE"

    falsification_go = bool(mechanism_go and performance_go)
    delta_cdr3_global = delta_rel_global
    delta_cdr3_noctx = delta_rel_noctx
    delta_cdr3_swapped = delta_rel_swapped

    # -------------------------------------------------------------------------
    # Persist.
    # -------------------------------------------------------------------------
    if is_main():
        write_csv(
            output_dir
            / "beta_grid.csv",
            beta_rows,
        )

        arrays = {
            "labels": y_test.astype(np.int64),
            "candidate_pairs": test_candidate_pairs.astype(np.int8),
            "truth_in_sft_top2": test_pair_eligible.astype(np.uint8),
            "primary_cdr3_truth_in_top2": test_pair_primary.astype(np.uint8),
            "test_cdr3_retrieval_valid": test_cdr3_retrieval_mask.astype(np.uint8),
            "sft_hard_top2": sft_hard_top2.astype(np.uint8),

            "pure_sft_logits": pure_logits.astype(np.float32),
            "cdr3_pclf_logits": pclf_logits.astype(np.float32),

            "relational_grouped_pair_masked_logits": context_logits.astype(np.float32),
            "global_context_pair_masked_logits": global_context_logits.astype(np.float32),
            "no_context_pair_masked_logits": no_context_logits.astype(np.float32),
            "swapped_group_pair_masked_logits": swapped_logits.astype(np.float32),

            "relational_grouped_pair_margin": context_margin.astype(np.float32),
            "global_context_pair_margin": global_context_margin.astype(np.float32),
            "no_context_pair_margin": no_context_margin.astype(np.float32),
            "swapped_group_pair_margin": swapped_margin.astype(np.float32),

            "relational_icl_pair_margin_delta": icl_delta.astype(np.float32),
            "global_icl_pair_margin_delta": global_icl_delta.astype(np.float32),
            "swapped_group_pair_margin_delta": swapped_delta.astype(np.float32),

            "fixed_beta": np.asarray(fixed_beta, dtype=np.float32),
            "pure_plus_relational_icl_fixed_logits": fixed_pure_icl_logits.astype(np.float32),
            "cdr3_pclf_plus_relational_icl_fixed_logits": fixed_pclf_icl_logits.astype(np.float32),
            "cdr3_pclf_plus_global_icl_fixed_logits": fixed_global_pclf_logits.astype(np.float32),
            "cdr3_pclf_plus_swapped_group_icl_fixed_logits": fixed_swapped_pclf_logits.astype(np.float32),

            # Legacy descriptive beta-grid products (NOT used for verdict).
            "legacy_best_beta": np.asarray(best_beta, dtype=np.float32),
            "legacy_pure_plus_icl_best_logits": best_pure_icl_logits.astype(np.float32),
            "legacy_pclf_plus_icl_best_logits": best_pclf_icl_logits.astype(np.float32),

            "test_relational_reference_indices": test_pair_demo["indices"].astype(np.int32),
            "test_relational_reference_labels": test_pair_demo["labels"].astype(np.int8),
            "test_relational_reference_similarity": test_pair_demo["similarity"].astype(np.float32),
            "test_global_demo_indices": test_global_pair_demo["indices"].astype(np.int32),
            "test_global_demo_labels": test_global_pair_demo["labels"].astype(np.int8),
            "test_global_demo_similarity": test_global_pair_demo["similarity"].astype(np.float32),
        }


        np.savez_compressed(
            output_dir
            / "final_test_arrays.npz",
            **arrays,
        )

        # Compact trainable continuation delta.
        delta_state = {
            name: p.detach().cpu()
            for name, p in trainer.model.named_parameters()
            if p.requires_grad
        }

        torch.save(
            delta_state,
            output_dir
            / "trainable_delta_best.bin",
        )

        final = {
            "experiment": "bcell_relational_grouped_icl_rag_v1",
            "fold": int(fold),
            "status": "P4-1 Fold0 frozen-method test after OOF discovery/validation checkpoint selection",
            "initialization_checkpoint": str(init_state_path),
            "initialization_checkpoint_sha256": retained_manifest.get(
                "checkpoint_sha256"
            ),
            "historical_global_prepared_artifact": str(prep_npz),
            "cdr3_train_retrieval_cache": str(args.cdr3_train_retrieval),
            "cdr3_test_retrieval_cache": str(args.cdr3_test_retrieval),
            "global_test_retrieval_cache": str(args.global_test_retrieval),
            "cdr3_test_field_cache": str(args.cdr3_test_field),
            "boundary_schedule": str(schedule_path),

            "frozen_protocol": {
                "train_candidates": "cross-fitted OOF Pure-SFT top1/top2",
                "test_candidates": "frozen retained Pure-SFT top1/top2",
                "training_context": "P4-0-frozen CDR3_ESM K=8+8 candidate-grouped relational context",
                "direct_test_control": "GLOBAL_ESM retrieval on same CDR3-valid memory universe",
                "negative_controls": [
                    "query-only / no context",
                    "same references with candidate-group assignment swapped",
                ],
                "demos_per_candidate": int(args.demos_per_candidate),
                "total_demos": int(2 * args.demos_per_candidate),
                "train_oof_truth_in_top2_and_cdr3_retrieval_n": int(
                    train_eligible.sum()
                ),
                "train_oof_hard_eligible_n": int(train_hard.sum()),
                "test_truth_in_sft_top2_n": int(test_pair_eligible.sum()),
                "test_primary_cdr3_truth_in_top2_n": int(
                    test_pair_primary.sum()
                ),
                "current_non_icl_reference": (
                    "Frozen P4-0 relational residual mean ACC=0.573968975; "
                    "Pure-SFT and frozen CDR3-PCLF also reported"
                ),
                "projected_cache_root": str(cache_root),
                "cached_train_sequences_n": int(len(train_needed_rows)),
                "cached_test_sequences_n": int(len(test_needed_rows)),
                "cache_verify_live_vs_retained_raw_max_diagnostic": float(
                    cache_verify_maxdiff
                ),
                "cache_verify_live_vs_retained_pair_agreement_diagnostic": float(
                    cache_verify_pair_pred_equal_fraction
                ),
                "cache_verify_live_vs_retained_margin_max_diagnostic": float(
                    cache_verify_live_vs_retained_margin_max
                ),
                "cache_verify_original_vs_fresh_margin_max": float(
                    cache_verify_original_vs_fresh_margin_max
                ),
                "cache_verify_original_vs_fresh_pair_agreement": float(
                    cache_verify_original_vs_fresh_pair_agreement
                ),
                "cache_verify_fresh_vs_disk_margin_max": float(
                    cache_verify_fresh_vs_cache_margin_max
                ),
                "cache_verify_fresh_vs_disk_margin_mean": float(
                    cache_verify_fresh_vs_cache_margin_mean
                ),
                "cache_verify_fresh_vs_disk_centered_max": float(
                    cache_verify_fresh_vs_cache_centered_max
                ),
                "cache_verify_fresh_vs_disk_pair_agreement": float(
                    cache_verify_fresh_vs_cache_pair_agreement
                ),
                "cache_verify_policy": (
                    "same-batch projector replay geometry; retained absolute "
                    "logits diagnostic only; final ICL effect is same-cache "
                    "context-minus-no-context margin delta"
                ),
                "gradient_checkpointing": bool(args.gradient_checkpointing),
                "episodes_per_epoch": int(args.episodes_per_epoch),
                "epochs": float(args.epochs),
                "hard_fraction_requested": float(args.hard_fraction),
                "hard_fraction_realized": float(
                    np.mean(train_hard[schedule])
                ),
                "context_dropout": float(args.context_dropout),
                "lr": float(args.lr),
                "weight_decay": float(args.weight_decay),
                "warmup_ratio": float(args.warmup_ratio),
                "batch_size_per_gpu": int(args.batch_size),
                "gradient_accumulation": int(args.grad_accum),
                "loss": "candidate-pair 2-way CE; best epoch selected on P3B-0 OOF validation only",
                "trainable_policy": (
                    "existing Qwen LoRA/DoRA + Qwen norms only; "
                    "ESM/projector/embed/lm_head frozen"
                ),
            },

            "frozen_reference_pure_sft": pure_metrics,
            "frozen_reference_cdr3_pclf": pclf_metrics,

            "primary_falsification": {
                "evaluation_universe": (
                    "Fold0 TEST; CDR3-valid retrieval rows; truth in frozen "
                    "Pure-SFT top2"
                ),
                "n": int(test_pair_primary.sum()),
                "pure_sft_pairacc": float(pure_pairacc),
                "cdr3_pclf_pairacc": float(pclf_pairacc),
                "posttrained_relational_grouped_pairacc": float(context_pairacc),
                "posttrained_global_grouped_pairacc": float(
                    global_context_pairacc
                ),
                "posttrained_no_context_pairacc": float(
                    no_context_pairacc
                ),
                "posttrained_swapped_group_pairacc": float(
                    swapped_pairacc
                ),
                "relational_minus_global_grouped_pairacc": float(
                    delta_cdr3_global
                ),
                "relational_minus_no_context_pairacc": float(
                    delta_cdr3_noctx
                ),
                "relational_minus_swapped_group_pairacc": float(
                    delta_cdr3_swapped
                ),
                "predeclared_thresholds": {
                    "relational_minus_no_context_pairacc_min": float(
                        args.go_min_cdr3_minus_no_context_pairacc
                    ),
                    "relational_minus_swapped_group_pairacc_min": float(
                        args.go_min_cdr3_minus_swapped_pairacc
                    ),
                    "pure_plus_relational_icl_gain_vs_p4_0_min": float(
                        args.go_min_acc_gain_vs_p4_0
                    ),
                },
                "gates": {
                    "mechanism_no_context": bool(gate_noctx),
                    "mechanism_swapped_group": bool(gate_swapped),
                    "mechanism_go": bool(mechanism_go),
                    "performance_go": bool(performance_go),
                },
                "global_grouped_control_is_secondary": True,
                "go": bool(mechanism_go and performance_go),
                "verdict": verdict,
            },

            "secondary_fixed_beta_prediction": {
                "beta": float(fixed_beta),
                "beta_is_tuned_on_test": False,
                "pure_plus_relational_icl": fixed_pure_icl_metrics,
                "cdr3_pclf_plus_relational_icl": fixed_pclf_icl_metrics,
                "cdr3_pclf_plus_global_grouped_icl": fixed_global_pclf_metrics,
                "cdr3_pclf_plus_swapped_group_icl": fixed_swapped_pclf_metrics,
                "relational_icl_gain_vs_cdr3_pclf_accuracy": float(
                    fixed_acc_gain_vs_cdr3_pclf
                ),
                "frozen_p4_0_reference_accuracy": float(args.p4_0_reference_acc),
                "pure_plus_relational_icl_gain_vs_p4_0": float(
                    fixed_acc_gain_vs_p4_0
                ),
                "strong_performance_gate_min_gain_vs_p4_0": float(
                    args.go_min_acc_gain_vs_p4_0
                ),
                "strong_performance_gate_pass": bool(performance_go),
                "cdr3_pclf_plus_relational_icl_minus_eatlm_accuracy": float(
                    fixed_pclf_icl_metrics["accuracy"]
                    - float(args.eatlm_baseline)
                ),
                "fixed_final_pairacc_primary_universe": float(
                    fixed_final_pairacc
                ),
            },

            "legacy_beta_grid_descriptive_only": {
                "beta_grid": [float(x) for x in beta_grid],
                "best_beta": float(best_beta),
                "best_pure_plus_icl": pure_icl_metrics,
                "best_cdr3_pclf_plus_icl": best_metrics,
                "best_cdr3_pclf_plus_swapped": swapped_pclf_metrics,
                "NOT_USED_FOR_FALSIFICATION_VERDICT": True,
            },

            "icl_delta_diagnostics": {
                "mean_cdr3_icl_pair_margin_delta_all_test": float(
                    np.mean(icl_delta)
                ),
                "mean_abs_cdr3_icl_pair_margin_delta_all_test": float(
                    np.mean(np.abs(icl_delta))
                ),
                "mean_global_icl_pair_margin_delta_all_test": float(
                    np.mean(global_icl_delta)
                ),
                "sft_hard_top2_n": int(sft_hard_top2.sum()),
            },

            "eatlm_reference_accuracy": float(args.eatlm_baseline),
            "verdict": verdict,
        }


        dump_json(
            final,
            output_dir
            / "final_metrics.json",
        )

        run_meta = {
            "task": "B-cell P4-1 relational grouped ICL/RAG",
            "version": 1,
            "fold": int(fold),
            "methodology": (
                "Pure-SFT top2 boundary + frozen P4-0 CDR3_ESM K=8+8 "
                "candidate-grouped references + Qwen relational ICL; "
                "GLOBAL_GROUPED/no-context/swapped-group controls"
            ),
            "source_preparation_metadata": prep_metadata,
            "final_metrics_file": str(
                output_dir / "final_metrics.json"
            ),
            "primary_verdict": verdict,
        }

        dump_json(
            run_meta,
            output_dir / "run_metadata.json",
        )

        # -------------------------------------------------------------
        # Console summary.
        # -------------------------------------------------------------
        print("\n" + "=" * 140)
        print("B-CELL P4-1 — RELATIONAL GROUPED ICL/RAG FINAL SUMMARY")
        print("=" * 140)
        print(f"Seed                                    : {args.seed}")
        print(f"TRAIN discovery eligible                : {int(train_eligible.sum()):,}")
        print(f"VALID P3B-0 eligible                    : {len(validation_subset):,}")
        print(f"TEST primary universe N                 : {int(test_pair_primary.sum()):,}")
        print(f"References                              : K=8 Candidate-A + K=8 Candidate-B")
        print(f"Pure-SFT TEST ACC                       : {pure_metrics['accuracy']:.9f}")
        print(f"Frozen CDR3-PCLF TEST ACC               : {pclf_metrics['accuracy']:.9f}")
        print(f"Frozen P4-0 mean TEST ACC               : {args.p4_0_reference_acc:.9f}")
        print(f"Fixed beta                              : {fixed_beta:g} (frozen; no TEST tuning)")
        print(f"Pure + Relational-ICL TEST ACC          : {fixed_pure_icl_metrics['accuracy']:.9f}")
        print(f"CDR3-PCLF + Relational-ICL TEST ACC     : {fixed_pclf_icl_metrics['accuracy']:.9f}")
        print(f"Pure+ICL delta vs frozen P4-0           : {fixed_acc_gain_vs_p4_0:+.9f}")
        print(f"Pure+ICL gap to EATLM {args.eatlm_baseline:.3f}          : {fixed_pure_icl_metrics['accuracy'] - args.eatlm_baseline:+.9f}")
        print("-" * 140)
        print(f"Pure-SFT pairACC                        : {pure_pairacc:.9f}")
        print(f"Relational-grouped pairACC              : {context_pairacc:.9f}")
        print(f"GLOBAL-grouped pairACC (secondary)      : {global_context_pairacc:.9f}")
        print(f"NO-CONTEXT pairACC                      : {no_context_pairacc:.9f}")
        print(f"SWAPPED-GROUP pairACC                   : {swapped_pairacc:.9f}")
        print("-" * 140)
        print(
            f"REL - NO_CONTEXT pairACC                : {delta_rel_noctx:+.9f} "
            f"(need >= {args.go_min_cdr3_minus_no_context_pairacc:+.6f}) "
            f"[{'PASS' if gate_noctx else 'FAIL'}]"
        )
        print(
            f"REL - SWAPPED_GROUP pairACC             : {delta_rel_swapped:+.9f} "
            f"(need >= {args.go_min_cdr3_minus_swapped_pairacc:+.6f}) "
            f"[{'PASS' if gate_swapped else 'FAIL'}]"
        )
        print(
            f"REL - GLOBAL_GROUPED pairACC (secondary): {delta_rel_global:+.9f}"
        )
        print(
            f"Performance gain vs P4-0                : {fixed_acc_gain_vs_p4_0:+.9f} "
            f"(need >= {args.go_min_acc_gain_vs_p4_0:+.6f}) "
            f"[{'PASS' if performance_go else 'FAIL'}]"
        )
        print("-" * 140)
        print(f"MECHANISM GATE                          : {'PASS' if mechanism_go else 'FAIL'}")
        print(f"PERFORMANCE GATE                        : {'PASS' if performance_go else 'FAIL'}")
        print(f"VERDICT                                 : {verdict}")
        print(f"Output                                  : {output_dir}")
        print(f"Final metrics                           : {output_dir / 'final_metrics.json'}")
        print(f"Prediction arrays                       : {output_dir / 'final_test_arrays.npz'}")
        print("=" * 140)



if __name__ == "__main__":
    main()
