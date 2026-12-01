#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Sequence-level retrieval and prediction fusion for SARS-CoV-2 prediction.

Constructs the frozen training-sequence retrieval component used by the
final RetriAntibody pipeline and stores the resulting retrieval correction
for downstream combination with the Same-Run ICL predictor.
"""

from __future__ import annotations

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import sys
import gc
import json
import random
import shutil
import argparse
import subprocess
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from datasets import load_from_disk, DatasetDict
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, set_seed

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    matthews_corrcoef,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
)
from scipy.stats import spearmanr

# Historical module name retained for exact checkpoint compatibility.
from sft_sars_clean_seed888 import SARSModel as Task4Model


SEED = 888
EPS = 1e-6


# =============================================================================
# 1. Arguments
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Task4 Residual-Retrieval Diagnostic v1"
    )

    p.add_argument(
        "--stage",
        choices=["prepare_oof", "diagnostic", "all"],
        default="all",
    )
    p.add_argument(
        "--outer_fold",
        type=int,
        default=0,
        help="0..9 = one outer fold; -1 = all ten outer folds.",
    )

    # -------------------------------------------------------------------------
    # Existing exact project implementation
    # -------------------------------------------------------------------------
    p.add_argument(
        "--train_script",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/scripts/"
            "sft_sars_clean_seed888.py"
        ),
    )
    p.add_argument(
        "--infer_script",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/scripts/"
            "infer_sars_pure_sft.py"
        ),
    )
    p.add_argument(
        "--qwen_path",
        type=str,
        default="/HARD-DRIVE/GPJ/drugDiscovery/LLMModels/Qwen3-0.6B",
    )
    p.add_argument(
        "--esm_path",
        type=str,
        default="/HARD-DRIVE/GPJ/drugDiscovery/LLMModels/esm2_t33_650M_UR50D",
    )
    p.add_argument(
        "--mlp_ckpt",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/"
            "trained_models/pretrained/stage1_projector_weights.pt"
        ),
    )
    p.add_argument(
        "--data_base_dir",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/QAS/"
            "stage2_sft_sars_10fold_seed888_clean"
        ),
    )
    p.add_argument(
        "--pure_model_base_dir",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/trained_models/sft/"
            "sft_sars_clean_seed888"
        ),
    )
    p.add_argument(
        "--pure_result_dir",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/results/"
            "sars_pure_sft_seed888"
        ),
    )

    # -------------------------------------------------------------------------
    # Nested OOF artifacts
    # -------------------------------------------------------------------------
    p.add_argument(
        "--nested_train_data_root",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/QAS/"
            "task4_residual_diag_v1_nested_train_data"
        ),
    )
    p.add_argument(
        "--nested_oof_data_root",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/QAS/"
            "task4_residual_diag_v1_nested_oof_data"
        ),
    )
    p.add_argument(
        "--nested_model_root",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/trained_models/"
            "task4_residual_diag_v1_nested_oof"
        ),
    )
    p.add_argument(
        "--nested_result_root",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/results/"
            "task4_residual_diag_v1_nested_oof"
        ),
    )
    p.add_argument(
        "--output_root",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/results/"
            "task4_residual_retrieval_diagnostic_v1_seed888"
        ),
    )

    # -------------------------------------------------------------------------
    # Nested cross-fitting
    # -------------------------------------------------------------------------
    p.add_argument("--crossfit_folds", type=int, default=5)
    p.add_argument("--inner_val_fraction", type=float, default=0.10)
    p.add_argument(
        "--devices",
        type=str,
        default="0",
        help="Physical GPU IDs, e.g. 0,1,2,3. One nested job per GPU.",
    )
    p.add_argument("--nested_batch_size", type=int, default=16)
    p.add_argument("--nested_eval_batch_size", type=int, default=16)
    p.add_argument("--nested_grad_accum", type=int, default=2)
    p.add_argument("--nested_epochs", type=int, default=5)
    p.add_argument("--nested_infer_batch_size", type=int, default=64)
    p.add_argument(
        "--rebuild_nested",
        action="store_true",
        help="Delete and rebuild nested artifacts for requested outer fold(s).",
    )
    p.add_argument(
        "--cleanup_nested_models",
        action="store_true",
        help="Delete nested model directories after successful OOF inference.",
    )

    # -------------------------------------------------------------------------
    # Outer-fold embedding extraction
    # -------------------------------------------------------------------------
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--embedding_batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--force_rebuild_embeddings", action="store_true")

    # -------------------------------------------------------------------------
    # FIXED retrieval protocol
    # -------------------------------------------------------------------------
    p.add_argument("--seq_k", type=int, default=16)
    p.add_argument("--run_k", type=int, default=16)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--retrieval_query_batch_size", type=int, default=128)

    # -------------------------------------------------------------------------
    # Predeclared GO / NO-GO heuristic.
    # This is deliberately NOT called a significance test.
    # -------------------------------------------------------------------------
    p.add_argument("--go_auc_gain", type=float, default=0.004)
    p.add_argument("--go_auc_positive_folds", type=int, default=8)
    p.add_argument("--go_threshold_gain", type=float, default=0.010)
    p.add_argument("--go_threshold_positive_folds", type=int, default=7)

    return p.parse_args()


# =============================================================================
# 2. Utilities
# =============================================================================

def set_all_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_seed(seed)


def parse_devices(x: str) -> List[str]:
    vals = [v.strip() for v in str(x).split(",") if v.strip()]
    if not vals:
        raise ValueError("--devices is empty")
    return vals


def sigmoid_np(x):
    x = np.asarray(x, dtype=np.float64)
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def logit_np(p, eps=EPS):
    p = np.asarray(p, dtype=np.float64)
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p) - np.log1p(-p)


def dump_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def safe_spearman(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    mask = np.isfinite(a) & np.isfinite(b)
    a = a[mask]
    b = b[mask]

    if len(a) < 3:
        return np.nan
    if np.allclose(a, a[0]) or np.allclose(b, b[0]):
        return np.nan

    return float(spearmanr(a, b).statistic)


def outer_data_path(args, fold):
    return Path(args.data_base_dir) / f"fold_{fold}"


def outer_model_path(args, fold):
    return (
        Path(args.pure_model_base_dir)
        / f"fold_{fold}"
        / f"pure_sft_sars_fold{fold}"
        / "pytorch_model.bin"
    )


def outer_prediction_path(args, fold):
    return (
        Path(args.pure_result_dir)
        / f"fold_{fold}"
        / "sequence_predictions.csv"
    )


def nested_roots(args, outer_fold):
    return {
        "train_data": Path(args.nested_train_data_root) / f"outer_{outer_fold}",
        "oof_data": Path(args.nested_oof_data_root) / f"outer_{outer_fold}",
        "models": Path(args.nested_model_root) / f"outer_{outer_fold}",
        "results": Path(args.nested_result_root) / f"outer_{outer_fold}",
    }


def nested_model_path(args, outer_fold, cf):
    r = nested_roots(args, outer_fold)
    return (
        r["models"]
        / f"fold_{cf}"
        / f"pure_sft_sars_fold{cf}"
        / "pytorch_model.bin"
    )


def nested_prediction_path(args, outer_fold, cf):
    r = nested_roots(args, outer_fold)
    return r["results"] / f"fold_{cf}" / "sequence_predictions.csv"


# =============================================================================
# 3. Metrics
# =============================================================================

def threshold_metrics(y, p, threshold):
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)

    pred = (p >= float(threshold)).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1],
    ).ravel()

    specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0

    return {
        "MCC": float(matthews_corrcoef(y, pred)),
        "F1": float(f1_score(y, pred, zero_division=0)),
        "Accuracy": float(accuracy_score(y, pred)),
        "Precision": float(precision_score(y, pred, zero_division=0)),
        "Recall": float(recall_score(y, pred, zero_division=0)),
        "Specificity": specificity,
    }


def youden_threshold(y, p):
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)

    fpr, tpr, thresholds = roc_curve(y, p)
    ok = np.isfinite(thresholds)

    fpr = fpr[ok]
    tpr = tpr[ok]
    thresholds = thresholds[ok]

    if len(thresholds) == 0:
        return 0.5

    return float(thresholds[int(np.argmax(tpr - fpr))])


def full_metrics(y, p, base_threshold=None):
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)

    own_thr = youden_threshold(y, p)

    out = {
        "AUC": float(roc_auc_score(y, p)),
        "PR_AUC": float(average_precision_score(y, p)),
        "YoudenThreshold": own_thr,
    }

    m05 = threshold_metrics(y, p, 0.5)
    my = threshold_metrics(y, p, own_thr)

    out.update({f"{k}_05": v for k, v in m05.items()})
    out.update({f"{k}_Youden": v for k, v in my.items()})

    if base_threshold is not None:
        mb = threshold_metrics(y, p, base_threshold)
        out.update({f"{k}_BaseThr": v for k, v in mb.items()})

    return out


# =============================================================================
# 4. Nested Run-level OOF construction
# =============================================================================

def build_run_index(raw_ds):
    runs = np.asarray([str(x) for x in raw_ds["Run"]], dtype=object)
    labels = np.asarray(raw_ds["label"], dtype=np.int64)

    run_to_indices = defaultdict(list)
    run_to_label = {}

    for i, (r, y) in enumerate(zip(runs, labels)):
        run_to_indices[r].append(i)

        if r in run_to_label and run_to_label[r] != int(y):
            raise RuntimeError(f"Run {r} has inconsistent labels.")

        run_to_label[r] = int(y)

    return run_to_indices, run_to_label


def rows_for_runs(run_to_indices, runs):
    rows = []
    for r in runs:
        rows.extend(run_to_indices[str(r)])
    return sorted(rows)


def prepare_nested_datasets(args, outer_fold):
    """
    Each nested TRAIN dataset has:
        train = inner-fit TRAIN Runs
        test  = inner-fit VALID Runs used ONLY for checkpoint selection

    Each nested OOF inference dataset has:
        test  = untouched cross-fit OOF Runs
    """
    set_all_seeds(SEED + outer_fold)

    ds = load_from_disk(str(outer_data_path(args, outer_fold)))
    outer_train = ds["train"]
    outer_test = ds["test"]

    run_to_indices, run_to_label = build_run_index(outer_train)

    train_runs = np.asarray(sorted(run_to_label.keys()), dtype=object)
    train_run_y = np.asarray(
        [run_to_label[str(r)] for r in train_runs],
        dtype=np.int64,
    )

    outer_test_runs = set(str(x) for x in outer_test["Run"])
    outer_train_runs = set(str(x) for x in train_runs)

    overlap = outer_train_runs & outer_test_runs
    if overlap:
        raise RuntimeError(
            f"Outer TRAIN/TEST Run leakage: {sorted(overlap)[:20]}"
        )

    counts = np.bincount(train_run_y, minlength=2)
    if int(np.min(counts)) < int(args.crossfit_folds):
        raise RuntimeError(
            f"Not enough Runs per class for {args.crossfit_folds}-fold "
            f"nested cross-fitting: {counts.tolist()}"
        )

    splitter = StratifiedKFold(
        n_splits=args.crossfit_folds,
        shuffle=True,
        random_state=SEED + outer_fold,
    )

    roots = nested_roots(args, outer_fold)
    for p in roots.values():
        p.mkdir(parents=True, exist_ok=True)

    summary_rows = []

    for cf, (fit_pool_pos, oof_pos) in enumerate(
        splitter.split(train_runs, train_run_y)
    ):
        fit_pool_runs = train_runs[fit_pool_pos]
        fit_pool_y = train_run_y[fit_pool_pos]
        oof_runs = train_runs[oof_pos]

        inner_train_runs, inner_val_runs = train_test_split(
            fit_pool_runs,
            test_size=float(args.inner_val_fraction),
            random_state=SEED + 1000 * outer_fold + cf,
            stratify=fit_pool_y,
        )

        inner_train_runs = sorted(str(x) for x in inner_train_runs)
        inner_val_runs = sorted(str(x) for x in inner_val_runs)
        oof_runs = sorted(str(x) for x in oof_runs)

        s_train = set(inner_train_runs)
        s_val = set(inner_val_runs)
        s_oof = set(oof_runs)

        if s_train & s_val or s_train & s_oof or s_val & s_oof:
            raise RuntimeError(
                f"Nested Run overlap, outer={outer_fold}, cf={cf}"
            )

        if (s_train | s_val | s_oof) != outer_train_runs:
            raise RuntimeError(
                f"Nested split does not exactly cover OUTER TRAIN, "
                f"outer={outer_fold}, cf={cf}"
            )

        if (s_train | s_val | s_oof) & outer_test_runs:
            raise RuntimeError(
                f"OUTER TEST leaked into nested data, outer={outer_fold}, cf={cf}"
            )

        idx_train = rows_for_runs(run_to_indices, inner_train_runs)
        idx_val = rows_for_runs(run_to_indices, inner_val_runs)
        idx_oof = rows_for_runs(run_to_indices, oof_runs)

        train_fold_dir = roots["train_data"] / f"fold_{cf}"
        oof_fold_dir = roots["oof_data"] / f"fold_{cf}"

        if args.rebuild_nested:
            if train_fold_dir.exists():
                shutil.rmtree(train_fold_dir)
            if oof_fold_dir.exists():
                shutil.rmtree(oof_fold_dir)

        if not train_fold_dir.exists():
            DatasetDict(
                {
                    "train": outer_train.select(idx_train),
                    # Existing trainer evaluates/selects on a split named "test".
                    "test": outer_train.select(idx_val),
                }
            ).save_to_disk(str(train_fold_dir))

        if not oof_fold_dir.exists():
            DatasetDict(
                {
                    # Existing inference reads only "test".
                    "train": outer_train.select(idx_train),
                    "test": outer_train.select(idx_oof),
                }
            ).save_to_disk(str(oof_fold_dir))

        meta = {
            "outer_fold": int(outer_fold),
            "crossfit_fold": int(cf),
            "outer_test_read": False,
            "n_inner_train_runs": len(inner_train_runs),
            "n_inner_val_runs": len(inner_val_runs),
            "n_oof_runs": len(oof_runs),
            "n_inner_train_sequences": len(idx_train),
            "n_inner_val_sequences": len(idx_val),
            "n_oof_sequences": len(idx_oof),
            "inner_train_positive_runs": int(
                sum(run_to_label[r] for r in inner_train_runs)
            ),
            "inner_val_positive_runs": int(
                sum(run_to_label[r] for r in inner_val_runs)
            ),
            "oof_positive_runs": int(
                sum(run_to_label[r] for r in oof_runs)
            ),
            "inner_train_runs": inner_train_runs,
            "inner_val_runs": inner_val_runs,
            "oof_runs": oof_runs,
        }

        dump_json(
            meta,
            roots["train_data"] / f"nested_split_{cf}.json",
        )

        summary_rows.append(
            {
                k: v
                for k, v in meta.items()
                if not isinstance(v, list)
            }
        )

    pd.DataFrame(summary_rows).to_csv(
        roots["train_data"] / "nested_split_summary.csv",
        index=False,
    )


def run_logged(cmd, env, log_path):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
        rc = proc.wait()

    if rc != 0:
        tail = "\n".join(
            log_path.read_text(
                encoding="utf-8",
                errors="replace",
            ).splitlines()[-120:]
        )
        raise RuntimeError(
            f"Command failed, exit={rc}\n"
            f"CMD: {' '.join(cmd)}\n"
            f"LOG: {log_path}\n"
            f"----- tail -----\n{tail}"
        )


def nested_worker(args, outer_fold, cf, physical_gpu):
    roots = nested_roots(args, outer_fold)

    model_fold_dir = roots["models"] / f"fold_{cf}"
    result_fold_dir = roots["results"] / f"fold_{cf}"

    if args.rebuild_nested:
        if model_fold_dir.exists():
            shutil.rmtree(model_fold_dir)
        if result_fold_dir.exists():
            shutil.rmtree(result_fold_dir)

    pred_path = nested_prediction_path(args, outer_fold, cf)
    model_path = nested_model_path(args, outer_fold, cf)

    if pred_path.exists() and not args.rebuild_nested:
        return {
            "cf": cf,
            "gpu": physical_gpu,
            "status": "already_complete",
        }

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(physical_gpu)

    if not model_path.exists():
        train_cmd = [
            sys.executable,
            str(Path(args.train_script).expanduser().resolve()),
            "--fold_idx", str(cf),
            "--qwen_path", str(args.qwen_path),
            "--esm_path", str(args.esm_path),
            "--mlp_ckpt", str(args.mlp_ckpt),
            "--data_base_dir", str(roots["train_data"]),
            "--output_base_dir", str(roots["models"]),
            "--batch_size", str(args.nested_batch_size),
            "--eval_batch_size", str(args.nested_eval_batch_size),
            "--grad_accum", str(args.nested_grad_accum),
            "--epochs", str(int(args.nested_epochs)),
        ]

        run_logged(
            train_cmd,
            env,
            result_fold_dir / "nested_train.log",
        )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Nested checkpoint was not created:\n{model_path}"
        )

    infer_cmd = [
        sys.executable,
        str(Path(args.infer_script).expanduser().resolve()),
        "--fold_idx", str(cf),
        "--device", "cuda:0",
        "--batch_size", str(args.nested_infer_batch_size),
        "--qwen_path", str(args.qwen_path),
        "--esm_path", str(args.esm_path),
        "--mlp_ckpt", str(args.mlp_ckpt),
        "--data_base_dir", str(roots["oof_data"]),
        "--model_base_dir", str(roots["models"]),
        "--output_base_dir", str(roots["results"]),
    ]

    run_logged(
        infer_cmd,
        env,
        result_fold_dir / "nested_oof_inference.log",
    )

    if not pred_path.exists():
        raise FileNotFoundError(
            f"Nested OOF prediction was not created:\n{pred_path}"
        )

    if args.cleanup_nested_models and model_fold_dir.exists():
        shutil.rmtree(model_fold_dir)

    return {
        "cf": cf,
        "gpu": physical_gpu,
        "status": "complete",
    }


def assemble_nested_oof(args, outer_fold):
    ds = load_from_disk(str(outer_data_path(args, outer_fold)))
    outer_train = ds["train"]

    pieces = []

    for cf in range(args.crossfit_folds):
        path = nested_prediction_path(args, outer_fold, cf)

        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_csv(path)

        required = {
            "sample_id",
            "Run",
            "sequence",
            "label",
            "logit",
            "probability",
        }
        missing = required - set(df.columns)

        if missing:
            raise RuntimeError(
                f"{path} missing columns: {sorted(missing)}"
            )

        df = df.copy()
        df["crossfit_fold"] = int(cf)
        pieces.append(df)

    all_oof = pd.concat(pieces, ignore_index=True)

    if all_oof["sample_id"].duplicated().any():
        dup = all_oof.loc[
            all_oof["sample_id"].duplicated(keep=False),
            ["sample_id", "Run", "crossfit_fold"],
        ].head(30)

        raise RuntimeError(
            "OOF sample_id duplication detected:\n"
            + dup.to_string(index=False)
        )

    raw_ids = np.asarray(outer_train["sample_id"], dtype=np.int64)
    got_ids = all_oof["sample_id"].to_numpy(dtype=np.int64)

    if set(raw_ids.tolist()) != set(got_ids.tolist()):
        missing = sorted(set(raw_ids.tolist()) - set(got_ids.tolist()))[:30]
        extra = sorted(set(got_ids.tolist()) - set(raw_ids.tolist()))[:30]
        raise RuntimeError(
            "OOF predictions do not exactly cover OUTER TRAIN.\n"
            f"missing={missing}\nextra={extra}"
        )

    aligned = (
        all_oof
        .set_index("sample_id", drop=False)
        .loc[raw_ids]
        .reset_index(drop=True)
    )

    raw_runs = np.asarray(
        [str(x) for x in outer_train["Run"]],
        dtype=object,
    )
    raw_seq = np.asarray(
        [str(x) for x in outer_train["sequence"]],
        dtype=object,
    )
    raw_y = np.asarray(
        outer_train["label"],
        dtype=np.int64,
    )

    if not np.array_equal(
        aligned["Run"].astype(str).to_numpy(dtype=object),
        raw_runs,
    ):
        raise RuntimeError("Nested OOF Run alignment failure.")

    if not np.array_equal(
        aligned["sequence"].astype(str).to_numpy(dtype=object),
        raw_seq,
    ):
        raise RuntimeError("Nested OOF sequence alignment failure.")

    if not np.array_equal(
        aligned["label"].to_numpy(dtype=np.int64),
        raw_y,
    ):
        raise RuntimeError("Nested OOF label alignment failure.")

    z = aligned["logit"].to_numpy(dtype=np.float64)
    p = aligned["probability"].to_numpy(dtype=np.float64)

    max_diff = float(np.max(np.abs(sigmoid_np(z) - p)))

    if max_diff > 1e-5:
        raise RuntimeError(
            f"OOF probability/logit mismatch: maxdiff={max_diff:.3g}"
        )

    roots = nested_roots(args, outer_fold)
    out_path = roots["results"] / "oof_train_predictions.csv"

    aligned.to_csv(out_path, index=False)

    dump_json(
        {
            "outer_fold": int(outer_fold),
            "crossfit_folds": int(args.crossfit_folds),
            "n_outer_train_sequences": int(len(outer_train)),
            "n_oof_predictions": int(len(aligned)),
            "all_outer_train_samples_predicted_once": True,
            "outer_test_used_for_nested_training_or_selection": False,
            "max_probability_reconstruction_diff": max_diff,
            "path": str(out_path),
        },
        roots["results"] / "oof_audit.json",
    )

    return out_path


def prepare_oof_for_outer_fold(args, outer_fold):
    print("\n" + "#" * 118)
    print(f"TASK4 NESTED OOF PREPARATION | OUTER FOLD {outer_fold}")
    print("#" * 118)

    prepare_nested_datasets(args, outer_fold)

    devices = parse_devices(args.devices)
    failures = []

    with ThreadPoolExecutor(max_workers=len(devices)) as ex:
        futs = {}

        for cf in range(args.crossfit_folds):
            gpu = devices[cf % len(devices)]

            fut = ex.submit(
                nested_worker,
                args,
                outer_fold,
                cf,
                gpu,
            )
            futs[fut] = (cf, gpu)

        for fut in as_completed(futs):
            cf, gpu = futs[fut]

            try:
                r = fut.result()
                print(
                    f"[outer {outer_fold}] cf={cf} GPU={gpu}: "
                    f"{r['status']}"
                )
            except Exception as e:
                failures.append((cf, gpu, str(e)))

    if failures:
        text = "\n\n".join(
            f"cf={cf}, gpu={gpu}\n{err}"
            for cf, gpu, err in failures
        )
        raise RuntimeError(
            f"Nested OOF failed for outer fold {outer_fold}:\n{text}"
        )

    oof_path = assemble_nested_oof(args, outer_fold)
    print(f"Honest outer-TRAIN OOF memory ready:\n{oof_path}")


# =============================================================================
# 5. Outer-fold Pure-SFT ESM representations
# =============================================================================

class EmbeddingDataset(Dataset):
    def __init__(self, raw_ds):
        self.raw_ds = raw_ds

    def __len__(self):
        return len(self.raw_ds)

    def __getitem__(self, i):
        x = self.raw_ds[i]
        return {
            "sample_id": int(x["sample_id"]),
            "sequence": str(x["sequence"]),
            "label": int(x["label"]),
            "Run": str(x["Run"]),
        }


class EmbeddingCollator:
    def __init__(self, esm_tokenizer):
        self.tok = esm_tokenizer

    def __call__(self, batch):
        seqs = [x["sequence"] for x in batch]

        enc = self.tok(
            seqs,
            padding=True,
            truncation=False,
            return_tensors="pt",
        )

        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "sample_id": np.asarray(
                [x["sample_id"] for x in batch],
                dtype=np.int64,
            ),
            "sequence": np.asarray(seqs, dtype=object),
            "label": np.asarray(
                [x["label"] for x in batch],
                dtype=np.int64,
            ),
            "Run": np.asarray(
                [x["Run"] for x in batch],
                dtype=object,
            ),
        }


def build_outer_model(args, fold):
    qtok = AutoTokenizer.from_pretrained(
        args.qwen_path,
        trust_remote_code=True,
    )

    if qtok.pad_token is None:
        qtok.pad_token = qtok.eos_token

    neg_ids = qtok.encode("0", add_special_tokens=False)
    pos_ids = qtok.encode("1", add_special_tokens=False)

    if len(neg_ids) != 1 or len(pos_ids) != 1:
        raise RuntimeError("'0' and '1' must each be one Qwen token.")

    model = Task4Model(
        args,
        qtok,
        int(neg_ids[0]),
        int(pos_ids[0]),
    )

    ckpt = outer_model_path(args, fold)

    if not ckpt.exists():
        raise FileNotFoundError(
            f"Outer Pure-SFT checkpoint missing:\n{ckpt}"
        )

    state = torch.load(
        ckpt,
        map_location="cpu",
        weights_only=False,
    )

    model.load_state_dict(state, strict=True)

    print(f"Loaded outer Pure-SFT checkpoint:\n{ckpt}")
    return model


@torch.no_grad()
def extract_embeddings(
    esm_model,
    esm_tokenizer,
    raw_ds,
    batch_size,
    num_workers,
    device,
):
    loader = DataLoader(
        EmbeddingDataset(raw_ds),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=EmbeddingCollator(esm_tokenizer),
    )

    esm_model.eval()
    esm_model.to(device)

    reps = []
    ids_out = []
    seq_out = []
    y_out = []
    run_out = []

    for bi, batch in enumerate(loader):
        ids = batch["input_ids"].to(
            device,
            non_blocking=True,
        )
        mask = batch["attention_mask"].to(
            device,
            non_blocking=True,
        )

        out = esm_model(
            input_ids=ids,
            attention_mask=mask,
        )

        h = out.last_hidden_state.float()

        # Keep real amino-acid tokens only.
        residue_mask = mask.bool().clone()
        residue_mask[:, 0] = False  # BOS

        lengths = mask.sum(dim=1).long()
        row = torch.arange(h.shape[0], device=device)
        eos_pos = lengths - 1
        residue_mask[row, eos_pos] = False  # EOS

        w = residue_mask.unsqueeze(-1).float()

        pooled = (
            (h * w).sum(dim=1)
            / w.sum(dim=1).clamp_min(1.0)
        )

        pooled = F.normalize(
            pooled,
            p=2,
            dim=-1,
        )

        reps.append(
            pooled.cpu().numpy().astype(np.float32)
        )
        ids_out.append(batch["sample_id"])
        seq_out.extend(batch["sequence"].tolist())
        y_out.append(batch["label"])
        run_out.extend(batch["Run"].tolist())

        if bi % 20 == 0 or bi + 1 == len(loader):
            print(f"Embedding batch {bi + 1}/{len(loader)}")

    esm_model.to("cpu")

    return {
        "repr": np.concatenate(reps, axis=0),
        "sample_id": np.concatenate(ids_out, axis=0),
        "sequence": np.asarray(seq_out, dtype=object),
        "label": np.concatenate(y_out, axis=0),
        "Run": np.asarray(run_out, dtype=object),
    }


def embedding_cache_path(args, fold):
    return (
        Path(args.output_root)
        / f"fold_{fold}"
        / "outer_puresft_esm_embeddings.npz"
    )


def get_outer_embeddings(args, fold, outer_train, outer_test):
    cache = embedding_cache_path(args, fold)
    cache.parent.mkdir(parents=True, exist_ok=True)

    if cache.exists() and not args.force_rebuild_embeddings:
        z = np.load(cache, allow_pickle=True)
        data = {k: z[k] for k in z.files}

        train_ids = np.asarray(
            outer_train["sample_id"],
            dtype=np.int64,
        )
        test_ids = np.asarray(
            outer_test["sample_id"],
            dtype=np.int64,
        )

        if not np.array_equal(data["train_sample_id"], train_ids):
            raise RuntimeError("Cached TRAIN embeddings are misaligned.")
        if not np.array_equal(data["test_sample_id"], test_ids):
            raise RuntimeError("Cached TEST embeddings are misaligned.")

        print(f"Loaded embedding cache:\n{cache}")
        return data

    model = build_outer_model(args, fold)
    etok = AutoTokenizer.from_pretrained(args.esm_path)
    device = torch.device(args.device)

    tr = extract_embeddings(
        model.esm,
        etok,
        outer_train,
        args.embedding_batch_size,
        args.num_workers,
        device,
    )
    te = extract_embeddings(
        model.esm,
        etok,
        outer_test,
        args.embedding_batch_size,
        args.num_workers,
        device,
    )

    data = {
        "train_repr": tr["repr"],
        "test_repr": te["repr"],
        "train_sample_id": tr["sample_id"],
        "test_sample_id": te["sample_id"],
        "train_sequence": tr["sequence"],
        "test_sequence": te["sequence"],
        "train_label": tr["label"],
        "test_label": te["label"],
        "train_Run": tr["Run"],
        "test_Run": te["Run"],
    }

    np.savez_compressed(cache, **data)
    print(f"Saved embedding cache:\n{cache}")

    del model
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return data


# =============================================================================
# 6. Exact retrieval + E0/E1/E2/E3 local posteriors
# =============================================================================

def exact_sequence_map(train_sequences):
    d = defaultdict(list)

    for i, s in enumerate(train_sequences):
        d[str(s)].append(i)

    return d


@torch.no_grad()
def retrieve_all_evidence(
    train_repr,
    query_repr,
    train_sequences,
    query_sequences,
    train_labels,
    train_runs,
    train_oof_prob,
    seq_k,
    run_k,
    temperature,
    query_batch_size,
    device,
):
    """
    Computes sequence-level and genuinely Run-balanced evidence from the SAME
    all-sequence cosine matrix.

    Sequence branch:
        top seq_k individual sequences.

    Run branch:
        similarity is first reduced to one max-similarity score per Run;
        top run_k unique Runs are selected;
        each selected Run receives one outer softmax weight.

    For p_base_run, within each Run we compute a similarity-weighted expectation
    of nested OOF Pure-SFT probabilities using ALL eligible sequences from that
    Run, then combine those Run expectations with one weight per Run.
    """
    train_repr = np.asarray(train_repr, dtype=np.float32)
    query_repr = np.asarray(query_repr, dtype=np.float32)
    train_labels = np.asarray(train_labels, dtype=np.int64)
    train_oof_prob = np.asarray(train_oof_prob, dtype=np.float64)
    train_runs = np.asarray([str(x) for x in train_runs], dtype=object)

    if len(train_repr) != len(train_labels):
        raise RuntimeError("TRAIN representation/label length mismatch.")
    if len(train_repr) != len(train_oof_prob):
        raise RuntimeError("TRAIN representation/OOF length mismatch.")

    n_train = len(train_repr)

    if seq_k >= n_train:
        raise ValueError("seq_k must be smaller than TRAIN size.")

    unique_runs = sorted(set(train_runs.tolist()))
    run_to_id = {r: i for i, r in enumerate(unique_runs)}
    n_runs = len(unique_runs)

    if run_k > n_runs:
        raise ValueError(
            f"run_k={run_k} exceeds number of TRAIN Runs={n_runs}"
        )

    run_labels = np.empty(n_runs, dtype=np.int64)

    for r, rid in run_to_id.items():
        vals = np.unique(train_labels[train_runs == r])

        if len(vals) != 1:
            raise RuntimeError(
                f"Run {r} has inconsistent labels: {vals.tolist()}"
            )

        run_labels[rid] = int(vals[0])

    train_run_id = np.asarray(
        [run_to_id[r] for r in train_runs],
        dtype=np.int64,
    )

    train_t = torch.from_numpy(train_repr).to(
        device=device,
        dtype=torch.float32,
    )

    label_t = torch.from_numpy(
        train_labels.astype(np.float32)
    ).to(device)

    oof_t = torch.from_numpy(
        train_oof_prob.astype(np.float32)
    ).to(device)

    run_id_t = torch.from_numpy(train_run_id).to(
        device=device,
        dtype=torch.long,
    )

    run_label_t = torch.from_numpy(
        run_labels.astype(np.float32)
    ).to(device)

    exact_map = exact_sequence_map(train_sequences)

    out = {
        "seq_p_label": [],
        "seq_p_base": [],
        "run_p_label": [],
        "run_p_base": [],
        "top1_similarity": [],
        "seq_neighbor_idx": [],
        "seq_neighbor_sim": [],
        "seq_neighbor_weight": [],
        "top_run_id": [],
        "top_run_sim": [],
        "top_run_weight": [],
        "run_effective_count": [],
    }

    T = float(temperature)

    for start in range(0, len(query_repr), query_batch_size):
        end = min(
            start + query_batch_size,
            len(query_repr),
        )

        q = torch.from_numpy(
            query_repr[start:end]
        ).to(
            device=device,
            dtype=torch.float32,
        )

        sim = q @ train_t.T
        B = sim.shape[0]

        # Exact-sequence exclusion.
        for local_i, seq in enumerate(query_sequences[start:end]):
            hits = exact_map.get(str(seq))

            if hits:
                idx = torch.as_tensor(
                    hits,
                    dtype=torch.long,
                    device=device,
                )
                sim[local_i, idx] = -float("inf")

        # ---------------------------------------------------------------------
        # Sequence KNN: E0 / E2 inputs
        # ---------------------------------------------------------------------
        top_sim, top_idx = torch.topk(
            sim,
            k=seq_k,
            dim=1,
            largest=True,
            sorted=True,
        )

        if torch.isinf(top_sim).any():
            raise RuntimeError(
                "Insufficient non-identical sequence neighbors."
            )

        seq_w = torch.softmax(top_sim / T, dim=1)

        seq_y = label_t[top_idx]
        seq_base = oof_t[top_idx]

        seq_p_label = torch.sum(seq_w * seq_y, dim=1)
        seq_p_base = torch.sum(seq_w * seq_base, dim=1)

        # ---------------------------------------------------------------------
        # Run-balanced retrieval: E1 / E3 inputs
        #
        # run_max[b,r] = best sequence similarity in Run r
        # ---------------------------------------------------------------------
        ridx = run_id_t.unsqueeze(0).expand(B, -1)

        run_max = torch.full(
            (B, n_runs),
            -float("inf"),
            dtype=torch.float32,
            device=device,
        )

        run_max.scatter_reduce_(
            dim=1,
            index=ridx,
            src=sim,
            reduce="amax",
            include_self=True,
        )

        top_run_sim, top_run_id = torch.topk(
            run_max,
            k=run_k,
            dim=1,
            largest=True,
            sorted=True,
        )

        if torch.isinf(top_run_sim).any():
            raise RuntimeError(
                "Insufficient eligible unique Runs after exact exclusion."
            )

        # Within-Run softmax of sequence similarities.
        #
        # max for each sequence's own Run:
        seq_run_max = torch.gather(
            run_max,
            dim=1,
            index=ridx,
        )

        finite = torch.isfinite(sim) & torch.isfinite(seq_run_max)

        centered = torch.zeros_like(sim)
        centered[finite] = (
            sim[finite] - seq_run_max[finite]
        ) / T

        kernel = torch.zeros_like(sim)
        kernel[finite] = torch.exp(
            torch.clamp(
                centered[finite],
                min=-80.0,
                max=0.0,
            )
        )

        run_den = torch.zeros(
            (B, n_runs),
            dtype=torch.float32,
            device=device,
        )
        run_num_base = torch.zeros_like(run_den)

        run_den.scatter_add_(
            dim=1,
            index=ridx,
            src=kernel,
        )

        run_num_base.scatter_add_(
            dim=1,
            index=ridx,
            src=kernel * oof_t.unsqueeze(0),
        )

        run_base = run_num_base / run_den.clamp_min(1e-12)

        selected_base = torch.gather(
            run_base,
            dim=1,
            index=top_run_id,
        )

        selected_label = run_label_t[top_run_id]

        run_w = torch.softmax(
            top_run_sim / T,
            dim=1,
        )

        run_p_label = torch.sum(
            run_w * selected_label,
            dim=1,
        )

        run_p_base = torch.sum(
            run_w * selected_base,
            dim=1,
        )

        effective_runs = 1.0 / torch.sum(
            run_w * run_w,
            dim=1,
        ).clamp_min(1e-12)

        out["seq_p_label"].append(
            seq_p_label.cpu().numpy()
        )
        out["seq_p_base"].append(
            seq_p_base.cpu().numpy()
        )
        out["run_p_label"].append(
            run_p_label.cpu().numpy()
        )
        out["run_p_base"].append(
            run_p_base.cpu().numpy()
        )
        out["top1_similarity"].append(
            top_sim[:, 0].cpu().numpy()
        )
        out["seq_neighbor_idx"].append(
            top_idx.cpu().numpy().astype(np.int64)
        )
        out["seq_neighbor_sim"].append(
            top_sim.cpu().numpy().astype(np.float32)
        )
        out["seq_neighbor_weight"].append(
            seq_w.cpu().numpy().astype(np.float32)
        )
        out["top_run_id"].append(
            top_run_id.cpu().numpy().astype(np.int64)
        )
        out["top_run_sim"].append(
            top_run_sim.cpu().numpy().astype(np.float32)
        )
        out["top_run_weight"].append(
            run_w.cpu().numpy().astype(np.float32)
        )
        out["run_effective_count"].append(
            effective_runs.cpu().numpy()
        )

        print(
            f"Retrieval queries {start}:{end}/{len(query_repr)}"
        )

    del train_t
    del label_t
    del oof_t
    del run_id_t
    del run_label_t

    for k in list(out.keys()):
        out[k] = np.concatenate(out[k], axis=0)

    out["unique_runs"] = np.asarray(unique_runs, dtype=object)
    out["run_labels"] = run_labels

    return out


# =============================================================================
# 7. Existing outer predictions + nested OOF alignment
# =============================================================================

def load_outer_predictions(args, fold, outer_test):
    path = outer_prediction_path(args, fold)

    if not path.exists():
        raise FileNotFoundError(
            f"Outer Pure-SFT predictions missing:\n{path}"
        )

    df = pd.read_csv(path)

    required = {
        "sample_id",
        "Run",
        "sequence",
        "label",
        "logit",
        "probability",
    }

    missing = required - set(df.columns)

    if missing:
        raise RuntimeError(
            f"{path} missing columns: {sorted(missing)}"
        )

    raw_ids = np.asarray(
        outer_test["sample_id"],
        dtype=np.int64,
    )
    raw_runs = np.asarray(
        [str(x) for x in outer_test["Run"]],
        dtype=object,
    )
    raw_seq = np.asarray(
        [str(x) for x in outer_test["sequence"]],
        dtype=object,
    )
    raw_y = np.asarray(
        outer_test["label"],
        dtype=np.int64,
    )

    if not np.array_equal(
        df["sample_id"].to_numpy(dtype=np.int64),
        raw_ids,
    ):
        raise RuntimeError("Outer prediction sample_id mismatch.")

    if not np.array_equal(
        df["Run"].astype(str).to_numpy(dtype=object),
        raw_runs,
    ):
        raise RuntimeError("Outer prediction Run mismatch.")

    if not np.array_equal(
        df["sequence"].astype(str).to_numpy(dtype=object),
        raw_seq,
    ):
        raise RuntimeError("Outer prediction sequence mismatch.")

    if not np.array_equal(
        df["label"].to_numpy(dtype=np.int64),
        raw_y,
    ):
        raise RuntimeError("Outer prediction label mismatch.")

    z = df["logit"].to_numpy(dtype=np.float64)
    p = df["probability"].to_numpy(dtype=np.float64)

    d = float(np.max(np.abs(sigmoid_np(z) - p)))

    if d > 1e-5:
        raise RuntimeError(
            f"Outer probability/logit reconstruction failed: maxdiff={d}"
        )

    return df, z, p, raw_y


def load_oof_memory(args, fold, outer_train):
    path = (
        Path(args.nested_result_root)
        / f"outer_{fold}"
        / "oof_train_predictions.csv"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Honest OOF memory is missing:\n{path}\n"
            f"Run --stage prepare_oof --outer_fold {fold} first."
        )

    df = pd.read_csv(path)

    ids = np.asarray(
        outer_train["sample_id"],
        dtype=np.int64,
    )

    if not np.array_equal(
        df["sample_id"].to_numpy(dtype=np.int64),
        ids,
    ):
        raise RuntimeError("Nested OOF memory sample order mismatch.")

    if not np.array_equal(
        df["label"].to_numpy(dtype=np.int64),
        np.asarray(outer_train["label"], dtype=np.int64),
    ):
        raise RuntimeError("Nested OOF memory label mismatch.")

    return df, df["probability"].to_numpy(dtype=np.float64)


# =============================================================================
# 8. Evidence diagnostics
# =============================================================================

def evidence_diagnostics(
    y,
    z_base,
    p_base,
    evidence,
    base_threshold,
):
    y = np.asarray(y, dtype=np.int64)
    z_base = np.asarray(z_base, dtype=np.float64)
    p_base = np.asarray(p_base, dtype=np.float64)
    e = np.asarray(evidence, dtype=np.float64)

    probability_residual = y.astype(np.float64) - p_base

    base_pred = (
        p_base >= float(base_threshold)
    ).astype(np.int64)

    wrong = base_pred != y

    if np.any(wrong):
        desired_direction = np.where(
            y[wrong] == 1,
            1.0,
            -1.0,
        )

        error_direction_accuracy = float(
            np.mean(
                np.sign(e[wrong])
                == desired_direction
            )
        )

        mean_signed_correction = float(
            np.mean(
                desired_direction * e[wrong]
            )
        )
    else:
        error_direction_accuracy = np.nan
        mean_signed_correction = np.nan

    return {
        "spearman_evidence_vs_base_logit": safe_spearman(
            e,
            z_base,
        ),
        "spearman_evidence_vs_probability_residual": safe_spearman(
            e,
            probability_residual,
        ),
        "mean_evidence": float(np.mean(e)),
        "mean_abs_evidence": float(np.mean(np.abs(e))),
        "std_evidence": float(np.std(e, ddof=1)),
        "base_error_fraction": float(np.mean(wrong)),
        "base_error_direction_accuracy": error_direction_accuracy,
        "mean_signed_evidence_on_base_errors": mean_signed_correction,
    }


# =============================================================================
# 9. One outer-fold diagnostic
# =============================================================================

def diagnostic_outer_fold(args, fold):
    set_all_seeds(SEED + fold)

    print("\n" + "=" * 118)
    print(f"TASK4 RESIDUAL-RETRIEVAL DIAGNOSTIC v1 | OUTER FOLD {fold}")
    print("=" * 118)
    print(f"sequence K          : {args.seq_k}")
    print(f"Run K               : {args.run_k}")
    print(f"temperature         : {args.temperature}")
    print(f"fixed alpha         : {args.alpha}")
    print("outer-test tuning   : NONE")
    print("exact sequence      : excluded")
    print("memory probabilities: nested OOF only")
    print("=" * 118)

    ds = load_from_disk(str(outer_data_path(args, fold)))
    outer_train = ds["train"]
    outer_test = ds["test"]

    oof_df, train_oof_prob = load_oof_memory(
        args,
        fold,
        outer_train,
    )

    base_df, z_base, p_base, y_test = load_outer_predictions(
        args,
        fold,
        outer_test,
    )

    emb = get_outer_embeddings(
        args,
        fold,
        outer_train,
        outer_test,
    )

    train_labels = np.asarray(
        outer_train["label"],
        dtype=np.int64,
    )
    train_runs = np.asarray(
        [str(x) for x in outer_train["Run"]],
        dtype=object,
    )
    train_sequences = np.asarray(
        [str(x) for x in outer_train["sequence"]],
        dtype=object,
    )
    test_sequences = np.asarray(
        [str(x) for x in outer_test["sequence"]],
        dtype=object,
    )

    if not np.array_equal(
        emb["train_label"].astype(np.int64),
        train_labels,
    ):
        raise RuntimeError("TRAIN embedding-label mismatch.")

    if not np.array_equal(
        emb["test_label"].astype(np.int64),
        y_test,
    ):
        raise RuntimeError("TEST embedding-label mismatch.")

    retrieval = retrieve_all_evidence(
        train_repr=emb["train_repr"],
        query_repr=emb["test_repr"],
        train_sequences=train_sequences,
        query_sequences=test_sequences,
        train_labels=train_labels,
        train_runs=train_runs,
        train_oof_prob=train_oof_prob,
        seq_k=args.seq_k,
        run_k=args.run_k,
        temperature=args.temperature,
        query_batch_size=args.retrieval_query_batch_size,
        device=torch.device(args.device),
    )

    pi_sequence = float(np.mean(train_labels))
    pi_run = float(np.mean(retrieval["run_labels"]))

    seq_p_label = np.asarray(
        retrieval["seq_p_label"],
        dtype=np.float64,
    )
    seq_p_base = np.asarray(
        retrieval["seq_p_base"],
        dtype=np.float64,
    )
    run_p_label = np.asarray(
        retrieval["run_p_label"],
        dtype=np.float64,
    )
    run_p_base = np.asarray(
        retrieval["run_p_base"],
        dtype=np.float64,
    )

    evidence = {
        "E0_vanilla_label": (
            logit_np(seq_p_label)
            - logit_np(pi_sequence)
        ),
        "E1_runbalanced_label": (
            logit_np(run_p_label)
            - logit_np(pi_run)
        ),
        "E2_vanilla_residual": (
            logit_np(seq_p_label)
            - logit_np(seq_p_base)
        ),
        "E3_runbalanced_residual": (
            logit_np(run_p_label)
            - logit_np(run_p_base)
        ),
    }

    # This threshold is benchmark-style: selected from the same outer
    # evaluation split, but once selected from Pure-SFT it is frozen for
    # every retrieval correction. AUC/PR remain the primary diagnostics.
    base_thr = youden_threshold(y_test, p_base)

    probability = {
        "PureSFT": p_base,
    }

    for name, e in evidence.items():
        probability[name] = sigmoid_np(
            z_base + float(args.alpha) * e
        )

    metrics = {
        "PureSFT": full_metrics(
            y_test,
            p_base,
            base_threshold=base_thr,
        )
    }

    for name in evidence:
        metrics[name] = full_metrics(
            y_test,
            probability[name],
            base_threshold=base_thr,
        )

    comparison_metrics = [
        "AUC",
        "PR_AUC",
        "MCC_BaseThr",
        "F1_BaseThr",
        "MCC_Youden",
        "F1_Youden",
        "MCC_05",
        "F1_05",
    ]

    deltas = {}

    for name in evidence:
        deltas[name] = {
            metric: float(
                metrics[name][metric]
                - metrics["PureSFT"][metric]
            )
            for metric in comparison_metrics
        }

    diagnostics = {
        name: evidence_diagnostics(
            y_test,
            z_base,
            p_base,
            e,
            base_thr,
        )
        for name, e in evidence.items()
    }

    outdir = Path(args.output_root) / f"fold_{fold}"
    outdir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # Per-query output
    # -------------------------------------------------------------------------
    pred = base_df.copy()

    pred["pure_sft_logit"] = z_base
    pred["pure_sft_probability"] = p_base
    pred["seq_local_label_probability"] = seq_p_label
    pred["seq_local_oof_base_probability"] = seq_p_base
    pred["run_local_label_probability"] = run_p_label
    pred["run_local_oof_base_probability"] = run_p_base
    pred["top1_similarity"] = retrieval["top1_similarity"]
    pred["run_effective_neighbor_count"] = retrieval["run_effective_count"]

    for name, e in evidence.items():
        pred[f"{name}_evidence"] = e
        pred[f"{name}_probability"] = probability[name]

    pred.to_csv(
        outdir / "test_predictions_all_methods.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Compact sequence-neighbor audit
    # -------------------------------------------------------------------------
    train_ids = np.asarray(
        outer_train["sample_id"],
        dtype=np.int64,
    )

    neighbor_rows = []

    for q in range(len(outer_test)):
        for rank in range(args.seq_k):
            i = int(retrieval["seq_neighbor_idx"][q, rank])

            neighbor_rows.append(
                {
                    "query_sample_id": int(outer_test[q]["sample_id"]),
                    "query_Run": str(outer_test[q]["Run"]),
                    "rank": int(rank + 1),
                    "neighbor_sample_id": int(train_ids[i]),
                    "neighbor_Run": str(train_runs[i]),
                    "neighbor_label": int(train_labels[i]),
                    "neighbor_oof_probability": float(train_oof_prob[i]),
                    "cosine_similarity": float(
                        retrieval["seq_neighbor_sim"][q, rank]
                    ),
                    "normalized_weight": float(
                        retrieval["seq_neighbor_weight"][q, rank]
                    ),
                }
            )

    pd.DataFrame(neighbor_rows).to_csv(
        outdir / "topk_neighbor_audit.csv.gz",
        index=False,
        compression="gzip",
    )

    # -------------------------------------------------------------------------
    # Compact Run-neighbor audit
    # -------------------------------------------------------------------------
    unique_runs = retrieval["unique_runs"]
    run_labels = retrieval["run_labels"]

    run_rows = []

    for q in range(len(outer_test)):
        for rank in range(args.run_k):
            rid = int(retrieval["top_run_id"][q, rank])

            run_rows.append(
                {
                    "query_sample_id": int(outer_test[q]["sample_id"]),
                    "query_Run": str(outer_test[q]["Run"]),
                    "rank": int(rank + 1),
                    "neighbor_Run": str(unique_runs[rid]),
                    "neighbor_Run_label": int(run_labels[rid]),
                    "Run_similarity": float(
                        retrieval["top_run_sim"][q, rank]
                    ),
                    "Run_weight": float(
                        retrieval["top_run_weight"][q, rank]
                    ),
                }
            )

    pd.DataFrame(run_rows).to_csv(
        outdir / "toprun_audit.csv.gz",
        index=False,
        compression="gzip",
    )

    result = {
        "version": "task4_residual_retrieval_diagnostic_v1",
        "outer_fold": int(fold),
        "protocol": {
            "outer_test_tuning": False,
            "outer_test_used_to_build_oof_memory": False,
            "nested_crossfit_folds": int(args.crossfit_folds),
            "retrieval_representation": (
                "outer-fold Pure-SFT fine-tuned ESM; contextual non-special "
                "residue mean; L2-normalized"
            ),
            "exact_sequence_matches_excluded": True,
            "seq_k": int(args.seq_k),
            "run_k": int(args.run_k),
            "temperature": float(args.temperature),
            "alpha": float(args.alpha),
            "fusion": "z_final = z_PureSFT + alpha * evidence",
        },
        "priors": {
            "sequence_positive_prior": pi_sequence,
            "run_positive_prior": pi_run,
        },
        "metrics": metrics,
        "deltas_vs_puresft": deltas,
        "evidence_diagnostics": diagnostics,
        "retrieval_diagnostics": {
            "mean_top1_similarity": float(
                np.mean(retrieval["top1_similarity"])
            ),
            "median_top1_similarity": float(
                np.median(retrieval["top1_similarity"])
            ),
            "mean_run_effective_neighbor_count": float(
                np.mean(retrieval["run_effective_count"])
            ),
            "mean_abs_E0": float(
                np.mean(np.abs(evidence["E0_vanilla_label"]))
            ),
            "mean_abs_E1": float(
                np.mean(np.abs(evidence["E1_runbalanced_label"]))
            ),
            "mean_abs_E2": float(
                np.mean(np.abs(evidence["E2_vanilla_residual"]))
            ),
            "mean_abs_E3": float(
                np.mean(np.abs(evidence["E3_runbalanced_residual"]))
            ),
        },
        "oof_memory": {
            "n_sequences": int(len(oof_df)),
            "mean_oof_probability": float(np.mean(train_oof_prob)),
            "oof_auc_vs_inherited_labels": float(
                roc_auc_score(
                    np.asarray(outer_train["label"], dtype=np.int64),
                    train_oof_prob,
                )
            ),
        },
    }

    dump_json(
        result,
        outdir / "metrics.json",
    )

    # -------------------------------------------------------------------------
    # Console
    # -------------------------------------------------------------------------
    print("\n" + "-" * 118)
    print("OUTER-TEST RESULTS")
    print("-" * 118)
    print(
        f"{'method':29s} "
        f"{'AUC':>9s} {'PR':>9s} "
        f"{'MCC@Base':>10s} {'F1@Base':>10s} "
        f"{'dAUC':>9s} {'dMCC':>9s} {'dF1':>9s}"
    )

    method_order = [
        "PureSFT",
        "E0_vanilla_label",
        "E1_runbalanced_label",
        "E2_vanilla_residual",
        "E3_runbalanced_residual",
    ]

    for name in method_order:
        m = metrics[name]

        if name == "PureSFT":
            da = dm = df = 0.0
        else:
            da = deltas[name]["AUC"]
            dm = deltas[name]["MCC_BaseThr"]
            df = deltas[name]["F1_BaseThr"]

        print(
            f"{name:29s} "
            f"{m['AUC']:9.6f} {m['PR_AUC']:9.6f} "
            f"{m['MCC_BaseThr']:10.6f} {m['F1_BaseThr']:10.6f} "
            f"{da:+9.6f} {dm:+9.6f} {df:+9.6f}"
        )

    print("-" * 118)
    print("EVIDENCE DIAGNOSTICS")

    for name in evidence:
        d = diagnostics[name]

        print(
            f"{name:29s} "
            f"rho(e,z0)={d['spearman_evidence_vs_base_logit']:+.4f} | "
            f"rho(e,y-p0)={d['spearman_evidence_vs_probability_residual']:+.4f} | "
            f"error-dir={d['base_error_direction_accuracy']:.4f}"
        )

    print("-" * 118)

    return result


# =============================================================================
# 10. Ten-fold aggregation
# =============================================================================

def aggregate_all(args):
    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)

    method_order = [
        "PureSFT",
        "E0_vanilla_label",
        "E1_runbalanced_label",
        "E2_vanilla_residual",
        "E3_runbalanced_residual",
    ]

    rows = []
    diagnostic_rows = []

    for fold in range(10):
        path = root / f"fold_{fold}" / "metrics.json"

        if not path.exists():
            raise FileNotFoundError(
                f"Cannot make 10-fold summary; missing:\n{path}"
            )

        with open(path, "r", encoding="utf-8") as f:
            result = json.load(f)

        for method in method_order:
            row = {
                "fold": int(fold),
                "method": method,
                **result["metrics"][method],
            }

            if method != "PureSFT":
                for metric, value in result[
                    "deltas_vs_puresft"
                ][method].items():
                    row[f"delta_{metric}"] = float(value)

            rows.append(row)

        for method, d in result["evidence_diagnostics"].items():
            diagnostic_rows.append(
                {
                    "fold": int(fold),
                    "method": method,
                    **d,
                }
            )

    per_fold = pd.DataFrame(rows)
    diagnostics_df = pd.DataFrame(diagnostic_rows)

    per_fold.to_csv(
        root / "per_fold_metrics.csv",
        index=False,
    )
    diagnostics_df.to_csv(
        root / "per_fold_evidence_diagnostics.csv",
        index=False,
    )

    metric_names = [
        "AUC",
        "PR_AUC",
        "MCC_BaseThr",
        "F1_BaseThr",
        "MCC_Youden",
        "F1_Youden",
        "MCC_05",
        "F1_05",
    ]

    summary_rows = []

    for method in method_order:
        sub = (
            per_fold[per_fold["method"] == method]
            .sort_values("fold")
        )

        for metric in metric_names:
            x = sub[metric].to_numpy(dtype=np.float64)

            summary_rows.append(
                {
                    "method": method,
                    "metric": metric,
                    "mean": float(np.mean(x)),
                    "std_sample": float(np.std(x, ddof=1)),
                    "min": float(np.min(x)),
                    "max": float(np.max(x)),
                    "n_folds": int(len(x)),
                }
            )

    summary = pd.DataFrame(summary_rows)

    summary.to_csv(
        root / "summary_10fold.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Paired fold deltas
    # -------------------------------------------------------------------------
    base = (
        per_fold[per_fold["method"] == "PureSFT"]
        .sort_values("fold")
        .reset_index(drop=True)
    )

    delta_rows = []

    for method in method_order[1:]:
        cur = (
            per_fold[per_fold["method"] == method]
            .sort_values("fold")
            .reset_index(drop=True)
        )

        if cur["fold"].tolist() != base["fold"].tolist():
            raise RuntimeError(
                f"Cross-fold alignment failure for {method}"
            )

        for metric in metric_names:
            d = (
                cur[metric].to_numpy(dtype=np.float64)
                - base[metric].to_numpy(dtype=np.float64)
            )

            delta_rows.append(
                {
                    "method": method,
                    "metric": metric,
                    "mean_delta": float(np.mean(d)),
                    "std_delta": float(np.std(d, ddof=1)),
                    "positive_folds": int(np.sum(d > 0)),
                    "negative_folds": int(np.sum(d < 0)),
                    "zero_folds": int(np.sum(d == 0)),
                    "fold_deltas": json.dumps(
                        [float(x) for x in d.tolist()]
                    ),
                }
            )

    delta_df = pd.DataFrame(delta_rows)

    delta_df.to_csv(
        root / "paired_deltas_vs_puresft.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Evidence diagnostic summary
    # -------------------------------------------------------------------------
    diag_summary_rows = []

    diagnostic_names = [
        "spearman_evidence_vs_base_logit",
        "spearman_evidence_vs_probability_residual",
        "mean_abs_evidence",
        "base_error_direction_accuracy",
        "mean_signed_evidence_on_base_errors",
    ]

    for method, g in diagnostics_df.groupby("method", sort=False):
        for name in diagnostic_names:
            x = g[name].to_numpy(dtype=np.float64)
            x = x[np.isfinite(x)]

            diag_summary_rows.append(
                {
                    "method": method,
                    "diagnostic": name,
                    "mean": (
                        float(np.mean(x))
                        if len(x)
                        else np.nan
                    ),
                    "std_sample": (
                        float(np.std(x, ddof=1))
                        if len(x) > 1
                        else 0.0
                    ),
                    "n_folds": int(len(x)),
                }
            )

    pd.DataFrame(diag_summary_rows).to_csv(
        root / "evidence_diagnostic_summary.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Predeclared E3 GO / NO-GO heuristic
    # -------------------------------------------------------------------------
    e3 = (
        delta_df[
            delta_df["method"]
            == "E3_runbalanced_residual"
        ]
        .set_index("metric")
    )

    auc_gain = float(e3.loc["AUC", "mean_delta"])
    auc_pos = int(e3.loc["AUC", "positive_folds"])

    mcc_gain = float(e3.loc["MCC_BaseThr", "mean_delta"])
    mcc_pos = int(e3.loc["MCC_BaseThr", "positive_folds"])

    f1_gain = float(e3.loc["F1_BaseThr", "mean_delta"])
    f1_pos = int(e3.loc["F1_BaseThr", "positive_folds"])

    auc_pass = (
        auc_gain >= float(args.go_auc_gain)
        and auc_pos >= int(args.go_auc_positive_folds)
    )

    mcc_pass = (
        mcc_gain >= float(args.go_threshold_gain)
        and mcc_pos >= int(args.go_threshold_positive_folds)
    )

    f1_pass = (
        f1_gain >= float(args.go_threshold_gain)
        and f1_pos >= int(args.go_threshold_positive_folds)
    )

    go_no_go = {
        "heuristic_only_not_a_significance_test": True,
        "primary_method": "E3_runbalanced_residual",
        "criteria": {
            "AUC": {
                "required_mean_gain": float(args.go_auc_gain),
                "required_positive_folds": int(
                    args.go_auc_positive_folds
                ),
                "observed_mean_gain": auc_gain,
                "observed_positive_folds": auc_pos,
                "pass": bool(auc_pass),
            },
            "MCC_at_frozen_PureSFT_threshold": {
                "required_mean_gain": float(args.go_threshold_gain),
                "required_positive_folds": int(
                    args.go_threshold_positive_folds
                ),
                "observed_mean_gain": mcc_gain,
                "observed_positive_folds": mcc_pos,
                "pass": bool(mcc_pass),
            },
            "F1_at_frozen_PureSFT_threshold": {
                "required_mean_gain": float(args.go_threshold_gain),
                "required_positive_folds": int(
                    args.go_threshold_positive_folds
                ),
                "observed_mean_gain": f1_gain,
                "observed_positive_folds": f1_pos,
                "pass": bool(f1_pass),
            },
        },
        "GO_for_next_ICL_stage": bool(
            auc_pass or mcc_pass or f1_pass
        ),
        "interpretation": (
            "GO means E3 passed at least one predeclared effect-size/"
            "consistency heuristic. It is not a statistical-significance claim. "
            "NO-GO means do not train a new ICL model before changing the "
            "retrieval/evidence representation."
        ),
    }

    dump_json(
        go_no_go,
        root / "go_no_go.json",
    )

    # -------------------------------------------------------------------------
    # Console
    # -------------------------------------------------------------------------
    print("\n" + "=" * 118)
    print("TASK4 RESIDUAL-RETRIEVAL DIAGNOSTIC v1 — 10-FOLD SUMMARY")
    print("=" * 118)

    for method in method_order:
        sub = (
            summary[summary["method"] == method]
            .set_index("metric")
        )

        print(f"\n{method}")

        for metric in [
            "AUC",
            "PR_AUC",
            "MCC_BaseThr",
            "F1_BaseThr",
        ]:
            rr = sub.loc[metric]

            print(
                f"  {metric:<12s}: "
                f"{rr['mean']:.6f} ± {rr['std_sample']:.6f}"
            )

    print("\nPAIRED GAINS VS PureSFT")

    for method in method_order[1:]:
        sub = (
            delta_df[delta_df["method"] == method]
            .set_index("metric")
        )

        print(f"\n{method}")

        for metric in [
            "AUC",
            "PR_AUC",
            "MCC_BaseThr",
            "F1_BaseThr",
        ]:
            rr = sub.loc[metric]

            print(
                f"  {metric:<12s}: "
                f"{rr['mean_delta']:+.6f} ± {rr['std_delta']:.6f} | "
                f"positive={int(rr['positive_folds'])}/10"
            )

    print("\nPREDECLARED E3 GO / NO-GO")
    print(json.dumps(go_no_go, indent=2, ensure_ascii=False))
    print("=" * 118)


# =============================================================================
# 11. Main
# =============================================================================

def main():
    args = parse_args()

    if args.outer_fold == -1:
        outer_folds = list(range(10))
    else:
        if not 0 <= args.outer_fold <= 9:
            raise ValueError("--outer_fold must be -1 or 0..9")
        outer_folds = [args.outer_fold]

    if args.crossfit_folds < 2:
        raise ValueError("--crossfit_folds must be >=2")

    if not 0.0 < args.inner_val_fraction < 0.5:
        raise ValueError("--inner_val_fraction must be in (0,0.5)")

    if args.seq_k <= 0 or args.run_k <= 0:
        raise ValueError("--seq_k and --run_k must be >0")

    if args.temperature <= 0:
        raise ValueError("--temperature must be >0")

    print("=" * 118)
    print("TASK4 RESIDUAL-RETRIEVAL DIAGNOSTIC v1")
    print("=" * 118)
    print(f"stage              : {args.stage}")
    print(f"outer folds        : {outer_folds}")
    print(f"nested crossfit    : {args.crossfit_folds}")
    print(f"nested GPUs        : {parse_devices(args.devices)}")
    print(f"sequence K         : {args.seq_k}")
    print(f"Run K              : {args.run_k}")
    print(f"temperature        : {args.temperature}")
    print(f"fixed alpha        : {args.alpha}")
    print("outer-test tuning  : NONE")
    print("=" * 118)

    if args.stage in {"prepare_oof", "all"}:
        for fold in outer_folds:
            prepare_oof_for_outer_fold(
                args,
                fold,
            )

    if args.stage in {"diagnostic", "all"}:
        for fold in outer_folds:
            diagnostic_outer_fold(
                args,
                fold,
            )

        if args.outer_fold == -1:
            aggregate_all(args)

    print("\nDONE")


if __name__ == "__main__":
    main()
