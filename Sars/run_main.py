#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Evaluate the final Same-Run ICL pipeline for SARS-CoV-2 status prediction.

The script loads the trained K=2 Same-Run context consumer, performs
sequence-level prediction, and aggregates sequence probabilities within
each profile using a 5% trimmed mean.
"""

from __future__ import annotations

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import gc
import json
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_from_disk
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

# Reuse the exact tested context implementation.
from icl_core import (
    SEED,
    Task4PureModel,
    RepertoireEpisodeDataset,
    RepertoireEpisodeCollator,
    RepertoireContextICLModel,
    get_tokenizers,
    infer_episode_dataset,
    strip_module_prefix,
    set_all_seeds,
)

K = 2


# =============================================================================
# 1. CLI
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Task4 zero-training Run-level postprocess for RAG and K=2 ICL"
    )

    p.add_argument(
        "--stage",
        choices=["rag", "icl", "all", "aggregate"],
        default="all",
    )
    p.add_argument("--devices", type=str, default="0,1,2,3")
    p.add_argument("--worker_fold", type=int, default=-1, help=argparse.SUPPRESS)
    p.add_argument("--device", type=str, default="cuda:0")

    p.add_argument(
        "--project_results_root",
        type=str,
        default="/HARD-DRIVE/GPJ/drugDiscovery/sars/results",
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
        "--pure_result_root",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/results/"
            "sars_pure_sft_seed888"
        ),
    )

    # Existing final K=2 models.
    p.add_argument(
        "--icl_model_root",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/trained_models/"
            "task4_repertoire_context_icl_k2_outer10_final_v1_seed888"
        ),
    )

    # RAG can be passed explicitly.  If omitted, safely auto-discover.
    p.add_argument("--rag_root", type=str, default=None)
    p.add_argument(
        "--rag_sequence_filename",
        type=str,
        default="sequence_predictions_rag.csv",
    )
    p.add_argument(
        "--rag_probability_col",
        type=str,
        default="rag_probability",
    )
    p.add_argument(
        "--rag_base_match_tolerance",
        type=float,
        default=1e-5,
    )

    p.add_argument(
        "--output_root",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/results/"
            "task4_runlevel_postprocess_v1_seed888"
        ),
    )

    # Historical profile aggregation.
    p.add_argument("--trim_fraction", type=float, default=0.05)

    # Strict ICL inference.
    p.add_argument("--min_run_size", type=int, default=9)
    p.add_argument("--context_repeats", type=int, default=20)
    p.add_argument("--infer_batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=4)

    # Model-constructor compatibility.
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
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/trained_models/pretrained/"
            "stage1_projector_weights.pt"
        ),
    )
    p.add_argument("--esm_strategy", type=str, default="lora")
    p.add_argument("--qwen_strategy", type=str, default="lora")
    p.add_argument("--projector_lr", type=float, default=1e-4)
    p.add_argument("--esm_lr", type=float, default=5e-5)

    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


# =============================================================================
# 2. Metrics / aggregation
# =============================================================================

def dump_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=True)


def sigmoid_np(z):
    z = np.asarray(z, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def trimmed_mean(values, trim_fraction):
    x = np.sort(np.asarray(values, dtype=np.float64))
    n = len(x)
    if n == 0:
        return np.nan

    k = int(math.floor(n * float(trim_fraction)))
    if k == 0 or 2 * k >= n:
        return float(np.mean(x))

    return float(np.mean(x[k:n-k]))


def calculate_metrics(y_true, probs):
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)

    if len(np.unique(y_true)) != 2:
        raise RuntimeError("Both Run-level classes are required.")

    auc = float(roc_auc_score(y_true, probs))
    pr_auc = float(average_precision_score(y_true, probs))

    fpr, tpr, thresholds = roc_curve(y_true, probs)
    finite = np.isfinite(thresholds)
    fpr = fpr[finite]
    tpr = tpr[finite]
    thresholds = thresholds[finite]

    if len(thresholds) == 0:
        threshold = 0.5
    else:
        threshold = float(thresholds[int(np.argmax(tpr - fpr))])

    pred = (probs >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        y_true, pred, labels=[0, 1]
    ).ravel()

    specificity = (
        float(tn / (tn + fp))
        if (tn + fp) > 0
        else 0.0
    )

    return {
        "AUC": auc,
        "PR_AUC": pr_auc,
        "MCC": float(matthews_corrcoef(y_true, pred)),
        "F1": float(f1_score(y_true, pred, zero_division=0)),
        "Accuracy": float(accuracy_score(y_true, pred)),
        "Precision": float(precision_score(y_true, pred, zero_division=0)),
        "Recall": float(recall_score(y_true, pred, zero_division=0)),
        "Specificity": specificity,
        "Threshold": threshold,
        "N": int(len(y_true)),
        "PositiveRate": float(np.mean(y_true)),
    }


def profile_aggregate(seq_df, probability_col, trim_fraction):
    req = {"Run", "label", probability_col}
    missing = req - set(seq_df.columns)
    if missing:
        raise RuntimeError(
            f"profile_aggregate missing columns: {sorted(missing)}"
        )

    rows = []

    for run, g in seq_df.groupby("Run", sort=False):
        labels = g["label"].astype(int).unique()

        if len(labels) != 1:
            raise RuntimeError(
                f"Run {run} has multiple labels: {labels.tolist()}"
            )

        p = g[probability_col].to_numpy(np.float64)

        row = {
            "Run": str(run),
            "label": int(labels[0]),
            "n_sequences": int(len(g)),
            "mean_probability": float(np.mean(p)),
            "trimmed_mean_probability": trimmed_mean(
                p, trim_fraction
            ),
        }

        if "Disease" in g.columns:
            vals = (
                g["Disease"]
                .dropna()
                .astype(str)
                .unique()
            )
            row["Disease"] = vals[0] if len(vals) else ""

        rows.append(row)

    return pd.DataFrame(rows)


def summarize_across_folds(per_fold_df, method_name):
    rows = []

    for metric in [
        "AUC",
        "PR_AUC",
        "MCC",
        "F1",
        "Accuracy",
        "Precision",
        "Recall",
        "Specificity",
    ]:
        x = per_fold_df[metric].to_numpy(np.float64)

        rows.append({
            "method": method_name,
            "metric": metric,
            "mean": float(np.mean(x)),
            "std_sample": float(np.std(x, ddof=1)),
            "min": float(np.min(x)),
            "max": float(np.max(x)),
            "n_folds": int(len(x)),
        })

    return pd.DataFrame(rows)


# =============================================================================
# 3. Current Pure-SFT Run-level reproduction
# =============================================================================

def pure_prediction_path(args, fold):
    return (
        Path(args.pure_result_root)
        / f"fold_{fold}"
        / "sequence_predictions.csv"
    )


def build_pure_runlevel(args):
    out_root = Path(args.output_root)
    rows = []

    for fold in range(10):
        path = pure_prediction_path(args, fold)
        if not path.exists():
            raise FileNotFoundError(
                f"Missing Pure-SFT sequence predictions:\n{path}"
            )

        df = pd.read_csv(path)

        profile = profile_aggregate(
            df,
            probability_col="probability",
            trim_fraction=args.trim_fraction,
        )

        m = calculate_metrics(
            profile["label"].to_numpy(np.int64),
            profile["trimmed_mean_probability"].to_numpy(np.float64),
        )

        rows.append({"fold": fold, **m})

    per_fold = pd.DataFrame(rows)
    summary = summarize_across_folds(per_fold, "Pure-SFT")

    out_root.mkdir(parents=True, exist_ok=True)
    per_fold.to_csv(
        out_root / "pure_runlevel_per_fold.csv",
        index=False,
    )
    summary.to_csv(
        out_root / "pure_runlevel_summary.csv",
        index=False,
    )

    return per_fold, summary


# =============================================================================
# 4. Existing Pure-SFT + RAG -> Run level
# =============================================================================

def candidate_base_probability_col(df):
    for c in [
        "probability",
        "pure_sft_probability",
        "runseq_probability",
    ]:
        if c in df.columns:
            return c
    return None


def rag_candidate_matches_current_pure(args, candidate_root):
    """
    Reject an old/incompatible RAG experiment unless its underlying base
    predictions reproduce the CURRENT Pure-SFT predictions.
    """
    candidate_root = Path(candidate_root)

    try:
        for fold in range(10):
            rag_path = (
                candidate_root
                / f"fold_{fold}"
                / args.rag_sequence_filename
            )

            pure_path = pure_prediction_path(args, fold)

            if not rag_path.exists() or not pure_path.exists():
                return False, "missing fold file"

            rag = pd.read_csv(rag_path)
            pure = pd.read_csv(pure_path)

            if args.rag_probability_col not in rag.columns:
                return False, (
                    f"missing {args.rag_probability_col}"
                )

            base_col = candidate_base_probability_col(rag)

            if base_col is None:
                return False, "no identifiable base probability column"

            if len(rag) != len(pure):
                return False, "length mismatch"

            # Prefer sample_id alignment if present; otherwise strict row labels/Runs.
            if (
                "sample_id" in rag.columns
                and
                "sample_id" in pure.columns
            ):
                if not np.array_equal(
                    rag["sample_id"].to_numpy(np.int64),
                    pure["sample_id"].to_numpy(np.int64),
                ):
                    return False, "sample_id mismatch"
            else:
                if not np.array_equal(
                    rag["Run"].astype(str).to_numpy(object),
                    pure["Run"].astype(str).to_numpy(object),
                ):
                    return False, "Run/order mismatch"

            if not np.array_equal(
                rag["label"].to_numpy(np.int64),
                pure["label"].to_numpy(np.int64),
            ):
                return False, "label mismatch"

            err = float(
                np.max(
                    np.abs(
                        rag[base_col].to_numpy(np.float64)
                        -
                        pure["probability"].to_numpy(np.float64)
                    )
                )
            )

            if err > float(args.rag_base_match_tolerance):
                return False, (
                    f"base prediction mismatch fold={fold}, max_abs={err}"
                )

        return True, "MATCH"

    except Exception as e:
        return False, repr(e)


def resolve_rag_root(args):
    if args.rag_root is not None:
        root = Path(args.rag_root).expanduser().resolve()

        ok, reason = rag_candidate_matches_current_pure(
            args, root
        )

        if not ok:
            raise RuntimeError(
                "Explicit --rag_root does not match the current "
                f"Pure-SFT benchmark:\n{root}\nReason: {reason}"
            )

        return root

    results_root = Path(args.project_results_root).expanduser().resolve()

    if not results_root.exists():
        raise FileNotFoundError(results_root)

    first_fold_hits = list(
        results_root.rglob(
            f"fold_0/{args.rag_sequence_filename}"
        )
    )

    candidate_roots = sorted(
        set(
            p.parent.parent
            for p in first_fold_hits
        )
    )

    good = []
    diagnostics = []

    for root in candidate_roots:
        ok, reason = rag_candidate_matches_current_pure(
            args, root
        )
        diagnostics.append((root, ok, reason))

        if ok:
            good.append(root)

    if len(good) == 1:
        return good[0]

    detail = "\n".join(
        f"  {'MATCH' if ok else 'reject'}  {root}  [{reason}]"
        for root, ok, reason in diagnostics
    )

    if len(good) == 0:
        raise RuntimeError(
            "Could not auto-discover a RAG result root whose base predictions "
            "match current Pure-SFT.\n"
            f"Searched under: {results_root}\n"
            f"Candidates:\n{detail}\n\n"
            "Pass the exact current RAG directory with --rag_root."
        )

    raise RuntimeError(
        "RAG auto-discovery is ambiguous; multiple current-Pure-compatible "
        f"roots were found:\n"
        + "\n".join(f"  {x}" for x in good)
        + "\nPass one explicitly with --rag_root."
    )


def build_rag_runlevel(args):
    out_root = Path(args.output_root) / "rag"
    out_root.mkdir(parents=True, exist_ok=True)

    rag_root = resolve_rag_root(args)

    (out_root / "resolved_rag_root.txt").write_text(
        str(rag_root) + "\n",
        encoding="utf-8",
    )

    print(f"\nResolved CURRENT Pure-SFT + RAG root:\n  {rag_root}")

    rows = []

    for fold in range(10):
        path = (
            rag_root
            / f"fold_{fold}"
            / args.rag_sequence_filename
        )

        df = pd.read_csv(path)

        profile = profile_aggregate(
            df,
            probability_col=args.rag_probability_col,
            trim_fraction=args.trim_fraction,
        )

        fold_dir = out_root / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        profile.to_csv(
            fold_dir / "profile_predictions_rag_postprocess.csv",
            index=False,
        )

        m = calculate_metrics(
            profile["label"].to_numpy(np.int64),
            profile["trimmed_mean_probability"].to_numpy(np.float64),
        )

        rows.append({
            "fold": fold,
            "n_profiles": int(len(profile)),
            **m,
        })

        print(
            f"[RAG fold {fold}] "
            f"AUC={m['AUC']:.6f} PR={m['PR_AUC']:.6f} "
            f"MCC={m['MCC']:.6f} F1={m['F1']:.6f}"
        )

    per_fold = pd.DataFrame(rows)
    summary = summarize_across_folds(
        per_fold,
        "Pure-SFT + RAG",
    )

    per_fold.to_csv(
        out_root / "rag_runlevel_per_fold.csv",
        index=False,
    )

    summary.to_csv(
        out_root / "rag_runlevel_summary.csv",
        index=False,
    )

    return per_fold, summary


# =============================================================================
# 5. Existing final K=2 ICL -> Run level (inference only)
# =============================================================================

def outer_pure_model_path(args, fold):
    return (
        Path(args.pure_model_base_dir)
        / f"fold_{fold}"
        / f"pure_sft_sars_fold{fold}"
        / "pytorch_model.bin"
    )


def icl_delta_path(args, fold):
    return (
        Path(args.icl_model_root)
        / f"fold_{fold}"
        / "K_2"
        / "best_context_delta.bin"
    )


def load_icl_model(args, fold, qtok, neg_id, pos_id):
    base_path = outer_pure_model_path(args, fold)
    delta_path = icl_delta_path(args, fold)

    if not base_path.exists():
        raise FileNotFoundError(
            f"Missing outer Pure-SFT model:\n{base_path}"
        )

    if not delta_path.exists():
        raise FileNotFoundError(
            f"Missing trained K=2 ICL delta:\n{delta_path}"
        )

    pure = Task4PureModel(
        args,
        qtok,
        neg_id,
        pos_id,
    )

    base_state = torch.load(
        base_path,
        map_location="cpu",
        weights_only=False,
    )

    base_state = strip_module_prefix(base_state)

    pure.load_state_dict(
        base_state,
        strict=True,
    )

    model = RepertoireContextICLModel(
        pure,
        qtok,
        neg_id,
        pos_id,
        K,
    )

    del pure
    gc.collect()

    delta = torch.load(
        delta_path,
        map_location="cpu",
        weights_only=False,
    )

    if not isinstance(delta, dict) or len(delta) == 0:
        raise RuntimeError(
            f"Invalid/empty ICL delta:\n{delta_path}"
        )

    model_keys = set(model.state_dict().keys())
    unknown = sorted(set(delta.keys()) - model_keys)

    if unknown:
        raise RuntimeError(
            "ICL delta contains unknown keys, first 20:\n"
            + "\n".join(unknown[:20])
        )

    incompatible = model.load_state_dict(
        delta,
        strict=False,
    )

    if incompatible.unexpected_keys:
        raise RuntimeError(
            "Unexpected keys loading ICL delta:\n"
            f"{incompatible.unexpected_keys[:20]}"
        )

    print(
        f"[fold {fold}] restored ICL delta ({len(delta)} tensors):\n"
        f"  {delta_path}"
    )

    return model


def load_pure_test_predictions(args, fold, test_raw):
    path = pure_prediction_path(args, fold)

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = {
        "sample_id",
        "Run",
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
        test_raw["sample_id"],
        dtype=np.int64,
    )

    got_ids = df["sample_id"].to_numpy(np.int64)

    if not np.array_equal(raw_ids, got_ids):
        raise RuntimeError(
            f"Fold {fold}: Pure/test sample_id mismatch."
        )

    return df


def profile_from_episode_logits(
    episode_df,
    logit_col,
    out_probability_col,
    trim_fraction,
):
    x = episode_df[
        ["sample_id", "Run", "label", logit_col]
    ].copy()

    x[out_probability_col] = sigmoid_np(
        x[logit_col].to_numpy(np.float64)
    )

    return profile_aggregate(
        x,
        probability_col=out_probability_col,
        trim_fraction=trim_fraction,
    )


def run_icl_worker(args, fold):
    set_all_seeds(
        SEED + 900000 + int(fold)
    )

    out_dir = (
        Path(args.output_root)
        / "icl"
        / f"fold_{fold}"
    )

    summary_path = out_dir / "runlevel_summary.json"

    if summary_path.exists() and not args.overwrite:
        print(
            f"[ICL fold {fold}] already complete -> SKIP"
        )
        return

    if args.overwrite and out_dir.exists():
        import shutil
        shutil.rmtree(out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)

    data_path = (
        Path(args.data_base_dir)
        / f"fold_{fold}"
    )

    ds = load_from_disk(str(data_path))
    test_raw = ds["test"]

    qtok, etok, neg_id, pos_id = get_tokenizers(args)

    pure_df = load_pure_test_predictions(
        args,
        fold,
        test_raw,
    )

    pure_logit_by_id = {
        int(r.sample_id): float(r.logit)
        for r in pure_df.itertuples()
    }

    model = load_icl_model(
        args,
        fold,
        qtok,
        neg_id,
        pos_id,
    )

    device = torch.device(args.device)

    model.to(device)
    model.eval()

    meta_collator = RepertoireEpisodeCollator(
        etok,
        include_metadata=True,
    )

    metric_rows = []
    run_prediction_frames = []

    pure_profile_reference = None

    for rep in range(int(args.context_repeats)):
        same_ds = RepertoireEpisodeDataset(
            test_raw,
            K,
            args.min_run_size,
            "same",
            False,
            seed=(
                SEED
                + 300000
                + 1000 * int(fold)
                + 100 * K
            ),
            context_repeat=rep,
        )

        episode = infer_episode_dataset(
            model,
            same_ds,
            meta_collator,
            args.infer_batch_size,
            device,
            pure_logit_by_id,
            args.num_workers,
        )

        # Pure, Arithmetic and learned ICL are all evaluated on EXACTLY
        # the same K=2 draw/query population.
        pure_profile = profile_from_episode_logits(
            episode,
            "pure_logit",
            "pure_probability",
            args.trim_fraction,
        )

        arithmetic_profile = profile_from_episode_logits(
            episode,
            "arithmetic_logit",
            "arithmetic_probability",
            args.trim_fraction,
        )

        icl_profile = profile_from_episode_logits(
            episode,
            "model_logit",
            "icl_probability",
            args.trim_fraction,
        )

        if pure_profile_reference is None:
            pure_profile_reference = pure_profile[
                ["Run", "label", "n_sequences",
                 "mean_probability", "trimmed_mean_probability"]
            ].copy()

        # Alignment at Run level.
        p = pure_profile.sort_values("Run").reset_index(drop=True)
        a = arithmetic_profile.sort_values("Run").reset_index(drop=True)
        i = icl_profile.sort_values("Run").reset_index(drop=True)

        if not np.array_equal(
            p["Run"].astype(str).to_numpy(object),
            i["Run"].astype(str).to_numpy(object),
        ):
            raise RuntimeError(
                f"fold={fold} rep={rep}: Run alignment failure."
            )

        if not np.array_equal(
            p["label"].to_numpy(np.int64),
            i["label"].to_numpy(np.int64),
        ):
            raise RuntimeError(
                f"fold={fold} rep={rep}: label alignment failure."
            )

        y = p["label"].to_numpy(np.int64)

        m_pure = calculate_metrics(
            y,
            p["trimmed_mean_probability"].to_numpy(np.float64),
        )

        m_arith = calculate_metrics(
            y,
            a["trimmed_mean_probability"].to_numpy(np.float64),
        )

        m_icl = calculate_metrics(
            y,
            i["trimmed_mean_probability"].to_numpy(np.float64),
        )

        row = {
            "fold": int(fold),
            "context_repeat": int(rep),
            "n_profiles": int(len(p)),
        }

        for prefix, m in [
            ("Pure", m_pure),
            ("ArithmeticK2", m_arith),
            ("ICLK2", m_icl),
        ]:
            for key, value in m.items():
                row[f"{prefix}_{key}"] = value

        row["ICL_minus_Pure_AUC"] = (
            m_icl["AUC"] - m_pure["AUC"]
        )

        row["ICL_minus_Arithmetic_AUC"] = (
            m_icl["AUC"] - m_arith["AUC"]
        )

        metric_rows.append(row)

        # Save Run-level predictions, not massive sequence episode files.
        r = pd.DataFrame({
            "fold": int(fold),
            "context_repeat": int(rep),
            "Run": p["Run"].astype(str),
            "label": y.astype(int),
            "n_sequences": p["n_sequences"].to_numpy(np.int64),
            "Pure_trimmed_mean_probability":
                p["trimmed_mean_probability"].to_numpy(np.float64),
            "ArithmeticK2_trimmed_mean_probability":
                a["trimmed_mean_probability"].to_numpy(np.float64),
            "ICLK2_trimmed_mean_probability":
                i["trimmed_mean_probability"].to_numpy(np.float64),
        })

        run_prediction_frames.append(r)

        print(
            f"[ICL fold {fold}] draw {rep + 1}/{args.context_repeats} | "
            f"Run AUC Pure={m_pure['AUC']:.6f} "
            f"Arithmetic={m_arith['AUC']:.6f} "
            f"ICL={m_icl['AUC']:.6f}"
        )

    repeat_df = pd.DataFrame(metric_rows)

    repeat_df.to_csv(
        out_dir / "runlevel_repeat_metrics.csv",
        index=False,
    )

    pd.concat(
        run_prediction_frames,
        ignore_index=True,
    ).to_csv(
        out_dir / "run_predictions_strict_draws.csv.gz",
        index=False,
        compression="gzip",
    )

    methods = ["Pure", "ArithmeticK2", "ICLK2"]
    summary = {
        "fold": int(fold),
        "K": K,
        "n_draws": int(args.context_repeats),
        "trim_fraction": float(args.trim_fraction),
        "protocol": (
            "Run metrics computed independently for each exact K=2 "
            "same-Run context draw; fold metric = mean across draws."
        ),
        "methods": {},
        "deltas": {},
    }

    for method in methods:
        summary["methods"][method] = {}

        for metric in ["AUC", "PR_AUC", "MCC", "F1"]:
            v = repeat_df[
                f"{method}_{metric}"
            ].to_numpy(np.float64)

            summary["methods"][method][metric] = {
                "mean_over_draws": float(np.mean(v)),
                "sd_over_draws": float(np.std(v, ddof=1))
                if len(v) > 1 else 0.0,
            }

    for col in [
        "ICL_minus_Pure_AUC",
        "ICL_minus_Arithmetic_AUC",
    ]:
        v = repeat_df[col].to_numpy(np.float64)

        summary["deltas"][col] = {
            "mean_over_draws": float(np.mean(v)),
            "sd_over_draws": float(np.std(v, ddof=1))
            if len(v) > 1 else 0.0,
            "positive_draws": int(np.sum(v > 0)),
            "n_draws": int(len(v)),
        }

    dump_json(summary, summary_path)

    print(
        f"\n[ICL fold {fold}] RUN-LEVEL COMPLETE | "
        f"ICL AUC="
        f"{summary['methods']['ICLK2']['AUC']['mean_over_draws']:.6f}"
    )

    del model
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =============================================================================
# 6. ICL scheduler / aggregate
# =============================================================================

def parse_devices(x):
    vals = [v.strip() for v in str(x).split(",") if v.strip()]
    if not vals:
        raise ValueError("--devices is empty.")
    return vals


def child_command(args, fold):
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--stage", "icl",
        "--worker_fold", str(fold),
        "--device", "cuda:0",
        "--data_base_dir", str(args.data_base_dir),
        "--pure_model_base_dir", str(args.pure_model_base_dir),
        "--pure_result_root", str(args.pure_result_root),
        "--icl_model_root", str(args.icl_model_root),
        "--output_root", str(args.output_root),
        "--trim_fraction", str(args.trim_fraction),
        "--min_run_size", str(args.min_run_size),
        "--context_repeats", str(args.context_repeats),
        "--infer_batch_size", str(args.infer_batch_size),
        "--num_workers", str(args.num_workers),
        "--qwen_path", str(args.qwen_path),
        "--esm_path", str(args.esm_path),
        "--mlp_ckpt", str(args.mlp_ckpt),
        "--esm_strategy", str(args.esm_strategy),
        "--qwen_strategy", str(args.qwen_strategy),
        "--projector_lr", str(args.projector_lr),
        "--esm_lr", str(args.esm_lr),
    ]

    if args.overwrite:
        cmd.append("--overwrite")

    return cmd


def run_logged(cmd, env, log_path):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with open(log_path, "w", encoding="utf-8") as f:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=f,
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
            f"Child failed exit={rc}\n"
            f"LOG={log_path}\n"
            f"{tail}"
        )


def run_gpu_queue(args, gpu, folds):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        "expandable_segments:True",
    )

    for fold in folds:
        summary_path = (
            Path(args.output_root)
            / "icl"
            / f"fold_{fold}"
            / "runlevel_summary.json"
        )

        if summary_path.exists() and not args.overwrite:
            print(f"[ICL SKIP] fold={fold}")
            continue

        log_path = (
            Path(args.output_root)
            / "icl"
            / "logs"
            / f"fold_{fold}.log"
        )

        print(
            f"[ICL START] fold={fold} physical_gpu={gpu} "
            f"log={log_path}",
            flush=True,
        )

        run_logged(
            child_command(args, fold),
            env,
            log_path,
        )

        print(
            f"[ICL DONE ] fold={fold}",
            flush=True,
        )


def run_icl_all(args):
    devices = parse_devices(args.devices)

    queues = {gpu: [] for gpu in devices}

    for i, fold in enumerate(range(10)):
        queues[
            devices[i % len(devices)]
        ].append(fold)

    failures = []

    with ThreadPoolExecutor(
        max_workers=len(devices)
    ) as ex:
        futures = {}

        for gpu, folds in queues.items():
            if not folds:
                continue

            fut = ex.submit(
                run_gpu_queue,
                args,
                gpu,
                folds,
            )

            futures[fut] = (gpu, folds)

        for fut in as_completed(futures):
            gpu, folds = futures[fut]

            try:
                fut.result()
            except Exception as e:
                failures.append(
                    (gpu, folds, str(e))
                )

    if failures:
        for gpu, folds, err in failures:
            print(
                f"\nFAILED GPU QUEUE gpu={gpu}, folds={folds}\n{err}"
            )

        raise RuntimeError(
            "One or more ICL inference queues failed. "
            "Completed folds are preserved."
        )


def aggregate_icl_runlevel(args):
    root = Path(args.output_root) / "icl"
    rows = []

    for fold in range(10):
        path = (
            root
            / f"fold_{fold}"
            / "runlevel_summary.json"
        )

        if not path.exists():
            raise FileNotFoundError(
                f"Missing ICL Run-level fold summary:\n{path}"
            )

        s = json.loads(
            path.read_text(encoding="utf-8")
        )

        row = {"fold": fold}

        for method in ["Pure", "ArithmeticK2", "ICLK2"]:
            for metric in ["AUC", "PR_AUC", "MCC", "F1"]:
                row[f"{method}_{metric}"] = float(
                    s["methods"][method][metric]["mean_over_draws"]
                )

        row["ICL_minus_Pure_AUC"] = float(
            s["deltas"]["ICL_minus_Pure_AUC"]["mean_over_draws"]
        )

        row["ICL_minus_Arithmetic_AUC"] = float(
            s["deltas"]["ICL_minus_Arithmetic_AUC"]["mean_over_draws"]
        )

        rows.append(row)

    per_fold = pd.DataFrame(rows)

    per_fold.to_csv(
        root / "icl_runlevel_per_fold.csv",
        index=False,
    )

    summary_rows = []

    for method in ["Pure", "ArithmeticK2", "ICLK2"]:
        for metric in ["AUC", "PR_AUC", "MCC", "F1"]:
            x = per_fold[
                f"{method}_{metric}"
            ].to_numpy(np.float64)

            summary_rows.append({
                "method": method,
                "metric": metric,
                "mean": float(np.mean(x)),
                "std_sample": float(np.std(x, ddof=1)),
                "min": float(np.min(x)),
                "max": float(np.max(x)),
                "n_folds": 10,
            })

    summary = pd.DataFrame(summary_rows)

    summary.to_csv(
        root / "icl_runlevel_summary.csv",
        index=False,
    )

    return per_fold, summary


# =============================================================================
# 7. Final compact table
# =============================================================================

def summary_value(summary_df, method, metric):
    r = summary_df[
        (summary_df["method"] == method)
        &
        (summary_df["metric"] == metric)
    ]

    if len(r) != 1:
        raise RuntimeError(
            f"Could not uniquely resolve {method}/{metric}"
        )

    return (
        float(r.iloc[0]["mean"]),
        float(r.iloc[0]["std_sample"]),
    )


def build_current_table(args):
    root = Path(args.output_root)

    pure_path = root / "pure_runlevel_summary.csv"
    rag_path = root / "rag" / "rag_runlevel_summary.csv"
    icl_path = root / "icl" / "icl_runlevel_summary.csv"

    if not pure_path.exists():
        return

    pure = pd.read_csv(pure_path)

    rows = []

    def add_method(display_name, summary_df, internal_name):
        row = {"Method": display_name}

        for metric in ["AUC", "PR_AUC", "MCC", "F1"]:
            mean, sd = summary_value(
                summary_df,
                internal_name,
                metric,
            )

            row[f"{metric}_mean"] = mean
            row[f"{metric}_sd"] = sd

        rows.append(row)

    add_method(
        "Pure-SFT",
        pure,
        "Pure-SFT",
    )

    if rag_path.exists():
        rag = pd.read_csv(rag_path)

        add_method(
            "Pure-SFT + RAG",
            rag,
            "Pure-SFT + RAG",
        )

    if icl_path.exists():
        icl = pd.read_csv(icl_path)

        add_method(
            "Repertoire-Context ICL K=2",
            icl,
            "ICLK2",
        )

    # Explicit placeholder so the paper table is structurally ready.
    rows.append({
        "Method": "ICL + RAG",
        "AUC_mean": np.nan,
        "AUC_sd": np.nan,
        "PR_AUC_mean": np.nan,
        "PR_AUC_sd": np.nan,
        "MCC_mean": np.nan,
        "MCC_sd": np.nan,
        "F1_mean": np.nan,
        "F1_sd": np.nan,
    })

    table = pd.DataFrame(rows)

    table.to_csv(
        root / "current_runlevel_table.csv",
        index=False,
    )

    print("\n" + "=" * 128)
    print("CURRENT RUN-LEVEL TABLE")
    print("=" * 128)

    for _, r in table.iterrows():
        name = str(r["Method"])

        if pd.isna(r["AUC_mean"]):
            print(f"{name:<34s} | TBD")
            continue

        print(
            f"{name:<34s} | "
            f"AUC={r['AUC_mean']:.6f} ± {r['AUC_sd']:.6f} | "
            f"PR={r['PR_AUC_mean']:.6f} ± {r['PR_AUC_sd']:.6f} | "
            f"MCC={r['MCC_mean']:.6f} ± {r['MCC_sd']:.6f} | "
            f"F1={r['F1_mean']:.6f} ± {r['F1_sd']:.6f}"
        )

    print("=" * 128)


# =============================================================================
# 8. Main
# =============================================================================

def main():
    args = parse_args()

    if args.worker_fold != -1:
        fold = int(args.worker_fold)

        if not 0 <= fold <= 9:
            raise ValueError("--worker_fold must be 0..9")

        run_icl_worker(args, fold)
        return

    # Always reproduce Pure Run-level first, because it is a useful
    # sanity check and is cheap.
    build_pure_runlevel(args)

    if args.stage in {"rag", "all"}:
        build_rag_runlevel(args)

    if args.stage in {"icl", "all"}:
        run_icl_all(args)
        aggregate_icl_runlevel(args)

    if args.stage == "aggregate":
        # No inference / RAG processing; only aggregate existing outputs.
        icl_root = Path(args.output_root) / "icl"
        if all(
            (
                icl_root
                / f"fold_{f}"
                / "runlevel_summary.json"
            ).exists()
            for f in range(10)
        ):
            aggregate_icl_runlevel(args)

    build_current_table(args)

    print(f"\nOutputs:\n  {Path(args.output_root)}")


if __name__ == "__main__":
    main()
