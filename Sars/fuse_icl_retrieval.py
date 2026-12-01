#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Combine Same-Run ICL predictions with the frozen sequence-level retrieval
correction.

The same retrieval correction used with the reference predictor is applied
to the ICL logit without retraining or test-set tuning. Sequence-level
probabilities are subsequently aggregated to the profile level using the
same 5% trimmed-mean protocol.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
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

EPS = 1e-8


def parse_args():
    p = argparse.ArgumentParser(description="Task4 FAST-FILL offline ICL+RAG fusion")
    p.add_argument(
        "--fast_root",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/results/"
            "task4_fastfill_icl_rag_v1_seed888"
        ),
    )
    p.add_argument(
        "--rag_root",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/results/"
            "task4_residual_retrieval_diagnostic_v1_seed888"
        ),
    )
    p.add_argument("--draw", type=int, default=0)
    p.add_argument(
        "--rag_probability_col",
        type=str,
        default="E0_vanilla_label_probability",
    )
    p.add_argument("--trim_fraction", type=float, default=0.05)
    p.add_argument(
        "--output_root",
        type=str,
        default=None,
        help="Default: <fast_root>/fastfill_fusion",
    )
    return p.parse_args()


def sigmoid_np(z):
    z = np.asarray(z, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def logit_np(p, eps=EPS):
    p = np.asarray(p, dtype=np.float64)
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p) - np.log1p(-p)


def youden_threshold(y, p):
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    if len(np.unique(y)) != 2:
        raise RuntimeError("Both classes are required for Youden threshold.")
    fpr, tpr, thresholds = roc_curve(y, p)
    ok = np.isfinite(thresholds)
    fpr = fpr[ok]
    tpr = tpr[ok]
    thresholds = thresholds[ok]
    if len(thresholds) == 0:
        return 0.5
    return float(thresholds[int(np.argmax(tpr - fpr))])


def threshold_metrics(y, p, threshold):
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    pred = (p >= float(threshold)).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0
    return {
        "MCC": float(matthews_corrcoef(y, pred)),
        "F1": float(f1_score(y, pred, zero_division=0)),
        "Accuracy": float(accuracy_score(y, pred)),
        "Precision": float(precision_score(y, pred, zero_division=0)),
        "Recall": float(recall_score(y, pred, zero_division=0)),
        "Specificity": specificity,
    }


def sequence_metrics(y, p, base_threshold):
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    tm = threshold_metrics(y, p, base_threshold)
    return {
        "AUC": float(roc_auc_score(y, p)),
        "PR_AUC": float(average_precision_score(y, p)),
        "MCC_BaseThr": tm["MCC"],
        "F1_BaseThr": tm["F1"],
        "Accuracy_BaseThr": tm["Accuracy"],
        "Precision_BaseThr": tm["Precision"],
        "Recall_BaseThr": tm["Recall"],
        "Specificity_BaseThr": tm["Specificity"],
        "BaseThreshold": float(base_threshold),
        "N": int(len(y)),
    }


def trimmed_mean(values, trim_fraction):
    x = np.sort(np.asarray(values, dtype=np.float64))
    n = len(x)
    if n == 0:
        return np.nan
    k = int(math.floor(n * float(trim_fraction)))
    if k == 0 or 2 * k >= n:
        return float(np.mean(x))
    return float(np.mean(x[k:n-k]))


def profile_aggregate(seq_df, probability_col, trim_fraction):
    req = {"Run", "label", probability_col}
    missing = req - set(seq_df.columns)
    if missing:
        raise RuntimeError(f"profile_aggregate missing columns: {sorted(missing)}")

    rows = []
    for run, g in seq_df.groupby("Run", sort=False):
        labels = g["label"].astype(int).unique()
        if len(labels) != 1:
            raise RuntimeError(f"Run {run} has multiple labels: {labels.tolist()}")
        p = g[probability_col].to_numpy(np.float64)
        rows.append({
            "Run": str(run),
            "label": int(labels[0]),
            "n_sequences": int(len(g)),
            "mean_probability": float(np.mean(p)),
            "trimmed_mean_probability": trimmed_mean(p, trim_fraction),
        })
    return pd.DataFrame(rows)


def run_metrics(y, p):
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    thr = youden_threshold(y, p)
    tm = threshold_metrics(y, p, thr)
    return {
        "AUC": float(roc_auc_score(y, p)),
        "PR_AUC": float(average_precision_score(y, p)),
        "MCC": tm["MCC"],
        "F1": tm["F1"],
        "Accuracy": tm["Accuracy"],
        "Precision": tm["Precision"],
        "Recall": tm["Recall"],
        "Specificity": tm["Specificity"],
        "Threshold": float(thr),
        "N": int(len(y)),
    }


def summarize_across_folds(per_fold_df, metric_names):
    rows = []
    for method in per_fold_df["method"].drop_duplicates().tolist():
        g = per_fold_df[per_fold_df["method"] == method]
        for metric in metric_names:
            x = g[metric].to_numpy(np.float64)
            rows.append({
                "method": method,
                "metric": metric,
                "mean": float(np.mean(x)),
                "std_sample": float(np.std(x, ddof=1)),
                "min": float(np.min(x)),
                "max": float(np.max(x)),
                "n_folds": int(len(x)),
            })
    return pd.DataFrame(rows)


def strict_align(icl, rag, fold, rag_probability_col):
    req_icl = {
        "sample_id", "Run", "label", "pure_logit", "model_logit",
    }
    req_rag = {
        "sample_id", "Run", "label", "pure_sft_logit", rag_probability_col,
    }
    missing_i = req_icl - set(icl.columns)
    missing_r = req_rag - set(rag.columns)
    if missing_i:
        raise RuntimeError(f"fold {fold}: ICL file missing {sorted(missing_i)}")
    if missing_r:
        raise RuntimeError(f"fold {fold}: RAG file missing {sorted(missing_r)}")

    if icl["sample_id"].duplicated().any():
        raise RuntimeError(f"fold {fold}: duplicate sample_id in ICL draw")
    if rag["sample_id"].duplicated().any():
        raise RuntimeError(f"fold {fold}: duplicate sample_id in RAG file")

    # Keep EXACTLY the ICL population and preserve ICL row order.
    rag_small = rag[
        ["sample_id", "Run", "label", "pure_sft_logit", rag_probability_col]
    ].copy()
    x = icl.merge(
        rag_small,
        on="sample_id",
        how="left",
        suffixes=("_icl", "_rag"),
        validate="one_to_one",
        sort=False,
    )

    if len(x) != len(icl):
        raise RuntimeError(
            f"fold {fold}: ICL alignment length changed: ICL={len(icl)} merged={len(x)}"
        )
    if x[rag_probability_col].isna().any():
        n = int(x[rag_probability_col].isna().sum())
        raise RuntimeError(f"fold {fold}: {n} ICL queries missing from RAG predictions")

    if not np.array_equal(
        x["label_icl"].to_numpy(np.int64),
        x["label_rag"].to_numpy(np.int64),
    ):
        raise RuntimeError(f"fold {fold}: label mismatch after sample_id merge")
    if not np.array_equal(
        x["Run_icl"].astype(str).to_numpy(object),
        x["Run_rag"].astype(str).to_numpy(object),
    ):
        raise RuntimeError(f"fold {fold}: Run mismatch after sample_id merge")

    pure_diff = float(np.max(np.abs(
        x["pure_logit"].to_numpy(np.float64)
        - x["pure_sft_logit"].to_numpy(np.float64)
    )))
    if pure_diff > 1e-4:
        raise RuntimeError(
            f"fold {fold}: ICL Pure-SFT logit does not match RAG base; "
            f"max_abs={pure_diff}"
        )

    return x, pure_diff


def main():
    args = parse_args()
    fast_root = Path(args.fast_root).expanduser().resolve()
    rag_root = Path(args.rag_root).expanduser().resolve()
    out_root = (
        Path(args.output_root).expanduser().resolve()
        if args.output_root is not None
        else fast_root / "fastfill_fusion"
    )
    out_root.mkdir(parents=True, exist_ok=True)

    seq_rows = []
    run_rows = []
    audit_rows = []

    methods = [
        ("PureSFT_on_ICL_population", "pure_probability"),
        ("PureSFT_plus_RAG_E0_on_ICL_population", "rag_probability"),
        ("ICL_K2_single_draw", "icl_probability"),
        ("ICL_K2_plus_RAG_E0", "icl_rag_probability"),
    ]

    for fold in range(10):
        icl_path = (
            fast_root / "icl" / f"fold_{fold}"
            / f"sequence_predictions_icl_draw{int(args.draw)}.csv.gz"
        )
        rag_path = rag_root / f"fold_{fold}" / "test_predictions_all_methods.csv"

        if not icl_path.exists():
            raise FileNotFoundError(f"Missing ICL draw file:\n{icl_path}")
        if not rag_path.exists():
            raise FileNotFoundError(f"Missing RAG diagnostic file:\n{rag_path}")

        icl = pd.read_csv(icl_path)
        rag = pd.read_csv(rag_path)
        x, pure_diff = strict_align(
            icl, rag, fold, args.rag_probability_col
        )

        y = x["label_icl"].to_numpy(np.int64)
        z_pure = x["pure_logit"].to_numpy(np.float64)
        z_icl = x["model_logit"].to_numpy(np.float64)
        p_rag = x[args.rag_probability_col].to_numpy(np.float64)

        # Recover the EXACT already-frozen E0 logit correction.
        delta_rag = logit_np(p_rag) - z_pure
        z_icl_rag = z_icl + delta_rag

        out = pd.DataFrame({
            "sample_id": x["sample_id"].to_numpy(np.int64),
            "Run": x["Run_icl"].astype(str).to_numpy(object),
            "label": y,
            "context_repeat": x["context_repeat"].to_numpy(np.int64)
                if "context_repeat" in x.columns else int(args.draw),
            "pure_logit": z_pure,
            "icl_logit": z_icl,
            "pure_probability": sigmoid_np(z_pure),
            "rag_probability": p_rag,
            "rag_delta_logit": delta_rag,
            "icl_probability": sigmoid_np(z_icl),
            "icl_rag_logit": z_icl_rag,
            "icl_rag_probability": sigmoid_np(z_icl_rag),
        })
        if "peer_sample_ids" in x.columns:
            out["peer_sample_ids"] = x["peer_sample_ids"].astype(str).to_numpy(object)

        fold_out = out_root / f"fold_{fold}"
        fold_out.mkdir(parents=True, exist_ok=True)
        out.to_csv(
            fold_out / "sequence_predictions_icl_plus_rag.csv.gz",
            index=False,
            compression="gzip",
        )

        # Sequence level: Pure-derived threshold is frozen for every method.
        base_thr = youden_threshold(y, out["pure_probability"].to_numpy(np.float64))
        for method, col in methods:
            m = sequence_metrics(y, out[col].to_numpy(np.float64), base_thr)
            seq_rows.append({"fold": fold, "method": method, **m})

        # Run level: same historical 5% trimmed-mean + method-specific Youden.
        run_profiles = {}
        for method, col in methods:
            prof = profile_aggregate(
                out[["Run", "label", col]],
                probability_col=col,
                trim_fraction=args.trim_fraction,
            )
            run_profiles[method] = prof
            m = run_metrics(
                prof["label"].to_numpy(np.int64),
                prof["trimmed_mean_probability"].to_numpy(np.float64),
            )
            run_rows.append({"fold": fold, "method": method, **m})
            prof.to_csv(
                fold_out / f"run_predictions_{method}.csv",
                index=False,
            )

        audit_rows.append({
            "fold": fold,
            "n_icl_queries": int(len(icl)),
            "n_rag_queries_total": int(len(rag)),
            "n_aligned_queries": int(len(out)),
            "n_aligned_runs": int(out["Run"].nunique()),
            "max_abs_pure_logit_mismatch": pure_diff,
            "mean_abs_rag_delta_logit": float(np.mean(np.abs(delta_rag))),
            "max_abs_rag_delta_logit": float(np.max(np.abs(delta_rag))),
        })

        seq_icl = seq_rows[-2]
        seq_fuse = seq_rows[-1]
        run_icl = run_rows[-2]
        run_fuse = run_rows[-1]
        print(
            f"[fold {fold}] Nseq={len(out):5d} Nruns={out['Run'].nunique():3d} | "
            f"SEQ AUC ICL={seq_icl['AUC']:.6f} ICL+RAG={seq_fuse['AUC']:.6f} | "
            f"RUN AUC ICL={run_icl['AUC']:.6f} ICL+RAG={run_fuse['AUC']:.6f}"
        )

    seq_df = pd.DataFrame(seq_rows)
    run_df = pd.DataFrame(run_rows)
    audit_df = pd.DataFrame(audit_rows)

    seq_metric_names = [
        "AUC", "PR_AUC", "MCC_BaseThr", "F1_BaseThr",
        "Accuracy_BaseThr", "Precision_BaseThr", "Recall_BaseThr",
        "Specificity_BaseThr",
    ]
    run_metric_names = [
        "AUC", "PR_AUC", "MCC", "F1", "Accuracy",
        "Precision", "Recall", "Specificity",
    ]

    seq_summary = summarize_across_folds(seq_df, seq_metric_names)
    run_summary = summarize_across_folds(run_df, run_metric_names)

    seq_df.to_csv(out_root / "sequence_per_fold.csv", index=False)
    seq_summary.to_csv(out_root / "sequence_summary.csv", index=False)
    run_df.to_csv(out_root / "run_per_fold.csv", index=False)
    run_summary.to_csv(out_root / "run_summary.csv", index=False)
    audit_df.to_csv(out_root / "alignment_audit.csv", index=False)

    def print_summary(title, summary, metric_names):
        print("\n" + "=" * 126)
        print(title)
        print("=" * 126)
        for method in [m for m, _ in methods]:
            sub = summary[summary["method"] == method].set_index("metric")
            print(f"\n{method}")
            for metric in metric_names:
                r = sub.loc[metric]
                print(
                    f"  {metric:<14s}: "
                    f"{r['mean']:.6f} ± {r['std_sample']:.6f}"
                )

    print_summary(
        "TASK4 FAST-FILL — SEQUENCE-LEVEL 10-FOLD SUMMARY",
        seq_summary,
        ["AUC", "PR_AUC", "MCC_BaseThr", "F1_BaseThr"],
    )
    print_summary(
        "TASK4 FAST-FILL — RUN-LEVEL 10-FOLD SUMMARY",
        run_summary,
        ["AUC", "PR_AUC", "MCC", "F1"],
    )

    # Compact table containing exactly the two urgently requested methods.
    compact_rows = []
    for level, summary, names in [
        ("sequence", seq_summary, ["AUC", "PR_AUC", "MCC_BaseThr", "F1_BaseThr"]),
        ("run", run_summary, ["AUC", "PR_AUC", "MCC", "F1"]),
    ]:
        for method in ["ICL_K2_single_draw", "ICL_K2_plus_RAG_E0"]:
            sub = summary[summary["method"] == method].set_index("metric")
            row = {"level": level, "method": method}
            for metric in names:
                row[f"{metric}_mean"] = float(sub.loc[metric, "mean"])
                row[f"{metric}_sd"] = float(sub.loc[metric, "std_sample"])
            compact_rows.append(row)
    pd.DataFrame(compact_rows).to_csv(
        out_root / "urgent_table_icl_and_icl_plus_rag.csv",
        index=False,
    )

    print(f"\nOutputs:\n  {out_root}")


if __name__ == "__main__":
    main()
