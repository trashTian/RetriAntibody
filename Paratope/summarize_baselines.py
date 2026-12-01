#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import json
from pathlib import Path

import numpy as np


METRICS = [
    "ROC_AUC",
    "PR_AUC",
    "MCC",
    "F1",
]

BASELINES = {
    "ESM2-650M": (
        "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/"
        "trained_models/reproducible_baselines/"
        "paratope_esm2_cdr_only_v1"
    ),

    "AntiBERTy": (
        "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/"
        "trained_models/reproducible_baselines/"
        "paratope_antiberty_cdr_only_v1"
    ),

    "AbLang": (
        "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/"
        "trained_models/reproducible_baselines/"
        "paratope_ablang_cdr_only_v1"
    ),
}


def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--ours_external_dir",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/results/"
            "paratope_paraem_external_frozen_v1"
        ),
    )

    p.add_argument(
        "--output_dir",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/results/"
            "paratope_reproducible_baselines_10fold_summary"
        ),
    )

    return p.parse_args()


def load_json(path):

    with open(
        path,
        encoding="utf-8",
    ) as f:

        return json.load(f)


def mean_std(values):

    x = np.asarray(
        values,
        dtype=np.float64,
    )

    return {
        "mean":
            float(
                np.mean(x)
            ),

        "std":
            float(
                np.std(
                    x,
                    ddof=1,
                )
            ),

        "min":
            float(
                np.min(x)
            ),

        "max":
            float(
                np.max(x)
            ),

        "n":
            int(
                len(x)
            ),
    }


def save_csv(
    path,
    rows,
):

    if not rows:
        raise RuntimeError(
            "No rows to save."
        )

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


def load_baselines():

    per_fold = []

    for fold in range(10):

        row = {
            "fold":
                fold,
        }

        for (
            model_name,
            root,
        ) in BASELINES.items():

            path = (
                Path(root)
                / f"fold_{fold}"
                / "metrics.json"
            )

            if not path.is_file():

                raise FileNotFoundError(
                    f"Missing:\n{path}"
                )

            payload = load_json(
                path
            )

            if (
                "valid_metrics"
                not in payload
                or
                "external_metrics"
                not in payload
            ):

                raise RuntimeError(
                    f"{path}: "
                    "missing valid_metrics/"
                    "external_metrics"
                )

            for metric in METRICS:

                row[
                    f"{model_name}_internal_{metric}"
                ] = float(
                    payload[
                        "valid_metrics"
                    ][metric]
                )

                row[
                    f"{model_name}_external_{metric}"
                ] = float(
                    payload[
                        "external_metrics"
                    ][metric]
                )

            row[
                f"{model_name}_best_epoch"
            ] = int(
                payload[
                    "best_epoch"
                ]
            )

        per_fold.append(
            row
        )

    return per_fold


def summarize_baselines(
    per_fold,
    split,
):

    summary = {}

    for model_name in BASELINES:

        summary[
            model_name
        ] = {}

        for metric in METRICS:

            values = [
                row[
                    f"{model_name}_{split}_{metric}"
                ]
                for row
                in per_fold
            ]

            summary[
                model_name
            ][metric] = (
                mean_std(
                    values
                )
            )

    return summary


def summary_to_rows(
    summary,
):

    rows = []

    for (
        method,
        metrics,
    ) in summary.items():

        row = {
            "Method":
                method,
        }

        for metric in METRICS:

            row[
                f"{metric}_mean"
            ] = metrics[
                metric
            ][
                "mean"
            ]

            row[
                f"{metric}_std"
            ] = metrics[
                metric
            ][
                "std"
            ]

        rows.append(
            row
        )

    return rows


def load_ours_external_per_fold(
    ours_dir,
):

    path = (
        Path(
            ours_dir
        )
        / "external_per_fold_metrics.csv"
    )

    if not path.is_file():

        raise FileNotFoundError(
            path
        )

    rows = []

    with open(
        path,
        newline="",
        encoding="utf-8",
    ) as f:

        reader = csv.DictReader(
            f
        )

        for x in reader:

            rows.append(
                x
            )

    if len(rows) != 10:

        raise RuntimeError(
            "Expected 10 rows in "
            "ours external per-fold table; "
            f"found {len(rows)}"
        )

    by_fold = {
        int(
            row[
                "fold"
            ]
        ):
        row
        for row
        in rows
    }

    if (
        set(
            by_fold
        )
        != set(
            range(10)
        )
    ):

        raise RuntimeError(
            "Ours external table does "
            "not contain folds 0..9."
        )

    return by_fold


def build_combined_external(
    baseline_per_fold,
    ours_by_fold,
):

    combined = []

    ours_methods = [
        "Pure-SFT",
        "Pure-SFT+RAG",
        "ICL",
        "ICL+RAG",
    ]

    # Previous summarizer used AUC instead of ROC_AUC.
    ours_metric_map = {
        "ROC_AUC":
            "AUC",

        "PR_AUC":
            "PR_AUC",

        "MCC":
            "MCC",

        "F1":
            "F1",
    }

    for baseline_row in baseline_per_fold:

        fold = int(
            baseline_row[
                "fold"
            ]
        )

        ours_row = (
            ours_by_fold[
                fold
            ]
        )

        row = {
            "fold":
                fold,
        }

        # ----------------------------------------------------
        # Reproducible baselines
        # ----------------------------------------------------

        for model_name in BASELINES:

            for metric in METRICS:

                row[
                    f"{model_name}_{metric}"
                ] = float(
                    baseline_row[
                        f"{model_name}_external_{metric}"
                    ]
                )

        # ----------------------------------------------------
        # Our four frozen settings
        # ----------------------------------------------------

        for method in ours_methods:

            for (
                metric,
                old_metric,
            ) in ours_metric_map.items():

                key = (
                    f"{method}_"
                    f"{old_metric}"
                )

                if (
                    key
                    not in ours_row
                ):

                    raise RuntimeError(
                        f"Missing column "
                        f"{key!r} in "
                        "ours external CSV."
                    )

                row[
                    f"{method}_{metric}"
                ] = float(
                    ours_row[
                        key
                    ]
                )

        combined.append(
            row
        )

    return combined


def summarize_combined_external(
    combined,
):

    methods = [
        "ESM2-650M",
        "AntiBERTy",
        "AbLang",
        "Pure-SFT",
        "Pure-SFT+RAG",
        "ICL",
        "ICL+RAG",
    ]

    summary = {}

    for method in methods:

        summary[
            method
        ] = {}

        for metric in METRICS:

            values = [
                row[
                    f"{method}_{metric}"
                ]
                for row
                in combined
            ]

            summary[
                method
            ][metric] = (
                mean_std(
                    values
                )
            )

    return summary


def build_key_deltas(
    combined,
):

    """
    Descriptive paired fold-wise comparisons only.

    We intentionally do NOT perform a paired t-test because these
    repeated 90/10 holdouts are overlapping and are therefore not
    ten independent biological replicates.
    """

    comparisons = [
        (
            "Pure-SFT+RAG",
            "ESM2-650M",
        ),
        (
            "Pure-SFT+RAG",
            "AntiBERTy",
        ),
        (
            "Pure-SFT+RAG",
            "AbLang",
        ),
        (
            "ICL+RAG",
            "ESM2-650M",
        ),
        (
            "Pure-SFT+RAG",
            "Pure-SFT",
        ),
    ]

    rows = []

    for (
        method_a,
        method_b,
    ) in comparisons:

        for metric in METRICS:

            deltas = np.asarray(
                [
                    row[
                        f"{method_a}_{metric}"
                    ]
                    -
                    row[
                        f"{method_b}_{metric}"
                    ]
                    for row
                    in combined
                ],
                dtype=np.float64,
            )

            rows.append(
                {
                    "Comparison":
                        (
                            f"{method_a} - "
                            f"{method_b}"
                        ),

                    "Metric":
                        metric,

                    "Delta_mean":
                        float(
                            np.mean(
                                deltas
                            )
                        ),

                    "Delta_std":
                        float(
                            np.std(
                                deltas,
                                ddof=1,
                            )
                        ),

                    "Positive_folds":
                        int(
                            np.sum(
                                deltas > 0
                            )
                        ),

                    "Negative_folds":
                        int(
                            np.sum(
                                deltas < 0
                            )
                        ),

                    "Zero_folds":
                        int(
                            np.sum(
                                deltas == 0
                            )
                        ),
                }
            )

    return rows


def print_table(
    title,
    summary,
):

    print(
        "\n"
        + "=" * 110
    )

    print(
        title
    )

    print(
        "=" * 110
    )

    print(
        f"{'Method':<20s}"
        f"{'ROC-AUC':>22s}"
        f"{'PR-AUC':>22s}"
        f"{'MCC':>22s}"
        f"{'F1':>22s}"
    )

    print(
        "-" * 108
    )

    for (
        method,
        metrics,
    ) in summary.items():

        vals = []

        for metric in METRICS:

            stat = metrics[
                metric
            ]

            vals.append(
                f"{stat['mean']:.4f} "
                f"± "
                f"{stat['std']:.4f}"
            )

        print(
            f"{method:<20s}"
            f"{vals[0]:>22s}"
            f"{vals[1]:>22s}"
            f"{vals[2]:>22s}"
            f"{vals[3]:>22s}"
        )

    print(
        "=" * 110
    )


def main():

    args = parse_args()

    out_dir = Path(
        args.output_dir
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # 1. Load three self-run baselines
    # ========================================================

    baseline_per_fold = (
        load_baselines()
    )

    save_csv(
        out_dir
        / "baseline_all_metrics_per_fold.csv",
        baseline_per_fold,
    )

    # ========================================================
    # 2. Internal summary
    # ========================================================

    internal_summary = (
        summarize_baselines(
            baseline_per_fold,
            "internal",
        )
    )

    save_csv(
        out_dir
        / "baseline_internal_summary.csv",
        summary_to_rows(
            internal_summary
        ),
    )

    with (
        out_dir
        / "baseline_internal_summary.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            internal_summary,
            f,
            indent=2,
        )

    # ========================================================
    # 3. External baseline summary
    # ========================================================

    external_baseline_summary = (
        summarize_baselines(
            baseline_per_fold,
            "external",
        )
    )

    save_csv(
        out_dir
        / "baseline_external_summary.csv",
        summary_to_rows(
            external_baseline_summary
        ),
    )

    with (
        out_dir
        / "baseline_external_summary.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            external_baseline_summary,
            f,
            indent=2,
        )

    # ========================================================
    # 4. Merge with Pure-SFT / RAG / ICL results
    # ========================================================

    ours_by_fold = (
        load_ours_external_per_fold(
            args.ours_external_dir
        )
    )

    combined = (
        build_combined_external(
            baseline_per_fold,
            ours_by_fold,
        )
    )

    save_csv(
        out_dir
        / "combined_external_per_fold.csv",
        combined,
    )

    combined_summary = (
        summarize_combined_external(
            combined
        )
    )

    save_csv(
        out_dir
        / "combined_external_summary.csv",
        summary_to_rows(
            combined_summary
        ),
    )

    with (
        out_dir
        / "combined_external_summary.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            combined_summary,
            f,
            indent=2,
        )

    # ========================================================
    # 5. Descriptive paired fold-wise deltas
    # ========================================================

    delta_rows = (
        build_key_deltas(
            combined
        )
    )

    save_csv(
        out_dir
        / "combined_external_key_deltas.csv",
        delta_rows,
    )

    # ========================================================
    # Console
    # ========================================================

    print_table(
        (
            "PARATOPE SELF-RUN BASELINES "
            "— INTERNAL 10-HOLDOUT SUMMARY"
        ),
        internal_summary,
    )

    print_table(
        (
            "PARATOPE SELF-RUN BASELINES "
            "— INDEPENDENT EXTERNAL SUMMARY"
        ),
        external_baseline_summary,
    )

    print_table(
        (
            "PARATOPE INDEPENDENT EXTERNAL "
            "— COMBINED FINAL TABLE"
        ),
        combined_summary,
    )

    print(
        "\n"
        + "=" * 110
    )

    print(
        "KEY PAIRED FOLD-WISE DELTAS"
    )

    print(
        "=" * 110
    )

    for row in delta_rows:

        print(
            f"{row['Comparison']:<34s} "
            f"{row['Metric']:<8s} "
            f"{row['Delta_mean']:+.6f} "
            f"± {row['Delta_std']:.6f} "
            f"| positive="
            f"{row['Positive_folds']}/10"
        )

    print(
        "\nSaved to:"
    )

    print(
        f"  {out_dir}"
    )


if __name__ == "__main__":

    main()