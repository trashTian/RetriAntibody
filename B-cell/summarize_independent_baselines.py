#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
summarize_bcell_independent_baselines_3seed.py

Summarize B-cell independent-test reproducible baselines.

Expected structure:

trained_models/reproducible_baselines/bcell_independent_v1/
    esm2/
        seed42/metrics.json
        seed888/metrics.json
        seed2026/metrics.json
    antiberty/
        seed42/metrics.json
        seed888/metrics.json
        seed2026/metrics.json
    ablang/
        seed42/metrics.json
        seed888/metrics.json
        seed2026/metrics.json

Outputs:
    validation_per_seed.csv
    final_test_per_seed.csv
    validation_summary.csv
    final_test_summary.csv
    baseline_summary_3seed.json
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


MODELS = [
    ("esm2", "ESM2-650M"),
    ("antiberty", "AntiBERTy"),
    ("ablang", "AbLang-H"),
]

SEEDS = [
    42,
    888,
    2026,
]

METRICS = [
    "accuracy",
    "macro_f1",
    "weighted_f1",
    "balanced_accuracy",
    "mcc",
]


def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--input_root",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/"
            "trained_models/reproducible_baselines/"
            "bcell_independent_v1"
        ),
    )

    p.add_argument(
        "--output_dir",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/"
            "results/bcell_independent_baselines_3seed_summary"
        ),
    )

    return p.parse_args()


def load_metrics(path):

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as f:

        x = json.load(f)

    required = [
        "model",
        "seed",
        "best_epoch",
        "validation_metrics",
        "final_test_metrics",
    ]

    for key in required:

        if key not in x:

            raise RuntimeError(
                f"{path}: missing {key}"
            )

    return x


def fmt(mean, std):

    return (
        f"{mean:.4f} ± {std:.4f}"
    )


def summarize(rows):

    result = {}

    for metric in METRICS:

        values = np.asarray(
            [
                float(
                    row[metric]
                )
                for row in rows
            ],
            dtype=np.float64,
        )

        result[metric] = {
            "mean":
                float(
                    np.mean(values)
                ),

            # sample standard deviation across seeds
            "std":
                float(
                    np.std(
                        values,
                        ddof=1,
                    )
                ),

            "min":
                float(
                    np.min(values)
                ),

            "max":
                float(
                    np.max(values)
                ),

            "values":
                [
                    float(v)
                    for v in values
                ],
        }

    return result


def save_csv(path, rows, fieldnames):

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    args = parse_args()

    root = Path(
        args.input_root
    )

    out = Path(
        args.output_dir
    )

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_results = {}

    validation_per_seed = []
    test_per_seed = []

    print(
        "=" * 120
    )

    print(
        "B-CELL INDEPENDENT BASELINES — 3-SEED SUMMARY"
    )

    print(
        "=" * 120
    )

    # ============================================================
    # Load all runs
    # ============================================================

    for model_key, display_name in MODELS:

        model_results = []

        for seed in SEEDS:

            path = (
                root
                / model_key
                / f"seed{seed}"
                / "metrics.json"
            )

            if not path.is_file():

                raise FileNotFoundError(
                    path
                )

            x = load_metrics(
                path
            )

            if int(
                x["seed"]
            ) != seed:

                raise RuntimeError(
                    f"{path}: "
                    f"seed mismatch "
                    f"{x['seed']} != {seed}"
                )

            val = x[
                "validation_metrics"
            ]

            test = x[
                "final_test_metrics"
            ]

            row_val = {
                "model":
                    display_name,

                "model_key":
                    model_key,

                "seed":
                    seed,

                "best_epoch":
                    int(
                        x["best_epoch"]
                    ),
            }

            row_test = dict(
                row_val
            )

            for metric in METRICS:

                if metric not in val:

                    raise RuntimeError(
                        f"{path}: "
                        f"validation missing "
                        f"{metric}"
                    )

                if metric not in test:

                    raise RuntimeError(
                        f"{path}: "
                        f"final_test missing "
                        f"{metric}"
                    )

                row_val[
                    metric
                ] = float(
                    val[metric]
                )

                row_test[
                    metric
                ] = float(
                    test[metric]
                )

            validation_per_seed.append(
                row_val
            )

            test_per_seed.append(
                row_test
            )

            model_results.append(
                {
                    "seed":
                        seed,

                    "best_epoch":
                        int(
                            x[
                                "best_epoch"
                            ]
                        ),

                    "validation":
                        val,

                    "final_test":
                        test,
                }
            )

        all_results[
            model_key
        ] = {
            "display_name":
                display_name,

            "runs":
                model_results,
        }

    # ============================================================
    # Save per-seed files
    # ============================================================

    fields = [
        "model",
        "model_key",
        "seed",
        "best_epoch",
    ] + METRICS

    save_csv(
        out
        / "validation_per_seed.csv",
        validation_per_seed,
        fields,
    )

    save_csv(
        out
        / "final_test_per_seed.csv",
        test_per_seed,
        fields,
    )

    # ============================================================
    # Summary
    # ============================================================

    validation_summary_rows = []
    test_summary_rows = []

    final_json = {
        "seeds":
            SEEDS,

        "n_seeds":
            len(
                SEEDS
            ),

        "models":
            {},
    }

    for model_key, display_name in MODELS:

        val_rows = [
            row
            for row
            in validation_per_seed
            if row[
                "model_key"
            ] == model_key
        ]

        test_rows = [
            row
            for row
            in test_per_seed
            if row[
                "model_key"
            ] == model_key
        ]

        val_summary = summarize(
            val_rows
        )

        test_summary = summarize(
            test_rows
        )

        best_epochs = [
            int(
                row[
                    "best_epoch"
                ]
            )
            for row
            in test_rows
        ]

        final_json[
            "models"
        ][
            model_key
        ] = {
            "display_name":
                display_name,

            "best_epochs":
                best_epochs,

            "validation":
                val_summary,

            "final_test":
                test_summary,
        }

        val_out = {
            "model":
                display_name,

            "best_epochs":
                ",".join(
                    str(x)
                    for x
                    in best_epochs
                ),
        }

        test_out = dict(
            val_out
        )

        for metric in METRICS:

            val_out[
                metric
            ] = fmt(
                val_summary[
                    metric
                ][
                    "mean"
                ],
                val_summary[
                    metric
                ][
                    "std"
                ],
            )

            test_out[
                metric
            ] = fmt(
                test_summary[
                    metric
                ][
                    "mean"
                ],
                test_summary[
                    metric
                ][
                    "std"
                ],
            )

        validation_summary_rows.append(
            val_out
        )

        test_summary_rows.append(
            test_out
        )

    summary_fields = [
        "model",
        "best_epochs",
    ] + METRICS

    save_csv(
        out
        / "validation_summary.csv",
        validation_summary_rows,
        summary_fields,
    )

    save_csv(
        out
        / "final_test_summary.csv",
        test_summary_rows,
        summary_fields,
    )

    with open(
        out
        / "baseline_summary_3seed.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            final_json,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # ============================================================
    # Console
    # ============================================================

    print(
        "\n"
        + "=" * 120
    )

    print(
        "VALIDATION — 3 SEEDS"
    )

    print(
        "=" * 120
    )

    header = (
        f"{'Method':<18s}"
        f"{'ACC':>20s}"
        f"{'Macro-F1':>20s}"
        f"{'Balanced ACC':>20s}"
        f"{'MCC':>20s}"
    )

    print(
        header
    )

    print(
        "-" * 120
    )

    for model_key, display_name in MODELS:

        x = final_json[
            "models"
        ][
            model_key
        ][
            "validation"
        ]

        print(
            f"{display_name:<18s}"
            f"{fmt(x['accuracy']['mean'], x['accuracy']['std']):>20s}"
            f"{fmt(x['macro_f1']['mean'], x['macro_f1']['std']):>20s}"
            f"{fmt(x['balanced_accuracy']['mean'], x['balanced_accuracy']['std']):>20s}"
            f"{fmt(x['mcc']['mean'], x['mcc']['std']):>20s}"
        )

    print(
        "\n"
        + "=" * 120
    )

    print(
        "INDEPENDENT FINAL TEST — 3 SEEDS"
    )

    print(
        "=" * 120
    )

    print(
        header
    )

    print(
        "-" * 120
    )

    for model_key, display_name in MODELS:

        x = final_json[
            "models"
        ][
            model_key
        ][
            "final_test"
        ]

        print(
            f"{display_name:<18s}"
            f"{fmt(x['accuracy']['mean'], x['accuracy']['std']):>20s}"
            f"{fmt(x['macro_f1']['mean'], x['macro_f1']['std']):>20s}"
            f"{fmt(x['balanced_accuracy']['mean'], x['balanced_accuracy']['std']):>20s}"
            f"{fmt(x['mcc']['mean'], x['mcc']['std']):>20s}"
        )

    print(
        "\n"
        + "=" * 120
    )

    print(
        "PER-SEED FINAL TEST"
    )

    print(
        "=" * 120
    )

    for model_key, display_name in MODELS:

        print(
            f"\n{display_name}"
        )

        for row in test_per_seed:

            if row[
                "model_key"
            ] != model_key:

                continue

            print(
                f"  seed={row['seed']:<4d} "
                f"epoch={row['best_epoch']:<2d} | "
                f"ACC={row['accuracy']:.6f} | "
                f"MacroF1={row['macro_f1']:.6f} | "
                f"BalACC={row['balanced_accuracy']:.6f} | "
                f"MCC={row['mcc']:.6f}"
            )

    print(
        "\n"
        + "=" * 120
    )

    print(
        "B-CELL INDEPENDENT BASELINE SUMMARY: PASS"
    )

    print(
        "=" * 120
    )

    print(
        f"Saved to:\n  {out}"
    )


if __name__ == "__main__":

    main()