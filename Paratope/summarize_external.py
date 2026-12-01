#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import json
from pathlib import Path

import numpy as np


# =============================================================================
# Configuration
# =============================================================================

ROOT = Path(
    "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/results/"
    "paratope_paraem_external_frozen_v1"
)

METRICS = [
    "AUC",
    "PR_AUC",
    "MCC",
    "F1",
]

# Display name -> prefix stored in fold_X_metrics.json
METHODS = {
    "Pure-SFT":
        "PURE SFT",

    "Pure-SFT+RAG":
        "SFT + TEST-TIME RAG",

    "ICL":
        "MULTI-HOOK ICL",

    "ICL+RAG":
        "ICL + TEST-TIME RAG",
}


# =============================================================================
# Utilities
# =============================================================================

def resolve_method(
    metrics,
    prefix,
):
    """
    Find one method entry in the metrics JSON by its stable title prefix.

    Example JSON keys:
        PURE SFT — Fold 0
        SFT + TEST-TIME RAG — Fold 0
        MULTI-HOOK ICL — Fold 0
        ICL + TEST-TIME RAG — Fold 0
    """

    matches = [
        key
        for key in metrics
        if key.startswith(prefix)
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Could not uniquely resolve method prefix={prefix!r}; "
            f"matches={matches}; "
            f"available={list(metrics.keys())}"
        )

    return metrics[
        matches[0]
    ]


def mean_std(values):
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    return {
        "mean":
            float(
                np.mean(values)
            ),

        # sample SD for 10-fold reporting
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

        "n":
            int(
                len(values)
            ),
    }


def delta_stats(values):
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    return {
        "mean":
            float(
                np.mean(values)
            ),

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

        "positive_folds":
            int(
                np.sum(
                    values > 0
                )
            ),

        "negative_folds":
            int(
                np.sum(
                    values < 0
                )
            ),

        "zero_folds":
            int(
                np.sum(
                    values == 0
                )
            ),
    }


# =============================================================================
# Load all 10 folds
# =============================================================================

rows = []


for fold in range(10):

    path = (
        ROOT
        / f"fold_{fold}_metrics.json"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Missing fold metrics:\n{path}"
        )

    with open(
        path,
        encoding="utf-8",
    ) as f:

        payload = json.load(f)

    metrics_dict = payload[
        "metrics"
    ]

    row = {
        "fold":
            fold,
    }

    # -------------------------------------------------------------------------
    # Resolve all four methods
    # -------------------------------------------------------------------------

    resolved = {}

    for (
        display_name,
        prefix,
    ) in METHODS.items():

        resolved[
            display_name
        ] = resolve_method(
            metrics_dict,
            prefix,
        )

    # -------------------------------------------------------------------------
    # Per-method metrics
    # -------------------------------------------------------------------------

    for method in METHODS:

        for metric in METRICS:

            row[
                f"{method}_{metric}"
            ] = float(
                resolved[
                    method
                ][metric]
            )

    # -------------------------------------------------------------------------
    # Main deltas
    # -------------------------------------------------------------------------

    for metric in METRICS:

        pure = row[
            f"Pure-SFT_{metric}"
        ]

        rag = row[
            f"Pure-SFT+RAG_{metric}"
        ]

        icl = row[
            f"ICL_{metric}"
        ]

        final = row[
            f"ICL+RAG_{metric}"
        ]

        # Component contribution relative to Pure-SFT
        row[
            f"Delta_RAG_vs_Pure_{metric}"
        ] = (
            rag - pure
        )

        row[
            f"Delta_ICL_vs_Pure_{metric}"
        ] = (
            icl - pure
        )

        row[
            f"Delta_Final_vs_Pure_{metric}"
        ] = (
            final - pure
        )

        # Complementarity diagnostics
        row[
            f"Delta_Final_vs_ICL_{metric}"
        ] = (
            final - icl
        )

        row[
            f"Delta_Final_vs_RAG_{metric}"
        ] = (
            final - rag
        )

    rows.append(
        row
    )


# =============================================================================
# Save per-fold table
# =============================================================================

per_fold_csv = (
    ROOT
    / "external_per_fold_metrics.csv"
)

with open(
    per_fold_csv,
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


# =============================================================================
# Aggregate four methods
# =============================================================================

summary = {
    "protocol":
        "paratope_independent_external_frozen_10fold",

    "n_folds":
        10,

    "external_antibodies":
        198,

    "external_cdrs":
        1188,

    "decision_threshold":
        0.5,

    "threshold_selected_on_external":
        False,

    "external_tuning":
        False,

    "methods": {},

    "deltas": {},
}


for method in METHODS:

    summary[
        "methods"
    ][method] = {}

    for metric in METRICS:

        values = [
            row[
                f"{method}_{metric}"
            ]
            for row in rows
        ]

        summary[
            "methods"
        ][method][metric] = (
            mean_std(
                values
            )
        )


# =============================================================================
# Aggregate paired fold-wise deltas
# =============================================================================

DELTA_SPECS = {
    "Pure-SFT+RAG - Pure-SFT":
        "Delta_RAG_vs_Pure",

    "ICL - Pure-SFT":
        "Delta_ICL_vs_Pure",

    "ICL+RAG - Pure-SFT":
        "Delta_Final_vs_Pure",

    "ICL+RAG - ICL":
        "Delta_Final_vs_ICL",

    "ICL+RAG - Pure-SFT+RAG":
        "Delta_Final_vs_RAG",
}


for (
    display_name,
    prefix,
) in DELTA_SPECS.items():

    summary[
        "deltas"
    ][display_name] = {}

    for metric in METRICS:

        values = [
            row[
                f"{prefix}_{metric}"
            ]
            for row in rows
        ]

        summary[
            "deltas"
        ][display_name][metric] = (
            delta_stats(
                values
            )
        )


# =============================================================================
# Save compact four-method summary CSV
# =============================================================================

summary_rows = []


for method in METHODS:

    row = {
        "Method":
            method,
    }

    for metric in METRICS:

        stat = (
            summary[
                "methods"
            ][method][metric]
        )

        row[
            f"{metric}_mean"
        ] = stat["mean"]

        row[
            f"{metric}_std"
        ] = stat["std"]

    summary_rows.append(
        row
    )


summary_csv = (
    ROOT
    / "external_summary_10fold.csv"
)

with open(
    summary_csv,
    "w",
    newline="",
    encoding="utf-8",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(
            summary_rows[0].keys()
        ),
    )

    writer.writeheader()

    writer.writerows(
        summary_rows
    )


# =============================================================================
# Save delta CSV
# =============================================================================

delta_rows = []


for (
    comparison,
    metrics,
) in summary[
    "deltas"
].items():

    row = {
        "Comparison":
            comparison,
    }

    for metric in METRICS:

        stat = metrics[
            metric
        ]

        row[
            f"{metric}_mean"
        ] = stat[
            "mean"
        ]

        row[
            f"{metric}_std"
        ] = stat[
            "std"
        ]

        row[
            f"{metric}_positive_folds"
        ] = stat[
            "positive_folds"
        ]

    delta_rows.append(
        row
    )


delta_csv = (
    ROOT
    / "external_delta_10fold.csv"
)

with open(
    delta_csv,
    "w",
    newline="",
    encoding="utf-8",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(
            delta_rows[0].keys()
        ),
    )

    writer.writeheader()

    writer.writerows(
        delta_rows
    )


# =============================================================================
# Save complete JSON
# =============================================================================

summary_json = (
    ROOT
    / "external_summary_10fold.json"
)

with open(
    summary_json,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        summary,
        f,
        indent=2,
        ensure_ascii=False,
    )


# =============================================================================
# Console output
# =============================================================================

print(
    "\n"
    + "=" * 108
)

print(
    "PARATOPE INDEPENDENT EXTERNAL TEST — "
    "10-FOLD FROZEN SUMMARY"
)

print(
    "=" * 108
)

print(
    "External antibodies : 198"
)

print(
    "External CDRs       : 1188"
)

print(
    "Decision threshold  : 0.5 (frozen)"
)

print(
    "External tuning     : NONE"
)

print(
    "Retraining          : NONE"
)

print(
    "-" * 108
)


# =============================================================================
# Four-method results
# =============================================================================

for method in METHODS:

    print(
        f"\n{method}"
    )

    for metric in METRICS:

        stat = (
            summary[
                "methods"
            ][method][metric]
        )

        print(
            f"{metric:<8s}: "
            f"{stat['mean']:.6f} "
            f"± "
            f"{stat['std']:.6f}"
        )


# =============================================================================
# Main deltas
# =============================================================================

print(
    "\n"
    + "-" * 108
)

print(
    "PAIRED FOLD-WISE DELTAS"
)

print(
    "-" * 108
)


for comparison in [
    "Pure-SFT+RAG - Pure-SFT",
    "ICL - Pure-SFT",
    "ICL+RAG - Pure-SFT",
    "ICL+RAG - ICL",
    "ICL+RAG - Pure-SFT+RAG",
]:

    print(
        f"\n{comparison}"
    )

    for metric in METRICS:

        stat = (
            summary[
                "deltas"
            ][comparison][metric]
        )

        print(
            f"{metric:<8s}: "
            f"{stat['mean']:+.6f} "
            f"± "
            f"{stat['std']:.6f} "
            f"| positive folds = "
            f"{stat['positive_folds']}/10"
        )


# =============================================================================
# Compact paper-ready table
# =============================================================================

print(
    "\n"
    + "=" * 108
)

print(
    "PAPER-READY TABLE"
)

print(
    "=" * 108
)

header = (
    f"{'Method':<22s}"
    f"{'ROC-AUC':>21s}"
    f"{'PR-AUC':>21s}"
    f"{'MCC':>21s}"
    f"{'F1':>21s}"
)

print(
    header
)

print(
    "-" * len(header)
)


for method in METHODS:

    values = []

    for metric in METRICS:

        stat = (
            summary[
                "methods"
            ][method][metric]
        )

        values.append(
            f"{stat['mean']:.4f} "
            f"± "
            f"{stat['std']:.4f}"
        )

    print(
        f"{method:<22s}"
        f"{values[0]:>21s}"
        f"{values[1]:>21s}"
        f"{values[2]:>21s}"
        f"{values[3]:>21s}"
    )


print(
    "=" * 108
)

print(
    "\nSaved:"
)

print(
    f"  {per_fold_csv}"
)

print(
    f"  {summary_csv}"
)

print(
    f"  {delta_csv}"
)

print(
    f"  {summary_json}"
)