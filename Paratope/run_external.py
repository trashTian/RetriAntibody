#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Frozen independent-test evaluation for Paratope.

This script reuses the already-frozen:
    infer_paratope_icl_plus_rag.py

The ONLY evaluation-level modification is:
    - do NOT select a decision threshold on the external test labels
    - use fixed threshold = 0.5 for MCC/F1/Accuracy/Precision/Recall

ROC-AUC and PR-AUC remain threshold-free.

Models, retrieval, ICL, RAG, and fusion parameters are unchanged.
"""

import os
import sys
import json

import numpy as np

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
)

import run_main as base


# ============================================================
# Frozen external evaluation protocol
# ============================================================

FIXED_THRESHOLD = 0.5

RESULT_ROOT = (
    "/HARD-DATA/GPJ/AIDD_4_immune/"
    "UnifyLLM/results/"
    "paratope_paraem_external_frozen_v1"
)


# ============================================================
# Capture metrics printed by the original implementation
# ============================================================

captured_metrics = {}

original_print_metrics = (
    base.print_metrics
)


def frozen_calculate_metrics(
    y_true,
    y_prob,
):
    """
    Independent-test metrics.

    IMPORTANT:
        The external labels are NOT used for threshold selection.

    Threshold-free:
        ROC-AUC
        PR-AUC

    Fixed operating point:
        threshold = 0.5
        MCC / F1 / Accuracy / Precision / Recall
    """

    y_true = np.asarray(
        y_true,
        dtype=np.int64,
    ).reshape(-1)

    y_prob = np.asarray(
        y_prob,
        dtype=np.float64,
    ).reshape(-1)

    if (
        y_true.shape
        != y_prob.shape
    ):
        raise RuntimeError(
            f"Shape mismatch: "
            f"y_true={y_true.shape}, "
            f"y_prob={y_prob.shape}"
        )

    if not np.all(
        np.isfinite(
            y_prob
        )
    ):
        raise RuntimeError(
            "Non-finite probabilities detected."
        )

    auc = float(
        roc_auc_score(
            y_true,
            y_prob,
        )
    )

    pr_auc = float(
        average_precision_score(
            y_true,
            y_prob,
        )
    )

    preds = (
        y_prob
        >= FIXED_THRESHOLD
    ).astype(
        np.int64
    )

    return {
        "AUC":
            auc,

        "PR_AUC":
            pr_auc,

        "MCC":
            float(
                matthews_corrcoef(
                    y_true,
                    preds,
                )
            ),

        "F1":
            float(
                f1_score(
                    y_true,
                    preds,
                    zero_division=0,
                )
            ),

        "Accuracy":
            float(
                accuracy_score(
                    y_true,
                    preds,
                )
            ),

        "Precision":
            float(
                precision_score(
                    y_true,
                    preds,
                    zero_division=0,
                )
            ),

        "Recall":
            float(
                recall_score(
                    y_true,
                    preds,
                    zero_division=0,
                )
            ),

        "Threshold":
            float(
                FIXED_THRESHOLD
            ),
    }


def capture_print_metrics(
    title,
    metrics,
):
    """
    Keep original console output and additionally
    capture metrics for machine-readable JSON.
    """

    original_print_metrics(
        title,
        metrics,
    )

    captured_metrics[
        str(title)
    ] = {
        str(k): float(v)
        for k, v
        in metrics.items()
    }


def get_fold_idx():
    """
    Read --fold_idx without changing the argument
    parser of the original script.
    """

    if "--fold_idx" not in sys.argv:
        return 0

    idx = (
        sys.argv.index(
            "--fold_idx"
        )
    )

    if (
        idx + 1
        >= len(sys.argv)
    ):
        raise RuntimeError(
            "--fold_idx has no value."
        )

    return int(
        sys.argv[
            idx + 1
        ]
    )


def main():

    fold_idx = (
        get_fold_idx()
    )

    if not (
        0 <= fold_idx <= 9
    ):
        raise ValueError(
            f"Invalid fold_idx: "
            f"{fold_idx}"
        )

    # --------------------------------------------------------
    # Monkey-patch evaluation ONLY.
    #
    # Everything else:
    #     model loading
    #     ICL inference
    #     SFT inference
    #     residue embedding
    #     retrieval
    #     RAG evidence
    #     fusion
    #
    # is reused unchanged.
    # --------------------------------------------------------

    base.calculate_metrics = (
        frozen_calculate_metrics
    )

    base.print_metrics = (
        capture_print_metrics
    )

    print(
        "\n"
        + "=" * 80
    )

    print(
        "PARATOPE INDEPENDENT EXTERNAL "
        "FROZEN EVALUATION"
    )

    print(
        "=" * 80
    )

    print(
        f"Fold                 : "
        f"{fold_idx}"
    )

    print(
        f"Decision threshold   : "
        f"{FIXED_THRESHOLD}"
    )

    print(
        "Threshold selection   : "
        "DISABLED on external set"
    )

    print(
        "Retraining            : NO"
    )

    print(
        "External tuning       : NO"
    )

    print(
        "=" * 80
    )

    # --------------------------------------------------------
    # Run original frozen method.
    # --------------------------------------------------------

    base.main()

    # --------------------------------------------------------
    # Save structured metrics
    # --------------------------------------------------------

    os.makedirs(
        RESULT_ROOT,
        exist_ok=True,
    )

    output_path = os.path.join(
        RESULT_ROOT,
        f"fold_{fold_idx}_metrics.json",
    )

    payload = {
        "experiment":
            "paratope_paraem_external_frozen_v1",

        "fold_idx":
            int(
                fold_idx
            ),

        "evaluation_set":
            (
                "ParaEM/SAbDab2 external; "
                "strict six-CDR QC; "
                "ATUE-relative >=95% "
                "VH/VL homology excluded"
            ),

        "external_antibodies":
            198,

        "external_cdrs":
            1188,

        "decision_threshold":
            float(
                FIXED_THRESHOLD
            ),

        "threshold_selected_on_external":
            False,

        "retrained":
            False,

        "external_parameter_tuning":
            False,

        "frozen_retrieval": {
            "icl_num_demos":
                3,

            "icl_preselect":
                64,

            "rag_k":
                32,

            "rag_temperature":
                0.07,

            "fusion_alpha":
                0.5,

            "retrieval_space":
                "esm",
        },

        "metrics":
            captured_metrics,
    }

    with open(
        output_path,
        "w",
    ) as f:

        json.dump(
            payload,
            f,
            indent=2,
        )

    print(
        "\n"
        + "=" * 80
    )

    print(
        "FROZEN EXTERNAL EVALUATION: PASS"
    )

    print(
        f"Metrics saved to:\n"
        f"{output_path}"
    )

    print(
        "=" * 80
    )


if __name__ == "__main__":
    main()