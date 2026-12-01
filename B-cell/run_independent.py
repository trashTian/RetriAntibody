#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
B-cell independent evaluation:
Pure-SFT v4-final + EXACT SAME frozen RAG.

IMPORTANT
---------
This script DOES NOT recompute retrieval.

It reuses the already frozen retrieval cache produced for the
AntiBERTy transferability experiment:

    d* <= 6
    nearest labels unanimous
    TRAIN-only memory

Expected frozen retrieval audit:
    TEST N              = 3737
    neighbor d<=6       = 254
    unanimous RAG gate  = 239

Only the base predictions are replaced by the new v4-final
Pure-SFT predictions for seeds 42 / 888 / 2026.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
)

from scipy.stats import binomtest


# =============================================================================
# Paths
# =============================================================================

ROOT = Path(
    "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM"
)

PURE_ROOT = (
    ROOT
    / "trained_models/SFT"
    / "sft_bcell_independent_highcap_v4_final"
)

# Frozen retrieval cache already validated by the AntiBERTy experiment.
RETRIEVAL_CACHE = (
    ROOT
    / "results"
    / "bcell_independent_antiberty_frozen_rag_v1"
    / "frozen_retrieval_cache.csv"
)

OUTPUT_ROOT = (
    ROOT
    / "results"
    / "bcell_independent_puresft_frozen_rag_v4_final"
)

SEEDS = [42, 888, 2026]

EXPECTED_TEST_N = 3737
EXPECTED_NEIGHBOR_D6 = 254
EXPECTED_GATE_N = 239


# =============================================================================
# Hard audit: known new Pure-SFT results
# =============================================================================

EXPECTED_BASE = {

    42: {
        "accuracy": 0.28177682633128176,
        "macro_f1": 0.25844278290796824,
        "weighted_f1": 0.2669162169363641,
        "balanced_accuracy": 0.27014928275372657,
        "mcc": 0.12103756985819367,
    },

    888: {
        "accuracy": 0.28418517527428416,
        "macro_f1": 0.27926362176394665,
        "weighted_f1": 0.2848718447186158,
        "balanced_accuracy": 0.2756690572148542,
        "mcc": 0.12043044084186283,
    },

    2026: {
        "accuracy": 0.28686111854428686,
        "macro_f1": 0.28239835393816987,
        "weighted_f1": 0.29154917039542805,
        "balanced_accuracy": 0.27622489047864374,
        "mcc": 0.12495315908251314,
    },
}


# =============================================================================
# Metrics
# =============================================================================

def metrics(y_true, y_pred):

    return {
        "accuracy":
            float(
                accuracy_score(
                    y_true,
                    y_pred,
                )
            ),

        "macro_f1":
            float(
                f1_score(
                    y_true,
                    y_pred,
                    average="macro",
                    zero_division=0,
                )
            ),

        "weighted_f1":
            float(
                f1_score(
                    y_true,
                    y_pred,
                    average="weighted",
                    zero_division=0,
                )
            ),

        "balanced_accuracy":
            float(
                balanced_accuracy_score(
                    y_true,
                    y_pred,
                )
            ),

        "mcc":
            float(
                matthews_corrcoef(
                    y_true,
                    y_pred,
                )
            ),
    }


def mean_std(values):

    x = np.asarray(
        values,
        dtype=float,
    )

    return (
        float(np.mean(x)),
        float(np.std(x, ddof=1)),
    )


# =============================================================================
# Frozen retrieval cache
# =============================================================================

def load_frozen_retrieval():

    if not RETRIEVAL_CACHE.is_file():

        raise FileNotFoundError(
            "\nFrozen retrieval cache not found:\n"
            f"{RETRIEVAL_CACHE}\n\n"
            "Do NOT silently recompute retrieval. "
            "Use the previously frozen cache."
        )

    df = pd.read_csv(
        RETRIEVAL_CACHE,
        dtype={
            "sample_id": str,
        },
    )

    if len(df) != EXPECTED_TEST_N:

        raise RuntimeError(
            f"Expected {EXPECTED_TEST_N} test rows, "
            f"got {len(df)}"
        )

    required = {
        "sample_id",
        "true_label",
        "nearest_distance",
        "memory_label",
        "rag_gate",
    }

    missing = (
        required
        - set(df.columns)
    )

    if missing:

        raise RuntimeError(
            f"Frozen retrieval cache missing columns: "
            f"{sorted(missing)}"
        )

    if df["sample_id"].duplicated().any():

        raise RuntimeError(
            "Duplicate sample_id in retrieval cache."
        )

    # -------------------------------------------------------------------------
    # Frozen protocol audit
    # -------------------------------------------------------------------------

    d = pd.to_numeric(
        df["nearest_distance"],
        errors="coerce",
    )

    neighbor_d6 = int(
        (
            (d >= 0)
            &
            (d <= 6)
        ).sum()
    )

    gate_n = int(
        (
            pd.to_numeric(
                df["rag_gate"],
                errors="raise",
            )
            == 1
        ).sum()
    )

    if neighbor_d6 != EXPECTED_NEIGHBOR_D6:

        raise RuntimeError(
            "\nFROZEN RETRIEVAL AUDIT FAILED\n"
            f"Expected neighbor d<=6 : "
            f"{EXPECTED_NEIGHBOR_D6}\n"
            f"Observed               : "
            f"{neighbor_d6}"
        )

    if gate_n != EXPECTED_GATE_N:

        raise RuntimeError(
            "\nFROZEN RAG GATE AUDIT FAILED\n"
            f"Expected gate : {EXPECTED_GATE_N}\n"
            f"Observed      : {gate_n}"
        )

    print(
        "=" * 110
    )

    print(
        "FROZEN RETRIEVAL CACHE: PASS"
    )

    print(
        "=" * 110
    )

    print(
        f"TEST N              : {len(df):,}"
    )

    print(
        f"Neighbor within d<=6: "
        f"{neighbor_d6} "
        f"({neighbor_d6/len(df):.3%})"
    )

    print(
        f"Unanimous RAG gate  : "
        f"{gate_n} "
        f"({gate_n/len(df):.3%})"
    )

    print(
        "=" * 110
    )

    return df


# =============================================================================
# One seed
# =============================================================================

def evaluate_seed(
    seed,
    retrieval,
):

    prediction_path = (
        PURE_ROOT
        / f"seed{seed}"
        / "final_test_predictions.csv"
    )

    if not prediction_path.is_file():

        raise FileNotFoundError(
            prediction_path
        )

    pred = pd.read_csv(
        prediction_path,
        dtype={
            "sample_id": str,
        },
    )

    required = {
        "sample_id",
        "true_label",
        "pred_label",
    }

    missing = (
        required
        - set(pred.columns)
    )

    if missing:

        raise RuntimeError(
            f"seed={seed}: prediction file "
            f"missing {sorted(missing)}"
        )

    if len(pred) != EXPECTED_TEST_N:

        raise RuntimeError(
            f"seed={seed}: expected "
            f"{EXPECTED_TEST_N} predictions, "
            f"got {len(pred)}"
        )

    if pred["sample_id"].duplicated().any():

        raise RuntimeError(
            f"seed={seed}: duplicate sample_id."
        )

    # -------------------------------------------------------------------------
    # Join by sample ID. Never rely on row order.
    # -------------------------------------------------------------------------

    df = pred.merge(
        retrieval[
            [
                "sample_id",
                "true_label",
                "nearest_distance",
                "memory_label",
                "rag_gate",
            ]
        ],

        on="sample_id",

        how="inner",

        suffixes=(
            "_model",
            "_retrieval",
        ),

        validate="one_to_one",
    )

    if len(df) != EXPECTED_TEST_N:

        raise RuntimeError(
            f"seed={seed}: sample-ID join produced "
            f"{len(df)} rows."
        )

    # -------------------------------------------------------------------------
    # Label identity audit
    # -------------------------------------------------------------------------

    y_model = (
        df["true_label_model"]
        .astype(int)
        .to_numpy()
    )

    y_retrieval = (
        df["true_label_retrieval"]
        .astype(int)
        .to_numpy()
    )

    if not np.array_equal(
        y_model,
        y_retrieval,
    ):

        bad = np.where(
            y_model != y_retrieval
        )[0]

        raise RuntimeError(
            f"seed={seed}: true-label mismatch "
            f"between Pure-SFT predictions and "
            f"frozen retrieval cache. "
            f"N={len(bad)}"
        )

    y_true = y_model

    base_pred = (
        df["pred_label"]
        .astype(int)
        .to_numpy()
    )

    rag_pred = (
        base_pred.copy()
    )

    gate = (
        df["rag_gate"]
        .astype(int)
        .to_numpy()
        == 1
    )

    memory_label = (
        df["memory_label"]
        .astype(int)
        .to_numpy()
    )

    if np.any(
        memory_label[gate] < 0
    ):

        raise RuntimeError(
            f"seed={seed}: gated sample "
            f"has invalid memory label."
        )

    # -------------------------------------------------------------------------
    # EXACT frozen utilization rule:
    # gated -> override by memory label
    # otherwise -> retain Pure-SFT prediction
    # -------------------------------------------------------------------------

    rag_pred[gate] = (
        memory_label[gate]
    )

    base_m = metrics(
        y_true,
        base_pred,
    )

    rag_m = metrics(
        y_true,
        rag_pred,
    )

    delta = {
        k:
            float(
                rag_m[k]
                -
                base_m[k]
            )
        for k in base_m
    }

    # -------------------------------------------------------------------------
    # HARD audit:
    # base metrics must reproduce the new v4-final metrics.json.
    # -------------------------------------------------------------------------

    expected = (
        EXPECTED_BASE[
            seed
        ]
    )

    for metric_name, expected_value in expected.items():

        observed = (
            base_m[
                metric_name
            ]
        )

        if not np.isclose(
            observed,
            expected_value,
            atol=1e-10,
            rtol=0.0,
        ):

            raise RuntimeError(
                f"\nseed={seed}: BASE METRIC AUDIT FAILED\n"
                f"{metric_name}\n"
                f"expected = {expected_value:.12f}\n"
                f"observed = {observed:.12f}\n"
            )

    # -------------------------------------------------------------------------
    # Per-sample diagnostics
    # -------------------------------------------------------------------------

    base_correct = (
        base_pred == y_true
    )

    rag_correct = (
        rag_pred == y_true
    )

    changed = (
        rag_pred != base_pred
    )

    rescued = (
        (~base_correct)
        &
        rag_correct
    )

    harmed = (
        base_correct
        &
        (~rag_correct)
    )

    rescued_n = int(
        rescued.sum()
    )

    harmed_n = int(
        harmed.sum()
    )

    net_n = (
        rescued_n
        -
        harmed_n
    )

    changed_n = int(
        changed.sum()
    )

    # Exact paired test among discordant outcomes.
    discordant_n = (
        rescued_n
        +
        harmed_n
    )

    if discordant_n > 0:

        mcnemar_p = float(
            binomtest(
                rescued_n,
                n=discordant_n,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )

    else:

        mcnemar_p = 1.0

    # -------------------------------------------------------------------------
    # Gated subset
    # -------------------------------------------------------------------------

    base_gate_acc = float(
        accuracy_score(
            y_true[gate],
            base_pred[gate],
        )
    )

    memory_gate_acc = float(
        accuracy_score(
            y_true[gate],
            memory_label[gate],
        )
    )

    # -------------------------------------------------------------------------
    # Save per-sample
    # -------------------------------------------------------------------------

    out_seed = (
        OUTPUT_ROOT
        / f"seed{seed}"
    )

    out_seed.mkdir(
        parents=True,
        exist_ok=True,
    )

    out_df = pd.DataFrame(
        {
            "sample_id":
                df["sample_id"],

            "true_label":
                y_true,

            "puresft_pred":
                base_pred,

            "rag_pred":
                rag_pred,

            "nearest_distance":
                df[
                    "nearest_distance"
                ],

            "memory_label":
                memory_label,

            "rag_gate":
                gate.astype(int),

            "changed":
                changed.astype(int),

            "base_correct":
                base_correct.astype(int),

            "rag_correct":
                rag_correct.astype(int),

            "rescued":
                rescued.astype(int),

            "harmed":
                harmed.astype(int),
        }
    )

    out_df.to_csv(
        out_seed
        / "per_sample_rag_predictions.csv",
        index=False,
    )

    summary = {

        "seed":
            seed,

        "test_n":
            int(len(df)),

        "frozen_retrieval": {
            "neighbor_d_le_6":
                EXPECTED_NEIGHBOR_D6,

            "rag_gate_n":
                EXPECTED_GATE_N,

            "rag_gate_fraction":
                float(
                    EXPECTED_GATE_N
                    /
                    EXPECTED_TEST_N
                ),

            "rule":
                (
                    "TRAIN-only full-sequence "
                    "Levenshtein; d*<=6; "
                    "nearest labels unanimous"
                ),

            "retuning":
                False,
        },

        "counts": {
            "changed":
                changed_n,

            "rescued":
                rescued_n,

            "harmed":
                harmed_n,

            "net_correct":
                net_n,
        },

        "gated_subset": {
            "puresft_accuracy":
                base_gate_acc,

            "memory_accuracy":
                memory_gate_acc,

            "delta":
                float(
                    memory_gate_acc
                    -
                    base_gate_acc
                ),
        },

        "puresft":
            base_m,

        "puresft_plus_rag":
            rag_m,

        "delta_rag_minus_pure":
            delta,

        "paired_exact_mcnemar_p":
            mcnemar_p,
    }

    with (
        out_seed
        / "summary.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
        )

    return summary


# =============================================================================
# Main
# =============================================================================

def main():

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    retrieval = (
        load_frozen_retrieval()
    )

    summaries = []

    for seed in SEEDS:

        print()
        print(
            "=" * 110
        )

        print(
            f"PURE-SFT + FROZEN RAG "
            f"— seed={seed}"
        )

        print(
            "=" * 110
        )

        s = evaluate_seed(
            seed,
            retrieval,
        )

        summaries.append(
            s
        )

        pure = s["puresft"]
        rag = s["puresft_plus_rag"]
        d = s["delta_rag_minus_pure"]
        c = s["counts"]
        g = s["gated_subset"]

        print(
            f"Pure-SFT ACC        : "
            f"{pure['accuracy']:.6f}"
        )

        print(
            f"Pure-SFT + RAG ACC  : "
            f"{rag['accuracy']:.6f}"
        )

        print(
            f"Δ ACC               : "
            f"{d['accuracy']:+.6f}"
        )

        print(
            f"Δ Macro-F1          : "
            f"{d['macro_f1']:+.6f}"
        )

        print(
            f"Δ Balanced ACC      : "
            f"{d['balanced_accuracy']:+.6f}"
        )

        print(
            f"Δ MCC               : "
            f"{d['mcc']:+.6f}"
        )

        print(
            f"Changed             : "
            f"{c['changed']}"
        )

        print(
            f"Rescued / harmed/net: "
            f"{c['rescued']} / "
            f"{c['harmed']} / "
            f"{c['net_correct']:+d}"
        )

        print(
            f"Gated subset ACC    : "
            f"{g['puresft_accuracy']:.6f} "
            f"-> "
            f"{g['memory_accuracy']:.6f}"
        )

        print(
            f"Paired exact p      : "
            f"{s['paired_exact_mcnemar_p']:.6g}"
        )

    # =========================================================================
    # 3-seed summary
    # =========================================================================

    metric_names = [
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "balanced_accuracy",
        "mcc",
    ]

    final = {
        "experiment":
            (
                "bcell_independent_"
                "puresft_frozen_rag_v4_final"
            ),

        "seeds":
            SEEDS,

        "frozen_retrieval": {
            "test_n":
                EXPECTED_TEST_N,

            "neighbor_d_le_6":
                EXPECTED_NEIGHBOR_D6,

            "rag_gate_n":
                EXPECTED_GATE_N,

            "rag_gate_fraction":
                float(
                    EXPECTED_GATE_N
                    /
                    EXPECTED_TEST_N
                ),

            "retuning":
                False,
        },

        "per_seed":
            summaries,

        "three_seed_summary":
            {},
    }

    print()
    print(
        "=" * 118
    )

    print(
        "B-CELL INDEPENDENT PURE-SFT + "
        "FROZEN RAG — 3-SEED SUMMARY"
    )

    print(
        "=" * 118
    )

    print(
        f"{'Metric':<22s}"
        f"{'Pure-SFT':>24s}"
        f"{'Pure-SFT+RAG':>24s}"
        f"{'Delta':>24s}"
        f"{'Positive':>12s}"
    )

    print(
        "-" * 106
    )

    csv_rows = []

    for metric in metric_names:

        pure_values = [
            x["puresft"][metric]
            for x in summaries
        ]

        rag_values = [
            x["puresft_plus_rag"][metric]
            for x in summaries
        ]

        delta_values = [
            x["delta_rag_minus_pure"][metric]
            for x in summaries
        ]

        pure_mean, pure_std = (
            mean_std(
                pure_values
            )
        )

        rag_mean, rag_std = (
            mean_std(
                rag_values
            )
        )

        delta_mean, delta_std = (
            mean_std(
                delta_values
            )
        )

        positive = int(
            sum(
                x > 0
                for x in delta_values
            )
        )

        final[
            "three_seed_summary"
        ][
            metric
        ] = {

            "puresft_mean":
                pure_mean,

            "puresft_std":
                pure_std,

            "rag_mean":
                rag_mean,

            "rag_std":
                rag_std,

            "delta_mean":
                delta_mean,

            "delta_std":
                delta_std,

            "positive_seeds":
                positive,
        }

        print(
            f"{metric:<22s}"
            f"{pure_mean:10.6f} ± {pure_std:<9.6f}"
            f"{rag_mean:10.6f} ± {rag_std:<9.6f}"
            f"{delta_mean:+10.6f} ± {delta_std:<9.6f}"
            f"{positive:>9d}/3"
        )

        csv_rows.append(
            {
                "metric":
                    metric,

                "puresft_mean":
                    pure_mean,

                "puresft_std":
                    pure_std,

                "rag_mean":
                    rag_mean,

                "rag_std":
                    rag_std,

                "delta_mean":
                    delta_mean,

                "delta_std":
                    delta_std,

                "positive_seeds":
                    positive,
            }
        )

    with (
        OUTPUT_ROOT
        / "summary_3seed.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            final,
            f,
            indent=2,
        )

    pd.DataFrame(
        csv_rows
    ).to_csv(
        OUTPUT_ROOT
        / "summary_3seed.csv",
        index=False,
    )

    print(
        "=" * 118
    )

    print(
        f"Saved to:\n"
        f"{OUTPUT_ROOT}"
    )

    print(
        "=" * 118
    )


if __name__ == "__main__":
    main()