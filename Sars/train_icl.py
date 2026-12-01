#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import gc
import json
import shutil
import subprocess
import sys

from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

import torch

from datasets import load_from_disk

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    matthews_corrcoef,
    f1_score,
)

from transformers import TrainingArguments


# =====================================================================
# Reuse EXACT tested implementation from previous experiment
# =====================================================================

from icl_core import (
    SEED,

    Task4PureModel,

    RepertoireEpisodeDataset,
    RepertoireEpisodeCollator,
    RepertoireContextICLModel,

    CompactICLTrainer,

    compute_metrics as trainer_compute_metrics,

    get_tokenizers,
    infer_episode_dataset,
    run_eligibility,

    set_all_seeds,
    strip_module_prefix,
)


K = 2


# =====================================================================
# 1. Arguments
# =====================================================================

def parse_args():

    p = argparse.ArgumentParser(
        description=(
            "Frozen K=2 Repertoire-Context ICL "
            "10 outer-fold final evaluation"
        )
    )

    # ---------------------------------------------------------
    # Parent scheduling
    # ---------------------------------------------------------

    p.add_argument(
        "--fold_idx",
        type=int,
        default=-1,
        help="-1 = all 10 folds; 0..9 = selected outer fold",
    )

    p.add_argument(
        "--devices",
        type=str,
        default="0",
        help="Physical GPU IDs, e.g. 0,1,2,3",
    )

    # Parent launches child processes with this.
    p.add_argument(
        "--worker_fold",
        type=int,
        default=-1,
        help=argparse.SUPPRESS,
    )

    p.add_argument(
        "--device",
        type=str,
        default="cuda:0",
    )

    # ---------------------------------------------------------
    # Existing model paths
    # ---------------------------------------------------------

    p.add_argument(
        "--qwen_path",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/"
            "LLMModels/Qwen3-0.6B"
        ),
    )

    p.add_argument(
        "--esm_path",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/"
            "LLMModels/esm2_t33_650M_UR50D"
        ),
    )

    p.add_argument(
        "--mlp_ckpt",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/"
            "trained_models/pretrained/"
            "stage1_projector_weights.pt"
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
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/"
            "trained_models/sft/"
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

    # ---------------------------------------------------------
    # Final outputs
    # ---------------------------------------------------------

    p.add_argument(
        "--model_output_root",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/"
            "trained_models/"
            "task4_repertoire_context_icl_k2_outer10_final_v1_seed888"
        ),
    )

    p.add_argument(
        "--output_root",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/results/"
            "task4_repertoire_context_icl_k2_outer10_final_v1_seed888"
        ),
    )

    # ---------------------------------------------------------
    # FROZEN scientific settings
    # ---------------------------------------------------------

    p.add_argument(
        "--min_run_size",
        type=int,
        default=9,
    )

    p.add_argument(
        "--inner_val_fraction",
        type=float,
        default=0.10,
    )

    p.add_argument(
        "--epochs",
        type=float,
        default=5.0,
    )

    p.add_argument(
        "--qwen_lr",
        type=float,
        default=1e-4,
    )

    p.add_argument(
        "--weight_decay",
        type=float,
        default=0.01,
    )

    p.add_argument(
        "--warmup_ratio",
        type=float,
        default=0.03,
    )

    # ---------------------------------------------------------
    # Compute settings
    # ---------------------------------------------------------

    p.add_argument(
        "--batch_size",
        type=int,
        default=4,
    )

    p.add_argument(
        "--eval_batch_size",
        type=int,
        default=8,
    )

    p.add_argument(
        "--grad_accum",
        type=int,
        default=4,
    )

    p.add_argument(
        "--infer_batch_size",
        type=int,
        default=8,
    )

    p.add_argument(
        "--num_workers",
        type=int,
        default=4,
    )

    # Robustness draws.
    p.add_argument(
        "--context_repeats",
        type=int,
        default=20,
    )

    # Historical Task4PureModel compatibility.
    p.add_argument(
        "--esm_strategy",
        type=str,
        default="lora",
    )

    p.add_argument(
        "--qwen_strategy",
        type=str,
        default="lora",
    )

    p.add_argument(
        "--projector_lr",
        type=float,
        default=1e-4,
    )

    p.add_argument(
        "--esm_lr",
        type=float,
        default=5e-5,
    )

    p.add_argument(
        "--overwrite",
        action="store_true",
    )

    return p.parse_args()


# =====================================================================
# 2. Generic utilities
# =====================================================================

def dump_json(obj, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            obj,
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=True,
        )


def parse_devices(x):

    out = [
        z.strip()
        for z in str(x).split(",")
        if z.strip()
    ]

    if not out:
        raise ValueError(
            "--devices is empty"
        )

    return out


def sigmoid_np(z):

    z = np.asarray(
        z,
        dtype=np.float64,
    )

    z = np.clip(
        z,
        -60.0,
        60.0,
    )

    return (
        1.0
        /
        (
            1.0
            +
            np.exp(-z)
        )
    )


def youden_threshold(
    y,
    probability,
):

    y = np.asarray(
        y,
        dtype=np.int64,
    )

    p = np.asarray(
        probability,
        dtype=np.float64,
    )

    fpr, tpr, th = roc_curve(
        y,
        p,
    )

    good = np.isfinite(
        th
    )

    fpr = fpr[good]
    tpr = tpr[good]
    th = th[good]

    if len(th) == 0:
        return 0.5

    return float(
        th[
            int(
                np.argmax(
                    tpr - fpr
                )
            )
        ]
    )


def metrics_from_logit(
    y,
    logit,
):

    y = np.asarray(
        y,
        dtype=np.int64,
    )

    z = np.asarray(
        logit,
        dtype=np.float64,
    ).reshape(-1)

    if len(y) != len(z):
        raise RuntimeError(
            "Metric length mismatch."
        )

    if len(
        np.unique(y)
    ) != 2:
        raise RuntimeError(
            "Both classes required."
        )

    p = sigmoid_np(
        z
    )

    threshold = youden_threshold(
        y,
        p,
    )

    pred_youden = (
        p >= threshold
    ).astype(
        np.int64
    )

    pred_05 = (
        p >= 0.5
    ).astype(
        np.int64
    )

    return {

        "AUC":
            float(
                roc_auc_score(
                    y,
                    z,
                )
            ),

        "PR_AUC":
            float(
                average_precision_score(
                    y,
                    z,
                )
            ),

        "YoudenThreshold":
            float(
                threshold
            ),

        "MCC_Youden":
            float(
                matthews_corrcoef(
                    y,
                    pred_youden,
                )
            ),

        "F1_Youden":
            float(
                f1_score(
                    y,
                    pred_youden,
                    zero_division=0,
                )
            ),

        "MCC_05":
            float(
                matthews_corrcoef(
                    y,
                    pred_05,
                )
            ),

        "F1_05":
            float(
                f1_score(
                    y,
                    pred_05,
                    zero_division=0,
                )
            ),
    }


def mean_sd(x):

    x = np.asarray(
        x,
        dtype=np.float64,
    )

    mean = float(
        np.mean(x)
    )

    if len(x) > 1:
        sd = float(
            np.std(
                x,
                ddof=1,
            )
        )
    else:
        sd = 0.0

    return mean, sd


# =====================================================================
# 3. Paths
# =====================================================================

def outer_data_path(
    args,
    fold,
):

    return (
        Path(
            args.data_base_dir
        )
        /
        f"fold_{fold}"
    )


def outer_pure_model_path(
    args,
    fold,
):

    return (
        Path(
            args.pure_model_base_dir
        )
        /
        f"fold_{fold}"
        /
        f"pure_sft_sars_fold{fold}"
        /
        "pytorch_model.bin"
    )


def outer_pure_prediction_path(
    args,
    fold,
):

    return (
        Path(
            args.pure_result_dir
        )
        /
        f"fold_{fold}"
        /
        "sequence_predictions.csv"
    )


def fold_model_dir(
    args,
    fold,
):

    return (
        Path(
            args.model_output_root
        )
        /
        f"fold_{fold}"
        /
        "K_2"
    )


def fold_result_dir(
    args,
    fold,
):

    return (
        Path(
            args.output_root
        )
        /
        f"fold_{fold}"
        /
        "K_2"
    )


# =====================================================================
# 4. Fixed internal Run split inside OUTER TRAIN
# =====================================================================

def build_run_table(
    raw_ds,
):

    runs = np.asarray(
        [
            str(x)
            for x
            in raw_ds["Run"]
        ],
        dtype=object,
    )

    labels = np.asarray(
        raw_ds["label"],
        dtype=np.int64,
    )

    run_to_idx = defaultdict(
        list
    )

    run_to_label = {}

    for i, (
        run,
        y,
    ) in enumerate(
        zip(
            runs,
            labels,
        )
    ):

        run = str(
            run
        )

        run_to_idx[
            run
        ].append(
            int(i)
        )

        if (
            run in run_to_label
            and
            run_to_label[run]
            != int(y)
        ):

            raise RuntimeError(
                f"Run {run} has inconsistent labels."
            )

        run_to_label[
            run
        ] = int(y)

    rows = []

    for run in sorted(
        run_to_idx
    ):

        rows.append({

            "Run":
                run,

            "label":
                int(
                    run_to_label[
                        run
                    ]
                ),

            "n_sequences":
                int(
                    len(
                        run_to_idx[
                            run
                        ]
                    )
                ),
        })

    return (
        pd.DataFrame(
            rows
        ),
        run_to_idx,
    )


def select_runs(
    raw_ds,
    run_to_idx,
    runs,
):

    idx = []

    for run in runs:

        idx.extend(
            run_to_idx[
                str(run)
            ]
        )

    idx = sorted(
        idx
    )

    return raw_ds.select(
        idx
    )


def make_inner_train_valid(
    args,
    outer_train,
    fold,
):

    table, run_to_idx = (
        build_run_table(
            outer_train
        )
    )

    needed = max(
        int(
            args.min_run_size
        ),
        K + 1,
    )

    eligible = (
        table[
            table[
                "n_sequences"
            ]
            >= needed
        ]
        .reset_index(
            drop=True
        )
    )

    run_y = (
        eligible[
            "label"
        ]
        .to_numpy(
            np.int64
        )
    )

    run_ids = (
        eligible[
            "Run"
        ]
        .to_numpy(
            object
        )
    )

    counts = (
        eligible
        .groupby(
            "label"
        )[
            "Run"
        ]
        .count()
        .to_dict()
    )

    if (
        len(
            np.unique(
                run_y
            )
        )
        != 2
    ):

        raise RuntimeError(
            f"Fold {fold}: eligible TRAIN "
            "does not contain both classes."
        )

    if min(
        counts.values()
    ) < 2:

        raise RuntimeError(
            f"Fold {fold}: insufficient eligible Runs: "
            f"{counts}"
        )

    train_runs, valid_runs = (
        train_test_split(

            run_ids,

            test_size=
                float(
                    args.inner_val_fraction
                ),

            random_state=
                SEED
                + 1000
                * int(fold)
                + 17,

            stratify=
                run_y,
        )
    )

    train_runs = sorted(
        str(x)
        for x
        in train_runs
    )

    valid_runs = sorted(
        str(x)
        for x
        in valid_runs
    )

    if (
        set(train_runs)
        &
        set(valid_runs)
    ):

        raise RuntimeError(
            "Inner Run leakage."
        )

    train_raw = select_runs(
        outer_train,
        run_to_idx,
        train_runs,
    )

    valid_raw = select_runs(
        outer_train,
        run_to_idx,
        valid_runs,
    )

    audit = {

        "needed_run_size":
            int(
                needed
            ),

        "n_outer_train_runs":
            int(
                len(
                    table
                )
            ),

        "n_eligible_outer_train_runs":
            int(
                len(
                    eligible
                )
            ),

        "eligible_run_class_counts":
            {
                str(
                    int(k)
                ):
                    int(v)

                for k, v
                in counts.items()
            },

        "n_inner_train_runs":
            int(
                len(
                    train_runs
                )
            ),

        "n_inner_valid_runs":
            int(
                len(
                    valid_runs
                )
            ),

        "n_inner_train_sequences":
            int(
                len(
                    train_raw
                )
            ),

        "n_inner_valid_sequences":
            int(
                len(
                    valid_raw
                )
            ),
    }

    return (
        train_raw,
        valid_raw,
        audit,
    )


# =====================================================================
# 5. Existing outer Pure-SFT
# =====================================================================

def load_outer_pure_model(
    args,
    fold,
    qtok,
    neg_id,
    pos_id,
):

    path = (
        outer_pure_model_path(
            args,
            fold,
        )
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Missing Pure-SFT checkpoint:\n{path}"
        )

    model = Task4PureModel(
        args,
        qtok,
        neg_id,
        pos_id,
    )

    state = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    state = strip_module_prefix(
        state
    )

    model.load_state_dict(
        state,
        strict=True,
    )

    print(
        "Loaded outer Pure-SFT strict=True:\n"
        f"{path}"
    )

    return model


def load_outer_pure_predictions(
    args,
    fold,
    outer_test,
):

    path = (
        outer_pure_prediction_path(
            args,
            fold,
        )
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Missing Pure-SFT predictions:\n{path}"
        )

    df = pd.read_csv(
        path
    )

    required = {
        "sample_id",
        "Run",
        "sequence",
        "label",
        "logit",
        "probability",
    }

    missing = (
        required
        -
        set(
            df.columns
        )
    )

    if missing:

        raise RuntimeError(
            f"{path} missing columns: "
            f"{sorted(missing)}"
        )

    raw_ids = np.asarray(
        outer_test[
            "sample_id"
        ],
        dtype=np.int64,
    )

    if not np.array_equal(

        raw_ids,

        df[
            "sample_id"
        ].to_numpy(
            np.int64
        ),
    ):

        raise RuntimeError(
            f"Fold {fold}: Pure ID mismatch."
        )

    raw_runs = np.asarray(
        [
            str(x)
            for x
            in outer_test["Run"]
        ],
        dtype=object,
    )

    if not np.array_equal(

        raw_runs,

        df[
            "Run"
        ].astype(
            str
        ).to_numpy(
            object
        ),
    ):

        raise RuntimeError(
            f"Fold {fold}: Pure Run mismatch."
        )

    raw_y = np.asarray(
        outer_test[
            "label"
        ],
        dtype=np.int64,
    )

    if not np.array_equal(

        raw_y,

        df[
            "label"
        ].to_numpy(
            np.int64
        ),
    ):

        raise RuntimeError(
            f"Fold {fold}: Pure label mismatch."
        )

    z = (
        df[
            "logit"
        ]
        .to_numpy(
            np.float64
        )
    )

    p = (
        df[
            "probability"
        ]
        .to_numpy(
            np.float64
        )
    )

    error = float(
        np.max(
            np.abs(
                sigmoid_np(z)
                -
                p
            )
        )
    )

    if error > 1e-5:

        raise RuntimeError(
            f"Fold {fold}: "
            f"Pure sigmoid mismatch={error}"
        )

    return df


# =====================================================================
# 6. One strict K=2 context draw
# =====================================================================

def align_same_diff(
    same,
    diff,
    fold,
    repeat,
):

    same = (
        same
        .sort_values(
            "sample_id"
        )
        .reset_index(
            drop=True
        )
    )

    diff = (
        diff
        .sort_values(
            "sample_id"
        )
        .reset_index(
            drop=True
        )
    )

    if not np.array_equal(

        same[
            "sample_id"
        ].to_numpy(
            np.int64
        ),

        diff[
            "sample_id"
        ].to_numpy(
            np.int64
        ),
    ):

        raise RuntimeError(
            f"Fold={fold} repeat={repeat}: "
            "same/diff ID mismatch."
        )

    if not np.array_equal(

        same[
            "label"
        ].to_numpy(
            np.int64
        ),

        diff[
            "label"
        ].to_numpy(
            np.int64
        ),
    ):

        raise RuntimeError(
            "same/diff label mismatch."
        )

    return (
        same,
        diff,
    )


def make_full_fallback_score(
    pure_df,
    eligible_df,
    score_column,
):

    score = (
        pure_df[
            "logit"
        ]
        .to_numpy(
            np.float64
        )
        .copy()
    )

    id_to_position = {

        int(sample_id):
            i

        for i, sample_id
        in enumerate(
            pure_df[
                "sample_id"
            ].to_numpy(
                np.int64
            )
        )
    }

    for row in eligible_df.itertuples():

        sid = int(
            row.sample_id
        )

        score[
            id_to_position[
                sid
            ]
        ] = float(
            getattr(
                row,
                score_column,
            )
        )

    return score


def evaluate_repeat(
    pure_df,
    same,
    diff,
    fold,
    repeat,
):

    same, diff = align_same_diff(
        same,
        diff,
        fold,
        repeat,
    )

    y_eligible = (
        same[
            "label"
        ]
        .to_numpy(
            np.int64
        )
    )

    y_full = (
        pure_df[
            "label"
        ]
        .to_numpy(
            np.int64
        )
    )

    scores = {

        "PureFull":
            pure_df[
                "logit"
            ].to_numpy(
                np.float64
            ),

        "PureEligible":
            same[
                "pure_logit"
            ].to_numpy(
                np.float64
            ),

        "ArithmeticEligible":
            same[
                "arithmetic_logit"
            ].to_numpy(
                np.float64
            ),

        "ContextOnlyEligible":
            same[
                "context_only_logit"
            ].to_numpy(
                np.float64
            ),

        "ICLSameEligible":
            same[
                "model_logit"
            ].to_numpy(
                np.float64
            ),

        "ICLDiffEligible":
            diff[
                "model_logit"
            ].to_numpy(
                np.float64
            ),

        "ArithmeticFullFallback":
            make_full_fallback_score(
                pure_df,
                same,
                "arithmetic_logit",
            ),

        "ICLFullFallback":
            make_full_fallback_score(
                pure_df,
                same,
                "model_logit",
            ),
    }

    row = {

        "fold":
            int(
                fold
            ),

        "context_repeat":
            int(
                repeat
            ),

        "n_full_queries":
            int(
                len(
                    pure_df
                )
            ),

        "n_eligible_queries":
            int(
                len(
                    same
                )
            ),

        "n_eligible_runs":
            int(
                same[
                    "Run"
                ].nunique()
            ),
    }

    full_methods = {
        "PureFull",
        "ArithmeticFullFallback",
        "ICLFullFallback",
    }

    for method, score in scores.items():

        if method in full_methods:

            metric = metrics_from_logit(
                y_full,
                score,
            )

        else:

            metric = metrics_from_logit(
                y_eligible,
                score,
            )

        for key, value in metric.items():

            row[
                f"{method}_{key}"
            ] = float(
                value
            )

    row[
        "ICLFull_minus_PureFull_AUC"
    ] = (
        row[
            "ICLFullFallback_AUC"
        ]
        -
        row[
            "PureFull_AUC"
        ]
    )

    row[
        "ICLFull_minus_ArithmeticFull_AUC"
    ] = (
        row[
            "ICLFullFallback_AUC"
        ]
        -
        row[
            "ArithmeticFullFallback_AUC"
        ]
    )

    row[
        "ICLEligible_minus_PureEligible_AUC"
    ] = (
        row[
            "ICLSameEligible_AUC"
        ]
        -
        row[
            "PureEligible_AUC"
        ]
    )

    row[
        "ICLEligible_minus_ArithmeticEligible_AUC"
    ] = (
        row[
            "ICLSameEligible_AUC"
        ]
        -
        row[
            "ArithmeticEligible_AUC"
        ]
    )

    row[
        "ICLEligible_minus_ICLDiff_AUC"
    ] = (
        row[
            "ICLSameEligible_AUC"
        ]
        -
        row[
            "ICLDiffEligible_AUC"
        ]
    )

    return row


def summarize_draws(
    repeat_df,
):

    methods = [
        "PureFull",
        "ArithmeticFullFallback",
        "ICLFullFallback",

        "PureEligible",
        "ArithmeticEligible",
        "ContextOnlyEligible",
        "ICLSameEligible",
        "ICLDiffEligible",
    ]

    metrics = [
        "AUC",
        "PR_AUC",
        "MCC_Youden",
        "F1_Youden",
        "MCC_05",
        "F1_05",
    ]

    method_summary = {}

    for method in methods:

        method_summary[
            method
        ] = {}

        for metric in metrics:

            values = (
                repeat_df[
                    f"{method}_{metric}"
                ]
                .to_numpy(
                    np.float64
                )
            )

            mean, sd = mean_sd(
                values
            )

            method_summary[
                method
            ][
                metric
            ] = {

                "mean_over_draws":
                    mean,

                "sd_over_draws":
                    sd,
            }

    delta_summary = {}

    for name in [

        "ICLFull_minus_PureFull_AUC",
        "ICLFull_minus_ArithmeticFull_AUC",

        "ICLEligible_minus_PureEligible_AUC",
        "ICLEligible_minus_ArithmeticEligible_AUC",
        "ICLEligible_minus_ICLDiff_AUC",
    ]:

        values = (
            repeat_df[
                name
            ]
            .to_numpy(
                np.float64
            )
        )

        mean, sd = mean_sd(
            values
        )

        delta_summary[
            name
        ] = {

            "mean_over_draws":
                mean,

            "sd_over_draws":
                sd,

            "positive_draws":
                int(
                    np.sum(
                        values
                        > 0
                    )
                ),

            "n_draws":
                int(
                    len(
                        values
                    )
                ),
        }

    return (
        method_summary,
        delta_summary,
    )


# =====================================================================
# 7. Run one final outer fold
# =====================================================================

def run_outer_fold(
    args,
    fold,
):

    set_all_seeds(
        SEED
        + 10000
        * int(fold)
        + K
    )

    result_dir = (
        fold_result_dir(
            args,
            fold,
        )
    )

    model_dir = (
        fold_model_dir(
            args,
            fold,
        )
    )

    summary_path = (
        result_dir
        /
        "fold_summary.json"
    )

    if (
        summary_path.exists()
        and
        not args.overwrite
    ):

        print(
            f"[SKIP] fold={fold}\n"
            f"{summary_path}"
        )

        return

    if args.overwrite:

        for directory in [
            result_dir,
            model_dir,
        ]:

            if directory.exists():

                shutil.rmtree(
                    directory
                )

    result_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    data_path = outer_data_path(
        args,
        fold,
    )

    ds = load_from_disk(
        str(
            data_path
        )
    )

    outer_train = ds[
        "train"
    ]

    outer_test = ds[
        "test"
    ]

    train_runs = set(
        str(x)
        for x
        in outer_train[
            "Run"
        ]
    )

    test_runs = set(
        str(x)
        for x
        in outer_test[
            "Run"
        ]
    )

    overlap = (
        train_runs
        &
        test_runs
    )

    if overlap:

        raise RuntimeError(
            f"Fold {fold}: outer Run leakage."
        )

    inner_train, inner_valid, split_audit = (
        make_inner_train_valid(
            args,
            outer_train,
            fold,
        )
    )

    qtok, etok, neg_id, pos_id = (
        get_tokenizers(
            args
        )
    )

    # ---------------------------------------------------------
    # Outer-test coverage
    # ---------------------------------------------------------

    eligibility = run_eligibility(
        outer_test,
        K,
        args.min_run_size,
    )

    eligibility.to_csv(
        result_dir
        /
        "outer_test_run_eligibility.csv",
        index=False,
    )

    eligible_runs = set(
        eligibility.loc[
            eligibility[
                "eligible"
            ],
            "Run",
        ]
        .astype(str)
        .tolist()
    )

    n_eligible = int(
        sum(
            str(run)
            in eligible_runs

            for run
            in outer_test[
                "Run"
            ]
        )
    )

    coverage = float(
        n_eligible
        /
        len(
            outer_test
        )
    )

    print(
        "\n"
        + "=" * 140
    )

    print(
        f"FINAL OUTER FOLD {fold} | K=2"
    )

    print(
        "=" * 140
    )

    print(
        f"OUTER TRAIN : {len(outer_train):,}"
    )

    print(
        f"OUTER TEST  : {len(outer_test):,}"
    )

    print(
        f"ICL train   : {len(inner_train):,}"
    )

    print(
        f"ICL valid   : {len(inner_valid):,}"
    )

    print(
        f"eligible    : "
        f"{n_eligible:,}/"
        f"{len(outer_test):,} "
        f"({coverage:.2%})"
    )

    print(
        "K           : 2 FROZEN"
    )

    print(
        "=" * 140
    )

    # ---------------------------------------------------------
    # Pure initializer
    # ---------------------------------------------------------

    pure_model = (
        load_outer_pure_model(
            args,
            fold,
            qtok,
            neg_id,
            pos_id,
        )
    )

    model = (
        RepertoireContextICLModel(
            pure_model,
            qtok,
            neg_id,
            pos_id,
            K,
        )
    )

    del pure_model

    gc.collect()

    # ---------------------------------------------------------
    # ICL train / validation
    # ---------------------------------------------------------

    train_dataset = (
        RepertoireEpisodeDataset(
            inner_train,
            K,
            args.min_run_size,
            "same",
            True,
            seed=
                SEED
                + 100000
                * fold
                + 11,
        )
    )

    valid_dataset = (
        RepertoireEpisodeDataset(
            inner_valid,
            K,
            args.min_run_size,
            "same",
            False,
            seed=
                SEED
                + 100000
                * fold
                + 29,
            context_repeat=0,
        )
    )

    collator = (
        RepertoireEpisodeCollator(
            etok,
            include_metadata=False,
        )
    )

    training_args = TrainingArguments(

        output_dir=
            str(
                model_dir
            ),

        seed=
            SEED,

        data_seed=
            SEED,

        per_device_train_batch_size=
            int(
                args.batch_size
            ),

        per_device_eval_batch_size=
            int(
                args.eval_batch_size
            ),

        gradient_accumulation_steps=
            int(
                args.grad_accum
            ),

        num_train_epochs=
            float(
                args.epochs
            ),

        learning_rate=
            float(
                args.qwen_lr
            ),

        weight_decay=
            float(
                args.weight_decay
            ),

        warmup_ratio=
            float(
                args.warmup_ratio
            ),

        lr_scheduler_type=
            "cosine",

        bf16=
            True,

        gradient_checkpointing=
            False,

        max_grad_norm=
            1.0,

        logging_steps=
            10,

        eval_strategy=
            "epoch",

        save_strategy=
            "epoch",

        save_total_limit=
            2,

        load_best_model_at_end=
            True,

        metric_for_best_model=
            "eval_auc",

        greater_is_better=
            True,

        label_names=[
            "labels"
        ],

        remove_unused_columns=
            False,

        report_to=
            "none",

        ddp_find_unused_parameters=
            False,

        save_safetensors=
            False,

        save_only_model=
            False,

        dataloader_num_workers=
            int(
                args.num_workers
            ),

        dataloader_pin_memory=
            True,
    )

    trainer = (
        CompactICLTrainer(

            model=
                model,

            args=
                training_args,

            train_dataset=
                train_dataset,

            eval_dataset=
                valid_dataset,

            data_collator=
                collator,

            compute_metrics=
                trainer_compute_metrics,
        )
    )

    trainer.train()

    valid_metrics = trainer.evaluate(
        eval_dataset=
            valid_dataset,

        metric_key_prefix=
            "inner_valid",
    )

    model = (
        trainer
        .accelerator
        .unwrap_model(
            trainer.model
        )
    )

    # Save final best LoRA delta.
    trainable_names = {
        name
        for name, parameter
        in model.named_parameters()
        if parameter.requires_grad
    }

    full_state = (
        model.state_dict()
    )

    compact_state = {

        key:
            value
            .detach()
            .cpu()

        for key, value
        in full_state.items()

        if key
        in trainable_names
    }

    torch.save(
        compact_state,
        model_dir
        /
        "best_context_delta.bin",
    )

    # =========================================================
    # OUTER TEST begins here
    # =========================================================

    pure_df = (
        load_outer_pure_predictions(
            args,
            fold,
            outer_test,
        )
    )

    pure_logit_by_id = {

        int(
            row.sample_id
        ):
            float(
                row.logit
            )

        for row
        in pure_df.itertuples()
    }

    device = torch.device(
        args.device
    )

    model.to(
        device
    )

    model.eval()

    meta_collator = (
        RepertoireEpisodeCollator(
            etok,
            include_metadata=True,
        )
    )

    repeat_rows = []

    for repeat in range(
        int(
            args.context_repeats
        )
    ):

        same_dataset = (
            RepertoireEpisodeDataset(
                outer_test,
                K,
                args.min_run_size,
                "same",
                False,

                seed=
                    SEED
                    + 300000
                    + 1000
                    * fold
                    + 100
                    * K,

                context_repeat=
                    repeat,
            )
        )

        diff_dataset = (
            RepertoireEpisodeDataset(
                outer_test,
                K,
                args.min_run_size,
                "different",
                False,

                seed=
                    SEED
                    + 400000
                    + 1000
                    * fold
                    + 100
                    * K,

                context_repeat=
                    repeat,
            )
        )

        same = infer_episode_dataset(

            model,
            same_dataset,
            meta_collator,

            args.infer_batch_size,
            device,

            pure_logit_by_id,
            args.num_workers,
        )

        diff = infer_episode_dataset(

            model,
            diff_dataset,
            meta_collator,

            args.infer_batch_size,
            device,

            pure_logit_by_id,
            args.num_workers,
        )

        repeat_rows.append(
            evaluate_repeat(
                pure_df,
                same,
                diff,
                fold,
                repeat,
            )
        )

        print(
            f"[fold {fold}] "
            f"strict draw "
            f"{repeat + 1}/"
            f"{args.context_repeats}"
        )

    repeat_df = pd.DataFrame(
        repeat_rows
    )

    repeat_df.to_csv(
        result_dir
        /
        "strict_single_draw_metrics.csv",
        index=False,
    )

    method_summary, delta_summary = (
        summarize_draws(
            repeat_df
        )
    )

    summary = {

        "experiment":
            "Frozen K=2 Repertoire-Context ICL outer10 final v1",

        "fold":
            int(
                fold
            ),

        "K":
            2,

        "context_labels_used":
            False,

        "icl_outer_test_model_selection":
            False,

        "initializer":
            str(
                outer_pure_model_path(
                    args,
                    fold,
                )
            ),

        "protocol_note":
            (
                "ICL stage selected using only an internal "
                "Run-level split of OUTER TRAIN. "
                "Historical outer Pure-SFT initializer reused."
            ),

        "test_coverage": {

            "n_full_test_sequences":
                int(
                    len(
                        outer_test
                    )
                ),

            "n_eligible_sequences":
                int(
                    n_eligible
                ),

            "eligible_fraction":
                float(
                    coverage
                ),

            "n_full_test_runs":
                int(
                    len(
                        test_runs
                    )
                ),

            "n_eligible_runs":
                int(
                    len(
                        eligible_runs
                    )
                ),
        },

        "split_audit":
            split_audit,

        "training": {

            "epochs":
                float(
                    args.epochs
                ),

            "batch_size":
                int(
                    args.batch_size
                ),

            "grad_accum":
                int(
                    args.grad_accum
                ),

            "qwen_lr":
                float(
                    args.qwen_lr
                ),

            "best_checkpoint":
                trainer.state.best_model_checkpoint,

            "best_inner_valid_auc":
                (
                    None
                    if
                    trainer.state.best_metric
                    is None
                    else
                    float(
                        trainer.state.best_metric
                    )
                ),

            "valid_metrics":
                {
                    key:
                        float(value)
                        if isinstance(
                            value,
                            (
                                int,
                                float,
                                np.integer,
                                np.floating,
                            ),
                        )
                        else value

                    for key, value
                    in valid_metrics.items()
                },
        },

        "primary_strict_single_draw": {

            "n_draws":
                int(
                    args.context_repeats
                ),

            "methods":
                method_summary,

            "deltas":
                delta_summary,
        },

        "scope":
            (
                "ICL/context methods use additional same-Run "
                "sequences and are not information-equivalent "
                "to sequence-only inference."
            ),
    }

    dump_json(
        summary,
        summary_path,
    )

    print(
        "\n"
        + "-" * 140
    )

    print(
        f"FINAL FOLD {fold} STRICT K=2"
    )

    print(
        "-" * 140
    )

    for method in [

        "PureFull",
        "ArithmeticFullFallback",
        "ICLFullFallback",

        "PureEligible",
        "ArithmeticEligible",
        "ICLSameEligible",
        "ICLDiffEligible",
    ]:

        metric = method_summary[
            method
        ]

        print(

            f"{method:<25s} | "

            f"AUC="
            f"{metric['AUC']['mean_over_draws']:.6f} | "

            f"PR="
            f"{metric['PR_AUC']['mean_over_draws']:.6f} | "

            f"MCC="
            f"{metric['MCC_Youden']['mean_over_draws']:.6f} | "

            f"F1="
            f"{metric['F1_Youden']['mean_over_draws']:.6f}"
        )

    print(
        "-" * 140
    )

    del (
        trainer,
        model,
        train_dataset,
        valid_dataset,
    )

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =====================================================================
# 8. Multi-GPU parent scheduler
# =====================================================================

def run_logged(
    cmd,
    env,
    log_path,
):

    log_path = Path(
        log_path
    )

    log_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        log_path,
        "w",
        encoding="utf-8",
    ) as f:

        process = subprocess.Popen(

            cmd,

            env=
                env,

            stdout=
                f,

            stderr=
                subprocess.STDOUT,

            text=
                True,
        )

        return_code = (
            process.wait()
        )

    if return_code != 0:

        tail = "\n".join(

            log_path
            .read_text(
                encoding="utf-8",
                errors="replace",
            )
            .splitlines()[
                -120:
            ]
        )

        raise RuntimeError(

            f"Child failed "
            f"exit={return_code}\n"
            f"LOG={log_path}\n"
            f"{tail}"
        )


def child_command(
    args,
    fold,
):

    command = [

        sys.executable,

        str(
            Path(
                __file__
            ).resolve()
        ),

        "--worker_fold",
        str(
            fold
        ),

        "--device",
        "cuda:0",

        "--qwen_path",
        args.qwen_path,

        "--esm_path",
        args.esm_path,

        "--mlp_ckpt",
        args.mlp_ckpt,

        "--data_base_dir",
        args.data_base_dir,

        "--pure_model_base_dir",
        args.pure_model_base_dir,

        "--pure_result_dir",
        args.pure_result_dir,

        "--model_output_root",
        args.model_output_root,

        "--output_root",
        args.output_root,

        "--min_run_size",
        str(
            args.min_run_size
        ),

        "--inner_val_fraction",
        str(
            args.inner_val_fraction
        ),

        "--epochs",
        str(
            args.epochs
        ),

        "--qwen_lr",
        str(
            args.qwen_lr
        ),

        "--weight_decay",
        str(
            args.weight_decay
        ),

        "--warmup_ratio",
        str(
            args.warmup_ratio
        ),

        "--batch_size",
        str(
            args.batch_size
        ),

        "--eval_batch_size",
        str(
            args.eval_batch_size
        ),

        "--grad_accum",
        str(
            args.grad_accum
        ),

        "--infer_batch_size",
        str(
            args.infer_batch_size
        ),

        "--num_workers",
        str(
            args.num_workers
        ),

        "--context_repeats",
        str(
            args.context_repeats
        ),

        "--esm_strategy",
        args.esm_strategy,

        "--qwen_strategy",
        args.qwen_strategy,

        "--projector_lr",
        str(
            args.projector_lr
        ),

        "--esm_lr",
        str(
            args.esm_lr
        ),
    ]

    if args.overwrite:

        command.append(
            "--overwrite"
        )

    return command


def run_one_child(
    args,
    fold,
    gpu,
):

    summary_path = (
        fold_result_dir(
            args,
            fold,
        )
        /
        "fold_summary.json"
    )

    if (
        summary_path.exists()
        and
        not args.overwrite
    ):

        print(
            f"[SKIP] fold={fold}"
        )

        return

    env = os.environ.copy()

    env[
        "CUDA_VISIBLE_DEVICES"
    ] = str(
        gpu
    )

    env.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        "expandable_segments:True",
    )

    log_path = (
        Path(
            args.output_root
        )
        /
        "logs"
        /
        f"fold_{fold}_final.log"
    )

    print(
        f"[START] fold={fold} "
        f"physical_gpu={gpu} "
        f"log={log_path}",
        flush=True,
    )

    run_logged(

        child_command(
            args,
            fold,
        ),

        env,

        log_path,
    )

    print(
        f"[DONE] fold={fold}",
        flush=True,
    )


def run_gpu_queue(
    args,
    gpu,
    fold_queue,
):

    for fold in fold_queue:

        run_one_child(
            args,
            fold,
            gpu,
        )


# =====================================================================
# 9. 10-fold aggregation
# =====================================================================

def get_method_value(
    summary,
    method,
    metric,
):

    return float(

        summary[
            "primary_strict_single_draw"
        ][
            "methods"
        ][
            method
        ][
            metric
        ][
            "mean_over_draws"
        ]
    )


def aggregate_final(
    args,
):

    summaries = []

    for fold in range(
        10
    ):

        path = (
            fold_result_dir(
                args,
                fold,
            )
            /
            "fold_summary.json"
        )

        if not path.exists():

            raise FileNotFoundError(
                f"Missing final fold {fold}:\n"
                f"{path}"
            )

        summaries.append(

            json.loads(

                path.read_text(
                    encoding="utf-8"
                )
            )
        )

    rows = []

    methods = [

        "PureFull",
        "ArithmeticFullFallback",
        "ICLFullFallback",

        "PureEligible",
        "ArithmeticEligible",
        "ContextOnlyEligible",
        "ICLSameEligible",
        "ICLDiffEligible",
    ]

    primary_metrics = [
        "AUC",
        "PR_AUC",
        "MCC_Youden",
        "F1_Youden",
    ]

    for summary in summaries:

        row = {

            "fold":
                int(
                    summary[
                        "fold"
                    ]
                ),

            "eligible_fraction":
                float(
                    summary[
                        "test_coverage"
                    ][
                        "eligible_fraction"
                    ]
                ),
        }

        for method in methods:

            for metric in primary_metrics:

                row[
                    f"{method}_{metric}"
                ] = get_method_value(
                    summary,
                    method,
                    metric,
                )

        for name, value in (

            summary[
                "primary_strict_single_draw"
            ][
                "deltas"
            ].items()
        ):

            row[
                name
            ] = float(
                value[
                    "mean_over_draws"
                ]
            )

            row[
                f"{name}_positive_draws"
            ] = int(
                value[
                    "positive_draws"
                ]
            )

        rows.append(
            row
        )

    per_fold = (
        pd.DataFrame(
            rows
        )
        .sort_values(
            "fold"
        )
        .reset_index(
            drop=True
        )
    )

    output_root = Path(
        args.output_root
    )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    per_fold.to_csv(
        output_root
        /
        "per_fold_final_metrics.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # Full-test Table-10-style table
    # ---------------------------------------------------------

    full_methods = [

        "PureFull",
        "ArithmeticFullFallback",
        "ICLFullFallback",
    ]

    full_rows = []

    for method in full_methods:

        row = {
            "method":
                method
        }

        for metric in primary_metrics:

            values = (
                per_fold[
                    f"{method}_{metric}"
                ]
                .to_numpy(
                    np.float64
                )
            )

            row[
                f"{metric}_mean"
            ] = float(
                np.mean(
                    values
                )
            )

            row[
                f"{metric}_sd"
            ] = float(
                np.std(
                    values,
                    ddof=1,
                )
            )

        full_rows.append(
            row
        )

    full_table = pd.DataFrame(
        full_rows
    )

    full_table.to_csv(
        output_root
        /
        "table10_full_coverage_summary.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # Eligible subset mechanistic table
    # ---------------------------------------------------------

    eligible_methods = [

        "PureEligible",
        "ArithmeticEligible",
        "ContextOnlyEligible",
        "ICLSameEligible",
        "ICLDiffEligible",
    ]

    eligible_rows = []

    for method in eligible_methods:

        row = {
            "method":
                method
        }

        for metric in primary_metrics:

            values = (
                per_fold[
                    f"{method}_{metric}"
                ]
                .to_numpy(
                    np.float64
                )
            )

            row[
                f"{metric}_mean"
            ] = float(
                np.mean(
                    values
                )
            )

            row[
                f"{metric}_sd"
            ] = float(
                np.std(
                    values,
                    ddof=1,
                )
            )

        eligible_rows.append(
            row
        )

    eligible_table = pd.DataFrame(
        eligible_rows
    )

    eligible_table.to_csv(
        output_root
        /
        "eligible_context_summary.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # Paired fold deltas
    # ---------------------------------------------------------

    delta_columns = [

        "ICLFull_minus_PureFull_AUC",
        "ICLFull_minus_ArithmeticFull_AUC",

        "ICLEligible_minus_PureEligible_AUC",
        "ICLEligible_minus_ArithmeticEligible_AUC",
        "ICLEligible_minus_ICLDiff_AUC",
    ]

    delta_summary = {}

    for column in delta_columns:

        values = (
            per_fold[
                column
            ]
            .to_numpy(
                np.float64
            )
        )

        delta_summary[
            column
        ] = {

            "mean":
                float(
                    np.mean(
                        values
                    )
                ),

            "sd":
                float(
                    np.std(
                        values,
                        ddof=1,
                    )
                ),

            "positive_folds":
                int(
                    np.sum(
                        values
                        > 0
                    )
                ),

            "n_folds":
                10,
        }

    final = {

        "experiment":
            "Frozen K=2 Repertoire-Context ICL outer10 final v1",

        "K":
            2,

        "n_outer_folds":
            10,

        "mean_eligible_fraction":
            float(
                per_fold[
                    "eligible_fraction"
                ].mean()
            ),

        "min_eligible_fraction":
            float(
                per_fold[
                    "eligible_fraction"
                ].min()
            ),

        "max_eligible_fraction":
            float(
                per_fold[
                    "eligible_fraction"
                ].max()
            ),

        "deltas":
            delta_summary,

        "primary_full_coverage_method":
            "ICLFullFallback",

        "scope_warning":
            (
                "ICLFullFallback uses the same full outer-test "
                "sequence set as PureFull, but eligible queries "
                "receive two additional same-Run sequences."
            ),
    }

    dump_json(
        final,
        output_root
        /
        "final_summary.json",
    )

    # ---------------------------------------------------------
    # Console
    # ---------------------------------------------------------

    print(
        "\n"
        + "=" * 158
    )

    print(
        "10 OUTER-FOLD FINAL — FULL COVERAGE"
    )

    print(
        "=" * 158
    )

    print(
        f"Eligible context coverage: "
        f"{final['mean_eligible_fraction']:.2%} mean | "
        f"{final['min_eligible_fraction']:.2%} min | "
        f"{final['max_eligible_fraction']:.2%} max"
    )

    print()

    for _, row in full_table.iterrows():

        print(

            f"{row['method']:<28s} | "

            f"AUC="
            f"{row['AUC_mean']:.6f} ± "
            f"{row['AUC_sd']:.6f} | "

            f"PR="
            f"{row['PR_AUC_mean']:.6f} ± "
            f"{row['PR_AUC_sd']:.6f} | "

            f"MCC="
            f"{row['MCC_Youden_mean']:.6f} ± "
            f"{row['MCC_Youden_sd']:.6f} | "

            f"F1="
            f"{row['F1_Youden_mean']:.6f} ± "
            f"{row['F1_Youden_sd']:.6f}"
        )

    print(
        "\nELIGIBLE-CONTEXT SUBSET"
    )

    for _, row in eligible_table.iterrows():

        print(

            f"{row['method']:<28s} | "

            f"AUC="
            f"{row['AUC_mean']:.6f} ± "
            f"{row['AUC_sd']:.6f} | "

            f"PR="
            f"{row['PR_AUC_mean']:.6f} ± "
            f"{row['PR_AUC_sd']:.6f}"
        )

    print(
        "\nPAIRED FOLD DELTAS"
    )

    for name, value in delta_summary.items():

        print(

            f"{name:<43s}: "

            f"{value['mean']:+.6f} ± "
            f"{value['sd']:.6f} | "

            f"positive="
            f"{value['positive_folds']}/10"
        )

    print(
        "=" * 158
    )


# =====================================================================
# 10. Main
# =====================================================================

def main():

    args = parse_args()

    if (
        args.min_run_size
        < K + 1
    ):

        raise ValueError(
            "--min_run_size must be >=3."
        )

    if not (
        0.0
        <
        args.inner_val_fraction
        <
        0.5
    ):

        raise ValueError(
            "--inner_val_fraction invalid."
        )

    if (
        args.context_repeats
        < 1
    ):

        raise ValueError(
            "--context_repeats must be >=1."
        )

    # ---------------------------------------------------------
    # Worker mode
    # ---------------------------------------------------------

    if (
        args.worker_fold
        != -1
    ):

        fold = int(
            args.worker_fold
        )

        if not (
            0
            <= fold
            <= 9
        ):

            raise ValueError(
                "--worker_fold must be 0..9."
            )

        run_outer_fold(
            args,
            fold,
        )

        return

    # ---------------------------------------------------------
    # Parent mode
    # ---------------------------------------------------------

    if (
        args.fold_idx
        == -1
    ):

        folds = list(
            range(
                10
            )
        )

    else:

        if not (
            0
            <= args.fold_idx
            <= 9
        ):

            raise ValueError(
                "--fold_idx must be -1 or 0..9."
            )

        folds = [
            int(
                args.fold_idx
            )
        ]

    devices = parse_devices(
        args.devices
    )

    print(
        "=" * 150
    )

    print(
        "FROZEN K=2 OUTER10 FINAL"
    )

    print(
        "=" * 150
    )

    print(
        f"folds             : {folds}"
    )

    print(
        f"GPUs              : {devices}"
    )

    print(
        "K                 : 2"
    )

    print(
        f"context repeats   : "
        f"{args.context_repeats}"
    )

    print(
        f"micro/effective BS: "
        f"{args.batch_size} x "
        f"{args.grad_accum} = "
        f"{args.batch_size * args.grad_accum}"
    )

    print(
        "K search          : NONE"
    )

    print(
        "=" * 150
    )

    # ---------------------------------------------------------
    # IMPORTANT:
    # Give each GPU its own SEQUENTIAL queue.
    #
    # This avoids accidentally launching two folds on one GPU
    # just because another GPU finished earlier.
    # ---------------------------------------------------------

    gpu_queues = {
        gpu: []
        for gpu
        in devices
    }

    for i, fold in enumerate(
        folds
    ):

        gpu = devices[
            i
            %
            len(
                devices
            )
        ]

        gpu_queues[
            gpu
        ].append(
            fold
        )

    failures = []

    with ThreadPoolExecutor(
        max_workers=
            len(
                devices
            )
    ) as executor:

        futures = {}

        for gpu, queue in (
            gpu_queues.items()
        ):

            if not queue:
                continue

            future = executor.submit(
                run_gpu_queue,
                args,
                gpu,
                queue,
            )

            futures[
                future
            ] = (
                gpu,
                queue,
            )

        for future in as_completed(
            futures
        ):

            gpu, queue = (
                futures[
                    future
                ]
            )

            try:

                future.result()

            except Exception as error:

                failures.append(
                    (
                        gpu,
                        queue,
                        str(error),
                    )
                )

    if failures:

        print(
            "\nFAILED GPU QUEUES"
        )

        for gpu, queue, error in failures:

            print(
                f"\nGPU={gpu} "
                f"folds={queue}\n"
                f"{error}"
            )

        completed = [

            fold

            for fold in folds

            if (
                fold_result_dir(
                    args,
                    fold,
                )
                /
                "fold_summary.json"
            ).exists()
        ]

        print(
            "\nCompleted folds preserved:"
        )

        print(
            completed
        )

        print(
            "\nRerun the same command after fixing the "
            "failed GPU/fold; completed folds will be skipped."
        )

        raise RuntimeError(
            "One or more outer-fold queues failed."
        )

    if folds == list(
        range(
            10
        )
    ):

        aggregate_final(
            args
        )

    else:

        print(
            "\nSelected fold completed. "
            "No 10-fold aggregation requested."
        )


if __name__ == "__main__":

    main()