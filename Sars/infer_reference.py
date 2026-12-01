import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import argparse
import random

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader
from datasets import load_from_disk
from transformers import AutoTokenizer, set_seed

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

# ============================================================
# IMPORTANT:
# Reuse EXACT model / dataset / collator from training script
# ============================================================

from reference import (
    SARSModel,
    SARSDataset,
    SARSCollator,
)


SEED = 888


# ============================================================
# 1. Arguments
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="SARS Pure-SFT inference"
    )

    parser.add_argument(
        "--fold_idx",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--qwen_path",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/LLMModels/Qwen3-0.6B"
        ),
    )

    parser.add_argument(
        "--esm_path",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/LLMModels/esm2_t33_650M_UR50D"
        ),
    )

    parser.add_argument(
        "--mlp_ckpt",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/trained_models/pretrained/stage1_projector_weights.pt"
        ),
    )

    parser.add_argument(
        "--data_base_dir",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/QAS/stage2_sft_sars_10fold_seed888_clean"
        ),
    )

    parser.add_argument(
        "--model_base_dir",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/trained_models/sft/sft_sars_clean_seed888"
        ),
    )

    parser.add_argument(
        "--output_base_dir",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/results/sars_pure_sft_seed888"
        ),
    )

    # --------------------------------------------------------
    # Auxiliary profile-level aggregation.
    #
    # 0.05 = remove lowest/highest 5% before averaging.
    # Does NOT affect sequence-level metrics.
    # --------------------------------------------------------

    parser.add_argument(
        "--trim_fraction",
        type=float,
        default=0.05,
    )

    return parser.parse_args()


# ============================================================
# 2. Reproducibility
# ============================================================

def set_all_seeds(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_seed(seed)


# ============================================================
# 3. Utilities
# ============================================================

def sigmoid_np(x):

    x = np.asarray(
        x,
        dtype=np.float64,
    )

    return 1.0 / (
        1.0
        + np.exp(
            -np.clip(
                x,
                -50,
                50,
            )
        )
    )


def trimmed_mean(
    values,
    trim_fraction=0.05,
):

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    values = np.sort(
        values
    )

    n = len(values)

    if n == 0:
        raise ValueError(
            "Cannot calculate trimmed mean "
            "for empty array."
        )

    k = int(
        np.floor(
            n * trim_fraction
        )
    )

    if k == 0:
        return float(
            np.mean(values)
        )

    if 2 * k >= n:
        return float(
            np.mean(values)
        )

    return float(
        np.mean(
            values[
                k:n-k
            ]
        )
    )


# ============================================================
# 4. Metrics
# ============================================================

def calculate_metrics(
    y_true,
    probs,
):

    y_true = np.asarray(
        y_true,
        dtype=np.int64,
    )

    probs = np.asarray(
        probs,
        dtype=np.float64,
    )

    auc = float(
        roc_auc_score(
            y_true,
            probs,
        )
    )

    pr_auc = float(
        average_precision_score(
            y_true,
            probs,
        )
    )

    # ========================================================
    # Same threshold protocol as training:
    # Youden J on evaluation/test split
    # ========================================================

    fpr, tpr, thresholds = roc_curve(
        y_true,
        probs,
    )

    finite = np.isfinite(
        thresholds
    )

    fpr = fpr[finite]
    tpr = tpr[finite]
    thresholds = thresholds[finite]

    best_idx = int(
        np.argmax(
            tpr - fpr
        )
    )

    threshold = float(
        thresholds[
            best_idx
        ]
    )

    pred = (
        probs >= threshold
    ).astype(
        np.int64
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        pred,
        labels=[0, 1],
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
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
                    pred,
                )
            ),

        "F1":
            float(
                f1_score(
                    y_true,
                    pred,
                    zero_division=0,
                )
            ),

        "Accuracy":
            float(
                accuracy_score(
                    y_true,
                    pred,
                )
            ),

        "Precision":
            float(
                precision_score(
                    y_true,
                    pred,
                    zero_division=0,
                )
            ),

        "Recall":
            float(
                recall_score(
                    y_true,
                    pred,
                    zero_division=0,
                )
            ),

        "Specificity":
            float(
                specificity
            ),

        "Threshold":
            threshold,

        "N":
            int(
                len(y_true)
            ),

        "PositiveRate":
            float(
                np.mean(
                    y_true
                )
            ),
    }


def print_metrics(
    title,
    metrics,
):

    print(
        "\n"
        + "=" * 80
    )

    print(title)

    print(
        "=" * 80
    )

    print(
        f"AUC             : "
        f"{metrics['AUC']:.6f}"
    )

    print(
        f"PR-AUC          : "
        f"{metrics['PR_AUC']:.6f}"
    )

    print(
        f"MCC             : "
        f"{metrics['MCC']:.6f}"
    )

    print(
        f"F1              : "
        f"{metrics['F1']:.6f}"
    )

    print(
        f"Accuracy        : "
        f"{metrics['Accuracy']:.6f}"
    )

    print(
        f"Precision       : "
        f"{metrics['Precision']:.6f}"
    )

    print(
        f"Recall          : "
        f"{metrics['Recall']:.6f}"
    )

    print(
        f"Specificity     : "
        f"{metrics['Specificity']:.6f}"
    )

    print(
        f"Best Threshold  : "
        f"{metrics['Threshold']:.6f}"
    )

    print(
        f"N               : "
        f"{metrics['N']}"
    )

    print(
        f"Positive Rate   : "
        f"{metrics['PositiveRate']:.6f}"
    )

    print(
        "=" * 80
    )


# ============================================================
# 5. Model loading
# ============================================================

def load_model(
    args,
    qwen_tokenizer,
    device,
):

    neg_ids = (
        qwen_tokenizer.encode(
            "0",
            add_special_tokens=False,
        )
    )

    pos_ids = (
        qwen_tokenizer.encode(
            "1",
            add_special_tokens=False,
        )
    )

    if (
        len(neg_ids) != 1
        or len(pos_ids) != 1
    ):

        raise RuntimeError(
            "'0' and '1' must each "
            "be exactly one token."
        )

    neg_token_id = int(
        neg_ids[0]
    )

    pos_token_id = int(
        pos_ids[0]
    )

    print(
        f"Healthy token '0': "
        f"{neg_token_id}"
    )

    print(
        f"SARS token    '1': "
        f"{pos_token_id}"
    )

    model = SARSModel(
        args,
        qwen_tokenizer,
        neg_token_id,
        pos_token_id,
    )

    model_path = os.path.join(

        args.model_base_dir,

        f"fold_{args.fold_idx}",

        f"pure_sft_sars_fold"
        f"{args.fold_idx}",

        "pytorch_model.bin",
    )

    if not os.path.exists(
        model_path
    ):

        raise FileNotFoundError(
            model_path
        )

    print(
        "\nLoading model:"
    )

    print(
        model_path
    )

    state = torch.load(
        model_path,
        map_location="cpu",
        weights_only=False,
    )

    # DDP safeguard
    if (
        len(state) > 0
        and all(
            k.startswith("module.")
            for k
            in state.keys()
        )
    ):

        state = {

            k[len("module."):]:
                v

            for k, v
            in state.items()
        }

    model.load_state_dict(
        state,
        strict=True,
    )

    model.to(
        device
    )

    model.eval()

    print(
        "✅ Model loaded with strict=True."
    )

    return model


# ============================================================
# 6. Sequence-level inference
# ============================================================

@torch.inference_mode()
def run_inference(
    model,
    dataloader,
    device,
):

    all_logits = []
    all_labels = []

    for batch_idx, batch in enumerate(
        dataloader
    ):

        esm_input_ids = (
            batch[
                "esm_input_ids"
            ]
            .to(
                device,
                non_blocking=True,
            )
        )

        esm_attention_mask = (
            batch[
                "esm_attention_mask"
            ]
            .to(
                device,
                non_blocking=True,
            )
        )

        labels = (
            batch[
                "labels"
            ]
            .cpu()
            .numpy()
        )

        outputs = model(

            esm_input_ids=
                esm_input_ids,

            esm_attention_mask=
                esm_attention_mask,

            labels=None,
        )

        logits = (
            outputs[
                "logits"
            ]
            .detach()
            .float()
            .cpu()
            .numpy()
            .reshape(-1)
        )

        all_logits.append(
            logits
        )

        all_labels.append(
            labels
        )

        if (
            batch_idx + 1
        ) % 20 == 0:

            print(
                f"Inference batch "
                f"{batch_idx + 1}/"
                f"{len(dataloader)}"
            )

    all_logits = np.concatenate(
        all_logits
    )

    all_labels = np.concatenate(
        all_labels
    )

    return (
        all_logits,
        all_labels,
    )


# ============================================================
# 7. Profile / Run aggregation
# ============================================================

def aggregate_profiles(
    sequence_df,
    trim_fraction,
):

    profile_records = []

    for run_id, group in (
        sequence_df.groupby(
            "Run",
            sort=False,
        )
    ):

        labels = (
            group[
                "label"
            ]
            .astype(int)
            .unique()
        )

        if len(labels) != 1:

            raise RuntimeError(
                f"Run {run_id} contains "
                f"multiple labels: "
                f"{labels}"
            )

        y = int(
            labels[0]
        )

        probs = (
            group[
                "probability"
            ]
            .to_numpy(
                dtype=np.float64
            )
        )

        logits = (
            group[
                "logit"
            ]
            .to_numpy(
                dtype=np.float64
            )
        )

        profile_records.append({

            "Run":
                run_id,

            "Disease":
                str(
                    group[
                        "Disease"
                    ].iloc[0]
                ),

            "label":
                y,

            "n_sequences":
                int(
                    len(group)
                ),

            "mean_probability":
                float(
                    np.mean(
                        probs
                    )
                ),

            "median_probability":
                float(
                    np.median(
                        probs
                    )
                ),

            "trimmed_mean_probability":
                trimmed_mean(
                    probs,
                    trim_fraction,
                ),

            "mean_logit":
                float(
                    np.mean(
                        logits
                    )
                ),
        })

    return pd.DataFrame(
        profile_records
    )


# ============================================================
# 8. Main
# ============================================================

def main():

    args = parse_args()

    set_all_seeds(
        SEED
    )

    fold = args.fold_idx

    if not (
        0 <= fold <= 9
    ):

        raise ValueError(
            "fold_idx must be 0~9."
        )

    device = torch.device(
        args.device
    )

    print(
        "\n"
        + "=" * 80
    )

    print(
        f"SARS PURE-SFT INFERENCE — "
        f"FOLD {fold}"
    )

    print(
        "=" * 80
    )

    # ========================================================
    # Output
    # ========================================================

    output_dir = os.path.join(
        args.output_base_dir,
        f"fold_{fold}",
    )

    os.makedirs(
        output_dir,
        exist_ok=True,
    )

    # ========================================================
    # Tokenizers
    # ========================================================

    qwen_tokenizer = (
        AutoTokenizer.from_pretrained(
            args.qwen_path,
            trust_remote_code=True,
        )
    )

    if (
        qwen_tokenizer.pad_token
        is None
    ):

        qwen_tokenizer.pad_token = (
            qwen_tokenizer.eos_token
        )

    esm_tokenizer = (
        AutoTokenizer.from_pretrained(
            args.esm_path
        )
    )

    # ========================================================
    # Data
    # ========================================================

    data_path = os.path.join(
        args.data_base_dir,
        f"fold_{fold}",
    )

    print(
        f"\nLoading data:"
    )

    print(
        data_path
    )

    ds_dict = load_from_disk(
        data_path
    )

    test_raw = (
        ds_dict[
            "test"
        ]
    )

    print(
        f"Test sequences: "
        f"{len(test_raw)}"
    )

    print(
        f"Test Runs     : "
        f"{len(set(test_raw['Run']))}"
    )

    inference_dataset = (
        SARSDataset(
            test_raw
        )
    )

    collator = (
        SARSCollator(
            esm_tokenizer
        )
    )

    dataloader = DataLoader(

        inference_dataset,

        batch_size=
            args.batch_size,

        shuffle=False,

        collate_fn=
            collator,

        num_workers=4,

        pin_memory=True,
    )

    # ========================================================
    # Model
    # ========================================================

    model = load_model(
        args,
        qwen_tokenizer,
        device,
    )

    # ========================================================
    # Inference
    # ========================================================

    logits, labels = run_inference(
        model,
        dataloader,
        device,
    )

    if len(logits) != len(
        test_raw
    ):

        raise RuntimeError(
            "Prediction length mismatch."
        )

    raw_labels = np.asarray(
        test_raw[
            "label"
        ],
        dtype=np.int64,
    )

    if not np.array_equal(
        labels,
        raw_labels,
    ):

        raise RuntimeError(
            "Prediction / dataset "
            "label order mismatch."
        )

    probs = sigmoid_np(
        logits
    )

    # ========================================================
    # Sequence metrics
    # ========================================================

    sequence_metrics = (
        calculate_metrics(
            labels,
            probs,
        )
    )

    print_metrics(
        (
            f"PURE SFT — "
            f"SEQUENCE LEVEL "
            f"(Fold {fold})"
        ),
        sequence_metrics,
    )

    # ========================================================
    # Save sequence predictions
    # ========================================================

    sequence_df = pd.DataFrame({

        "sample_id":
            list(
                test_raw[
                    "sample_id"
                ]
            ),

        "Run":
            list(
                test_raw[
                    "Run"
                ]
            ),

        "Disease":
            list(
                test_raw[
                    "Disease"
                ]
            ),

        "sequence":
            list(
                test_raw[
                    "sequence"
                ]
            ),

        "label":
            labels.astype(
                int
            ),

        "logit":
            logits.astype(
                float
            ),

        "probability":
            probs.astype(
                float
            ),
    })

    sequence_path = os.path.join(
        output_dir,
        "sequence_predictions.csv",
    )

    sequence_df.to_csv(
        sequence_path,
        index=False,
    )

    # ========================================================
    # Profile aggregation
    # ========================================================

    profile_df = aggregate_profiles(

        sequence_df=
            sequence_df,

        trim_fraction=
            args.trim_fraction,
    )

    profile_path = os.path.join(
        output_dir,
        "profile_predictions.csv",
    )

    profile_df.to_csv(
        profile_path,
        index=False,
    )

    # --------------------------------------------------------
    # Primary profile output:
    # trimmed mean probability
    # --------------------------------------------------------

    profile_metrics_trim = (
        calculate_metrics(

            profile_df[
                "label"
            ].to_numpy(),

            profile_df[
                "trimmed_mean_probability"
            ].to_numpy(),
        )
    )

    print_metrics(
        (
            f"PROFILE LEVEL — "
            f"{args.trim_fraction * 100:.1f}% "
            f"TRIMMED MEAN "
            f"(Fold {fold})"
        ),
        profile_metrics_trim,
    )

    # --------------------------------------------------------
    # Also report simple mean as diagnostic
    # --------------------------------------------------------

    profile_metrics_mean = (
        calculate_metrics(

            profile_df[
                "label"
            ].to_numpy(),

            profile_df[
                "mean_probability"
            ].to_numpy(),
        )
    )

    print_metrics(
        (
            f"PROFILE LEVEL — "
            f"MEAN "
            f"(Fold {fold})"
        ),
        profile_metrics_mean,
    )

    # ========================================================
    # Save metrics
    # ========================================================

    result = {

        "fold":
            int(
                fold
            ),

        "sequence_level":
            sequence_metrics,

        "profile_trimmed_mean":
            profile_metrics_trim,

        "profile_mean":
            profile_metrics_mean,

        "trim_fraction":
            float(
                args.trim_fraction
            ),

        "num_sequences":
            int(
                len(sequence_df)
            ),

        "num_profiles":
            int(
                len(profile_df)
            ),
    }

    metrics_path = os.path.join(
        output_dir,
        "metrics.json",
    )

    with open(
        metrics_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            result,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(
        "\nSaved:"
    )

    print(
        sequence_path
    )

    print(
        profile_path
    )

    print(
        metrics_path
    )

    print(
        "\n"
        + "=" * 80
    )

    print(
        f"✅ SARS PURE-SFT "
        f"FOLD {fold} INFERENCE FINISHED"
    )

    print(
        "=" * 80
    )


if __name__ == "__main__":
    main()