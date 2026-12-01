"""
Inference for the paratope reference predictor.

Loads a trained paratope reference checkpoint and evaluates residue-level
predictions on a selected ATUE fold.
"""

import os
import argparse
from types import SimpleNamespace

import numpy as np
import torch

from torch.utils.data import DataLoader
from datasets import load_from_disk

from transformers import (
    AutoTokenizer,
)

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
# 直接复用训练代码中的模型 / Dataset / Collator
# ============================================================

from reference import (
    ESMToQwenCleanSFT,
    ParatopePureSFTDataset,
    ParatopePureSFTCollator,
)


# ============================================================
# 1. Args
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="Batched teacher-forced inference for clean Paratope SFT"
    )

    parser.add_argument(
        "--fold_idx",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
    )

    parser.add_argument(
        "--qwen_path",
        type=str,
        default=(
            "/HARD-DATA/GPJ/LLMModels/models/"
            "Qwen/Qwen3-0.6B"
        ),
    )

    parser.add_argument(
        "--esm_path",
        type=str,
        default=(
            "/HARD-DATA/GPJ/LLMModels/models/"
            "facebook/esm2_t33_650M_UR50D"
        ),
    )

    parser.add_argument(
        "--mlp_ckpt",
        type=str,
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/"
            "ImuneLLM_V1/trained_models/Pretrain/"
            "pretrained717/stage1_projector_weights.pt"
        ),
    )

    parser.add_argument(
        "--data_base_dir",
        type=str,
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/"
            "UnifyLLM/QAs/"
            "stage2_sft_paratope_10holdout_seed888_clean"
        ),
    )

    parser.add_argument(
        "--model_base_dir",
        type=str,
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/"
            "UnifyLLM/trained_models/SFT/"
            "sft_paratope_clean_seed888"
        ),
    )

    # 必须和训练时一样
    parser.add_argument(
        "--lora_r",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--lora_dropout",
        type=float,
        default=0.05,
    )

    return parser.parse_args()


# ============================================================
# 2. Metrics
#    与训练 compute_metrics 的核心协议保持一致
# ============================================================

def calculate_metrics(
    y_true,
    diffs,
):

    y_true = np.asarray(
        y_true
    ).reshape(-1)

    diffs = np.asarray(
        diffs
    ).reshape(-1)

    # 只保留真实 residue
    valid = (
        (y_true == 0)
        | (y_true == 1)
    )

    y_true = y_true[valid]
    diffs = diffs[valid]

    if len(y_true) == 0:
        raise RuntimeError(
            "No valid labels."
        )

    # --------------------------------------------------------
    # logit(1) - logit(0) -> probability
    # --------------------------------------------------------

    probs = 1.0 / (
        1.0
        + np.exp(
            -np.clip(
                diffs,
                -50,
                50,
            )
        )
    )

    # --------------------------------------------------------
    # Ranking metrics
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Baseline protocol:
    # Youden J determines operating threshold
    # --------------------------------------------------------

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

    best_thresh = float(
        thresholds[
            best_idx
        ]
    )

    preds = (
        probs >= best_thresh
    ).astype(int)

    # --------------------------------------------------------
    # Classification metrics
    # --------------------------------------------------------

    mcc = float(
        matthews_corrcoef(
            y_true,
            preds,
        )
    )

    f1 = float(
        f1_score(
            y_true,
            preds,
            zero_division=0,
        )
    )

    accuracy = float(
        accuracy_score(
            y_true,
            preds,
        )
    )

    precision = float(
        precision_score(
            y_true,
            preds,
            zero_division=0,
        )
    )

    recall = float(
        recall_score(
            y_true,
            preds,
            zero_division=0,
        )
    )

    tn, fp, fn, tp = (
        confusion_matrix(
            y_true,
            preds,
            labels=[0, 1],
        )
        .ravel()
    )

    specificity = (
        float(
            tn / (tn + fp)
        )
        if (tn + fp) > 0
        else 0.0
    )

    return {
        "ROC_AUC":
            auc,

        "PR_AUC":
            pr_auc,

        "MCC":
            mcc,

        "F1":
            f1,

        "Accuracy":
            accuracy,

        "Precision":
            precision,

        "Recall":
            recall,

        "Specificity":
            specificity,

        "Best_Threshold":
            best_thresh,

        "N_Residues":
            int(len(y_true)),

        "Positive_Rate":
            float(
                np.mean(y_true)
            ),
    }


# ============================================================
# 3. Robust checkpoint loading
# ============================================================

def load_checkpoint_strict(
    model,
    checkpoint_path,
):

    if not os.path.exists(
        checkpoint_path
    ):
        raise FileNotFoundError(
            checkpoint_path
        )

    print(
        "\n📥 Loading model:"
    )

    print(
        checkpoint_path
    )

    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    # --------------------------------------------------------
    # 极少数情况下可能带 module. 前缀
    # --------------------------------------------------------

    if (
        len(state_dict) > 0
        and all(
            k.startswith("module.")
            for k in state_dict.keys()
        )
    ):

        state_dict = {
            k[len("module."):]:
                v
            for k, v
            in state_dict.items()
        }

    # --------------------------------------------------------
    # 最终 pytorch_model.bin 应该与模型结构精确对应
    # --------------------------------------------------------

    try:

        model.load_state_dict(
            state_dict,
            strict=True,
        )

    except RuntimeError as e:

        print(
            "\n❌ Strict checkpoint loading failed."
        )

        print(e)

        raise

    print(
        "✅ Checkpoint loaded with strict=True."
    )


# ============================================================
# 4. Main
# ============================================================

def main():

    args = parse_args()

    device = torch.device(
        args.device
    )

    fold_idx = args.fold_idx

    print(
        "\n"
        + "=" * 80
    )

    print(
        f"PURE SFT INFERENCE - FOLD {fold_idx}"
    )

    print(
        "=" * 80
    )

    # ========================================================
    # 1. Tokenizers
    # ========================================================

    qwen_tokenizer = (
        AutoTokenizer.from_pretrained(
            args.qwen_path,
            trust_remote_code=True,
        )
    )

    if qwen_tokenizer.pad_token is None:

        qwen_tokenizer.pad_token = (
            qwen_tokenizer.eos_token
        )

    esm_tokenizer = (
        AutoTokenizer.from_pretrained(
            args.esm_path
        )
    )

    # ========================================================
    # 2. Same fixed label tokens as training
    # ========================================================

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
            "'0' and '1' must each be exactly one token."
        )

    neg_token_id = int(
        neg_ids[0]
    )

    pos_token_id = int(
        pos_ids[0]
    )

    print(
        f"'0' token ID: {neg_token_id}"
    )

    print(
        f"'1' token ID: {pos_token_id}"
    )

    # ========================================================
    # 3. Model architecture
    #
    # 必须与训练时完全一致
    # ========================================================

    model_args = SimpleNamespace(

        qwen_path=
            args.qwen_path,

        esm_path=
            args.esm_path,

        mlp_ckpt=
            args.mlp_ckpt,

        lora_r=
            args.lora_r,

        lora_dropout=
            args.lora_dropout,
    )

    # pos_weight 只影响 loss，
    # inference logits 完全不受影响。
    model = ESMToQwenCleanSFT(

        args=model_args,

        qwen_tokenizer=
            qwen_tokenizer,

        neg_token_id=
            neg_token_id,

        pos_token_id=
            pos_token_id,

        pos_weight=1.0,
    )

    # ========================================================
    # 4. Final best model path
    # ========================================================

    model_path = os.path.join(

        args.model_base_dir,

        f"fold_{fold_idx}",

        f"pure_sft_clean_fold{fold_idx}",

        "pytorch_model.bin",
    )

    load_checkpoint_strict(
        model,
        model_path,
    )

    model.to(
        device
    )

    model.eval()

    # ========================================================
    # 5. Test dataset
    # ========================================================

    fold_data_path = os.path.join(

        args.data_base_dir,

        f"fold_{fold_idx}",
    )

    ds_dict = load_from_disk(
        fold_data_path
    )

    if "test" not in ds_dict:

        raise RuntimeError(
            "No test split found."
        )

    raw_test = ds_dict[
        "test"
    ]

    test_dataset = (
        ParatopePureSFTDataset(

            raw_test,

            qwen_tokenizer,

            esm_tokenizer,

            neg_token_id,

            pos_token_id,
        )
    )

    collator = (
        ParatopePureSFTCollator(

            qwen_pad_id=
                qwen_tokenizer.pad_token_id,

            esm_pad_id=
                esm_tokenizer.pad_token_id,
        )
    )

    # ========================================================
    # 6. LARGE-BATCH inference
    # ========================================================

    loader = DataLoader(

        test_dataset,

        batch_size=
            args.batch_size,

        shuffle=False,

        collate_fn=
            collator,

        num_workers=4,

        pin_memory=True,

        persistent_workers=True,
    )

    print(
        f"\nTest CDRs   : {len(test_dataset)}"
    )

    print(
        f"Batch size  : {args.batch_size}"
    )

    print(
        f"Num batches : {len(loader)}"
    )

    # ========================================================
    # 7. Teacher-forced inference
    #
    # EXACT same forward path as Trainer evaluation
    # ========================================================

    all_diffs = []
    all_labels = []

    with torch.inference_mode():

        for batch_idx, batch in enumerate(
            loader
        ):

            batch = {

                k:
                    v.to(
                        device,
                        non_blocking=True,
                    )

                for k, v
                in batch.items()
            }

            # -----------------------------------------------
            # SAME FORWARD AS TRAINER EVALUATION
            # -----------------------------------------------

            outputs = model(
                **batch
            )

            # B x max_CDR_length
            diffs = (
                outputs["logits"]
                .detach()
                .float()
                .cpu()
                .numpy()
            )

            labels = (
                batch["labels"]
                .detach()
                .cpu()
                .numpy()
            )

            all_diffs.append(
                diffs.reshape(-1)
            )

            all_labels.append(
                labels.reshape(-1)
            )

            print(
                f"\rInference "
                f"{batch_idx + 1}/"
                f"{len(loader)}",
                end="",
                flush=True,
            )

    print()

    all_diffs = np.concatenate(
        all_diffs
    )

    all_labels = np.concatenate(
        all_labels
    )

    # ========================================================
    # 8. Metrics
    # ========================================================

    metrics = calculate_metrics(
        y_true=all_labels,
        diffs=all_diffs,
    )

    # ========================================================
    # 9. Print only
    # ========================================================

    print(
        "\n"
        + "=" * 72
    )

    print(
        f"👑 PURE SFT RESULTS "
        f"(Fold {fold_idx})"
    )

    print(
        "=" * 72
    )

    print(
        f"ROC-AUC             : "
        f"{metrics['ROC_AUC']:.6f}"
    )

    print(
        f"PR-AUC              : "
        f"{metrics['PR_AUC']:.6f}"
    )

    print(
        f"MCC                 : "
        f"{metrics['MCC']:.6f}"
    )

    print(
        f"F1                  : "
        f"{metrics['F1']:.6f}"
    )

    print(
        f"Accuracy            : "
        f"{metrics['Accuracy']:.6f}"
    )

    print(
        f"Precision           : "
        f"{metrics['Precision']:.6f}"
    )

    print(
        f"Recall              : "
        f"{metrics['Recall']:.6f}"
    )

    print(
        f"Specificity         : "
        f"{metrics['Specificity']:.6f}"
    )

    print(
        f"Best Threshold      : "
        f"{metrics['Best_Threshold']:.6f}"
    )

    print(
        f"Residues            : "
        f"{metrics['N_Residues']}"
    )

    print(
        f"Positive Rate       : "
        f"{metrics['Positive_Rate']:.6f}"
    )

    print(
        "=" * 72
    )


if __name__ == "__main__":
    main()