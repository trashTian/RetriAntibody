"""
Main paratope RetriAntibody evaluation.

This script evaluates four prediction configurations using the same
reference and retrieval settings:

    Reference predictor
    ICL
    Prediction fusion
    ICL + prediction fusion

The combined ICL + prediction-fusion configuration corresponds to the
final RetriAntibody pipeline for paratope prediction.
"""
import os
import gc
import argparse

import numpy as np
import torch

from torch.utils.data import DataLoader
from datasets import load_from_disk

from transformers import AutoTokenizer

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    matthews_corrcoef,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
)


# ============================================================
# ICL implementation
# ============================================================

from train_icl import (
    MultiHookParatopeICL,
    ParatopeICLDataset,
    ParatopeICLCollator,
)


# ============================================================
# Reuse EXACT successful Test-Time RAG implementation
# ============================================================

from retrieval_fusion import (
    load_model as load_sft_model,
    extract_residue_embeddings,
    retrieve_probability,
    get_sft_predictions,
    probability_to_logit,
    sigmoid,
)


# ============================================================
# 1. Arguments
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Combine multi-hook ICL prediction with "
            "the frozen Pure-SFT test-time RAG evidence"
        )
    )

    parser.add_argument(
        "--fold_idx",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
    )

    # ========================================================
    # Batch sizes
    # ========================================================

    parser.add_argument(
        "--icl_batch_size",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--sft_batch_size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--embed_batch_size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--query_batch_size",
        type=int,
        default=512,
    )

    # ========================================================
    # Frozen RAG protocol
    # ========================================================

    parser.add_argument(
        "--k",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.07,
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--retrieval_space",
        type=str,
        default="esm",
        choices=["esm", "projector"],
    )

    # ========================================================
    # Base models
    # ========================================================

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
            "pretrained717/"
            "stage1_projector_weights.pt"
        ),
    )

    # ========================================================
    # Data
    # ========================================================

    parser.add_argument(
        "--sft_data_base_dir",
        type=str,
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/"
            "UnifyLLM/QAs/"
            "stage2_sft_paratope_10holdout_seed888_clean"
        ),
    )

    parser.add_argument(
        "--icl_data_base_dir",
        type=str,
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/"
            "UnifyLLM/QAs/"
            "stage2_icl_paratope_10holdout_seed888_k3"
        ),
    )

    # ========================================================
    # Models
    #
    # IMPORTANT:
    # load_sft_model() expects args.model_base_dir
    # ========================================================

    parser.add_argument(
        "--model_base_dir",
        type=str,
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/"
            "UnifyLLM/trained_models/SFT/"
            "sft_paratope_clean_seed888"
        ),
        help="Pure-SFT model directory used by RAG branch.",
    )

    parser.add_argument(
        "--icl_model_base_dir",
        type=str,
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/"
            "UnifyLLM/trained_models/ICL/"
            "icl_paratope_clean_seed888"
        ),
    )

    # ========================================================
    # Architecture
    # ========================================================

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
# ============================================================

def calculate_metrics(
    y_true,
    y_prob,
):

    y_true = np.asarray(
        y_true,
        dtype=np.int64,
    ).reshape(-1)

    y_prob = np.asarray(
        y_prob,
        dtype=np.float64,
    ).reshape(-1)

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

    # --------------------------------------------------------
    # Same Youden-J protocol used everywhere else
    # --------------------------------------------------------

    fpr, tpr, thresholds = roc_curve(
        y_true,
        y_prob,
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

    preds = (
        y_prob >= threshold
    ).astype(np.int64)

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
            threshold,
    }


# ============================================================
# 3. Print
# ============================================================

def print_metrics(
    title,
    metrics,
):

    print(
        "\n"
        + "=" * 72
    )

    print(
        title
    )

    print(
        "=" * 72
    )

    print(
        f"AUC        : "
        f"{metrics['AUC']:.6f}"
    )

    print(
        f"PR-AUC     : "
        f"{metrics['PR_AUC']:.6f}"
    )

    print(
        f"MCC        : "
        f"{metrics['MCC']:.6f}"
    )

    print(
        f"F1         : "
        f"{metrics['F1']:.6f}"
    )

    print(
        f"Accuracy   : "
        f"{metrics['Accuracy']:.6f}"
    )

    print(
        f"Precision  : "
        f"{metrics['Precision']:.6f}"
    )

    print(
        f"Recall     : "
        f"{metrics['Recall']:.6f}"
    )

    print(
        f"Threshold  : "
        f"{metrics['Threshold']:.6f}"
    )

    print(
        "=" * 72
    )


# ============================================================
# 4. Strict ICL checkpoint loader
# ============================================================

def load_icl_model(
    args,
    qwen_tokenizer,
    neg_token_id,
    pos_token_id,
    device,
):

    model = MultiHookParatopeICL(

        args=args,

        qwen_tokenizer=
            qwen_tokenizer,

        neg_token_id=
            neg_token_id,

        pos_token_id=
            pos_token_id,

        # loss weight irrelevant during inference
        pos_weight=1.0,
    )

    model_path = os.path.join(

        args.icl_model_base_dir,

        f"fold_{args.fold_idx}",

        f"icl_sft_k3_fold{args.fold_idx}",

        "pytorch_model.bin",
    )

    if not os.path.exists(
        model_path
    ):

        raise FileNotFoundError(
            model_path
        )

    print(
        "\nLoading ICL model:"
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
            for k in state.keys()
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
        "✅ ICL model loaded."
    )

    return model


# ============================================================
# 5. Batched ICL score extraction
# ============================================================

@torch.inference_mode()
def get_icl_predictions(
    model,
    raw_icl_test,
    qwen_tokenizer,
    esm_tokenizer,
    neg_token_id,
    pos_token_id,
    device,
    batch_size,
):

    dataset = ParatopeICLDataset(

        raw_icl_test,

        qwen_tokenizer,

        neg_token_id,

        pos_token_id,
    )

    collator = ParatopeICLCollator(
        esm_tokenizer=
            esm_tokenizer
    )

    loader = DataLoader(

        dataset,

        batch_size=
            batch_size,

        shuffle=False,

        collate_fn=
            collator,

        num_workers=4,

        pin_memory=True,

        persistent_workers=True,
    )

    all_scores = []
    all_labels = []

    for batch_idx, batch in enumerate(
        loader
    ):

        gpu_batch = {}

        for key, value in batch.items():

            if torch.is_tensor(
                value
            ):

                gpu_batch[
                    key
                ] = value.to(
                    device,
                    non_blocking=True,
                )

            else:

                gpu_batch[
                    key
                ] = value

        outputs = model(
            **gpu_batch
        )

        scores = (
            outputs[
                "logits"
            ]
            .detach()
            .float()
            .cpu()
            .numpy()
        )

        labels = (
            gpu_batch[
                "labels"
            ]
            .detach()
            .cpu()
            .numpy()
        )

        valid = (
            labels != -100
        )

        all_scores.append(
            scores[
                valid
            ]
        )

        all_labels.append(
            labels[
                valid
            ]
        )

        print(
            f"\rICL inference "
            f"{batch_idx + 1}/"
            f"{len(loader)}",
            end="",
            flush=True,
        )

    print()

    return (
        np.concatenate(
            all_scores
        ).astype(np.float64),

        np.concatenate(
            all_labels
        ).astype(np.int64),
    )


# ============================================================
# 6. Verify ICL / Pure-SFT test sets are exactly aligned
# ============================================================

def verify_test_alignment(
    sft_test,
    icl_test,
):

    if len(
        sft_test
    ) != len(
        icl_test
    ):

        raise RuntimeError(
            "SFT and ICL test sizes differ."
        )

    for i in range(
        len(sft_test)
    ):

        sft_item = sft_test[i]
        icl_item = icl_test[i]

        sft_seq = str(
            sft_item[
                "sequence"
            ]
        )

        icl_seq = str(
            icl_item[
                "sequence"
            ]
        )

        if (
            sft_seq
            != icl_seq
        ):

            raise RuntimeError(
                f"Sequence mismatch "
                f"at test item {i}."
            )

        sft_label = [
            int(x)
            for x
            in sft_item[
                "label"
            ]
        ]

        icl_label = [
            int(x)
            for x
            in icl_item[
                "label"
            ]
        ]

        if (
            sft_label
            != icl_label
        ):

            raise RuntimeError(
                f"Label mismatch "
                f"at test item {i}."
            )

        sft_id = str(
            sft_item.get(
                "sample_id",
                i,
            )
        )

        icl_id = str(
            icl_item.get(
                "sample_id",
                i,
            )
        )

        if (
            sft_id
            != icl_id
        ):

            raise RuntimeError(
                f"sample_id mismatch "
                f"at test item {i}."
            )

    print(
        "✅ SFT and ICL test sets are exactly aligned."
    )


# ============================================================
# 7. Main
# ============================================================

def main():

    args = parse_args()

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
        f"ICL + TEST-TIME RAG — FOLD {fold}"
    )

    print(
        "=" * 80
    )

    print(
        f"K               : {args.k}"
    )

    print(
        f"Temperature     : {args.temperature}"
    )

    print(
        f"Alpha           : {args.alpha}"
    )

    print(
        f"Retrieval space : {args.retrieval_space}"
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

    neg_ids = qwen_tokenizer.encode(
        "0",
        add_special_tokens=False,
    )

    pos_ids = qwen_tokenizer.encode(
        "1",
        add_special_tokens=False,
    )

    if (
        len(neg_ids) != 1
        or len(pos_ids) != 1
    ):

        raise RuntimeError(
            "'0' and '1' must "
            "each be exactly one token."
        )

    neg_token_id = int(
        neg_ids[0]
    )

    pos_token_id = int(
        pos_ids[0]
    )

    # ========================================================
    # Load both datasets
    # ========================================================

    sft_data_path = os.path.join(
        args.sft_data_base_dir,
        f"fold_{fold}",
    )

    icl_data_path = os.path.join(
        args.icl_data_base_dir,
        f"fold_{fold}",
    )

    sft_data = load_from_disk(
        sft_data_path
    )

    icl_data = load_from_disk(
        icl_data_path
    )

    train_set = (
        sft_data[
            "train"
        ]
    )

    sft_test = (
        sft_data[
            "test"
        ]
    )

    icl_test = (
        icl_data[
            "test"
        ]
    )

    verify_test_alignment(
        sft_test,
        icl_test,
    )

    # ========================================================
    # STEP 1
    # ICL prediction
    # ========================================================

    print(
        "\n[1/6] Multi-hook ICL inference..."
    )

    icl_model = load_icl_model(

        args,

        qwen_tokenizer,

        neg_token_id,

        pos_token_id,

        device,
    )

    icl_diff, icl_labels = (
        get_icl_predictions(

            model=
                icl_model,

            raw_icl_test=
                icl_test,

            qwen_tokenizer=
                qwen_tokenizer,

            esm_tokenizer=
                esm_tokenizer,

            neg_token_id=
                neg_token_id,

            pos_token_id=
                pos_token_id,

            device=
                device,

            batch_size=
                args.icl_batch_size,
        )
    )

    # Free ICL model before loading Pure-SFT model
    del icl_model

    gc.collect()

    torch.cuda.empty_cache()

    # ========================================================
    # STEP 2
    # Load Pure-SFT model
    #
    # IMPORTANT:
    # this model defines the FROZEN retrieval representation.
    # ========================================================

    print(
        "\n[2/6] Loading frozen Pure-SFT retrieval model..."
    )

    sft_model = load_sft_model(

        args,

        qwen_tokenizer,

        neg_token_id,

        pos_token_id,
    )

    # ========================================================
    # STEP 3
    # Pure-SFT prediction
    #
    # This is not needed mathematically for ICL+RAG,
    # but serves as a strong sanity check.
    # ========================================================

    print(
        "\n[3/6] Pure-SFT sanity-check inference..."
    )

    sft_diff, sft_labels = (
        get_sft_predictions(

            sft_model,

            sft_test,

            qwen_tokenizer,

            esm_tokenizer,

            neg_token_id,

            pos_token_id,

            device,

            args.sft_batch_size,
        )
    )

    # ========================================================
    # Label/order alignment
    # ========================================================

    if not np.array_equal(
        icl_labels,
        sft_labels,
    ):

        raise RuntimeError(
            "ICL and SFT residue-label order differs."
        )

    y_true = (
        sft_labels
    )

    # ========================================================
    # STEP 4
    # Build EXACT same train retrieval datastore as previous
    # Test-Time RAG experiment.
    # ========================================================

    print(
        "\n[4/6] Encoding TRAIN retrieval datastore..."
    )

    train_emb, train_labels = (
        extract_residue_embeddings(

            model=
                sft_model,

            dataset=
                train_set,

            esm_tokenizer=
                esm_tokenizer,

            device=
                device,

            batch_size=
                args.embed_batch_size,

            retrieval_space=
                args.retrieval_space,
        )
    )

    # ========================================================
    # STEP 5
    # Test retrieval embeddings
    # ========================================================

    print(
        "\n[5/6] Encoding TEST retrieval queries..."
    )

    test_emb, test_retrieval_labels = (
        extract_residue_embeddings(

            model=
                sft_model,

            dataset=
                sft_test,

            esm_tokenizer=
                esm_tokenizer,

            device=
                device,

            batch_size=
                args.embed_batch_size,

            retrieval_space=
                args.retrieval_space,
        )
    )

    if not np.array_equal(
        y_true,
        test_retrieval_labels.numpy(),
    ):

        raise RuntimeError(
            "Retrieval test residue order differs."
        )

    # ========================================================
    # STEP 6
    # KNN retrieval probability
    # ========================================================

    print(
        "\n[6/6] Computing frozen residue-level RAG evidence..."
    )

    retrieval_prob, top1_similarity = (
        retrieve_probability(

            train_embeddings=
                train_emb,

            train_labels=
                train_labels,

            query_embeddings=
                test_emb,

            device=
                device,

            k=
                args.k,

            temperature=
                args.temperature,

            query_batch_size=
                args.query_batch_size,
        )
    )

    # ========================================================
    # Same prior correction as original Test-Time RAG
    # ========================================================

    train_prior = float(
        train_labels
        .float()
        .mean()
        .item()
    )

    prior_logit = float(
        probability_to_logit(
            train_prior
        )
    )

    retrieval_logit = (
        probability_to_logit(
            retrieval_prob
        )
    )

    retrieval_evidence = (
        retrieval_logit
        - prior_logit
    )

    # ========================================================
    # Four methods
    # ========================================================

    sft_prob = sigmoid(
        sft_diff
    )

    icl_prob = sigmoid(
        icl_diff
    )

    # Original frozen SFT + RAG
    sft_rag_diff = (
        sft_diff
        + args.alpha
        * retrieval_evidence
    )

    sft_rag_prob = sigmoid(
        sft_rag_diff
    )

    # ========================================================
    # NEW:
    # ICL + SAME frozen retrieval evidence
    # ========================================================

    icl_rag_diff = (
        icl_diff
        + args.alpha
        * retrieval_evidence
    )

    icl_rag_prob = sigmoid(
        icl_rag_diff
    )

    # ========================================================
    # Metrics
    # ========================================================

    sft_metrics = (
        calculate_metrics(
            y_true,
            sft_prob,
        )
    )

    sft_rag_metrics = (
        calculate_metrics(
            y_true,
            sft_rag_prob,
        )
    )

    icl_metrics = (
        calculate_metrics(
            y_true,
            icl_prob,
        )
    )

    icl_rag_metrics = (
        calculate_metrics(
            y_true,
            icl_rag_prob,
        )
    )

    # ========================================================
    # Results
    # ========================================================

    print_metrics(
        f"PURE SFT — Fold {fold}",
        sft_metrics,
    )

    print_metrics(
        f"SFT + TEST-TIME RAG — Fold {fold}",
        sft_rag_metrics,
    )

    print_metrics(
        f"MULTI-HOOK ICL — Fold {fold}",
        icl_metrics,
    )

    print_metrics(
        f"ICL + TEST-TIME RAG — Fold {fold}",
        icl_rag_metrics,
    )

    # ========================================================
    # Key deltas
    # ========================================================

    print(
        "\n"
        + "=" * 72
    )

    print(
        "KEY DELTAS"
    )

    print(
        "=" * 72
    )

    for metric in [
        "AUC",
        "PR_AUC",
        "MCC",
        "F1",
    ]:

        pure = (
            sft_metrics[
                metric
            ]
        )

        sft_rag = (
            sft_rag_metrics[
                metric
            ]
        )

        icl = (
            icl_metrics[
                metric
            ]
        )

        icl_rag = (
            icl_rag_metrics[
                metric
            ]
        )

        print(
            f"\n{metric}"
        )

        print(
            f"  Pure SFT          : "
            f"{pure:.6f}"
        )

        print(
            f"  SFT + RAG         : "
            f"{sft_rag:.6f} "
            f"({sft_rag - pure:+.6f} vs SFT)"
        )

        print(
            f"  ICL               : "
            f"{icl:.6f} "
            f"({icl - pure:+.6f} vs SFT)"
        )

        print(
            f"  ICL + RAG         : "
            f"{icl_rag:.6f} "
            f"({icl_rag - icl:+.6f} vs ICL)"
        )

        print(
            f"  ICL+RAG vs SFT+RAG: "
            f"{icl_rag - sft_rag:+.6f}"
        )

    # ========================================================
    # Diagnostics
    # ========================================================

    print(
        "\n"
        + "=" * 72
    )

    print(
        "RETRIEVAL DIAGNOSTICS"
    )

    print(
        "=" * 72
    )

    print(
        f"Train positive prior  : "
        f"{train_prior:.6f}"
    )

    print(
        f"Mean top-1 similarity : "
        f"{np.mean(top1_similarity):.6f}"
    )

    print(
        f"Median top-1 similarity: "
        f"{np.median(top1_similarity):.6f}"
    )

    print(
        f"Mean retrieval prob   : "
        f"{np.mean(retrieval_prob):.6f}"
    )

    print(
        "=" * 72
    )


if __name__ == "__main__":
    main()