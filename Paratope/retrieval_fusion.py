"""
Residue-level retrieval and prediction fusion for paratope prediction.

A training-residue datastore is constructed from the frozen reference
predictor representation. Top-32 retrieved residues produce a
similarity-weighted label probability, which is converted to prior-centered
log-odds evidence and fused with the predictor logit.
"""
import os
import argparse
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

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
# Reuse EXACT same model / dataset / collator
# ============================================================

from sft_paratope_clean_v1 import (
    ESMToQwenCleanSFT,
    ParatopePureSFTDataset,
    ParatopePureSFTCollator,
)


# ============================================================
# 1. Arguments
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="Test-time retrieval augmentation for Paratope SFT"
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

    parser.add_argument(
        "--batch_size",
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

    # --------------------------------------------------------
    # Retrieval
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Paths
    # --------------------------------------------------------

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

    # 必须和训练一致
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
    )

    y_prob = np.asarray(
        y_prob,
        dtype=np.float64,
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

    # --------------------------------------------------------
    # Same Youden-J protocol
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
        thresholds[best_idx]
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

        "ACC":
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
# 3. Load exact final checkpoint
# ============================================================

def load_model(
    args,
    tokenizer,
    neg_token_id,
    pos_token_id,
):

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

    model = ESMToQwenCleanSFT(

        args=model_args,

        qwen_tokenizer=
            tokenizer,

        neg_token_id=
            neg_token_id,

        pos_token_id=
            pos_token_id,

        pos_weight=1.0,
    )

    model_path = os.path.join(

        args.model_base_dir,

        f"fold_{args.fold_idx}",

        f"pure_sft_clean_fold{args.fold_idx}",

        "pytorch_model.bin",
    )

    print(
        f"\nLoading:\n{model_path}"
    )

    state = torch.load(
        model_path,
        map_location="cpu",
        weights_only=False,
    )

    model.load_state_dict(
        state,
        strict=True,
    )

    model.to(
        args.device
    )

    model.eval()

    print(
        "✅ Model loaded."
    )

    return model


# ============================================================
# 4. Extract residue representations
# ============================================================

@torch.inference_mode()
def extract_residue_embeddings(
    model,
    dataset,
    esm_tokenizer,
    device,
    batch_size,
    retrieval_space="esm",
):

    all_embeddings = []
    all_labels = []

    n = len(dataset)

    for start in range(
        0,
        n,
        batch_size,
    ):

        end = min(
            start + batch_size,
            n,
        )

        items = [
            dataset[i]
            for i in range(
                start,
                end,
            )
        ]

        sequences = [
            str(x["sequence"])
            for x in items
        ]

        encoded = esm_tokenizer(

            sequences,

            padding=True,

            truncation=False,

            return_tensors="pt",
        )

        encoded = {
            k: v.to(device)
            for k, v
            in encoded.items()
        }

        outputs = model.esm(
            input_ids=
                encoded["input_ids"],

            attention_mask=
                encoded["attention_mask"],
        )

        hidden = (
            outputs.last_hidden_state
        )

        if retrieval_space == "projector":

            hidden = model.projector(
                hidden
            )

        # ----------------------------------------------------
        # Extract only real residues:
        # CLS + residues + EOS
        # ----------------------------------------------------

        for b, item in enumerate(
            items
        ):

            sequence = str(
                item["sequence"]
            )

            labels = [
                int(x)
                for x in item["label"]
            ]

            L = len(sequence)

            if L != len(labels):

                raise RuntimeError(
                    "Sequence / label mismatch."
                )

            residue_hidden = hidden[
                b,
                1:1 + L,
                :
            ].float()

            residue_hidden = F.normalize(
                residue_hidden,
                p=2,
                dim=-1,
            )

            all_embeddings.append(
                residue_hidden.cpu()
            )

            all_labels.append(
                torch.tensor(
                    labels,
                    dtype=torch.long,
                )
            )

        print(
            f"\rEmbedding "
            f"{end}/{n}",
            end="",
            flush=True,
        )

    print()

    embeddings = torch.cat(
        all_embeddings,
        dim=0,
    )

    labels = torch.cat(
        all_labels,
        dim=0,
    )

    return embeddings, labels


# ============================================================
# 5. Pure-SFT scores
#    EXACT Trainer evaluation path
# ============================================================

@torch.inference_mode()
def get_sft_predictions(
    model,
    raw_test,
    qwen_tokenizer,
    esm_tokenizer,
    neg_token_id,
    pos_token_id,
    device,
    batch_size,
):

    dataset = ParatopePureSFTDataset(

        raw_test,

        qwen_tokenizer,

        esm_tokenizer,

        neg_token_id,

        pos_token_id,
    )

    collator = ParatopePureSFTCollator(

        qwen_pad_id=
            qwen_tokenizer.pad_token_id,

        esm_pad_id=
            esm_tokenizer.pad_token_id,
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
    )

    all_diffs = []
    all_labels = []

    for idx, batch in enumerate(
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

        outputs = model(
            **batch
        )

        diffs = (
            outputs["logits"]
            .float()
            .cpu()
            .numpy()
        )

        labels = (
            batch["labels"]
            .cpu()
            .numpy()
        )

        valid = (
            (labels == 0)
            | (labels == 1)
        )

        all_diffs.append(
            diffs[valid]
        )

        all_labels.append(
            labels[valid]
        )

    return (
        np.concatenate(
            all_diffs
        ),
        np.concatenate(
            all_labels
        ).astype(np.int64),
    )


# ============================================================
# 6. kNN retrieval
# ============================================================

@torch.inference_mode()
def retrieve_probability(
    train_embeddings,
    train_labels,
    query_embeddings,
    device,
    k=32,
    temperature=0.07,
    query_batch_size=512,
):

    # --------------------------------------------------------
    # Keep datastore on GPU in fp16
    # --------------------------------------------------------

    bank = (
        train_embeddings
        .to(
            device=device,
            dtype=torch.float16,
        )
    )

    bank_labels = (
        train_labels
        .to(
            device=device,
            dtype=torch.float32,
        )
    )

    query_embeddings = (
        query_embeddings
        .to(
            dtype=torch.float16
        )
    )

    probs = []
    top1_sims = []

    n_query = (
        query_embeddings.shape[0]
    )

    for start in range(
        0,
        n_query,
        query_batch_size,
    ):

        end = min(
            start + query_batch_size,
            n_query,
        )

        query = (
            query_embeddings[
                start:end
            ]
            .to(device)
        )

        # cosine similarity because vectors normalized
        sim = (
            query
            @ bank.T
        )

        values, indices = torch.topk(

            sim,

            k=min(
                k,
                bank.shape[0],
            ),

            dim=-1,
        )

        # soft similarity weighting
        weights = torch.softmax(

            values.float()
            / temperature,

            dim=-1,
        )

        neighbor_labels = (
            bank_labels[
                indices
            ]
        )

        p = (
            weights
            * neighbor_labels
        ).sum(
            dim=-1
        )

        probs.append(
            p.cpu()
        )

        top1_sims.append(
            values[:, 0]
            .float()
            .cpu()
        )

        print(
            f"\rRetrieval "
            f"{end}/{n_query}",
            end="",
            flush=True,
        )

    print()

    return (
        torch.cat(
            probs
        ).numpy(),

        torch.cat(
            top1_sims
        ).numpy(),
    )


# ============================================================
# 7. Logit helpers
# ============================================================

def probability_to_logit(
    p,
):

    p = np.clip(
        p,
        1e-4,
        1.0 - 1e-4,
    )

    return np.log(
        p / (1.0 - p)
    )


def sigmoid(
    x,
):

    x = np.clip(
        x,
        -50,
        50,
    )

    return 1.0 / (
        1.0 + np.exp(-x)
    )


# ============================================================
# 8. Pretty print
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
# 9. Main
# ============================================================

def main():

    args = parse_args()

    device = torch.device(
        args.device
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

    if qwen_tokenizer.pad_token is None:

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

    assert len(neg_ids) == 1
    assert len(pos_ids) == 1

    neg_token_id = neg_ids[0]
    pos_token_id = pos_ids[0]

    # ========================================================
    # Data
    # ========================================================

    fold_path = os.path.join(

        args.data_base_dir,

        f"fold_{args.fold_idx}",
    )

    data = load_from_disk(
        fold_path
    )

    train_set = data[
        "train"
    ]

    test_set = data[
        "test"
    ]

    print(
        f"\nFold {args.fold_idx}"
    )

    print(
        f"Train CDRs: {len(train_set)}"
    )

    print(
        f"Test CDRs : {len(test_set)}"
    )

    # ========================================================
    # Load SFT model
    # ========================================================

    model = load_model(

        args,

        qwen_tokenizer,

        neg_token_id,

        pos_token_id,
    )

    # ========================================================
    # 1. Pure SFT prediction
    # ========================================================

    print(
        "\n[1/4] Pure SFT inference..."
    )

    sft_diff, y_true = (
        get_sft_predictions(

            model,

            test_set,

            qwen_tokenizer,

            esm_tokenizer,

            neg_token_id,

            pos_token_id,

            device,

            args.batch_size,
        )
    )

    sft_prob = sigmoid(
        sft_diff
    )

    # ========================================================
    # 2. Build train datastore
    # ========================================================

    print(
        "\n[2/4] Building TRAIN retrieval datastore..."
    )

    train_emb, train_labels = (
        extract_residue_embeddings(

            model,

            train_set,

            esm_tokenizer,

            device,

            args.embed_batch_size,

            args.retrieval_space,
        )
    )

    print(
        f"Train residue bank: "
        f"{train_emb.shape}"
    )

    # ========================================================
    # 3. Query embeddings
    # ========================================================

    print(
        "\n[3/4] Encoding TEST residues..."
    )

    test_emb, test_labels = (
        extract_residue_embeddings(

            model,

            test_set,

            esm_tokenizer,

            device,

            args.embed_batch_size,

            args.retrieval_space,
        )
    )

    # Extremely important:
    # guarantee exact ordering alignment
    if not np.array_equal(
        y_true,
        test_labels.numpy(),
    ):

        raise RuntimeError(
            "SFT / retrieval label order mismatch."
        )

    # ========================================================
    # 4. Retrieval
    # ========================================================

    print(
        "\n[4/4] kNN retrieval..."
    )

    rag_prob, top1_similarity = (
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
    # Prior-corrected retrieval evidence
    # ========================================================

    train_prior = float(
        train_labels
        .float()
        .mean()
        .item()
    )

    retrieval_logit = (
        probability_to_logit(
            rag_prob
        )
    )

    prior_logit = float(
        probability_to_logit(
            train_prior
        )
    )

    # Retrieval evidence relative to background
    retrieval_evidence = (
        retrieval_logit
        - prior_logit
    )

    # ========================================================
    # Final fusion
    # ========================================================

    fused_diff = (
        sft_diff
        + args.alpha
        * retrieval_evidence
    )

    fused_prob = sigmoid(
        fused_diff
    )

    # ========================================================
    # Evaluation
    # ========================================================

    sft_metrics = calculate_metrics(
        y_true,
        sft_prob,
    )

    rag_metrics = calculate_metrics(
        y_true,
        rag_prob,
    )

    fused_metrics = calculate_metrics(
        y_true,
        fused_prob,
    )

    print_metrics(

        f"PURE SFT — Fold {args.fold_idx}",

        sft_metrics,
    )

    print_metrics(

        (
            f"RETRIEVAL ONLY "
            f"(K={args.k})"
        ),

        rag_metrics,
    )

    print_metrics(

        (
            f"SFT + TEST-TIME RAG "
            f"(K={args.k}, "
            f"alpha={args.alpha})"
        ),

        fused_metrics,
    )

    # ========================================================
    # Diagnostic information
    # ========================================================

    print(
        "\nRetrieval diagnostics"
    )

    print(
        f"Train positive prior : "
        f"{train_prior:.6f}"
    )

    print(
        f"Mean top-1 similarity: "
        f"{np.mean(top1_similarity):.6f}"
    )

    print(
        f"Median top-1 sim     : "
        f"{np.median(top1_similarity):.6f}"
    )

    print(
        f"Mean retrieval prob  : "
        f"{np.mean(rag_prob):.6f}"
    )

    print(
        "\nΔ SFT -> SFT+RAG"
    )

    print(
        f"AUC : "
        f"{fused_metrics['AUC'] - sft_metrics['AUC']:+.6f}"
    )

    print(
        f"MCC : "
        f"{fused_metrics['MCC'] - sft_metrics['MCC']:+.6f}"
    )

    print(
        f"F1  : "
        f"{fused_metrics['F1'] - sft_metrics['F1']:+.6f}"
    )


if __name__ == "__main__":
    main()