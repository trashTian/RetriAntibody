"""
Prepare retrieval-conditioned ICL data for paratope prediction.

For each query, candidate CDRs are retrieved from the corresponding
training partition. Candidates are preselected by pooled similarity and
reranked using residue-level correspondence. The top three CDRs are used
as contextual demonstrations.
"""

import os
import gc
import json
import argparse
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F

from datasets import (
    Dataset,
    DatasetDict,
    load_from_disk,
)

from transformers import AutoTokenizer


# ============================================================
# IMPORTANT:
# Reuse exactly the same model-loading implementation used
# by the successful Test-Time RAG experiment.
# ============================================================

from retrieval_fusion import load_model


# ============================================================
# Constants
# ============================================================

HOOK_TOKEN = "<|reserved_special_token_70|>"


# ============================================================
# 1. Args
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Generate retrieval-conditioned ICL data "
            "for Paratope whole-CDR labeling"
        )
    )

    # --------------------------------------------------------
    # Fold
    #
    # -1 = generate all folds 0~9
    # --------------------------------------------------------

    parser.add_argument(
        "--fold_idx",
        type=int,
        default=-1,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=888,
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
    )

    # --------------------------------------------------------
    # Retrieval
    # --------------------------------------------------------

    parser.add_argument(
        "--num_demos",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--preselect_n",
        type=int,
        default=64,
        help=(
            "Mean-pooled retrieval shortlist size. "
            "Final ranking uses residue-level mean-max score."
        ),
    )

    parser.add_argument(
        "--retrieval_space",
        type=str,
        default="esm",
        choices=[
            "esm",
            "projector",
        ],
    )

    parser.add_argument(
        "--embed_batch_size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--exclude_exact_sequence",
        action="store_true",
        default=True,
    )

    # --------------------------------------------------------
    # Model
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
            "pretrained717/"
            "stage1_projector_weights.pt"
        ),
    )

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

    # --------------------------------------------------------
    # Input
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    parser.add_argument(
        "--output_base_dir",
        type=str,
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/"
            "UnifyLLM/QAs/"
            "stage2_icl_paratope_10holdout_seed888_k3"
        ),
    )

    return parser.parse_args()


# ============================================================
# 2. Utilities
# ============================================================

def to_int_list(x):

    return [
        int(v)
        for v in x
    ]


def label_to_string(labels):

    return "".join(
        str(int(x))
        for x in labels
    )


def normalize_sample_id(
    x,
):

    if isinstance(
        x,
        np.generic,
    ):
        return x.item()

    return x


# ============================================================
# 3. Build ICL question
# ============================================================

def build_icl_question(
    demo_labels,
):

    """
    demo_labels:
        labels in PROMPT order.

    Prompt order is:
        least similar
            ...
        most similar
        Target

    The most relevant example is therefore closest
    to the target.
    """

    lines = [
        "Task: Paratope Labeling",
        "",
    ]

    for i, labels in enumerate(
        demo_labels,
        start=1,
    ):

        lines.extend([
            f"Example {i}",
            f"CDR Sequence: {HOOK_TOKEN}",
            (
                "Labels: "
                + label_to_string(
                    labels
                )
            ),
            "",
        ])

    lines.extend([
        "Target",
        f"CDR Sequence: {HOOK_TOKEN}",
        "Labels:",
        "",
    ])

    return "\n".join(
        lines
    )


# ============================================================
# 4. Extract one contextual representation per residue
# ============================================================

@torch.inference_mode()
def extract_cdr_embeddings(
    model,
    dataset,
    esm_tokenizer,
    device,
    batch_size,
    retrieval_space,
):

    """
    Returns

        residue_embeddings:
            list[N] of [Li, D] CPU float16 tensors

        pooled_embeddings:
            [N, D] CPU float32 tensor

    All residue vectors are L2-normalized.

    Pool vector =
        normalized mean of normalized residue embeddings.
    """

    residue_embeddings = []
    pooled_embeddings = []

    n = len(
        dataset
    )

    for start in range(
        0,
        n,
        batch_size,
    ):

        end = min(
            start + batch_size,
            n,
        )

        records = [
            dataset[i]
            for i in range(
                start,
                end,
            )
        ]

        sequences = [
            str(
                item["sequence"]
            )
            for item in records
        ]

        encoded = esm_tokenizer(
            sequences,
            padding=True,
            truncation=False,
            return_tensors="pt",
        )

        encoded = {
            k:
                v.to(
                    device,
                    non_blocking=True,
                )
            for k, v
            in encoded.items()
        }

        outputs = model.esm(
            input_ids=
                encoded["input_ids"],

            attention_mask=
                encoded[
                    "attention_mask"
                ],
        )

        hidden = (
            outputs
            .last_hidden_state
        )

        if (
            retrieval_space
            == "projector"
        ):

            hidden = (
                model.projector(
                    hidden
                )
            )

        # ----------------------------------------------------
        # CLS + residues + EOS
        # ----------------------------------------------------

        for b, item in enumerate(
            records
        ):

            sequence = str(
                item["sequence"]
            )

            L = len(sequence)

            expected_tokens = (
                int(
                    encoded[
                        "attention_mask"
                    ][b]
                    .sum()
                    .item()
                )
            )

            if (
                expected_tokens
                != L + 2
            ):

                raise RuntimeError(
                    f"Unexpected ESM length. "
                    f"sequence={L}, "
                    f"tokens={expected_tokens}, "
                    f"seq={sequence}"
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

            pooled = (
                residue_hidden
                .mean(
                    dim=0
                )
            )

            pooled = F.normalize(
                pooled,
                p=2,
                dim=0,
            )

            residue_embeddings.append(
                residue_hidden
                .to(
                    dtype=torch.float16
                )
                .cpu()
            )

            pooled_embeddings.append(
                pooled.cpu()
            )

        print(
            f"\rEmbedding CDRs "
            f"{end}/{n}",
            end="",
            flush=True,
        )

    print()

    pooled_embeddings = (
        torch.stack(
            pooled_embeddings,
            dim=0,
        )
        .float()
    )

    return (
        residue_embeddings,
        pooled_embeddings,
    )


# ============================================================
# 5. Exact residue-level CDR scoring
# ============================================================

@torch.inference_mode()
def residue_mean_max_scores(
    query_embedding,
    candidate_indices,
    train_embeddings,
    device,
):

    """
    S(q,d) =
        mean_i max_j cosine(h_q_i, h_d_j)

    query_embedding and candidate residue embeddings
    are already individually L2-normalized.
    """

    if (
        len(candidate_indices)
        == 0
    ):

        raise RuntimeError(
            "Empty candidate list."
        )

    candidate_tensors = [
        train_embeddings[
            int(idx)
        ]
        for idx
        in candidate_indices
    ]

    num_candidates = len(
        candidate_tensors
    )

    max_len = max(
        x.shape[0]
        for x
        in candidate_tensors
    )

    dim = (
        query_embedding
        .shape[-1]
    )

    dtype = torch.float16

    padded = torch.zeros(
        (
            num_candidates,
            max_len,
            dim,
        ),
        dtype=dtype,
        device=device,
    )

    mask = torch.zeros(
        (
            num_candidates,
            max_len,
        ),
        dtype=torch.bool,
        device=device,
    )

    for i, emb in enumerate(
        candidate_tensors
    ):

        L = emb.shape[0]

        padded[
            i,
            :L,
            :
        ] = emb.to(
            device=device,
            dtype=dtype,
        )

        mask[
            i,
            :L
        ] = True

    query = query_embedding.to(
        device=device,
        dtype=dtype,
    )

    # --------------------------------------------------------
    # [M, Lq, Ld]
    # --------------------------------------------------------

    similarities = torch.einsum(
        "qd,mld->mql",
        query,
        padded,
    )

    similarities = (
        similarities.masked_fill(
            ~mask[:, None, :],
            -1e4,
        )
    )

    # best residue in each candidate CDR
    best_residue_similarity = (
        similarities
        .max(
            dim=-1
        )
        .values
    )

    # average over query residues
    cdr_scores = (
        best_residue_similarity
        .mean(
            dim=-1
        )
    )

    return (
        cdr_scores
        .float()
        .cpu()
        .numpy()
    )


# ============================================================
# 6. Retrieve demonstrations for one query
# ============================================================

@torch.inference_mode()
def retrieve_demos(
    query_embedding,
    query_pooled,
    query_sequence,
    query_sample_id,

    train_embeddings,
    train_pooled_gpu,

    train_sequences,
    train_sample_ids,

    num_demos,
    preselect_n,

    exclude_exact_sequence,
    device,
):

    n_train = len(
        train_embeddings
    )

    # --------------------------------------------------------
    # Stage 1:
    # cheap pooled cosine pre-selection
    # --------------------------------------------------------

    q_pool = (
        query_pooled
        .to(
            device=device,
            dtype=torch.float16,
        )
    )

    pooled_scores = (
        train_pooled_gpu
        @ q_pool
    )

    # --------------------------------------------------------
    # Valid candidate mask
    # --------------------------------------------------------

    valid_mask = torch.ones(
        n_train,
        dtype=torch.bool,
        device=device,
    )

    for idx in range(
        n_train
    ):

        # Leave-one-query-out during train retrieval
        if (
            query_sample_id
            is not None
            and train_sample_ids[idx]
            == query_sample_id
        ):

            valid_mask[idx] = False
            continue

        # Main ICL experiment:
        # exclude exact sequence copies
        if (
            exclude_exact_sequence
            and train_sequences[idx]
            == query_sequence
        ):

            valid_mask[idx] = False

    valid_indices = (
        torch.nonzero(
            valid_mask,
            as_tuple=False,
        )
        .squeeze(-1)
    )

    if (
        valid_indices.numel()
        < num_demos
    ):

        raise RuntimeError(
            f"Not enough valid demonstrations. "
            f"valid={valid_indices.numel()}, "
            f"required={num_demos}"
        )

    pooled_scores = (
        pooled_scores.masked_fill(
            ~valid_mask,
            -1e4,
        )
    )

    shortlist_size = min(
        preselect_n,
        int(
            valid_indices.numel()
        ),
    )

    _, shortlist = torch.topk(
        pooled_scores,
        k=shortlist_size,
        largest=True,
    )

    shortlist = (
        shortlist
        .cpu()
        .numpy()
        .astype(int)
    )

    # --------------------------------------------------------
    # Stage 2:
    # residue-level mean-max re-ranking
    # --------------------------------------------------------

    exact_scores = (
        residue_mean_max_scores(
            query_embedding=
                query_embedding,

            candidate_indices=
                shortlist,

            train_embeddings=
                train_embeddings,

            device=
                device,
        )
    )

    order = np.argsort(
        exact_scores
    )[::-1]

    top_local = order[
        :num_demos
    ]

    top_ids = [
        int(
            shortlist[i]
        )
        for i
        in top_local
    ]

    top_scores = [
        float(
            exact_scores[i]
        )
        for i
        in top_local
    ]

    # top_ids currently:
    #
    #   most similar -> least similar
    #
    # For prompt we reverse them so most similar
    # demonstration is closest to the Target.
    prompt_ids = list(
        reversed(
            top_ids
        )
    )

    prompt_scores = list(
        reversed(
            top_scores
        )
    )

    return (
        prompt_ids,
        prompt_scores,
    )


# ============================================================
# 7. Build one ICL split
# ============================================================

def build_icl_split(
    query_dataset,
    query_embeddings,
    query_pooled,

    train_dataset,
    train_embeddings,
    train_pooled_gpu,

    num_demos,
    preselect_n,

    exclude_exact_sequence,
    device,

    is_train_split,
):

    train_sequences = [
        str(
            train_dataset[i][
                "sequence"
            ]
        )
        for i in range(
            len(train_dataset)
        )
    ]

    train_labels = [
        to_int_list(
            train_dataset[i][
                "label"
            ]
        )
        for i in range(
            len(train_dataset)
        )
    ]

    train_sample_ids = [
        normalize_sample_id(
            train_dataset[i].get(
                "sample_id",
                i,
            )
        )
        for i in range(
            len(train_dataset)
        )
    ]

    records = []

    for q_idx in range(
        len(query_dataset)
    ):

        item = (
            query_dataset[
                q_idx
            ]
        )

        query_sequence = str(
            item["sequence"]
        )

        query_labels = to_int_list(
            item["label"]
        )

        query_sample_id = (
            normalize_sample_id(
                item.get(
                    "sample_id",
                    q_idx,
                )
            )
        )

        if (
            len(query_sequence)
            != len(query_labels)
        ):

            raise RuntimeError(
                f"Sequence/label mismatch "
                f"for query {q_idx}"
            )

        # ----------------------------------------------------
        # For TRAIN:
        #   query_sample_id must be excluded.
        #
        # For TEST:
        #   sample IDs should not occur in train anyway.
        #   Pass the test ID as well; harmless and safer.
        # ----------------------------------------------------

        (
            demo_indices,
            demo_scores,
        ) = retrieve_demos(

            query_embedding=
                query_embeddings[
                    q_idx
                ],

            query_pooled=
                query_pooled[
                    q_idx
                ],

            query_sequence=
                query_sequence,

            query_sample_id=
                query_sample_id,

            train_embeddings=
                train_embeddings,

            train_pooled_gpu=
                train_pooled_gpu,

            train_sequences=
                train_sequences,

            train_sample_ids=
                train_sample_ids,

            num_demos=
                num_demos,

            preselect_n=
                preselect_n,

            exclude_exact_sequence=
                exclude_exact_sequence,

            device=
                device,
        )

        # ----------------------------------------------------
        # demo_indices are already in PROMPT order:
        #
        # least similar -> most similar
        # ----------------------------------------------------

        demo_sequences = [
            train_sequences[i]
            for i
            in demo_indices
        ]

        demo_labels = [
            train_labels[i]
            for i
            in demo_indices
        ]

        demo_sample_ids = [
            train_sample_ids[i]
            for i
            in demo_indices
        ]

        # Retrieval rank:
        # prompt order for K=3 is [3,2,1]
        demo_retrieval_ranks = list(
            range(
                num_demos,
                0,
                -1,
            )
        )

        question = build_icl_question(
            demo_labels=
                demo_labels
        )

        answer = label_to_string(
            query_labels
        )

        # IMPORTANT:
        # placeholder order must match hook_sequences order
        hook_sequences = (
            demo_sequences
            + [query_sequence]
        )

        record = {

            # -----------------------------------------------
            # Keep original Pure-SFT-compatible fields
            # -----------------------------------------------

            "sample_id":
                query_sample_id,

            "sequence":
                query_sequence,

            "label":
                query_labels,

            # -----------------------------------------------
            # ICL fields
            # -----------------------------------------------

            "query_id":
                query_sample_id,

            "query_sequence":
                query_sequence,

            "demo_ids":
                demo_sample_ids,

            "demo_sequences":
                demo_sequences,

            "demo_labels":
                demo_labels,

            "demo_scores":
                demo_scores,

            "demo_retrieval_ranks":
                demo_retrieval_ranks,

            "hook_sequences":
                hook_sequences,

            "question":
                question,

            "answer":
                answer,

            "num_demos":
                num_demos,

            "split_role":
                (
                    "train"
                    if is_train_split
                    else "test"
                ),
        }

        records.append(
            record
        )

        if (
            (q_idx + 1) % 50 == 0
            or q_idx + 1
            == len(query_dataset)
        ):

            print(
                f"\rICL construction "
                f"{q_idx + 1}/"
                f"{len(query_dataset)}",
                end="",
                flush=True,
            )

    print()

    return records


# ============================================================
# 8. Sanity checks
# ============================================================

def validate_records(
    records,
    num_demos,
    exclude_exact_sequence,
):

    for idx, item in enumerate(
        records
    ):

        query_seq = (
            item[
                "query_sequence"
            ]
        )

        query_labels = (
            item["label"]
        )

        if (
            len(query_seq)
            != len(query_labels)
        ):

            raise RuntimeError(
                f"[{idx}] query length mismatch."
            )

        if (
            len(
                item["demo_sequences"]
            )
            != num_demos
        ):

            raise RuntimeError(
                f"[{idx}] wrong demo count."
            )

        if (
            len(
                item["hook_sequences"]
            )
            != num_demos + 1
        ):

            raise RuntimeError(
                f"[{idx}] wrong hook count."
            )

        question_hook_count = (
            item["question"]
            .count(
                HOOK_TOKEN
            )
        )

        if (
            question_hook_count
            != num_demos + 1
        ):

            raise RuntimeError(
                f"[{idx}] question has "
                f"{question_hook_count} hooks."
            )

        if (
            item[
                "hook_sequences"
            ][-1]
            != query_seq
        ):

            raise RuntimeError(
                f"[{idx}] last hook is not target."
            )

        for (
            demo_seq,
            demo_label,
        ) in zip(
            item[
                "demo_sequences"
            ],
            item[
                "demo_labels"
            ],
        ):

            if (
                len(demo_seq)
                != len(demo_label)
            ):

                raise RuntimeError(
                    f"[{idx}] demo length mismatch."
                )

            if (
                exclude_exact_sequence
                and demo_seq
                == query_seq
            ):

                raise RuntimeError(
                    f"[{idx}] exact sequence "
                    f"duplicate leaked into demo."
                )

        # Most similar example must be nearest Target
        scores = (
            item["demo_scores"]
        )

        if not all(
            scores[i]
            <= scores[i + 1]
            for i in range(
                len(scores) - 1
            )
        ):

            raise RuntimeError(
                f"[{idx}] demo scores are not "
                f"ascending in prompt order."
            )

        if (
            item["answer"]
            != label_to_string(
                query_labels
            )
        ):

            raise RuntimeError(
                f"[{idx}] answer mismatch."
            )


# ============================================================
# 9. Generate one fold
# ============================================================

def generate_fold(
    args,
    fold_idx,
):

    print(
        "\n"
        + "=" * 80
    )

    print(
        f"GENERATING ICL DATA — FOLD {fold_idx}"
    )

    print(
        "=" * 80
    )

    device = torch.device(
        args.device
    )

    # ========================================================
    # Dataset
    # ========================================================

    fold_path = os.path.join(
        args.data_base_dir,
        f"fold_{fold_idx}",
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
        f"Train CDRs : {len(train_set)}"
    )

    print(
        f"Test CDRs  : {len(test_set)}"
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
            "'0' and '1' must be "
            "single Qwen tokens."
        )

    neg_token_id = int(
        neg_ids[0]
    )

    pos_token_id = int(
        pos_ids[0]
    )

    # ========================================================
    # The existing RAG loader reads args.fold_idx
    # ========================================================

    original_fold_idx = (
        args.fold_idx
    )

    args.fold_idx = (
        fold_idx
    )

    # ========================================================
    # Load Pure SFT checkpoint
    # ========================================================

    model = load_model(
        args,
        qwen_tokenizer,
        neg_token_id,
        pos_token_id,
    )

    model.eval()

    # ========================================================
    # Encode TRAIN once
    # ========================================================

    print(
        "\n[1/4] Encoding TRAIN CDRs..."
    )

    (
        train_embeddings,
        train_pooled,
    ) = extract_cdr_embeddings(

        model=
            model,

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

    # ========================================================
    # Encode TEST once
    # ========================================================

    print(
        "\n[2/4] Encoding TEST CDRs..."
    )

    (
        test_embeddings,
        test_pooled,
    ) = extract_cdr_embeddings(

        model=
            model,

        dataset=
            test_set,

        esm_tokenizer=
            esm_tokenizer,

        device=
            device,

        batch_size=
            args.embed_batch_size,

        retrieval_space=
            args.retrieval_space,
    )

    # ========================================================
    # Model no longer needed.
    # Free Qwen/ESM GPU memory before retrieval ranking.
    # ========================================================

    del model

    gc.collect()

    torch.cuda.empty_cache()

    # Pooled train bank stays on GPU.
    train_pooled_gpu = (
        train_pooled
        .to(
            device=device,
            dtype=torch.float16,
        )
    )

    # ========================================================
    # Build ICL TRAIN
    # ========================================================

    print(
        "\n[3/4] Constructing ICL TRAIN..."
    )

    train_records = (
        build_icl_split(

            query_dataset=
                train_set,

            query_embeddings=
                train_embeddings,

            query_pooled=
                train_pooled,

            train_dataset=
                train_set,

            train_embeddings=
                train_embeddings,

            train_pooled_gpu=
                train_pooled_gpu,

            num_demos=
                args.num_demos,

            preselect_n=
                args.preselect_n,

            exclude_exact_sequence=
                args.exclude_exact_sequence,

            device=
                device,

            is_train_split=True,
        )
    )

    # ========================================================
    # Build ICL TEST
    # ========================================================

    print(
        "\n[4/4] Constructing ICL TEST..."
    )

    test_records = (
        build_icl_split(

            query_dataset=
                test_set,

            query_embeddings=
                test_embeddings,

            query_pooled=
                test_pooled,

            train_dataset=
                train_set,

            train_embeddings=
                train_embeddings,

            train_pooled_gpu=
                train_pooled_gpu,

            num_demos=
                args.num_demos,

            preselect_n=
                args.preselect_n,

            exclude_exact_sequence=
                args.exclude_exact_sequence,

            device=
                device,

            is_train_split=False,
        )
    )

    # ========================================================
    # Validation
    # ========================================================

    print(
        "\nValidating generated records..."
    )

    validate_records(
        train_records,
        num_demos=
            args.num_demos,
        exclude_exact_sequence=
            args.exclude_exact_sequence,
    )

    validate_records(
        test_records,
        num_demos=
            args.num_demos,
        exclude_exact_sequence=
            args.exclude_exact_sequence,
    )

    print(
        "✅ All validation checks passed."
    )

    # ========================================================
    # Save DatasetDict
    # ========================================================

    output_fold_dir = os.path.join(
        args.output_base_dir,
        f"fold_{fold_idx}",
    )

    os.makedirs(
        args.output_base_dir,
        exist_ok=True,
    )

    dataset_dict = DatasetDict({

        "train":
            Dataset.from_list(
                train_records
            ),

        "test":
            Dataset.from_list(
                test_records
            ),
    })

    if os.path.exists(
        output_fold_dir
    ):

        raise FileExistsError(
            f"Output already exists:\n"
            f"{output_fold_dir}\n"
            f"Delete it explicitly if you "
            f"really want to regenerate it."
        )

    dataset_dict.save_to_disk(
        output_fold_dir
    )

    # ========================================================
    # Metadata
    # ========================================================

    model_path = os.path.join(
        args.model_base_dir,
        f"fold_{fold_idx}",
        f"pure_sft_clean_fold{fold_idx}",
        "pytorch_model.bin",
    )

    metadata = {

        "created_at":
            datetime.now().isoformat(),

        "seed":
            args.seed,

        "fold_idx":
            fold_idx,

        "train_size":
            len(train_set),

        "test_size":
            len(test_set),

        "num_demos":
            args.num_demos,

        "retrieval_space":
            args.retrieval_space,

        "preselect_n":
            args.preselect_n,

        "exclude_exact_sequence":
            args.exclude_exact_sequence,

        "retrieval_model":
            model_path,

        "retrieval_rule":
            (
                "mean over query residues of "
                "maximum cosine similarity to "
                "candidate residues"
            ),

        "preselection_rule":
            (
                "cosine similarity between "
                "mean-pooled normalized CDR "
                "representations"
            ),

        "train_retrieval_pool":
            (
                "train only; leave-one-query-out; "
                "exact-sequence excluded"
            ),

        "test_retrieval_pool":
            (
                "train only; exact-sequence excluded"
            ),

        "demo_prompt_order":
            (
                "least similar -> most similar -> target"
            ),

        "prediction_task":
            (
                "whole-CDR -> whole residue-label sequence"
            ),
    }

    with open(
        os.path.join(
            output_fold_dir,
            "icl_metadata.json",
        ),
        "w",
    ) as f:

        json.dump(
            metadata,
            f,
            indent=2,
        )

    # ========================================================
    # Print one example
    # ========================================================

    example = (
        train_records[0]
    )

    print(
        "\n"
        + "=" * 80
    )

    print(
        "EXAMPLE GENERATED TRAIN SAMPLE"
    )

    print(
        "=" * 80
    )

    print(
        example[
            "question"
        ]
    )

    print(
        "Answer:"
    )

    print(
        example[
            "answer"
        ]
    )

    print(
        "\nDemo scores:"
    )

    print(
        example[
            "demo_scores"
        ]
    )

    print(
        "\nHook sequences:"
    )

    for i, seq in enumerate(
        example[
            "hook_sequences"
        ]
    ):

        print(
            i,
            seq,
        )

    print(
        "\n✅ Saved:"
    )

    print(
        output_fold_dir
    )

    # ========================================================
    # Cleanup
    # ========================================================

    del train_pooled_gpu
    del train_embeddings
    del test_embeddings
    del train_pooled
    del test_pooled

    gc.collect()

    torch.cuda.empty_cache()

    args.fold_idx = (
        original_fold_idx
    )


# ============================================================
# 10. Main
# ============================================================

def main():

    args = parse_args()

    torch.manual_seed(
        args.seed
    )

    np.random.seed(
        args.seed
    )

    torch.backends.cuda.matmul.allow_tf32 = True

    if (
        args.fold_idx == -1
    ):

        folds = list(
            range(10)
        )

    else:

        if not (
            0
            <= args.fold_idx
            <= 9
        ):

            raise ValueError(
                "fold_idx must be -1 or 0~9."
            )

        folds = [
            args.fold_idx
        ]

    print(
        "=" * 80
    )

    print(
        "PARATOPE RETRIEVAL-CONDITIONED ICL DATA GENERATION"
    )

    print(
        "=" * 80
    )

    print(
        f"Folds                  : {folds}"
    )

    print(
        f"Number of demos        : {args.num_demos}"
    )

    print(
        f"Retrieval space        : {args.retrieval_space}"
    )

    print(
        f"Preselection candidates: {args.preselect_n}"
    )

    print(
        f"Exclude exact sequence : "
        f"{args.exclude_exact_sequence}"
    )

    for fold_idx in folds:

        generate_fold(
            args,
            fold_idx,
        )

    print(
        "\n"
        + "=" * 80
    )

    print(
        "✅ ALL REQUESTED ICL FOLDS GENERATED"
    )

    print(
        "=" * 80
    )


if __name__ == "__main__":
    main()