"""
Train the paratope ICL predictor.

Three retrieved CDRs are provided as labeled demonstrations. Demonstration
labels are used only as context, while supervision is applied exclusively
to the target residue labels.
"""
import os
import gc
import shutil
import random
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset
from datasets import load_from_disk

from transformers import (
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    matthews_corrcoef,
    f1_score,
)

# ============================================================
# Reuse EXACT same clean SFT architecture / initialization
# ============================================================
from reference import ESMToQwenCleanSFT


GLOBAL_SEED = 888


# ============================================================
# 1. Reproducibility
# ============================================================

def set_all_seeds(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    set_seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# 2. Arguments
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Multi-hook multimodal ICL SFT "
            "for Paratope labeling"
        )
    )

    parser.add_argument(
        "--fold_idx",
        type=int,
        default=0,
    )

    # --------------------------------------------------------
    # Models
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

    # --------------------------------------------------------
    # Data
    # --------------------------------------------------------

    parser.add_argument(
        "--data_base_dir",
        type=str,
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/"
            "UnifyLLM/QAs/"
            "stage2_icl_paratope_10holdout_seed888_k3"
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
            "UnifyLLM/trained_models/ICL/"
            "icl_paratope_clean_seed888"
        ),
    )

    # --------------------------------------------------------
    # LoRA
    # --------------------------------------------------------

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
    # Training
    #
    # Pure SFT:
    #   batch 32
    #
    # ICL:
    #   batch 8 * grad_accum 4
    #
    # same effective per-GPU batch = 32
    # --------------------------------------------------------

    parser.add_argument(
        "--train_batch_size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--grad_accum",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=8,
    )

    # --------------------------------------------------------
    # Differential LR
    # --------------------------------------------------------

    parser.add_argument(
        "--projector_lr",
        type=float,
        default=5e-5,
    )

    parser.add_argument(
        "--esm_lr",
        type=float,
        default=1e-5,
    )

    parser.add_argument(
        "--qwen_lr",
        type=float,
        default=3e-5,
    )

    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.01,
    )

    # --------------------------------------------------------
    # Positive-class weighting
    #
    # <= 0 -> train-fold ratio
    # --------------------------------------------------------

    parser.add_argument(
        "--pos_weight",
        type=float,
        default=-1.0,
    )

    return parser.parse_args()


# ============================================================
# 3. Construct structured multimodal prompt
#
# IMPORTANT:
#
# We DO NOT simply tokenizer.encode(question).
#
# Demo labels are inserted explicitly as sequences of the
# existing single-token IDs for "0" and "1".
#
# This prevents Qwen BPE from turning e.g. "001101" into
# multi-digit tokens.
# ============================================================

def build_multihook_text_segments(
    item,
    tokenizer,
    neg_token_id,
    pos_token_id,
):

    demo_labels = item[
        "demo_labels"
    ]

    hook_sequences = item[
        "hook_sequences"
    ]

    num_demos = len(
        demo_labels
    )

    if len(hook_sequences) != (
        num_demos + 1
    ):
        raise RuntimeError(
            "hook_sequences must contain "
            "all demos + target."
        )

    im_start_id = (
        tokenizer.convert_tokens_to_ids(
            "<|im_start|>"
        )
    )

    im_end_id = (
        tokenizer.convert_tokens_to_ids(
            "<|im_end|>"
        )
    )

    # --------------------------------------------------------
    # Segment 0:
    #
    # <im_start>user
    # Task...
    # Example 1
    # CDR Sequence:
    #
    # Then hook #0 is inserted.
    # --------------------------------------------------------

    first_text = (
        "user\n"
        "Task: Paratope Labeling\n\n"
        "Example 1\n"
        "CDR Sequence: "
    )

    segments = [
        [im_start_id]
        + tokenizer.encode(
            first_text,
            add_special_tokens=False,
        )
    ]

    # --------------------------------------------------------
    # Segment after every DEMO hook
    # --------------------------------------------------------

    for demo_idx in range(
        num_demos
    ):

        labels = [
            int(x)
            for x
            in demo_labels[
                demo_idx
            ]
        ]

        label_ids = [
            (
                pos_token_id
                if y == 1
                else neg_token_id
            )
            for y in labels
        ]

        # text immediately after protein embedding
        prefix = tokenizer.encode(
            "\nLabels: ",
            add_special_tokens=False,
        )

        if demo_idx < (
            num_demos - 1
        ):

            suffix_text = (
                "\n\n"
                f"Example {demo_idx + 2}\n"
                "CDR Sequence: "
            )

        else:

            suffix_text = (
                "\n\n"
                "Target\n"
                "CDR Sequence: "
            )

        suffix = tokenizer.encode(
            suffix_text,
            add_special_tokens=False,
        )

        # Explicit one-token-per-residue labels
        segment = (
            prefix
            + label_ids
            + suffix
        )

        segments.append(
            segment
        )

    # --------------------------------------------------------
    # Final segment after TARGET protein hook
    #
    # Labels:
    # <im_end>
    # <im_start>assistant
    #
    # Then target labels are autoregressively predicted.
    # --------------------------------------------------------

    final_ids = (
        tokenizer.encode(
            "\nLabels:\n",
            add_special_tokens=False,
        )
        + [im_end_id]
        + tokenizer.encode(
            "\n",
            add_special_tokens=False,
        )
        + [im_start_id]
        + tokenizer.encode(
            "assistant\n",
            add_special_tokens=False,
        )
    )

    segments.append(
        final_ids
    )

    # number of text segments = hooks + 1
    if len(segments) != (
        len(hook_sequences) + 1
    ):

        raise RuntimeError(
            "Text-segment / hook mismatch."
        )

    return segments


# ============================================================
# 4. Dataset
# ============================================================

class ParatopeICLDataset(Dataset):

    def __init__(
        self,
        hf_dataset,
        qwen_tokenizer,
        neg_token_id,
        pos_token_id,
    ):

        self.items = []

        for idx in range(
            len(hf_dataset)
        ):

            item = hf_dataset[
                idx
            ]

            sequence = str(
                item["sequence"]
            )

            labels = [
                int(x)
                for x
                in item["label"]
            ]

            hook_sequences = [
                str(x)
                for x
                in item[
                    "hook_sequences"
                ]
            ]

            demo_sequences = [
                str(x)
                for x
                in item[
                    "demo_sequences"
                ]
            ]

            demo_labels = [
                [
                    int(v)
                    for v in x
                ]
                for x
                in item[
                    "demo_labels"
                ]
            ]

            # ------------------------------------------------
            # Sanity checks
            # ------------------------------------------------

            if (
                len(sequence)
                != len(labels)
            ):

                raise RuntimeError(
                    f"Target length mismatch "
                    f"at item {idx}"
                )

            if (
                hook_sequences[-1]
                != sequence
            ):

                raise RuntimeError(
                    f"Target must be last hook "
                    f"at item {idx}"
                )

            if (
                len(demo_sequences)
                != len(demo_labels)
            ):

                raise RuntimeError(
                    "Demo sequence/label "
                    "count mismatch."
                )

            for ds, dl in zip(
                demo_sequences,
                demo_labels,
            ):

                if len(ds) != len(dl):

                    raise RuntimeError(
                        f"Demo residue/label "
                        f"length mismatch "
                        f"at item {idx}"
                    )

            # ------------------------------------------------
            # Structured prompt
            # ------------------------------------------------

            segments = (
                build_multihook_text_segments(
                    item=item,
                    tokenizer=
                        qwen_tokenizer,
                    neg_token_id=
                        neg_token_id,
                    pos_token_id=
                        pos_token_id,
                )
            )

            # ------------------------------------------------
            # Target answer token IDs
            # ------------------------------------------------

            target_token_ids = [
                (
                    pos_token_id
                    if y == 1
                    else neg_token_id
                )
                for y in labels
            ]

            self.items.append({

                "text_segments":
                    segments,

                "hook_sequences":
                    hook_sequences,

                "target_token_ids":
                    target_token_ids,

                "labels":
                    labels,

                "sample_id":
                    item.get(
                        "sample_id",
                        idx,
                    ),
            })

    def __len__(
        self,
    ):

        return len(
            self.items
        )

    def __getitem__(
        self,
        idx,
    ):

        return self.items[
            idx
        ]


# ============================================================
# 5. Collator
#
# All protein hooks in the batch are flattened:
#
# sample0 demo1
# sample0 demo2
# sample0 demo3
# sample0 target
# sample1 demo1
# ...
#
# ESM therefore runs ONCE for all hooks in the batch.
# ============================================================

class ParatopeICLCollator:

    def __init__(
        self,
        esm_tokenizer,
    ):

        self.esm_tokenizer = (
            esm_tokenizer
        )

    def __call__(
        self,
        features,
    ):

        batch_size = len(
            features
        )

        text_segments = [
            x[
                "text_segments"
            ]
            for x in features
        ]

        hook_counts = [
            len(
                x[
                    "hook_sequences"
                ]
            )
            for x in features
        ]

        flat_hook_sequences = []

        hook_lengths = []

        for x in features:

            for seq in x[
                "hook_sequences"
            ]:

                flat_hook_sequences.append(
                    seq
                )

                hook_lengths.append(
                    len(seq)
                )

        # ----------------------------------------------------
        # ESM tokenize all hooks together
        # ----------------------------------------------------

        esm_batch = (
            self.esm_tokenizer(
                flat_hook_sequences,
                padding=True,
                truncation=False,
                return_tensors="pt",
            )
        )

        # ----------------------------------------------------
        # Validate ESM token lengths
        # ----------------------------------------------------

        for i, L in enumerate(
            hook_lengths
        ):

            actual = int(
                esm_batch[
                    "attention_mask"
                ][i]
                .sum()
                .item()
            )

            if actual != (
                L + 2
            ):

                raise RuntimeError(
                    f"Unexpected ESM length: "
                    f"residues={L}, "
                    f"tokens={actual}"
                )

        # ----------------------------------------------------
        # Target labels
        # ----------------------------------------------------

        max_target_len = max(
            len(
                x["labels"]
            )
            for x in features
        )

        labels = torch.full(
            (
                batch_size,
                max_target_len,
            ),
            fill_value=-100,
            dtype=torch.long,
        )

        target_token_ids = (
            torch.zeros(
                (
                    batch_size,
                    max_target_len,
                ),
                dtype=torch.long,
            )
        )

        target_lengths = []

        for i, x in enumerate(
            features
        ):

            L = len(
                x["labels"]
            )

            target_lengths.append(
                L
            )

            labels[
                i,
                :L
            ] = torch.tensor(
                x["labels"],
                dtype=torch.long,
            )

            target_token_ids[
                i,
                :L
            ] = torch.tensor(
                x[
                    "target_token_ids"
                ],
                dtype=torch.long,
            )

        return {

            # Python nested lists:
            # Trainer leaves these intact.
            "text_segments":
                text_segments,

            # Flattened multimodal hooks
            "esm_input_ids":
                esm_batch[
                    "input_ids"
                ],

            "esm_attention_mask":
                esm_batch[
                    "attention_mask"
                ],

            "hook_lengths":
                torch.tensor(
                    hook_lengths,
                    dtype=torch.long,
                ),

            "hook_counts":
                torch.tensor(
                    hook_counts,
                    dtype=torch.long,
                ),

            # Target
            "target_token_ids":
                target_token_ids,

            "target_lengths":
                torch.tensor(
                    target_lengths,
                    dtype=torch.long,
                ),

            # ONLY this is a Trainer label
            "labels":
                labels,
        }


# ============================================================
# 6. Multi-hook multimodal ICL model
#
# Reuse ALL modules from Pure SFT:
#
#   ESM2
#   projector
#   Qwen
#   ESM LoRA
#   Qwen LoRA
#
# Only the forward path changes.
# ============================================================

class MultiHookParatopeICL(
    ESMToQwenCleanSFT
):

    def __init__(
        self,
        args,
        qwen_tokenizer,
        neg_token_id,
        pos_token_id,
        pos_weight,
    ):

        super().__init__(
            args=args,
            qwen_tokenizer=
                qwen_tokenizer,
            neg_token_id=
                neg_token_id,
            pos_token_id=
                pos_token_id,
            pos_weight=
                pos_weight,
        )

        self.neg_token_id = int(
            neg_token_id
        )

        self.pos_token_id = int(
            pos_token_id
        )

        self.icl_pos_weight = float(
            pos_weight
        )

        # ----------------------------------------------------
        # Safety:
        # these ESM modules are unused by our loss.
        # ----------------------------------------------------

        for name, param in (
            self.esm
            .named_parameters()
        ):

            if (
                "pooler" in name
                or "contact_head" in name
            ):

                param.requires_grad = False

        # Qwen cache is useless during training
        if hasattr(
            self.qwen,
            "config",
        ):

            self.qwen.config.use_cache = (
                False
            )

    # ========================================================
    # Forward
    # ========================================================

    def forward(
        self,

        text_segments,

        esm_input_ids,
        esm_attention_mask,

        hook_lengths,
        hook_counts,

        target_token_ids,
        target_lengths,

        labels=None,
    ):

        device = (
            esm_input_ids.device
        )

        batch_size = int(
            hook_counts.shape[0]
        )

        # ====================================================
        # 1. ESM encodes ALL hooks in a single forward
        # ====================================================

        esm_outputs = self.esm(

            input_ids=
                esm_input_ids,

            attention_mask=
                esm_attention_mask,
        )

        esm_hidden = (
            esm_outputs
            .last_hidden_state
        )

        # ====================================================
        # 2. Project ESM -> Qwen space
        # ====================================================

        projected = self.projector(
            esm_hidden
        )

        # ====================================================
        # 3. Remove CLS / EOS separately for every hook
        # ====================================================

        protein_embeddings = []

        total_hooks = (
            projected.shape[0]
        )

        if total_hooks != int(
            hook_lengths.shape[0]
        ):

            raise RuntimeError(
                "Hook count mismatch."
            )

        for hook_idx in range(
            total_hooks
        ):

            L = int(
                hook_lengths[
                    hook_idx
                ].item()
            )

            residue_embeds = (
                projected[
                    hook_idx,
                    1:1 + L,
                    :
                ]
            )

            protein_embeddings.append(
                residue_embeds
            )

        # ====================================================
        # 4. Qwen embedding layer
        # ====================================================

        qwen_embedding = (
            self.qwen
            .get_input_embeddings()
        )

        qwen_dtype = (
            qwen_embedding.weight.dtype
        )

        # ====================================================
        # 5. Assemble each sample:
        #
        # text0
        # protein demo1
        # text1 (= demo1 labels + text)
        # protein demo2
        # ...
        # protein target
        # final assistant prefix
        # previous TRUE target labels
        #
        # Demo labels are context only.
        # ====================================================

        assembled = []

        prompt_lengths = []

        true_target_lengths = []

        protein_cursor = 0

        for b in range(
            batch_size
        ):

            num_hooks = int(
                hook_counts[
                    b
                ].item()
            )

            segments = (
                text_segments[
                    b
                ]
            )

            if len(segments) != (
                num_hooks + 1
            ):

                raise RuntimeError(
                    f"Sample {b}: "
                    f"segments={len(segments)}, "
                    f"hooks={num_hooks}"
                )

            pieces = []

            # -----------------------------------------------
            # Interleave:
            #
            # segment0
            # hook0
            # segment1
            # hook1
            # ...
            # final segment
            # -----------------------------------------------

            for h in range(
                num_hooks
            ):

                seg_ids = torch.tensor(
                    segments[h],
                    dtype=torch.long,
                    device=device,
                ).unsqueeze(0)

                seg_emb = (
                    qwen_embedding(
                        seg_ids
                    )[0]
                )

                pieces.append(
                    seg_emb
                )

                protein_emb = (
                    protein_embeddings[
                        protein_cursor
                    ]
                    .to(
                        dtype=qwen_dtype
                    )
                )

                pieces.append(
                    protein_emb
                )

                protein_cursor += 1

            # final text segment
            final_seg_ids = torch.tensor(
                segments[-1],
                dtype=torch.long,
                device=device,
            ).unsqueeze(0)

            final_seg_emb = (
                qwen_embedding(
                    final_seg_ids
                )[0]
            )

            pieces.append(
                final_seg_emb
            )

            prompt_embeds = torch.cat(
                pieces,
                dim=0,
            )

            prompt_len = int(
                prompt_embeds.shape[0]
            )

            target_len = int(
                target_lengths[
                    b
                ].item()
            )

            if target_len <= 0:

                raise RuntimeError(
                    "Empty target label sequence."
                )

            # -----------------------------------------------
            # Teacher forcing:
            #
            # To predict y1:
            #   prompt only
            #
            # To predict yi:
            #   y1...y_{i-1}
            #
            # We therefore append only target[:-1].
            # -----------------------------------------------

            if target_len > 1:

                previous_target_ids = (
                    target_token_ids[
                        b,
                        :target_len - 1
                    ]
                    .unsqueeze(0)
                )

                previous_target_embeds = (
                    qwen_embedding(
                        previous_target_ids
                    )[0]
                )

                full_embeds = torch.cat(
                    [
                        prompt_embeds,
                        previous_target_embeds,
                    ],
                    dim=0,
                )

            else:

                full_embeds = (
                    prompt_embeds
                )

            assembled.append(
                full_embeds
            )

            prompt_lengths.append(
                prompt_len
            )

            true_target_lengths.append(
                target_len
            )

        if protein_cursor != (
            total_hooks
        ):

            raise RuntimeError(
                "Not all protein hooks were consumed."
            )

        # ====================================================
        # 6. Pad multimodal Qwen embeddings
        # ====================================================

        max_input_len = max(
            x.shape[0]
            for x in assembled
        )

        hidden_dim = (
            assembled[0]
            .shape[-1]
        )

        inputs_embeds = torch.zeros(
            (
                batch_size,
                max_input_len,
                hidden_dim,
            ),
            dtype=qwen_dtype,
            device=device,
        )

        attention_mask = torch.zeros(
            (
                batch_size,
                max_input_len,
            ),
            dtype=torch.long,
            device=device,
        )

        for b, embeds in enumerate(
            assembled
        ):

            L = embeds.shape[0]

            inputs_embeds[
                b,
                :L,
                :
            ] = embeds

            attention_mask[
                b,
                :L
            ] = 1

        # ----------------------------------------------------
        # Explicit position IDs
        # ----------------------------------------------------

        position_ids = (
            attention_mask
            .long()
            .cumsum(
                dim=-1
            )
            - 1
        )

        position_ids.masked_fill_(
            attention_mask == 0,
            0,
        )

        # ====================================================
        # 7. Qwen
        # ====================================================

        qwen_outputs = self.qwen(

            inputs_embeds=
                inputs_embeds,

            attention_mask=
                attention_mask,

            position_ids=
                position_ids,

            use_cache=False,
        )

        vocab_logits = (
            qwen_outputs.logits
        )

        # ====================================================
        # 8. Extract ONLY target prediction positions
        #
        # prompt length = P
        #
        # y1 predicted by logit[P-1]
        # y2 predicted by logit[P]
        # ...
        # ====================================================

        max_target_len = int(
            labels.shape[1]
        )

        score_matrix = torch.zeros(
            (
                batch_size,
                max_target_len,
            ),
            dtype=torch.float32,
            device=device,
        )

        all_binary_logits = []
        all_binary_targets = []

        for b in range(
            batch_size
        ):

            P = prompt_lengths[
                b
            ]

            L = true_target_lengths[
                b
            ]

            start = P - 1
            end = start + L

            target_vocab_logits = (
                vocab_logits[
                    b,
                    start:end,
                    :
                ]
            )

            if (
                target_vocab_logits
                .shape[0]
                != L
            ):

                raise RuntimeError(
                    "Target logit extraction "
                    "length mismatch."
                )

            neg_logits = (
                target_vocab_logits[
                    :,
                    self.neg_token_id
                ]
            )

            pos_logits = (
                target_vocab_logits[
                    :,
                    self.pos_token_id
                ]
            )

            # Continuous binary score:
            #
            # logit(1) - logit(0)
            diff = (
                pos_logits
                - neg_logits
            )

            score_matrix[
                b,
                :L
            ] = diff.float()

            # Binary-only CE
            binary_logits = torch.stack(
                [
                    neg_logits,
                    pos_logits,
                ],
                dim=-1,
            )

            binary_targets = (
                labels[
                    b,
                    :L
                ]
            )

            all_binary_logits.append(
                binary_logits
            )

            all_binary_targets.append(
                binary_targets
            )

        # ====================================================
        # 9. Loss ONLY on TARGET labels
        # ====================================================

        all_binary_logits = torch.cat(
            all_binary_logits,
            dim=0,
        )

        all_binary_targets = torch.cat(
            all_binary_targets,
            dim=0,
        )

        class_weights = torch.tensor(
            [
                1.0,
                self.icl_pos_weight,
            ],
            dtype=torch.float32,
            device=device,
        )

        loss = F.cross_entropy(

            all_binary_logits.float(),

            all_binary_targets,

            weight=
                class_weights,
        )

        # Trainer only needs scores for metrics.
        # Target answer is the ONLY supervised component.
        return {

            "loss":
                loss,

            "logits":
                score_matrix.detach(),
        }


# ============================================================
# 7. Metrics
#
# Same protocol as Pure SFT:
#
# score = logit(1) - logit(0)
# probability = sigmoid(score)
# threshold = Youden J on eval split
# ============================================================

def compute_metrics(
    eval_preds,
):

    diffs = (
        eval_preds.predictions
    )

    y_true = (
        eval_preds.label_ids
    )

    if isinstance(
        diffs,
        (tuple, list),
    ):

        diffs = diffs[0]

    if isinstance(
        y_true,
        (tuple, list),
    ):

        raise RuntimeError(
            "Unexpected multiple label arrays."
        )

    diffs = np.asarray(
        diffs
    ).reshape(-1)

    y_true = np.asarray(
        y_true
    ).reshape(-1)

    valid = (
        y_true != -100
    )

    y_true = (
        y_true[
            valid
        ]
        .astype(int)
    )

    diffs = diffs[
        valid
    ]

    unique_labels = (
        np.unique(
            y_true
        )
    )

    if not np.all(
        np.isin(
            unique_labels,
            [0, 1],
        )
    ):

        raise RuntimeError(
            f"Invalid eval labels: "
            f"{unique_labels}"
        )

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

    auc = float(
        roc_auc_score(
            y_true,
            probs,
        )
    )

    fpr, tpr, thresholds = (
        roc_curve(
            y_true,
            probs,
        )
    )

    finite = np.isfinite(
        thresholds
    )

    fpr = fpr[
        finite
    ]

    tpr = tpr[
        finite
    ]

    thresholds = thresholds[
        finite
    ]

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
        probs >= threshold
    ).astype(int)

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

    return {

        "auc":
            auc,

        "mcc":
            mcc,

        "f1":
            f1,
    }


# ============================================================
# 8. Differential-LR Trainer
#
# Same LR policy as Pure SFT:
#
# projector : 5e-5
# ESM LoRA  : 1e-5
# Qwen LoRA : 3e-5
# ============================================================

class ParatopeICLTrainer(
    Trainer
):

    def __init__(
        self,
        *args,

        projector_lr,
        esm_lr,
        qwen_lr,
        weight_decay,

        **kwargs,
    ):

        super().__init__(
            *args,
            **kwargs,
        )

        self.projector_lr = (
            projector_lr
        )

        self.esm_lr = (
            esm_lr
        )

        self.qwen_lr = (
            qwen_lr
        )

        self.custom_weight_decay = (
            weight_decay
        )

    def create_optimizer(
        self,
    ):

        if self.optimizer is not None:

            return self.optimizer

        model = self.model

        projector_params = []
        esm_params = []
        qwen_params = []
        other_params = []

        seen = set()

        for name, param in (
            model.named_parameters()
        ):

            if not param.requires_grad:
                continue

            pid = id(param)

            if pid in seen:
                continue

            seen.add(
                pid
            )

            if name.startswith(
                "projector."
            ):

                projector_params.append(
                    param
                )

            elif name.startswith(
                "esm."
            ):

                esm_params.append(
                    param
                )

            elif name.startswith(
                "qwen."
            ):

                qwen_params.append(
                    param
                )

            else:

                other_params.append(
                    param
                )

        optimizer_groups = []

        if projector_params:

            optimizer_groups.append({

                "params":
                    projector_params,

                "lr":
                    self.projector_lr,

                "weight_decay":
                    self.custom_weight_decay,
            })

        if esm_params:

            optimizer_groups.append({

                "params":
                    esm_params,

                "lr":
                    self.esm_lr,

                "weight_decay":
                    self.custom_weight_decay,
            })

        if qwen_params:

            optimizer_groups.append({

                "params":
                    qwen_params,

                "lr":
                    self.qwen_lr,

                "weight_decay":
                    self.custom_weight_decay,
            })

        if other_params:

            optimizer_groups.append({

                "params":
                    other_params,

                "lr":
                    self.qwen_lr,

                "weight_decay":
                    self.custom_weight_decay,
            })

        self.optimizer = torch.optim.AdamW(

            optimizer_groups,

            betas=(
                0.9,
                0.999,
            ),

            eps=1e-8,
        )

        return self.optimizer


# ============================================================
# 9. Trainable parameter diagnostics
# ============================================================

def print_trainable_parameters(
    model,
):

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        "\n"
        + "=" * 72
    )

    print(
        f"Total parameters     : "
        f"{total:,}"
    )

    print(
        f"Trainable parameters : "
        f"{trainable:,}"
    )

    print(
        f"Trainable percentage : "
        f"{100 * trainable / total:.4f}%"
    )

    print(
        "=" * 72
    )

    # --------------------------------------------------------
    # Qwen embedding / LM head MUST remain frozen
    # --------------------------------------------------------

    bad = []

    for name, p in (
        model.qwen
        .named_parameters()
    ):

        if (
            (
                "embed_tokens"
                in name
                or "lm_head"
                in name
            )
            and p.requires_grad
        ):

            bad.append(
                name
            )

    if bad:

        raise RuntimeError(
            "Qwen embedding / LM head "
            f"unexpectedly trainable:\n{bad}"
        )

    print(
        "✅ Qwen embedding and LM head are frozen."
    )


# ============================================================
# 10. Main
# ============================================================

def main():

    args = parse_args()

    set_all_seeds(
        GLOBAL_SEED
    )

    fold_idx = (
        args.fold_idx
    )

    if not (
        0 <= fold_idx <= 9
    ):

        raise ValueError(
            "fold_idx must be 0~9."
        )

    # ========================================================
    # Data
    # ========================================================

    fold_data_path = os.path.join(

        args.data_base_dir,

        f"fold_{fold_idx}",
    )

    print(
        f"\nLoading ICL Fold {fold_idx}:"
    )

    print(
        fold_data_path
    )

    ds_dict = load_from_disk(
        fold_data_path
    )

    raw_train = ds_dict[
        "train"
    ]

    raw_test = ds_dict[
        "test"
    ]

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
    # Existing Qwen tokens "0" / "1"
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
            "'0' and '1' must "
            "each be exactly one Qwen token."
        )

    neg_token_id = int(
        neg_ids[0]
    )

    pos_token_id = int(
        pos_ids[0]
    )

    print(
        f"'0' token ID: "
        f"{neg_token_id}"
    )

    print(
        f"'1' token ID: "
        f"{pos_token_id}"
    )

    # ========================================================
    # Train-fold class statistics ONLY
    # ========================================================

    n_pos = 0
    n_neg = 0

    for item in raw_train:

        for y in item[
            "label"
        ]:

            if int(y) == 1:

                n_pos += 1

            else:

                n_neg += 1

    if args.pos_weight > 0:

        pos_weight = float(
            args.pos_weight
        )

    else:

        pos_weight = (
            n_neg / n_pos
        )

    print(
        "\nTraining label statistics:"
    )

    print(
        f"Positive residues : "
        f"{n_pos}"
    )

    print(
        f"Negative residues : "
        f"{n_neg}"
    )

    print(
        f"Positive weight   : "
        f"{pos_weight:.4f}"
    )

    # ========================================================
    # Dataset objects
    # ========================================================

    train_dataset = (
        ParatopeICLDataset(

            raw_train,

            qwen_tokenizer,

            neg_token_id,

            pos_token_id,
        )
    )

    test_dataset = (
        ParatopeICLDataset(

            raw_test,

            qwen_tokenizer,

            neg_token_id,

            pos_token_id,
        )
    )

    collator = (
        ParatopeICLCollator(
            esm_tokenizer=
                esm_tokenizer
        )
    )

    # ========================================================
    # Model
    #
    # IMPORTANT:
    #
    # This starts from the SAME original initialization as
    # Pure SFT:
    #
    # base ESM + stage1 projector + base Qwen + fresh LoRA
    #
    # It does NOT continue training from Pure-SFT checkpoint.
    #
    # That keeps Pure SFT vs ICL-SFT comparison clean.
    # ========================================================

    model = MultiHookParatopeICL(

        args=args,

        qwen_tokenizer=
            qwen_tokenizer,

        neg_token_id=
            neg_token_id,

        pos_token_id=
            pos_token_id,

        pos_weight=
            pos_weight,
    )

    print_trainable_parameters(
        model
    )

    # ========================================================
    # Output
    # ========================================================

    output_dir = os.path.join(

        args.output_base_dir,

        f"fold_{fold_idx}",

        f"icl_sft_k3_fold{fold_idx}",
    )

    os.makedirs(
        output_dir,
        exist_ok=True,
    )

    # ========================================================
    # TrainingArguments
    #
    # Test split is intentionally used for checkpoint
    # selection to remain aligned with current baseline
    # protocol.
    # ========================================================

    training_args = TrainingArguments(

        output_dir=
            output_dir,

        seed=
            GLOBAL_SEED,

        data_seed=
            GLOBAL_SEED,

        per_device_train_batch_size=
            args.train_batch_size,

        per_device_eval_batch_size=
            args.eval_batch_size,

        gradient_accumulation_steps=
            args.grad_accum,

        num_train_epochs=
            args.epochs,

        warmup_ratio=
            0.05,

        lr_scheduler_type=
            "cosine",

        bf16=
            True,

        max_grad_norm=
            1.0,

        logging_steps=
            10,

        # ----------------------------------------------------
        # Same checkpoint-selection logic as Pure SFT
        # ----------------------------------------------------

        eval_strategy=
            "steps",

        eval_steps=
            40,

        save_strategy=
            "steps",

        save_steps=
            40,

        save_total_limit=
            3,

        save_only_model=
            True,

        load_best_model_at_end=
            True,

        metric_for_best_model=
            "eval_auc",

        greater_is_better=
            True,

        # ----------------------------------------------------
        # CRITICAL:
        # only labels is Trainer's ground-truth tensor.
        # ----------------------------------------------------

        label_names=[
            "labels"
        ],

        save_safetensors=
            False,

        remove_unused_columns=
            False,

        report_to=
            "none",

        ddp_find_unused_parameters=
            False,

        dataloader_num_workers=
            4,

        dataloader_pin_memory=
            True,
    )

    # ========================================================
    # Trainer
    # ========================================================

    trainer = ParatopeICLTrainer(

        model=model,

        args=training_args,

        train_dataset=
            train_dataset,

        # Baseline-aligned checkpoint selection
        eval_dataset=
            test_dataset,

        data_collator=
            collator,

        compute_metrics=
            compute_metrics,

        projector_lr=
            args.projector_lr,

        esm_lr=
            args.esm_lr,

        qwen_lr=
            args.qwen_lr,

        weight_decay=
            args.weight_decay,
    )

    # ========================================================
    # Train
    # ========================================================

    trainer.train()

    trainer.accelerator.wait_for_everyone()

    # ========================================================
    # load_best_model_at_end=True
    #
    # trainer.model now contains best eval-AUC weights.
    #
    # Save ONLY final pytorch_model.bin.
    # ========================================================

    if trainer.is_world_process_zero():

        print(
            "\nBest checkpoint:"
        )

        print(
            trainer.state
            .best_model_checkpoint
        )

        print(
            f"Best eval AUC: "
            f"{trainer.state.best_metric}"
        )

        final_model_path = (
            os.path.join(
                output_dir,
                "pytorch_model.bin",
            )
        )

        torch.save(
            trainer.model.state_dict(),
            final_model_path,
        )

        print(
            "\n✅ Best ICL model saved:"
        )

        print(
            final_model_path
        )

    trainer.accelerator.wait_for_everyone()

    # ========================================================
    # Remove temporary checkpoint-* directories
    # ========================================================

    if trainer.is_world_process_zero():

        for name in os.listdir(
            output_dir
        ):

            path = os.path.join(
                output_dir,
                name,
            )

            if (
                name.startswith(
                    "checkpoint-"
                )
                and os.path.isdir(
                    path
                )
            ):

                shutil.rmtree(
                    path
                )

        print(
            "✅ Temporary checkpoints removed."
        )

        print(
            "\nFinal directory:"
        )

        print(
            output_dir
        )

        print(
            "\nExpected content:"
        )

        print(
            "pytorch_model.bin"
        )


if __name__ == "__main__":
    main()