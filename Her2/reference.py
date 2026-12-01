#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Reference predictor for HER2 binding prediction.

The model uses the full aligned antibody sequence with an
ESM2-650M -> projector -> Qwen3-0.6B architecture and predicts
binary HER2 binding labels.

Checkpoint selection is based on validation ROC-AUC.
The test partition is not accessed during training or model selection.
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"
import gc
import json
import random
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset
from datasets import load_from_disk

from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

from peft import LoraConfig, get_peft_model, TaskType

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
)


# ============================================================
# 0. Reproducibility
# ============================================================
def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_seed(seed)


# ============================================================
# 1. CLI
# ============================================================
def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "HER2 full-sequence discriminative SFT: native 0/1 + "
            "one-position binary CE + validation-AUC checkpoint selection"
        )
    )

    # Paths are CLI-first because this experiment is intended to run
    # on a different server.
    p.add_argument(
        "--qwen_path",
        type=str,
        default="/data1/gpj/LLMModels/models/models/Qwen--Qwen3-0.6B/snapshots/master",
    )
    p.add_argument(
        "--esm_path",
        type=str,
        default="/data1/gpj/LLMModels/models/facebook/esm2_t33_650M_UR50D",
    )
    p.add_argument(
        "--mlp_ckpt",
        type=str,
        default=(
            "/data1/gpj/AIDD/unifyllm/trained_models/pretrained/stage1_projector_weights.pt"
        ),
    )
    p.add_argument(
        "--data_path",
        type=str,
        default=(
            "/data1/gpj/AIDD/unifyllm/QAs/stage2_sft_her2_fullseq_retrieval_v1"
        ),
    )
    p.add_argument(
        "--output_base_dir",
        type=str,
        default=(
            "/data1/gpj/AIDD/unifyllm/trained_models/sft/her2_discriminative_sft_v1_922"
        ),
    )

    p.add_argument("--seed", type=int, default=888)

    # Keep HER2-style trainability/configuration by default.
    p.add_argument(
        "--esm_strategy",
        type=str,
        default="lora",
        choices=["frozen", "unfreeze_12", "lora"],
    )
    p.add_argument(
        "--qwen_strategy",
        type=str,
        default="lora",
        choices=["frozen", "lora", "full"],
    )

    p.add_argument(
        "--use_dora",
        action="store_true",
        help=(
            "Use DoRA adapters. Default is ordinary LoRA. "
            "Enable only when intentionally matching a DoRA baseline."
        ),
    )

    # These two switches are ON by default to preserve the historical HER2
    # trainable-parameter recipe. They can later be ablated independently.
    p.add_argument(
        "--freeze_norms",
        action="store_true",
        help=(
            "Ablation only: do NOT additionally train all ESM/Qwen Norm layers. "
            "Default preserves historical HER2 behavior (Norms trainable)."
        ),
    )
    p.add_argument(
        "--freeze_embed_lm_head",
        action="store_true",
        help=(
            "Ablation only: do NOT train Qwen embed_tokens/lm_head as "
            "modules_to_save. Default preserves historical HER2 behavior."
        ),
    )

    # Historical HER2-style LoRA hyperparameters.
    p.add_argument("--esm_lora_r", type=int, default=64)
    p.add_argument("--esm_lora_alpha", type=int, default=128)
    p.add_argument("--esm_lora_dropout", type=float, default=0.0)

    p.add_argument("--qwen_lora_r", type=int, default=64)
    p.add_argument("--qwen_lora_alpha", type=int, default=128)
    p.add_argument("--qwen_lora_dropout", type=float, default=0.01)

    # Historical HER2 optimization defaults.
    p.add_argument("--projector_lr", type=float, default=1e-4)
    p.add_argument("--esm_lr", type=float, default=2e-5)
    p.add_argument("--qwen_lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.05)

    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--eval_batch_size", type=int, default=32)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--epochs", type=float, default=8)

    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--max_seq_length", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=8)

    # Keep epoch-level evaluation by default to avoid changing another
    # experimental factor. A later experiment can use step-level evaluation.
    p.add_argument(
        "--eval_strategy",
        type=str,
        default="steps",
        choices=["epoch", "steps"],
    )
    p.add_argument("--eval_steps", type=int, default=10)

    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the most recent Trainer checkpoint if present.",
    )

    return p.parse_args()


# ============================================================
# 2. Projector
# ============================================================
class SwiGLUProjector(nn.Module):
    def __init__(self, esm_dim, llm_dim):
        super().__init__()
        self.gate_proj = nn.Linear(esm_dim, llm_dim, bias=False)
        self.up_proj = nn.Linear(esm_dim, llm_dim, bias=False)
        self.down_proj = nn.Linear(llm_dim, llm_dim, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(
            self.act_fn(self.gate_proj(x)) * self.up_proj(x)
        )


# ============================================================
# 3. Multimodal HER2 discriminative model
# ============================================================
class HER2DiscriminativeModel(nn.Module):
    def __init__(
        self,
        args,
        tokenizer,
        neg_token_id,
        pos_token_id,
    ):
        super().__init__()
        self.args = args
        self.neg_token_id = int(neg_token_id)
        self.pos_token_id = int(pos_token_id)

        self._keys_to_ignore_on_save = None

        self.esm = AutoModel.from_pretrained(
            args.esm_path,
            torch_dtype=torch.bfloat16,
        )
        self.esm.config.use_cache = False

        self.qwen = AutoModelForCausalLM.from_pretrained(
            args.qwen_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        self.qwen.config.use_cache = False

        # IMPORTANT: no tokenizer extension, no resize_token_embeddings.
        # Native Qwen "0" and "1" are used directly.

        self.projector = SwiGLUProjector(
            self.esm.config.hidden_size,
            self.qwen.config.hidden_size,
        ).to(dtype=torch.bfloat16)

        self._load_projector(args.mlp_ckpt)
        self._configure_esm()
        self._configure_qwen()

        for p in self.projector.parameters():
            p.requires_grad = True

        # Historical HER2 behavior: unfreeze all Norm parameters.
        # Keep it by default so the requested experiment isolates
        # the label/loss/checkpoint-selection changes.
        if not args.freeze_norms:
            n_norm = 0
            for name, p in self.named_parameters():
                if "norm" in name.lower() or "ln" in name.lower():
                    p.requires_grad = True
                    n_norm += p.numel()
            print(
                f"[trainability] Historical HER2 Norm unfreezing retained: "
                f"{n_norm:,} norm parameters."
            )
        else:
            print(
                "[trainability] Extra Norm unfreezing disabled "
                "(SARS-clean ablation mode)."
            )

    def _load_projector(self, path):
        if not path:
            print("[projector] No Stage-1 checkpoint supplied; using random init.")
            return

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Stage-1 projector checkpoint not found: {path}"
            )

        print(f"[projector] Loading Stage-1 projector: {path}")

        if path.endswith(".safetensors"):
            import safetensors.torch
            state = safetensors.torch.load_file(
                path,
                device="cpu",
            )
        else:
            state = torch.load(
                path,
                map_location="cpu",
                weights_only=False,
            )

        cleaned = {}
        for k, v in state.items():
            kk = k
            if kk.startswith("module."):
                kk = kk[len("module."):]
            if kk.startswith("projector."):
                kk = kk[len("projector."):]
            cleaned[kk] = v

        incompatible = self.projector.load_state_dict(
            cleaned,
            strict=False,
        )

        if incompatible.unexpected_keys:
            raise RuntimeError(
                "Unexpected Stage-1 projector keys: "
                f"{incompatible.unexpected_keys}"
            )

        if incompatible.missing_keys:
            print(
                "[projector] Warning: missing projector keys: "
                f"{incompatible.missing_keys}"
            )

    def _configure_esm(self):
        s = self.args.esm_strategy

        if s == "frozen":
            for p in self.esm.parameters():
                p.requires_grad = False

        elif s == "unfreeze_12":
            for p in self.esm.parameters():
                p.requires_grad = False
            for layer in self.esm.encoder.layer[-12:]:
                for p in layer.parameters():
                    p.requires_grad = True

        elif s == "lora":
            cfg = LoraConfig(
                r=self.args.esm_lora_r,
                lora_alpha=self.args.esm_lora_alpha,
                lora_dropout=self.args.esm_lora_dropout,
                bias="none",
                target_modules=r".*\.(query|key|value|dense)",
                use_dora=self.args.use_dora,
            )
            self.esm = get_peft_model(
                self.esm,
                cfg,
            )

        else:
            raise ValueError(s)

        if hasattr(self.esm, "pooler") and self.esm.pooler is not None:
            for p in self.esm.pooler.parameters():
                p.requires_grad = False

        if (
            hasattr(self.esm, "contact_head")
            and self.esm.contact_head is not None
        ):
            for p in self.esm.contact_head.parameters():
                p.requires_grad = False

    def _configure_qwen(self):
        s = self.args.qwen_strategy

        if s == "frozen":
            for p in self.qwen.parameters():
                p.requires_grad = False

        elif s == "full":
            for p in self.qwen.parameters():
                p.requires_grad = True

        elif s == "lora":
            modules_to_save = (
                None
                if self.args.freeze_embed_lm_head
                else ["embed_tokens", "lm_head"]
            )

            cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                inference_mode=False,
                r=self.args.qwen_lora_r,
                lora_alpha=self.args.qwen_lora_alpha,
                lora_dropout=self.args.qwen_lora_dropout,
                bias="none",
                use_dora=self.args.use_dora,
                target_modules=(
                    r".*\.(q_proj|k_proj|v_proj|o_proj|"
                    r"gate_proj|up_proj|down_proj)"
                ),
                modules_to_save=modules_to_save,
            )
            self.qwen = get_peft_model(
                self.qwen,
                cfg,
            )

        else:
            raise ValueError(s)

    def gradient_checkpointing_enable(
        self,
        gradient_checkpointing_kwargs=None,
    ):
        kwargs = dict(
            gradient_checkpointing_kwargs or {}
        )
        kwargs["use_reentrant"] = False

        self.qwen.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=kwargs
        )

        if (
            self.args.qwen_strategy == "lora"
            and hasattr(
                self.qwen,
                "enable_input_require_grads",
            )
        ):
            self.qwen.enable_input_require_grads()

        if self.args.esm_strategy != "frozen":
            self.esm.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs=kwargs
            )

    def forward(
        self,
        input_ids_a,
        attention_mask_a,
        input_ids_b,
        attention_mask_b,
        esm_seq_ids,
        esm_seq_mask,
        labels=None,
    ):
        """
        Sequence layout deliberately stays close to historical HER2:

            [Qwen user prompt A]
            [projected ESM full-aligned-antibody block]
            [Qwen prompt B ending at assistant newline]

        Only the NEXT-TOKEN logits after prompt B are used for classification.
        """

        with torch.set_grad_enabled(
            self.args.esm_strategy != "frozen"
        ):
            seq_feats = self.esm(
                input_ids=esm_seq_ids,
                attention_mask=esm_seq_mask,
            ).last_hidden_state

        seq_embeds = self.projector(
            seq_feats
        )

        embed = self.qwen.get_input_embeddings()
        qwen_dtype = embed.weight.dtype

        emb_a = embed(
            input_ids_a
        )
        emb_b = embed(
            input_ids_b
        )

        seq_embeds = seq_embeds.to(
            qwen_dtype
        )

        inputs_embeds = torch.cat(
            [
                emb_a,
                seq_embeds,
                emb_b,
            ],
            dim=1,
        )

        final_mask = torch.cat(
            [
                attention_mask_a,
                esm_seq_mask,
                attention_mask_b,
            ],
            dim=1,
        )

        long_mask = final_mask.long()
        position_ids = (
            long_mask.cumsum(
                dim=-1
            )
            - 1
        )
        position_ids.masked_fill_(
            long_mask == 0,
            0,
        )

        outputs = self.qwen(
            inputs_embeds=inputs_embeds,
            attention_mask=final_mask,
            position_ids=position_ids,
            use_cache=False,
        )

        batch_size = (
            input_ids_a.shape[0]
        )

        # Physical index of the last non-pad token in prompt B.
        # input_ids_a and ESM blocks are right-padded as fixed batch-width
        # blocks, exactly as in the historical HER2 assembly.
        b_lengths = (
            attention_mask_b.sum(
                dim=1
            )
        )

        last_positions = (
            input_ids_a.shape[1]
            + seq_embeds.shape[1]
            + b_lengths
            - 1
        ).long()

        batch_idx = torch.arange(
            batch_size,
            device=outputs.logits.device,
        )

        final_logits = outputs.logits[
            batch_idx,
            last_positions,
            :,
        ]

        neg_logits = final_logits[
            :,
            self.neg_token_id,
        ]
        pos_logits = final_logits[
            :,
            self.pos_token_id,
        ]

        # Continuous ranking score. Sigmoid(diff) is exactly the positive
        # probability from the two-class softmax over [z0, z1].
        diff = (
            pos_logits
            - neg_logits
        ).float()

        loss = None
        if labels is not None:
            binary_logits = torch.stack(
                [
                    neg_logits,
                    pos_logits,
                ],
                dim=-1,
            )

            # The core experimental change:
            # ONE classification position, TWO class logits only.
            loss = F.cross_entropy(
                binary_logits.float(),
                labels.long(),
            )

        return {
            "loss": loss,
            "logits": diff,
        }


# ============================================================
# 4. Dataset
# ============================================================
class HER2DiscriminativeDataset(Dataset):
    def __init__(
        self,
        hf_dataset,
        qwen_tokenizer,
        esm_tokenizer,
        max_seq_length,
    ):
        self.dataset = hf_dataset
        self.qwen_tokenizer = qwen_tokenizer
        self.esm_tokenizer = esm_tokenizer
        self.max_seq_length = int(
            max_seq_length
        )

        self.im_start_id = (
            qwen_tokenizer.convert_tokens_to_ids(
                "<|im_start|>"
            )
        )
        self.im_end_id = (
            qwen_tokenizer.convert_tokens_to_ids(
                "<|im_end|>"
            )
        )
        self.nl_ids = qwen_tokenizer.encode(
            "\n",
            add_special_tokens=False,
        )
        self.user_ids = qwen_tokenizer.encode(
            "user",
            add_special_tokens=False,
        )
        self.asst_ids = qwen_tokenizer.encode(
            "assistant",
            add_special_tokens=False,
        )

    def __len__(self):
        return len(
            self.dataset
        )

    def _question(self, item):
        """
        Preserve historical HER2 wording when available, changing only
        the requested answer vocabulary from special tokens to native 0/1.
        """
        if (
            "question" in item
            and item["question"] is not None
        ):
            q = str(
                item["question"]
            )
            q = q.replace(
                "<|binds_her2|>",
                "1",
            )
            q = q.replace(
                "<|not_binds_her2|>",
                "0",
            )
            return q

        return (
            "Task: Antibody-Antigen Specificity Prediction\n"
            "Target Antigen: HER2 "
            "(Human Epidermal Growth Factor Receptor 2)\n"
            "Antibody Context: <|reserved_special_token_70|>\n"
            "Question: Does this antibody exhibit specific binding "
            "affinity to the HER2 antigen?\n"
            "Answer (output only '1' for binder or '0' for non-binder):"
        )

    def __getitem__(
        self,
        idx,
    ):
        item = self.dataset[
            idx
        ]

        seq = str(
            item["sequence"]
        )
        y = int(
            item["label"]
        )

        if y not in (0, 1):
            raise ValueError(
                f"Non-binary HER2 label at index {idx}: {y}"
            )

        question = self._question(
            item
        )

        hook = (
            "<|reserved_special_token_70|>"
        )
        parts = question.split(
            hook
        )

        if len(parts) != 2:
            raise RuntimeError(
                f"Expected exactly one protein hook token at row {idx}; "
                f"found {len(parts)-1}."
            )

        text_pre = parts[0]
        text_post = parts[1]

        ids_pre = self.qwen_tokenizer.encode(
            text_pre,
            add_special_tokens=False,
        )
        ids_post = self.qwen_tokenizer.encode(
            text_post,
            add_special_tokens=False,
        )

        # Same ChatML wrapping as historical HER2, but STOP immediately
        # before the answer token. The last token below predicts native 0/1.
        ids_a = (
            [self.im_start_id]
            + self.user_ids
            + self.nl_ids
            + ids_pre
        )

        ids_b = (
            ids_post
            + [self.im_end_id]
            + self.nl_ids
            + [self.im_start_id]
            + self.asst_ids
            + self.nl_ids
        )

        esm_seq = self.esm_tokenizer(
            seq,
            padding=False,
            truncation=True,
            max_length=self.max_seq_length,
            return_tensors="pt",
        )

        return {
            "input_ids_a": torch.tensor(
                ids_a,
                dtype=torch.long,
            ),
            "input_ids_b": torch.tensor(
                ids_b,
                dtype=torch.long,
            ),
            "esm_seq_ids": (
                esm_seq[
                    "input_ids"
                ][0]
            ),
            "esm_seq_mask": (
                esm_seq[
                    "attention_mask"
                ][0]
            ),
            "labels": y,
        }


class HER2Collator:
    def __init__(
        self,
        qwen_pad_id,
        esm_pad_id,
    ):
        self.qwen_pad_id = (
            qwen_pad_id
        )
        self.esm_pad_id = (
            esm_pad_id
        )

    def __call__(
        self,
        batch,
    ):
        input_ids_a = (
            torch.nn.utils.rnn.pad_sequence(
                [
                    x["input_ids_a"]
                    for x in batch
                ],
                batch_first=True,
                padding_value=self.qwen_pad_id,
            )
        )

        input_ids_b = (
            torch.nn.utils.rnn.pad_sequence(
                [
                    x["input_ids_b"]
                    for x in batch
                ],
                batch_first=True,
                padding_value=self.qwen_pad_id,
            )
        )

        esm_seq_ids = (
            torch.nn.utils.rnn.pad_sequence(
                [
                    x["esm_seq_ids"]
                    for x in batch
                ],
                batch_first=True,
                padding_value=self.esm_pad_id,
            )
        )

        esm_seq_mask = (
            torch.nn.utils.rnn.pad_sequence(
                [
                    x["esm_seq_mask"]
                    for x in batch
                ],
                batch_first=True,
                padding_value=0,
            )
        )

        labels = torch.tensor(
            [
                x["labels"]
                for x in batch
            ],
            dtype=torch.long,
        )

        return {
            "input_ids_a": input_ids_a,
            "attention_mask_a": (
                input_ids_a
                != self.qwen_pad_id
            ).long(),
            "input_ids_b": input_ids_b,
            "attention_mask_b": (
                input_ids_b
                != self.qwen_pad_id
            ).long(),
            "esm_seq_ids": esm_seq_ids,
            "esm_seq_mask": esm_seq_mask,
            "labels": labels,
        }


# ============================================================
# 5. Validation metrics
# ============================================================
def compute_metrics(
    eval_preds,
):
    diffs = eval_preds.predictions
    y_true = eval_preds.label_ids

    if isinstance(
        diffs,
        (tuple, list),
    ):
        diffs = diffs[0]

    diffs = np.asarray(
        diffs
    ).reshape(-1)

    y_true = np.asarray(
        y_true
    ).reshape(-1).astype(
        np.int64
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

    pr_auc = float(
        average_precision_score(
            y_true,
            probs,
        )
    )

    # Fixed 0.5 classification metrics. These are directly compatible
    # with the EATLM-style fixed-threshold protocol discussed previously.
    pred05 = (
        probs >= 0.5
    ).astype(
        np.int64
    )

    return {
        "auc": auc,
        "pr_auc": pr_auc,
        "mcc_05": float(
            matthews_corrcoef(
                y_true,
                pred05,
            )
        ),
        "f1_05": float(
            f1_score(
                y_true,
                pred05,
                zero_division=0,
            )
        ),
        "accuracy_05": float(
            accuracy_score(
                y_true,
                pred05,
            )
        ),
        "precision_05": float(
            precision_score(
                y_true,
                pred05,
                zero_division=0,
            )
        ),
        "recall_05": float(
            recall_score(
                y_true,
                pred05,
                zero_division=0,
            )
        ),
    }


# ============================================================
# 6. Trainer / optimizer
# ============================================================
class HER2Trainer(Trainer):
    """
    Keeps the historical lightweight checkpoint idea:
    model state contains only trainable parameters.

    Optimizer/scheduler state can still be saved by Trainer when
    save_only_model=False, enabling actual resume.
    """

    def _save(
        self,
        output_dir=None,
        state_dict=None,
    ):
        output_dir = (
            output_dir
            if output_dir is not None
            else self.args.output_dir
        )

        os.makedirs(
            output_dir,
            exist_ok=True,
        )

        model = (
            self.model.module
            if hasattr(
                self.model,
                "module",
            )
            else self.model
        )

        if state_dict is None:
            trainable_names = {
                n
                for n, p
                in model.named_parameters()
                if p.requires_grad
            }

            state_dict = {
                k: v
                for k, v
                in model.state_dict().items()
                if k in trainable_names
            }

        super()._save(
            output_dir,
            state_dict,
        )

    def create_optimizer(
        self,
    ):
        if (
            self.optimizer
            is not None
        ):
            return self.optimizer

        args = self.model.args

        projector = []
        esm = []
        qwen = []

        for name, p in (
            self.model.named_parameters()
        ):
            if not p.requires_grad:
                continue

            if name.startswith(
                "projector."
            ):
                projector.append(p)

            elif name.startswith(
                "esm."
            ):
                esm.append(p)

            elif name.startswith(
                "qwen."
            ):
                qwen.append(p)

            else:
                raise RuntimeError(
                    "Unexpected trainable parameter: "
                    f"{name}"
                )

        groups = []

        if projector:
            groups.append(
                {
                    "params": projector,
                    "lr": args.projector_lr,
                    "weight_decay": (
                        args.weight_decay
                    ),
                }
            )

        if esm:
            groups.append(
                {
                    "params": esm,
                    "lr": args.esm_lr,
                    "weight_decay": (
                        args.weight_decay
                    ),
                }
            )

        if qwen:
            groups.append(
                {
                    "params": qwen,
                    "lr": args.qwen_lr,
                    "weight_decay": (
                        args.weight_decay
                    ),
                }
            )

        self.optimizer = (
            torch.optim.AdamW(
                groups,
                betas=(0.9, 0.999),
                eps=1e-8,
            )
        )

        return self.optimizer


# ============================================================
# 7. Diagnostics
# ============================================================
def print_trainable(
    model,
):
    total = 0
    trainable = 0

    by_group = {
        "esm": 0,
        "projector": 0,
        "qwen": 0,
    }

    for name, p in (
        model.named_parameters()
    ):
        total += p.numel()

        if p.requires_grad:
            trainable += p.numel()

            if name.startswith(
                "esm."
            ):
                by_group["esm"] += (
                    p.numel()
                )
            elif name.startswith(
                "projector."
            ):
                by_group[
                    "projector"
                ] += p.numel()
            elif name.startswith(
                "qwen."
            ):
                by_group["qwen"] += (
                    p.numel()
                )

    print("\nTrainable parameter summary")
    print("-" * 72)
    print(
        f"Total      : {total:,}"
    )
    print(
        f"Trainable  : {trainable:,} "
        f"({100.0*trainable/total:.4f}%)"
    )
    for k, v in (
        by_group.items()
    ):
        print(
            f"{k:10s}: {v:,}"
        )
    print("-" * 72)


def validate_dataset(
    ds,
):
    if "train" not in ds:
        raise ValueError(
            "DatasetDict missing train split."
        )
    if "validation" not in ds:
        raise ValueError(
            "DatasetDict missing validation split. "
            "This experiment requires validation-AUC checkpoint selection."
        )

    for split in (
        "train",
        "validation",
    ):
        cols = set(
            ds[split].column_names
        )
        required = {
            "sequence",
            "label",
        }
        missing = (
            required - cols
        )

        if missing:
            raise ValueError(
                f"{split} missing columns: "
                f"{sorted(missing)}"
            )

        y = np.asarray(
            ds[split]["label"],
            dtype=np.int64,
        )

        bad = np.setdiff1d(
            np.unique(y),
            np.asarray(
                [0, 1],
                dtype=np.int64,
            ),
        )

        if len(bad):
            raise ValueError(
                f"{split} has non-binary labels: "
                f"{bad.tolist()}"
            )


# ============================================================
# 8. Main
# ============================================================
def main():
    args = parse_args()
    set_all_seeds(
        args.seed
    )

    data_path = Path(
        args.data_path
    )
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: "
            f"{data_path}"
        )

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

    # Native Qwen single-token binary labels.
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
            "Qwen-native '0' and '1' must each "
            "tokenize to exactly one token."
        )

    neg_token_id = int(
        neg_ids[0]
    )
    pos_token_id = int(
        pos_ids[0]
    )

    print(
        f"Native non-binder token '0': "
        f"{neg_token_id}"
    )
    print(
        f"Native binder token     '1': "
        f"{pos_token_id}"
    )

    # IMPORTANT:
    # no tokenizer.add_tokens(...)
    # no resize_token_embeddings(...)

    esm_tokenizer = (
        AutoTokenizer.from_pretrained(
            args.esm_path
        )
    )

    ds = load_from_disk(
        str(data_path)
    )
    validate_dataset(
        ds
    )

    train_raw = ds[
        "train"
    ]
    val_raw = ds[
        "validation"
    ]

    print("\nDataset")
    print("-" * 72)
    print(
        f"Train      : {len(train_raw):,} | "
        f"positive rate="
        f"{np.mean(train_raw['label']):.6f}"
    )
    print(
        f"Validation : {len(val_raw):,} | "
        f"positive rate="
        f"{np.mean(val_raw['label']):.6f}"
    )
    if "test" in ds:
        print(
            "Test       : PRESENT BUT NOT READ/EVALUATED"
        )
    print("-" * 72)

    train_ds = (
        HER2DiscriminativeDataset(
            train_raw,
            qwen_tokenizer,
            esm_tokenizer,
            args.max_seq_length,
        )
    )
    val_ds = (
        HER2DiscriminativeDataset(
            val_raw,
            qwen_tokenizer,
            esm_tokenizer,
            args.max_seq_length,
        )
    )

    model = (
        HER2DiscriminativeModel(
            args,
            qwen_tokenizer,
            neg_token_id,
            pos_token_id,
        )
    )

    print_trainable(
        model
    )

    run_name = (
        "her2_fullseq_native01_binaryce_"
        f"esm650M_qwen0.6B_seed{args.seed}"
    )
    output_dir = os.path.join(
        args.output_base_dir,
        run_name,
    )

    eval_kwargs = {}
    save_kwargs = {}

    if (
        args.eval_strategy
        == "steps"
    ):
        eval_kwargs[
            "eval_steps"
        ] = args.eval_steps
        save_kwargs[
            "save_steps"
        ] = args.eval_steps

    training_args = (
        TrainingArguments(
            output_dir=output_dir,

            seed=args.seed,
            data_seed=args.seed,

            per_device_train_batch_size=(
                args.batch_size
            ),
            per_device_eval_batch_size=(
                args.eval_batch_size
            ),
            gradient_accumulation_steps=(
                args.grad_accum
            ),

            num_train_epochs=(
                args.epochs
            ),

            learning_rate=(
                args.qwen_lr
            ),
            weight_decay=(
                args.weight_decay
            ),
            warmup_ratio=(
                args.warmup_ratio
            ),
            lr_scheduler_type="cosine",

            bf16=True,
            gradient_checkpointing=True,
            max_grad_norm=1.0,

            logging_steps=10,

            eval_strategy=(
                args.eval_strategy
            ),
            save_strategy=(
                args.eval_strategy
            ),

            load_best_model_at_end=True,
            metric_for_best_model="auc",
            greater_is_better=True,

            save_total_limit=3,

            # Keep optimizer/scheduler state so --resume is real.
            save_only_model=False,
            save_safetensors=False,

            label_names=[
                "labels"
            ],
            remove_unused_columns=False,
            report_to="none",

            ddp_find_unused_parameters=True,

            dataloader_num_workers=(
                args.num_workers
            ),
            dataloader_pin_memory=True,

            **eval_kwargs,
            **save_kwargs,
        )
    )

    trainer = HER2Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=HER2Collator(
            qwen_tokenizer.pad_token_id,
            esm_tokenizer.pad_token_id,
        ),
        compute_metrics=(
            compute_metrics
        ),
    )

    print("\n" + "=" * 88)
    print(
        "HER2 DISCRIMINATIVE PURE SFT"
    )
    print("=" * 88)
    print(
        "Input             : full aligned antibody sequence"
    )
    print(
        "Output labels     : native Qwen 0/1"
    )
    print(
        "Loss              : one-position CE([logit0, logit1], y)"
    )
    print(
        "Ranking score     : logit1 - logit0"
    )
    print(
        "Checkpoint select : validation ROC-AUC"
    )
    print(
        f"Eval schedule     : {args.eval_strategy}"
    )
    print(
        f"DoRA              : {args.use_dora}"
    )
    print(
        "Norms             : "
        + (
            "historical HER2 trainable"
            if not args.freeze_norms
            else "no extra unfreezing"
        )
    )
    print(
        "embed/lm_head     : "
        + (
            "historical HER2 trainable"
            if not args.freeze_embed_lm_head
            else "frozen base modules"
        )
    )
    print(
        "TEST              : never used during training"
    )
    print(
        f"Output            : {output_dir}"
    )
    print("=" * 88)

    resume_ckpt = None
    if args.resume:
        resume_ckpt = (
            get_last_checkpoint(
                output_dir
            )
            if os.path.isdir(
                output_dir
            )
            else None
        )
        if resume_ckpt:
            print(
                f"Resuming from: "
                f"{resume_ckpt}"
            )

    trainer.train(
        resume_from_checkpoint=(
            resume_ckpt
        )
    )

    trainer.accelerator.wait_for_everyone()

    if trainer.is_world_process_zero():
        # At this point Trainer has already restored the best-AUC checkpoint.
        final_metrics = trainer.evaluate(
            eval_dataset=val_ds,
            metric_key_prefix=(
                "best_validation"
            ),
        )

        os.makedirs(
            output_dir,
            exist_ok=True,
        )

        metrics_path = os.path.join(
            output_dir,
            "best_validation_metrics.json",
        )

        with open(
            metrics_path,
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                {
                    k: (
                        float(v)
                        if isinstance(
                            v,
                            (
                                float,
                                np.floating,
                            ),
                        )
                        else v
                    )
                    for k, v
                    in final_metrics.items()
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

        metadata = {
            "experiment": (
                "HER2_fullseq_native01_"
                "one_position_binaryCE_v1"
            ),
            "seed": int(
                args.seed
            ),
            "data_path": str(
                data_path
            ),
            "test_used_during_training": False,
            "input": (
                "full aligned antibody sequence "
                "from dataset field 'sequence'"
            ),
            "label_mapping": {
                "0": "HER2 non-binder",
                "1": "HER2 binder",
            },
            "loss": (
                "cross_entropy([logit_0, logit_1], label) "
                "at one next-token classification position"
            ),
            "ranking_score": (
                "logit_1 - logit_0"
            ),
            "checkpoint_selection": (
                "validation ROC-AUC"
            ),
            "eval_strategy": (
                args.eval_strategy
            ),
            "use_dora": bool(
                args.use_dora
            ),
            "historical_her2_norm_unfreezing": (
                not args.freeze_norms
            ),
            "historical_her2_embed_lm_head_training": (
                not args.freeze_embed_lm_head
            ),
            "esm_lora": {
                "r": (
                    args.esm_lora_r
                ),
                "alpha": (
                    args.esm_lora_alpha
                ),
                "dropout": (
                    args.esm_lora_dropout
                ),
            },
            "qwen_lora": {
                "r": (
                    args.qwen_lora_r
                ),
                "alpha": (
                    args.qwen_lora_alpha
                ),
                "dropout": (
                    args.qwen_lora_dropout
                ),
            },
            "best_model_checkpoint": (
                trainer.state.best_model_checkpoint
            ),
            "best_validation_auc": (
                float(
                    trainer.state.best_metric
                )
                if trainer.state.best_metric
                is not None
                else None
            ),
        }

        metadata_path = os.path.join(
            output_dir,
            "run_metadata.json",
        )

        with open(
            metadata_path,
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                metadata,
                f,
                indent=2,
                ensure_ascii=False,
            )

        # Save current (best-restored) lightweight model once at the run root.
        trainer.save_model(
            output_dir
        )

        print("\nTraining finished.")
        print(
            f"Best checkpoint      : "
            f"{trainer.state.best_model_checkpoint}"
        )
        print(
            f"Best validation AUC  : "
            f"{trainer.state.best_metric}"
        )
        print(
            f"Validation metrics   : "
            f"{metrics_path}"
        )
        print(
            f"Run metadata         : "
            f"{metadata_path}"
        )
        print(
            "\nTEST was never read or evaluated."
        )

    trainer.accelerator.wait_for_everyone()

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
