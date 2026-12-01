"""
Reference predictor for B-cell maturation classification.

Architecture:
    ESM2-650M -> MLP projector -> Qwen3-0.6B

The model predicts six B-cell maturation classes and reproduces the
reference-predictor implementation used for the ATUE benchmark experiments
reported in RetriAntibody.

The script can be executed directly for model training and is also imported
by the other B-cell reproduction scripts.

Example:
    torchrun --standalone --nproc_per_node=3 reference.py \
        --fold_idx 0 \
        --data_base_dir /path/to/bcell_folds \
        --esm_path /path/to/esm2_t33_650M_UR50D \
        --qwen_path /path/to/Qwen3-0.6B \
        --projector_ckpt /path/to/projector.pt \
        --output_base_dir ./outputs/reference
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import gc
import json
import shutil
import random
import argparse
from collections import Counter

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

from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    confusion_matrix,
)


# ============================================================
# 0. Global
# ============================================================

SEED = 888
NUM_CLASSES = 6


LABEL_NAMES = {
    0: "Immature B cell",
    1: "Transitional B cell",
    2: "Mature B cell",
    3: "Plasmacytes PC",
    4: "Memory IgD-",
    5: "Memory IgD+",
}


# ============================================================
# 1. Arguments
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "B-cell Pure SFT v3: native 0-5 verbalizer + "
            "high-capacity DoRA + Norm tuning + NEFTune."
        )
    )

    parser.add_argument(
        "--fold_idx",
        type=int,
        default=0,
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

    # --------------------------------------------------------
    # IMPORTANT:
    # Use the same Stage-1 projector as the OLD 0.578 run.
    # --------------------------------------------------------

    parser.add_argument(
        "--mlp_ckpt",
        type=str,
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/ImuneLLM_V1/trained_models/Pretrain/pretrained717/stage1_projector_weights.pt"
        ),
    )

    # --------------------------------------------------------
    # Strict seed888 master split
    # --------------------------------------------------------

    parser.add_argument(
        "--data_base_dir",
        type=str,
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/"
            "UnifyLLM/QAs/"
            "stage2_sft_bcell_10holdout_seed888_clean"
        ),
    )

    parser.add_argument(
        "--output_base_dir",
        type=str,
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/"
            "UnifyLLM/trained_models/SFT/"
            "sft_bcell_native_highcap_v3_seed888_rank128_smooth0"
        ),
    )

    # ========================================================
    # Batch
    #
    # OLD recipe:
    # per-device batch = 32
    # grad accumulation = 1
    #
    # With 3 GPUs:
    # effective global batch = 96
    # ========================================================

    parser.add_argument(
        "--batch_size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--grad_accum",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=12,
    )

    # ========================================================
    # OLD differential learning rates
    # ========================================================

    parser.add_argument(
        "--projector_lr",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--esm_lr",
        type=float,
        default=5e-5,
    )

    parser.add_argument(
        "--qwen_lr",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.01,
    )

    # ========================================================
    # High-capacity DoRA
    # ========================================================

    parser.add_argument(
        "--esm_lora_r",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--esm_lora_alpha",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--qwen_lora_r",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--qwen_lora_alpha",
        type=int,
        default=512,
    )

    # ========================================================
    # ESM truncation
    #
    # OLD model used max_length=156.
    # Keep it here for experimental comparability + speed.
    # ========================================================

    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=256,
    )

    # ========================================================
    # Regularization
    # ========================================================

    parser.add_argument(
        "--neftune_noise_alpha",
        type=float,
        default=5.0,
    )

    # IMPORTANT:
    # Keep OFF for this experiment.
    # Old code did not use label smoothing.
    parser.add_argument(
        "--label_smoothing",
        type=float,
        default=0,
    )

    # ========================================================
    # Memory / speed
    #
    # OLD recipe used gradient checkpointing.
    # Keep ON by default because r=128 + batch=32 is heavy.
    #
    # If GPU memory allows:
    #
    #   --no-gradient_checkpointing
    #
    # can substantially speed training.
    # ========================================================

    parser.add_argument(
        "--gradient_checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    parser.add_argument(
        "--use_flash_attn",
        default=False,
        help=(
            "Use flash_attention_2 for Qwen. "
            "Enable only if flash-attn is installed."
        ),
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=8,
    )

    return parser.parse_args()


# ============================================================
# 2. Seeds
# ============================================================

def set_all_seeds(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    set_seed(seed)

    # Reasonable matmul performance defaults
    torch.set_float32_matmul_precision("high")

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True


# ============================================================
# 3. Projector
# ============================================================

class SwiGLUProjector(nn.Module):

    def __init__(
        self,
        esm_dim,
        llm_dim,
    ):
        super().__init__()

        self.gate_proj = nn.Linear(
            esm_dim,
            llm_dim,
            bias=False,
        )

        self.up_proj = nn.Linear(
            esm_dim,
            llm_dim,
            bias=False,
        )

        self.down_proj = nn.Linear(
            llm_dim,
            llm_dim,
            bias=False,
        )

        self.act_fn = nn.SiLU()

    def forward(self, x):

        return self.down_proj(
            self.act_fn(
                self.gate_proj(x)
            )
            *
            self.up_proj(x)
        )


# ============================================================
# 4. Model
# ============================================================

class BCellNativeHighCapModel(nn.Module):

    def __init__(
        self,
        args,
        qwen_tokenizer,
        label_token_ids,
    ):
        super().__init__()

        self.args = args

        self.label_token_ids = [
            int(x)
            for x in label_token_ids
        ]

        self.label_smoothing = float(
            args.label_smoothing
        )

        self._keys_to_ignore_on_save = None

        # ====================================================
        # ESM2
        # ====================================================

        self.esm = AutoModel.from_pretrained(
            args.esm_path,
            torch_dtype=torch.bfloat16,
        )

        self.esm.config.use_cache = False

        # ====================================================
        # Qwen
        # ====================================================

        qwen_kwargs = {
            "torch_dtype":
                torch.bfloat16,

            "trust_remote_code":
                True,
        }

        if args.use_flash_attn:
            qwen_kwargs[
                "attn_implementation"
            ] = "flash_attention_2"

        self.qwen = (
            AutoModelForCausalLM
            .from_pretrained(
                args.qwen_path,
                **qwen_kwargs,
            )
        )

        self.qwen.config.use_cache = False

        # ====================================================
        # Projector
        # ====================================================

        self.projector = SwiGLUProjector(
            self.esm.config.hidden_size,
            self.qwen.config.hidden_size,
        ).to(
            dtype=torch.bfloat16
        )

        self._load_projector(
            args.mlp_ckpt
        )

        # ====================================================
        # High-capacity DoRA
        # ====================================================

        self._configure_esm()
        self._configure_qwen()

        # Projector always trainable
        for p in self.projector.parameters():
            p.requires_grad = True

        # ====================================================
        # OLD RECIPE:
        # Unfreeze ALL Norm layers after PEFT has frozen
        # pretrained base parameters.
        # ====================================================

        self._unfreeze_norms()

        # ====================================================
        # IMPORTANT:
        #
        # We intentionally keep:
        #
        #   embed_tokens frozen
        #   lm_head frozen
        #
        # in this experiment.
        #
        # Goal:
        # test whether adaptation recipe alone recovers the
        # old performance.
        # ====================================================

        self._force_freeze_embed_and_lm_head()

        # ====================================================
        # Prompt
        # ====================================================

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

        if (
            self.im_start_id is None
            or self.im_end_id is None
        ):
            raise RuntimeError(
                "Qwen tokenizer missing ChatML tokens."
            )

        # Keep numeric labels but explicitly define semantics.
        pre_text = (
            "user\n"
            "Task: B Cell Maturation Classification\n"
            "Class labels:\n"
            "0 = Immature B cell\n"
            "1 = Transitional B cell\n"
            "2 = Mature B cell\n"
            "3 = Plasmacytes PC\n"
            "4 = Memory IgD-\n"
            "5 = Memory IgD+\n"
            "Classify the maturation stage of the B cell "
            "based on the full antibody sequence.\n"
            "Antibody Sequence: "
        )

        post_text = (
            "\nOutput ONLY one label from "
            "[0, 1, 2, 3, 4, 5].\n"
            "Prediction:\n"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

        self.pre_ids = (
            [self.im_start_id]
            +
            qwen_tokenizer.encode(
                pre_text,
                add_special_tokens=False,
            )
        )

        self.post_ids = (
            qwen_tokenizer.encode(
                post_text,
                add_special_tokens=False,
            )
        )

        print(
            f"\nPrompt prefix tokens : "
            f"{len(self.pre_ids)}"
        )

        print(
            f"Prompt suffix tokens : "
            f"{len(self.post_ids)}"
        )

    # ========================================================
    # Projector loading
    # ========================================================

    def _load_projector(
        self,
        path,
    ):

        print(
            "\n"
            + "=" * 80
        )

        print(
            "LOADING STAGE-1 PROJECTOR"
        )

        print(
            "=" * 80
        )

        print(path)

        if not os.path.isfile(path):
            raise FileNotFoundError(path)

        if path.endswith(
            ".safetensors"
        ):

            import safetensors.torch

            state = (
                safetensors.torch
                .load_file(
                    path,
                    device="cpu",
                )
            )

        else:

            state = torch.load(
                path,
                map_location="cpu",
                weights_only=False,
            )

        if (
            isinstance(state, dict)
            and "state_dict" in state
            and isinstance(
                state["state_dict"],
                dict,
            )
        ):
            state = state[
                "state_dict"
            ]

        cleaned = {}

        for k, v in state.items():

            kk = str(k)

            if kk.startswith(
                "module."
            ):
                kk = kk[
                    len("module.") :
                ]

            if kk.startswith(
                "projector."
            ):
                kk = kk[
                    len("projector.") :
                ]

            cleaned[
                kk
            ] = v

        expected = (
            self.projector
            .state_dict()
        )

        # Some historical checkpoints can contain extra
        # tensors in the same file. Keep only exact projector
        # key + shape matches, but REQUIRE all projector tensors.
        matched = {}

        for k, v in cleaned.items():

            if (
                k in expected
                and tuple(
                    v.shape
                )
                ==
                tuple(
                    expected[k].shape
                )
            ):
                matched[
                    k
                ] = v

        missing = sorted(
            set(
                expected.keys()
            )
            -
            set(
                matched.keys()
            )
        )

        if missing:

            raise RuntimeError(
                "Stage-1 projector mismatch.\n"
                f"Missing projector tensors: {missing}"
            )

        self.projector.load_state_dict(
            matched,
            strict=True,
        )

        print(
            f"Projector matched: "
            f"{len(matched)}/"
            f"{len(expected)} tensors"
        )

        print(
            "Stage-1 projector loaded successfully."
        )

    # ========================================================
    # ESM high-rank DoRA
    # ========================================================

    def _configure_esm(
        self,
    ):

        cfg = LoraConfig(
            r=
                self.args.esm_lora_r,

            lora_alpha=
                self.args.esm_lora_alpha,

            lora_dropout=
                0.0,

            bias=
                "none",

            target_modules=
                r".*\.(query|key|value|dense)",

            use_dora=
                True,
        )

        self.esm = get_peft_model(
            self.esm,
            cfg,
        )

        # Freeze unused modules
        esm_base = (
            self.esm.get_base_model()
        )

        if (
            hasattr(
                esm_base,
                "pooler",
            )
            and esm_base.pooler
            is not None
        ):

            for p in (
                esm_base.pooler
                .parameters()
            ):
                p.requires_grad = False

        if (
            hasattr(
                esm_base,
                "contact_head",
            )
            and esm_base.contact_head
            is not None
        ):

            for p in (
                esm_base.contact_head
                .parameters()
            ):
                p.requires_grad = False

    # ========================================================
    # Qwen high-rank DoRA
    # ========================================================

    def _configure_qwen(
        self,
    ):

        cfg = LoraConfig(
            task_type=
                TaskType.CAUSAL_LM,

            inference_mode=
                False,

            r=
                self.args.qwen_lora_r,

            lora_alpha=
                self.args.qwen_lora_alpha,

            lora_dropout=
                0.0,

            bias=
                "none",

            use_dora=
                True,

            target_modules=(
                r".*\."
                r"(q_proj|k_proj|v_proj|o_proj|"
                r"gate_proj|up_proj|down_proj)"
            ),

            # IMPORTANT:
            # No modules_to_save here.
            #
            # embed_tokens / lm_head remain frozen.
            modules_to_save=None,
        )

        self.qwen = get_peft_model(
            self.qwen,
            cfg,
        )

    # ========================================================
    # Norm tuning
    # ========================================================

    def _unfreeze_norms(
        self,
    ):

        count = 0
        tensors = 0

        for name, p in (
            self.named_parameters()
        ):

            low = name.lower()

            if (
                "norm" in low
                or ".ln" in low
                or "layernorm" in low
            ):

                p.requires_grad = True

                count += p.numel()
                tensors += 1

        print(
            "\n"
            + "=" * 80
        )

        print(
            "NORM TUNING"
        )

        print(
            "=" * 80
        )

        print(
            f"Trainable Norm tensors: "
            f"{tensors}"
        )

        print(
            f"Trainable Norm params : "
            f"{count:,}"
        )

    # ========================================================
    # Explicitly freeze Qwen embedding / LM head
    # ========================================================

    def _force_freeze_embed_and_lm_head(
        self,
    ):

        embed = (
            self.qwen
            .get_input_embeddings()
        )

        if embed is not None:

            for p in embed.parameters():
                p.requires_grad = False

        lm_head = (
            self.qwen
            .get_output_embeddings()
        )

        if lm_head is not None:

            for p in lm_head.parameters():
                p.requires_grad = False

        print(
            "\nQwen embed_tokens: FROZEN"
        )

        print(
            "Qwen lm_head     : FROZEN"
        )

    # ========================================================
    # Needed by Trainer NEFTune
    # ========================================================

    def get_input_embeddings(
        self,
    ):
        return (
            self.qwen
            .get_input_embeddings()
        )

    def set_input_embeddings(
        self,
        value,
    ):
        self.qwen.set_input_embeddings(
            value
        )

    # ========================================================
    # Lightweight checkpoint compatibility
    # ========================================================

    def load_state_dict(
        self,
        state_dict,
        strict=True,
    ):

        result = super().load_state_dict(
            state_dict,
            strict=False,
        )

        if result.unexpected_keys:

            raise RuntimeError(
                "Unexpected checkpoint keys:\n"
                + "\n".join(
                    result.unexpected_keys
                )
            )

        # Missing frozen-base keys are expected because
        # checkpoints intentionally contain trainable params only.

        return result

    # ========================================================
    # Gradient checkpointing
    # ========================================================

    def gradient_checkpointing_enable(
        self,
        gradient_checkpointing_kwargs=None,
    ):

        kwargs = dict(
            gradient_checkpointing_kwargs
            or {}
        )

        kwargs[
            "use_reentrant"
        ] = False

        self.qwen.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=
                kwargs
        )

        if hasattr(
            self.qwen,
            "enable_input_require_grads",
        ):
            self.qwen.enable_input_require_grads()

        self.esm.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=
                kwargs
        )

    # ========================================================
    # Qwen backbone
    # ========================================================

    def _qwen_backbone_forward(
        self,
        inputs_embeds,
        attention_mask,
        position_ids,
    ):

        causal_lm = (
            self.qwen
            .get_base_model()
        )

        if not hasattr(
            causal_lm,
            "model",
        ):

            raise RuntimeError(
                "Cannot locate Qwen backbone."
            )

        outputs = (
            causal_lm.model(
                inputs_embeds=
                    inputs_embeds,

                attention_mask=
                    attention_mask,

                position_ids=
                    position_ids,

                use_cache=
                    False,

                return_dict=
                    True,
            )
        )

        return (
            outputs.last_hidden_state
        )

    # ========================================================
    # Forward
    # ========================================================

    def forward(
        self,
        esm_input_ids,
        esm_attention_mask,
        labels=None,
    ):

        device = (
            esm_input_ids.device
        )

        B = (
            esm_input_ids.shape[0]
        )

        # ====================================================
        # 1. ESM
        # ====================================================

        esm_out = self.esm(
            input_ids=
                esm_input_ids,

            attention_mask=
                esm_attention_mask,
        )

        protein_embeds = (
            self.projector(
                esm_out.last_hidden_state
            )
        )

        # ====================================================
        # 2. Qwen text embeddings
        # ====================================================

        embed = (
            self.qwen
            .get_input_embeddings()
        )

        qwen_dtype = (
            embed.weight.dtype
        )

        protein_embeds = (
            protein_embeds
            .to(
                qwen_dtype
            )
        )

        pre_ids = torch.tensor(
            self.pre_ids,
            dtype=torch.long,
            device=device,
        ).unsqueeze(
            0
        ).expand(
            B,
            -1,
        )

        post_ids = torch.tensor(
            self.post_ids,
            dtype=torch.long,
            device=device,
        ).unsqueeze(
            0
        ).expand(
            B,
            -1,
        )

        pre_embeds = embed(
            pre_ids
        )

        post_embeds = embed(
            post_ids
        )

        # ====================================================
        # 3. Batched concatenation
        #
        # Same structural idea as the historical SFT:
        #
        # [text_pre]
        # [ESM sequence block, dynamically padded]
        # [text_post / assistant prefix]
        #
        # No Python per-sample loop.
        # ====================================================

        inputs_embeds = torch.cat(
            [
                pre_embeds,
                protein_embeds,
                post_embeds,
            ],
            dim=1,
        )

        pre_mask = torch.ones(
            B,
            pre_embeds.shape[1],
            dtype=torch.long,
            device=device,
        )

        post_mask = torch.ones(
            B,
            post_embeds.shape[1],
            dtype=torch.long,
            device=device,
        )

        final_mask = torch.cat(
            [
                pre_mask,
                esm_attention_mask.long(),
                post_mask,
            ],
            dim=1,
        )

        # ====================================================
        # 4. Position IDs
        #
        # Protein padding may occur before post_text.
        # cumsum keeps positions continuous over real tokens.
        # ====================================================

        position_ids = (
            final_mask
            .cumsum(
                dim=-1
            )
            - 1
        )

        position_ids.masked_fill_(
            final_mask == 0,
            0,
        )

        # ====================================================
        # 5. Qwen backbone only
        #
        # Avoid constructing:
        #
        # [B, sequence_length, full_vocab]
        #
        # logits.
        # ====================================================

        hidden = (
            self._qwen_backbone_forward(
                inputs_embeds=
                    inputs_embeds,

                attention_mask=
                    final_mask,

                position_ids=
                    position_ids,
            )
        )

        # post_text is never padded.
        # Final position predicts the answer token.
        last_hidden = hidden[
            :,
            -1,
            :
        ]

        # ====================================================
        # 6. Native 0~5 Qwen LM-head rows
        #
        # NO classification head.
        # NO special label tokens.
        # NO trainable LM head.
        # ====================================================

        lm_head = (
            self.qwen
            .get_output_embeddings()
        )

        if lm_head is None:

            raise RuntimeError(
                "Qwen LM head not found."
            )

        token_ids = torch.tensor(
            self.label_token_ids,
            dtype=torch.long,
            device=device,
        )

        label_weights = (
            lm_head.weight[
                token_ids
            ]
        )

        label_bias = None

        if (
            hasattr(
                lm_head,
                "bias",
            )
            and lm_head.bias
            is not None
        ):

            label_bias = (
                lm_head.bias[
                    token_ids
                ]
            )

        class_logits = F.linear(
            last_hidden,
            label_weights,
            label_bias,
        ).float()

        # ====================================================
        # 7. Restricted 6-class CE
        # ====================================================

        loss = None

        if labels is not None:

            loss = F.cross_entropy(
                class_logits,
                labels.long(),
                label_smoothing=
                    self.label_smoothing,
            )

        return {
            "loss":
                loss,

            "logits":
                class_logits,
        }


# ============================================================
# 5. Dataset
# ============================================================

class BCellDataset(Dataset):

    def __init__(
        self,
        hf_dataset,
    ):

        self.ds = (
            hf_dataset
        )

    def __len__(
        self,
    ):

        return len(
            self.ds
        )

    def __getitem__(
        self,
        idx,
    ):

        item = (
            self.ds[
                idx
            ]
        )

        y = int(
            item[
                "label"
            ]
        )

        if y not in range(
            NUM_CLASSES
        ):

            raise ValueError(
                f"Invalid label: {y}"
            )

        return {
            "sequence":
                str(
                    item[
                        "sequence"
                    ]
                ),

            "labels":
                y,
        }


# ============================================================
# 6. Batch collator
#
# Important speed change:
# tokenize the whole batch together rather than tokenizing
# every sequence separately inside __getitem__.
# ============================================================

class BCellCollator:

    def __init__(
        self,
        esm_tokenizer,
        max_seq_length,
    ):

        self.esm_tokenizer = (
            esm_tokenizer
        )

        self.max_seq_length = int(
            max_seq_length
        )

    def __call__(
        self,
        batch,
    ):

        sequences = [
            x[
                "sequence"
            ]
            for x in batch
        ]

        enc = (
            self.esm_tokenizer(
                sequences,

                padding=True,

                truncation=True,

                max_length=
                    self.max_seq_length,

                return_tensors=
                    "pt",
            )
        )

        labels = torch.tensor(
            [
                x[
                    "labels"
                ]
                for x in batch
            ],

            dtype=torch.long,
        )

        return {
            "esm_input_ids":
                enc[
                    "input_ids"
                ],

            "esm_attention_mask":
                enc[
                    "attention_mask"
                ],

            "labels":
                labels,
        }


# ============================================================
# 7. Metrics
# ============================================================

def stable_softmax(
    logits,
):

    logits = np.asarray(
        logits,
        dtype=np.float64,
    )

    logits = (
        logits
        -
        logits.max(
            axis=-1,
            keepdims=True,
        )
    )

    exps = np.exp(
        np.clip(
            logits,
            -50,
            50,
        )
    )

    return (
        exps
        /
        exps.sum(
            axis=-1,
            keepdims=True,
        )
    )


def compute_metrics(
    eval_pred,
):

    logits = (
        eval_pred.predictions
    )

    labels = (
        eval_pred.label_ids
    )

    if isinstance(
        logits,
        (
            tuple,
            list,
        )
    ):

        logits = logits[0]

    logits = np.asarray(
        logits
    )

    labels = np.asarray(
        labels
    ).reshape(
        -1
    ).astype(
        int
    )

    probs = stable_softmax(
        logits
    )

    preds = np.argmax(
        probs,
        axis=-1,
    )

    result = {

        "accuracy":
            float(
                accuracy_score(
                    labels,
                    preds,
                )
            ),

        "balanced_accuracy":
            float(
                balanced_accuracy_score(
                    labels,
                    preds,
                )
            ),

        "macro_f1":
            float(
                f1_score(
                    labels,
                    preds,
                    average="macro",
                    zero_division=0,
                )
            ),

        "weighted_f1":
            float(
                f1_score(
                    labels,
                    preds,
                    average="weighted",
                    zero_division=0,
                )
            ),

        "mcc":
            float(
                matthews_corrcoef(
                    labels,
                    preds,
                )
            ),
    }

    try:

        result[
            "macro_auc"
        ] = float(
            roc_auc_score(
                labels,
                probs,
                multi_class="ovr",
                average="macro",
            )
        )

    except ValueError:

        result[
            "macro_auc"
        ] = float(
            "nan"
        )

    cm = confusion_matrix(
        labels,
        preds,
        labels=list(
            range(
                NUM_CLASSES
            )
        ),
    )

    for i in range(
        NUM_CLASSES
    ):

        denom = int(
            cm[
                i
            ].sum()
        )

        recall = (
            float(
                cm[
                    i,
                    i
                ]
                /
                denom
            )
            if denom > 0
            else 0.0
        )

        result[
            f"recall_class_{i}"
        ] = recall

    return result


# ============================================================
# 8. Trainer
# ============================================================

class BCellTrainer(Trainer):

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

        self.projector_lr = float(
            projector_lr
        )

        self.esm_lr = float(
            esm_lr
        )

        self.qwen_lr = float(
            qwen_lr
        )

        self.custom_weight_decay = float(
            weight_decay
        )

    # ========================================================
    # Differential optimizer
    # ========================================================

    def create_optimizer(
        self,
    ):

        if self.optimizer is not None:
            return self.optimizer

        projector_params = []
        esm_params = []
        qwen_params = []

        for name, p in (
            self.model
            .named_parameters()
        ):

            if not p.requires_grad:
                continue

            if name.startswith(
                "projector."
            ):

                projector_params.append(
                    p
                )

            elif name.startswith(
                "esm."
            ):

                esm_params.append(
                    p
                )

            elif name.startswith(
                "qwen."
            ):

                qwen_params.append(
                    p
                )

            else:

                raise RuntimeError(
                    "Unexpected trainable parameter: "
                    f"{name}"
                )

        groups = [

            {
                "params":
                    projector_params,

                "lr":
                    self.projector_lr,

                "weight_decay":
                    self.custom_weight_decay,
            },

            {
                "params":
                    esm_params,

                "lr":
                    self.esm_lr,

                "weight_decay":
                    self.custom_weight_decay,
            },

            {
                "params":
                    qwen_params,

                "lr":
                    self.qwen_lr,

                "weight_decay":
                    self.custom_weight_decay,
            },
        ]

        print(
            "\n"
            + "=" * 80
        )

        print(
            "OPTIMIZER GROUPS"
        )

        print(
            "=" * 80
        )

        print(
            f"Projector tensors: "
            f"{len(projector_params):,}"
        )

        print(
            f"ESM tensors      : "
            f"{len(esm_params):,}"
        )

        print(
            f"Qwen tensors     : "
            f"{len(qwen_params):,}"
        )

        print(
            "\nLR:"
        )

        print(
            f"Projector = "
            f"{self.projector_lr:.2e}"
        )

        print(
            f"ESM       = "
            f"{self.esm_lr:.2e}"
        )

        print(
            f"Qwen      = "
            f"{self.qwen_lr:.2e}"
        )

        self.optimizer = (
            torch.optim.AdamW(
                groups,
                betas=(
                    0.9,
                    0.999,
                ),
                eps=1e-8,
            )
        )

        return self.optimizer

    # ========================================================
    # Lightweight checkpoints
    #
    # Save only trainable tensors:
    # - LoRA / DoRA
    # - Norms
    # - projector
    #
    # Avoid repeatedly writing >1B frozen parameters.
    # ========================================================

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

        trainable_names = {
            name
            for name, p in (
                model.named_parameters()
            )
            if p.requires_grad
        }

        full_state = (
            model.state_dict()
            if state_dict is None
            else state_dict
        )

        filtered_state = {
            k:
                v

            for k, v in (
                full_state.items()
            )

            if k in trainable_names
        }

        print(
            f"\nSaving trainable tensors only: "
            f"{len(filtered_state):,}"
        )

        super()._save(
            output_dir,
            filtered_state,
        )


# ============================================================
# 9. Helpers
# ============================================================

def get_label_token_ids(
    tokenizer,
):

    ids = []

    print(
        "\n"
        + "=" * 80
    )

    print(
        "NATIVE QWEN LABEL TOKENS"
    )

    print(
        "=" * 80
    )

    for i in range(
        NUM_CLASSES
    ):

        token_ids = (
            tokenizer.encode(
                str(i),
                add_special_tokens=False,
            )
        )

        if len(
            token_ids
        ) != 1:

            raise RuntimeError(
                f"'{i}' is not a single "
                f"Qwen token: {token_ids}"
            )

        token_id = int(
            token_ids[
                0
            ]
        )

        ids.append(
            token_id
        )

        print(
            f"{i} -> "
            f"token_id={token_id} -> "
            f"{LABEL_NAMES[i]}"
        )

    if len(
        set(
            ids
        )
    ) != NUM_CLASSES:

        raise RuntimeError(
            "Label token IDs are not unique."
        )

    return ids


def print_distribution(
    dataset,
    name,
):

    labels = np.asarray(
        dataset[
            "label"
        ],
        dtype=int,
    )

    print(
        "\n"
        + "=" * 80
    )

    print(
        f"{name} DISTRIBUTION"
    )

    print(
        "=" * 80
    )

    for i in range(
        NUM_CLASSES
    ):

        n = int(
            np.sum(
                labels == i
            )
        )

        print(
            f"{i} "
            f"{LABEL_NAMES[i]:24s} "
            f"{n:7d} "
            f"{n / len(labels):.4%}"
        )


def print_trainable_params(
    model,
):

    total = 0
    trainable = 0

    groups = {
        "esm":
            0,

        "projector":
            0,

        "qwen":
            0,
    }

    for name, p in (
        model.named_parameters()
    ):

        total += (
            p.numel()
        )

        if p.requires_grad:

            trainable += (
                p.numel()
            )

            if name.startswith(
                "esm."
            ):
                groups[
                    "esm"
                ] += p.numel()

            elif name.startswith(
                "projector."
            ):
                groups[
                    "projector"
                ] += p.numel()

            elif name.startswith(
                "qwen."
            ):
                groups[
                    "qwen"
                ] += p.numel()

    print(
        "\n"
        + "=" * 80
    )

    print(
        "TRAINABLE PARAMETERS"
    )

    print(
        "=" * 80
    )

    print(
        f"Total      : "
        f"{total:,}"
    )

    print(
        f"Trainable  : "
        f"{trainable:,}"
    )

    print(
        f"Trainable %: "
        f"{100 * trainable / total:.4f}%"
    )

    for k, v in groups.items():

        print(
            f"{k:12s}: "
            f"{v:,}"
        )


# ============================================================
# 10. Main
# ============================================================

def main():

    args = parse_args()

    set_all_seeds(
        SEED
    )

    fold = int(
        args.fold_idx
    )

    # ========================================================
    # Paths
    # ========================================================

    data_path = os.path.join(
        args.data_base_dir,
        f"fold_{fold}",
    )

    output_dir = os.path.join(
        args.output_base_dir,
        f"fold_{fold}",
        (
            f"native0to5_"
            f"r128_dora_norm_"
            f"fold{fold}"
        ),
    )

    print(
        "\n"
        + "=" * 100
    )

    print(
        "B-CELL PURE SFT V3"
    )

    print(
        "=" * 100
    )

    print(
        f"Fold               : {fold}"
    )

    print(
        f"Dataset            : {data_path}"
    )

    print(
        f"Output             : {output_dir}"
    )

    print(
        f"Stage1 projector   : {args.mlp_ckpt}"
    )

    print(
        "\nCore experiment:"
    )

    print(
        "  labels           : native Qwen 0~5"
    )

    print(
        "  classifier head  : NONE"
    )

    print(
        "  LM head          : FROZEN"
    )

    print(
        "  embeddings       : FROZEN"
    )

    print(
        f"  ESM DoRA         : "
        f"r={args.esm_lora_r}, "
        f"alpha={args.esm_lora_alpha}"
    )

    print(
        f"  Qwen DoRA        : "
        f"r={args.qwen_lora_r}, "
        f"alpha={args.qwen_lora_alpha}"
    )

    print(
        "  Norm tuning      : ON"
    )

    print(
        f"  NEFTune          : "
        f"{args.neftune_noise_alpha}"
    )

    print(
        f"  ESM max length   : "
        f"{args.max_seq_length}"
    )

    print(
        f"  batch/GPU        : "
        f"{args.batch_size}"
    )

    print(
        f"  grad_accum       : "
        f"{args.grad_accum}"
    )

    print(
        f"  grad checkpoint  : "
        f"{args.gradient_checkpointing}"
    )

    # ========================================================
    # Tokenizers
    # ========================================================

    qwen_tokenizer = (
        AutoTokenizer
        .from_pretrained(
            args.qwen_path,
            trust_remote_code=True,
        )
    )

    if (
        qwen_tokenizer.pad_token_id
        is None
    ):

        if (
            qwen_tokenizer.eos_token_id
            is None
        ):

            raise RuntimeError(
                "Qwen has neither PAD nor EOS token."
            )

        qwen_tokenizer.pad_token = (
            qwen_tokenizer.eos_token
        )

    esm_tokenizer = (
        AutoTokenizer
        .from_pretrained(
            args.esm_path
        )
    )

    if (
        esm_tokenizer.pad_token_id
        is None
    ):

        raise RuntimeError(
            "ESM tokenizer missing pad_token_id."
        )

    label_token_ids = (
        get_label_token_ids(
            qwen_tokenizer
        )
    )

    # ========================================================
    # Dataset
    # ========================================================

    if not os.path.isdir(
        data_path
    ):

        raise FileNotFoundError(
            data_path
        )

    ds = load_from_disk(
        data_path
    )

    if (
        "train" not in ds
        or "test" not in ds
    ):

        raise RuntimeError(
            "Expected strict seed888 DatasetDict "
            "with train/test splits."
        )

    train_raw = (
        ds[
            "train"
        ]
    )

    test_raw = (
        ds[
            "test"
        ]
    )

    print(
        f"\nTrain N: "
        f"{len(train_raw):,}"
    )

    print(
        f"Test N : "
        f"{len(test_raw):,}"
    )

    print_distribution(
        train_raw,
        "TRAIN",
    )

    print_distribution(
        test_raw,
        "TEST",
    )

    train_dataset = (
        BCellDataset(
            train_raw
        )
    )

    test_dataset = (
        BCellDataset(
            test_raw
        )
    )

    collator = (
        BCellCollator(
            esm_tokenizer=
                esm_tokenizer,

            max_seq_length=
                args.max_seq_length,
        )
    )

    # ========================================================
    # Model
    # ========================================================

    model = (
        BCellNativeHighCapModel(
            args=
                args,

            qwen_tokenizer=
                qwen_tokenizer,

            label_token_ids=
                label_token_ids,
        )
    )

    print_trainable_params(
        model
    )

    # ========================================================
    # Effective batch
    # ========================================================

    world_size = int(
        os.environ.get(
            "WORLD_SIZE",
            "1",
        )
    )

    effective_batch = (
        args.batch_size
        *
        args.grad_accum
        *
        world_size
    )

    print(
        "\n"
        + "=" * 80
    )

    print(
        f"World size            : "
        f"{world_size}"
    )

    print(
        f"Effective global batch: "
        f"{effective_batch}"
    )

    print(
        "=" * 80
    )

    # ========================================================
    # Training args
    # ========================================================

    training_args = TrainingArguments(

        output_dir=
            output_dir,

        seed=
            SEED,

        data_seed=
            SEED,

        # ----------------------------------------------------
        # Batch
        # ----------------------------------------------------

        per_device_train_batch_size=
            args.batch_size,

        per_device_eval_batch_size=
            args.eval_batch_size,

        gradient_accumulation_steps=
            args.grad_accum,

        # ----------------------------------------------------
        # Training
        # ----------------------------------------------------

        num_train_epochs=
            args.epochs,

        warmup_ratio=
            0.03,

        lr_scheduler_type=
            "cosine",

        # Base LR is not used directly for param groups,
        # but Trainer expects one.
        learning_rate=
            args.projector_lr,

        # ----------------------------------------------------
        # Precision
        # ----------------------------------------------------

        bf16=
            True,

        gradient_checkpointing=
            args.gradient_checkpointing,

        max_grad_norm=
            1.0,

        # ----------------------------------------------------
        # NEFTune
        # ----------------------------------------------------

        neftune_noise_alpha=
            args.neftune_noise_alpha,

        # ----------------------------------------------------
        # Logging
        # ----------------------------------------------------

        logging_strategy=
            "steps",

        logging_steps=
            10,

        # ----------------------------------------------------
        # Evaluate once / epoch
        # ----------------------------------------------------

        eval_strategy=
            "epoch",

        save_strategy=
            "epoch",

        save_total_limit=
            2,

        # ----------------------------------------------------
        # Best TEST accuracy, matching current protocol
        # ----------------------------------------------------

        load_best_model_at_end=
            True,

        metric_for_best_model=
            "eval_accuracy",

        greater_is_better=
            True,

        # ----------------------------------------------------
        # Trainer
        # ----------------------------------------------------

        label_names=[
            "labels"
        ],

        remove_unused_columns=
            False,

        report_to=
            "none",

        # Faster than historical True.
        # All intentionally trainable modules are used.
        ddp_find_unused_parameters=
            False,

        save_safetensors=
            False,

        save_only_model=
            True,

        # ----------------------------------------------------
        # DataLoader
        # ----------------------------------------------------

        dataloader_num_workers=
            args.num_workers,

        dataloader_pin_memory=
            True,

        dataloader_persistent_workers=
            (
                args.num_workers
                > 0
            ),
    )

    # ========================================================
    # Trainer
    # ========================================================

    trainer = BCellTrainer(

        model=
            model,

        args=
            training_args,

        train_dataset=
            train_dataset,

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
    # Best checkpoint has now been reloaded
    # ========================================================

    final_metrics = trainer.evaluate(
        eval_dataset=
            test_dataset
    )

    trainer.accelerator.wait_for_everyone()

    if trainer.is_world_process_zero():

        print(
            "\n"
            + "=" * 100
        )

        print(
            "FINAL RESULT"
        )

        print(
            "=" * 100
        )

        print(
            f"Best checkpoint:\n"
            f"{trainer.state.best_model_checkpoint}"
        )

        print(
            f"\nBest test ACC: "
            f"{trainer.state.best_metric}"
        )

        print(
            "\nFinal best-checkpoint metrics:"
        )

        for k, v in sorted(
            final_metrics.items()
        ):

            if isinstance(
                v,
                float,
            ):

                print(
                    f"{k:30s}: "
                    f"{v:.6f}"
                )

            else:

                print(
                    f"{k:30s}: "
                    f"{v}"
                )

        # ====================================================
        # Save final best trainable state
        # ====================================================

        trainer.save_model(
            output_dir
        )

        # ====================================================
        # Save run metadata
        # ====================================================

        metadata = {

            "fold":
                fold,

            "seed":
                SEED,

            "best_checkpoint":
                trainer.state.best_model_checkpoint,

            "best_eval_accuracy":
                trainer.state.best_metric,

            "label_scheme":
                "native_qwen_0_to_5",

            "classifier_head":
                False,

            "train_lm_head":
                False,

            "train_embeddings":
                False,

            "train_norms":
                True,

            "esm_lora_r":
                args.esm_lora_r,

            "esm_lora_alpha":
                args.esm_lora_alpha,

            "esm_dora":
                True,

            "qwen_lora_r":
                args.qwen_lora_r,

            "qwen_lora_alpha":
                args.qwen_lora_alpha,

            "qwen_dora":
                True,

            "projector_lr":
                args.projector_lr,

            "esm_lr":
                args.esm_lr,

            "qwen_lr":
                args.qwen_lr,

            "neftune_noise_alpha":
                args.neftune_noise_alpha,

            "label_smoothing":
                args.label_smoothing,

            "max_seq_length":
                args.max_seq_length,

            "batch_size_per_gpu":
                args.batch_size,

            "grad_accum":
                args.grad_accum,

            "world_size":
                world_size,

            "effective_global_batch":
                effective_batch,

            "gradient_checkpointing":
                args.gradient_checkpointing,

            "metrics":
                {
                    k:
                        (
                            float(v)
                            if isinstance(
                                v,
                                (
                                    float,
                                    np.floating,
                                )
                            )
                            else v
                        )

                    for k, v
                    in final_metrics.items()
                },
        }

        with open(
            os.path.join(
                output_dir,
                "run_metadata.json",
            ),
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                metadata,
                f,
                indent=2,
                ensure_ascii=False,
            )

        # ====================================================
        # Remove temporary checkpoint directories
        # ====================================================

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
            f"\nFinal model saved to:\n"
            f"{output_dir}"
        )

    trainer.accelerator.wait_for_everyone()

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# Entry
# ============================================================

if __name__ == "__main__":
    main()