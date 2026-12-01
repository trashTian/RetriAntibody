"""
Reference predictor for paratope prediction.

This script trains the residue-level reference predictor used in the
RetriAntibody paratope experiments.

Architecture:
    ESM2-650M -> MLP projector -> Qwen3-0.6B

The model predicts binary paratope labels for CDR residues.
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import json
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
from torch.optim import AdamW
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    matthews_corrcoef,
    f1_score,
)

# ============================================================
# 0. Global seed
# ============================================================

GLOBAL_SEED = 888


def set_all_seeds(seed=GLOBAL_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    set_seed(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# ============================================================
# 1. Arguments
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="Clean Pure-SFT Paratope Baseline"
    )

    parser.add_argument(
        "--fold_idx",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--qwen_path",
        type=str,
        default="/HARD-DATA/GPJ/LLMModels/models/Qwen/Qwen3-0.6B",
    )

    parser.add_argument(
        "--esm_path",
        type=str,
        default="/HARD-DATA/GPJ/LLMModels/models/facebook/esm2_t33_650M_UR50D",
    )

    parser.add_argument(
        "--mlp_ckpt",
        type=str,
        default="/HARD-DATA/GPJ/AIDD_4_immune/ImuneLLM_V1/trained_models/Pretrain/pretrained717/stage1_projector_weights.pt",
    )

    # 后面换成新的 seed=888 数据目录即可
    parser.add_argument(
        "--data_base_dir",
        type=str,
        default="/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/QAs/stage2_sft_paratope_10holdout_seed888_clean",
    )

    parser.add_argument(
        "--output_base_dir",
        type=str,
        default="/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/trained_models/SFT/sft_paratope_clean_seed888",
    )

    # --------------------------------------------------------
    # optimization
    # --------------------------------------------------------

    parser.add_argument(
        "--batch_size",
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
        default=10,
    )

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
        "--lora_r",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--lora_dropout",
        type=float,
        default=0.05,
    )

    # <=0 时自动根据 train fold 计算 Nneg / Npos
    parser.add_argument(
        "--pos_weight",
        type=float,
        default=0.0,
    )

    return parser.parse_args()


# ============================================================
# 2. Projector
# ============================================================

class SwiGLUProjector(nn.Module):

    def __init__(self, esm_dim, llm_dim):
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
            ) * self.up_proj(x)
        )


# ============================================================
# 3. Strict projector loading
# ============================================================

def load_projector_checkpoint(
    projector,
    ckpt_path,
):

    if ckpt_path is None:
        print("⚠️ No projector checkpoint.")
        return

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Projector checkpoint missing: {ckpt_path}"
        )

    print(
        f"📥 Loading projector checkpoint:\n"
        f"   {ckpt_path}"
    )

    if ckpt_path.endswith(".safetensors"):

        from safetensors.torch import load_file

        state_dict = load_file(
            ckpt_path,
            device="cpu",
        )

    else:

        state_dict = torch.load(
            ckpt_path,
            map_location="cpu",
            weights_only=False,
        )

    target_state = projector.state_dict()

    mapped_state = {}

    for key, value in state_dict.items():

        candidates = [key]

        # 常见前缀
        k = key

        for prefix in [
            "module.",
            "model.",
        ]:
            if k.startswith(prefix):
                k = k[len(prefix):]

        candidates.append(k)

        # 如果 checkpoint 是完整模型
        if "projector." in key:
            candidates.append(
                key.split("projector.")[-1]
            )

        matched_key = None

        for cand in candidates:

            if cand in target_state:

                if (
                    target_state[cand].shape
                    == value.shape
                ):
                    matched_key = cand
                    break

        if matched_key is not None:
            mapped_state[matched_key] = value

    expected = set(target_state.keys())
    actual = set(mapped_state.keys())

    missing = sorted(
        expected - actual
    )

    unexpected = sorted(
        actual - expected
    )

    print(
        f"Projector matched: "
        f"{len(actual)}/{len(expected)} tensors"
    )

    if missing:
        print("❌ Missing projector keys:")
        for k in missing:
            print("   ", k)

    if unexpected:
        print("❌ Unexpected projector keys:")
        for k in unexpected:
            print("   ", k)

    if missing or unexpected:
        raise RuntimeError(
            "Projector checkpoint was NOT loaded exactly."
        )

    projector.load_state_dict(
        mapped_state,
        strict=True,
    )

    print(
        "✅ Projector checkpoint loaded exactly."
    )


# ============================================================
# 4. Model
# ============================================================

class ESMToQwenCleanSFT(nn.Module):

    def __init__(
        self,
        args,
        qwen_tokenizer,
        neg_token_id,
        pos_token_id,
        pos_weight,
    ):

        super().__init__()

        self.args = args

        self.neg_token_id = neg_token_id
        self.pos_token_id = pos_token_id

        # ----------------------------------------------------
        # ESM2
        # ----------------------------------------------------

        self.esm = AutoModel.from_pretrained(
            args.esm_path,
            torch_dtype=torch.bfloat16,
        )

        self.esm.config.use_cache = False

        # ----------------------------------------------------
        # Qwen
        # ----------------------------------------------------

        self.qwen = AutoModelForCausalLM.from_pretrained(
            args.qwen_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )

        self.qwen.config.use_cache = False

        # ====================================================
        # IMPORTANT:
        # 不 resize vocabulary
        # 不新增 token
        # 不训练 embed_tokens
        # 不训练 lm_head
        # ====================================================

        # ----------------------------------------------------
        # Projector
        # ----------------------------------------------------

        self.projector = SwiGLUProjector(
            self.esm.config.hidden_size,
            self.qwen.config.hidden_size,
        ).to(
            dtype=torch.bfloat16
        )

        load_projector_checkpoint(
            self.projector,
            args.mlp_ckpt,
        )

        # ----------------------------------------------------
        # ESM LoRA
        # ----------------------------------------------------

        esm_lora = LoraConfig(
            r=args.lora_r,
            lora_alpha=2 * args.lora_r,
            lora_dropout=args.lora_dropout,
            bias="none",

            target_modules=r".*\.(query|key|value|dense)",
        )

        self.esm = get_peft_model(
            self.esm,
            esm_lora,
        )

        # ESM pooler/contact head 不参与我们的任务
        for name, param in self.esm.named_parameters():
            if "pooler" in name or "contact_head" in name:
                param.requires_grad = False
        for name, param in self.esm.named_parameters():
            if ("pooler" in name or "contact_head" in name):
                print(
                    f"[Frozen unused ESM module] "
                    f"{name}: requires_grad={param.requires_grad}"
                )
        # ----------------------------------------------------
        # Qwen LoRA
        # ----------------------------------------------------

        qwen_lora = LoraConfig(
            task_type=TaskType.CAUSAL_LM,

            inference_mode=False,

            r=args.lora_r,
            lora_alpha=2 * args.lora_r,
            lora_dropout=args.lora_dropout,

            bias="none",

            target_modules=(
                r".*\."
                r"(q_proj|k_proj|v_proj|o_proj|"
                r"gate_proj|up_proj|down_proj)"
            ),

            # 不要 modules_to_save
        )

        self.qwen = get_peft_model(
            self.qwen,
            qwen_lora,
        )

        # projector 始终训练
        for p in self.projector.parameters():
            p.requires_grad = True

        # ====================================================
        # 不额外解冻 Norm
        # ====================================================

        self.register_buffer(
            "class_weights",
            torch.tensor(
                [1.0, pos_weight],
                dtype=torch.float32,
            ),
        )

    # ========================================================
    # Forward
    # ========================================================

    def forward(
        self,

        input_ids_pre,
        attention_mask_pre,

        input_ids_prefix,
        attention_mask_prefix,

        label_token_ids,
        labels,

        esm_seq_ids,
        esm_seq_mask,

        **kwargs,
    ):

        device = esm_seq_ids.device

        batch_size = esm_seq_ids.shape[0]

        # ----------------------------------------------------
        # 1. ESM encoding
        # ----------------------------------------------------

        esm_outputs = self.esm(
            input_ids=esm_seq_ids,
            attention_mask=esm_seq_mask,
        )

        esm_hidden = (
            esm_outputs.last_hidden_state
        )

        projected = self.projector(
            esm_hidden
        )

        # ----------------------------------------------------
        # 2. Qwen embedding function
        # ----------------------------------------------------

        embedding_layer = (
            self.qwen.get_input_embeddings()
        )

        final_embeds_list = []

        label_starts = []
        label_lengths = []

        # ====================================================
        # 每条样本单独拼接，避免 padded protein embedding
        # 出现在序列内部
        # ====================================================

        for b in range(batch_size):

            # ------------------------------
            # text before protein
            # ------------------------------

            pre_len = int(
                attention_mask_pre[b]
                .sum()
                .item()
            )

            pre_ids = (
                input_ids_pre[
                    b,
                    :pre_len
                ]
            )

            pre_embeds = embedding_layer(
                pre_ids
            )

            # ------------------------------
            # protein residues
            # ------------------------------

            esm_valid_len = int(
                esm_seq_mask[b]
                .sum()
                .item()
            )

            # ESM2:
            # [CLS] residues [EOS]
            protein_len = (
                esm_valid_len - 2
            )

            if protein_len <= 0:
                raise RuntimeError(
                    "Invalid ESM sequence length."
                )

            residue_embeds = projected[
                b,
                1:1 + protein_len,
                :
            ]

            # ------------------------------
            # assistant prefix
            # ------------------------------

            prefix_len = int(
                attention_mask_prefix[b]
                .sum()
                .item()
            )

            prefix_ids = (
                input_ids_prefix[
                    b,
                    :prefix_len
                ]
            )

            prefix_embeds = embedding_layer(
                prefix_ids
            )

            # ------------------------------
            # answer tokens
            # ------------------------------

            label_len = int(
                (labels[b] != -100)
                .sum()
                .item()
            )

            current_label_ids = (
                label_token_ids[
                    b,
                    :label_len
                ]
            )

            label_embeds = embedding_layer(
                current_label_ids
            )

            # first label token position
            label_start = (
                pre_embeds.shape[0]
                + residue_embeds.shape[0]
                + prefix_embeds.shape[0]
            )

            label_starts.append(
                label_start
            )

            label_lengths.append(
                label_len
            )

            # ------------------------------
            # complete multimodal sequence
            # ------------------------------

            sample_embeds = torch.cat(
                [
                    pre_embeds,
                    residue_embeds,
                    prefix_embeds,
                    label_embeds,
                ],
                dim=0,
            )

            final_embeds_list.append(
                sample_embeds
            )

        # ----------------------------------------------------
        # 3. Pad Qwen inputs
        # ----------------------------------------------------

        inputs_embeds = (
            torch.nn.utils.rnn.pad_sequence(
                final_embeds_list,
                batch_first=True,
                padding_value=0.0,
            )
        )

        attention_mask = torch.zeros(
            (
                batch_size,
                inputs_embeds.shape[1],
            ),
            dtype=torch.long,
            device=device,
        )

        for b, emb in enumerate(
            final_embeds_list
        ):

            attention_mask[
                b,
                :emb.shape[0]
            ] = 1

        position_ids = (
            attention_mask.cumsum(dim=-1)
            - 1
        )

        position_ids.masked_fill_(
            attention_mask == 0,
            0,
        )

        # ----------------------------------------------------
        # 4. Qwen forward
        # ----------------------------------------------------

        outputs = self.qwen(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )

        logits = outputs.logits

        # ====================================================
        # 5. Only optimize binary {0,1} logits
        #
        # label token at position P
        # is predicted by logits at P-1
        # ====================================================

        all_binary_logits = []
        all_targets = []

        max_label_len = labels.shape[1]

        score_matrix = torch.zeros(
            (
                batch_size,
                max_label_len,
            ),
            dtype=torch.float32,
            device=device,
        )

        for b in range(batch_size):

            start = label_starts[b]
            length = label_lengths[b]

            # prediction positions:
            # first label is predicted by start-1
            pred_positions = torch.arange(
                start - 1,
                start - 1 + length,
                device=device,
            )

            neg_logits = logits[
                b,
                pred_positions,
                self.neg_token_id,
            ].float()

            pos_logits = logits[
                b,
                pred_positions,
                self.pos_token_id,
            ].float()

            binary_logits = torch.stack(
                [
                    neg_logits,
                    pos_logits,
                ],
                dim=-1,
            )

            targets = labels[
                b,
                :length
            ].long()

            all_binary_logits.append(
                binary_logits
            )

            all_targets.append(
                targets
            )

            # inference score:
            # logit(1) - logit(0)
            score_matrix[
                b,
                :length
            ] = (
                pos_logits
                - neg_logits
            )

        all_binary_logits = torch.cat(
            all_binary_logits,
            dim=0,
        )

        all_targets = torch.cat(
            all_targets,
            dim=0,
        )

        loss = F.cross_entropy(
            all_binary_logits,
            all_targets,
            weight=self.class_weights,
        )

        return {
            "loss": loss,
            "logits": score_matrix,
        }


# ============================================================
# 5. Dataset
# ============================================================

class ParatopePureSFTDataset(
    torch.utils.data.Dataset
):

    def __init__(
        self,
        hf_dataset,
        qwen_tokenizer,
        esm_tokenizer,
        neg_token_id,
        pos_token_id,
    ):

        self.dataset = hf_dataset

        self.qwen_tokenizer = (
            qwen_tokenizer
        )

        self.esm_tokenizer = (
            esm_tokenizer
        )

        self.neg_token_id = (
            neg_token_id
        )

        self.pos_token_id = (
            pos_token_id
        )

        self.im_start_id = (
            qwen_tokenizer
            .convert_tokens_to_ids(
                "<|im_start|>"
            )
        )

        self.im_end_id = (
            qwen_tokenizer
            .convert_tokens_to_ids(
                "<|im_end|>"
            )
        )

        self.user_ids = (
            qwen_tokenizer.encode(
                "user",
                add_special_tokens=False,
            )
        )

        self.assistant_ids = (
            qwen_tokenizer.encode(
                "assistant",
                add_special_tokens=False,
            )
        )

        self.newline_ids = (
            qwen_tokenizer.encode(
                "\n",
                add_special_tokens=False,
            )
        )

        self.hook_token = (
            "<|reserved_special_token_70|>"
        )

    def __len__(self):

        return len(
            self.dataset
        )

    def __getitem__(
        self,
        idx,
    ):

        item = self.dataset[idx]

        sequence = str(
            item["sequence"]
        )

        raw_labels = [
            int(x)
            for x in item["label"]
        ]

        # ====================================================
        # hard sanity check
        # ====================================================

        if (
            len(sequence)
            != len(raw_labels)
        ):
            raise ValueError(
                f"Sequence / label mismatch: "
                f"{len(sequence)} vs "
                f"{len(raw_labels)}"
            )

        # ----------------------------------------------------
        # Use original QA question
        # ----------------------------------------------------

        question = item["question"]

        parts = question.split(
            self.hook_token
        )

        if len(parts) != 2:
            raise ValueError(
                f"Question must contain exactly "
                f"one protein hook token:\n"
                f"{question}"
            )

        text_pre = parts[0]
        text_post = parts[1]

        # ====================================================
        # Chat user prefix
        # ====================================================

        pre_text_ids = (
            self.qwen_tokenizer.encode(
                text_pre,
                add_special_tokens=False,
            )
        )

        input_ids_pre = (
            [self.im_start_id]
            + self.user_ids
            + self.newline_ids
            + pre_text_ids
        )

        # ====================================================
        # Text after protein +
        # assistant prefix
        # ====================================================

        post_ids = (
            self.qwen_tokenizer.encode(
                text_post,
                add_special_tokens=False,
            )
        )

        input_ids_prefix = (
            post_ids
            + [self.im_end_id]
            + self.newline_ids
            + [self.im_start_id]
            + self.assistant_ids
            + self.newline_ids
        )

        # ====================================================
        # Label tokens
        #
        # 0 -> token "0"
        # 1 -> token "1"
        # ====================================================

        label_token_ids = [
            (
                self.pos_token_id
                if y == 1
                else self.neg_token_id
            )
            for y in raw_labels
        ]

        # ====================================================
        # ESM sequence
        #
        # IMPORTANT:
        # no truncation
        # ====================================================

        esm = self.esm_tokenizer(
            sequence,
            padding=False,
            truncation=False,
            return_tensors="pt",
        )

        esm_ids = (
            esm["input_ids"][0]
        )

        esm_mask = (
            esm["attention_mask"][0]
        )

        # ESM2 normally:
        # CLS + residues + EOS
        expected_len = (
            len(sequence) + 2
        )

        if len(esm_ids) != expected_len:

            raise RuntimeError(
                f"Unexpected ESM tokenization: "
                f"sequence length={len(sequence)}, "
                f"ESM length={len(esm_ids)}, "
                f"expected={expected_len}"
            )

        return {

            "input_ids_pre":
                torch.tensor(
                    input_ids_pre,
                    dtype=torch.long,
                ),

            "input_ids_prefix":
                torch.tensor(
                    input_ids_prefix,
                    dtype=torch.long,
                ),

            "label_token_ids":
                torch.tensor(
                    label_token_ids,
                    dtype=torch.long,
                ),

            # Trainer recognizes "labels"
            "labels":
                torch.tensor(
                    raw_labels,
                    dtype=torch.long,
                ),

            "esm_seq_ids":
                esm_ids,

            "esm_seq_mask":
                esm_mask,
        }


class TrainableOnlyTrainer(Trainer):

    # ========================================================
    # 1. 只保存 trainable parameters
    # ========================================================
    def _save(self, output_dir=None, state_dict=None):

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
            if hasattr(self.model, "module")
            else self.model
        )

        trainable_names = {
            name
            for name, param
            in model.named_parameters()
            if param.requires_grad
        }

        full_state_dict = (
            model.state_dict()
        )

        trainable_state_dict = {

            name:
                tensor.detach().cpu()

            for name, tensor
            in full_state_dict.items()

            if name in trainable_names
        }

        n_params = sum(
            x.numel()
            for x
            in trainable_state_dict.values()
        )

        # print(
        #     f"\n{'=' * 70}"
        # )

        # print(
        #     f"💾 Saving trainable-only model"
        # )

        # print(
        #     f"Trainable tensors     : "
        #     f"{len(trainable_state_dict)}"
        # )

        # print(
        #     f"Trainable parameters  : "
        #     f"{n_params:,}"
        # )

        # print(
        #     f"Checkpoint directory  : "
        #     f"{output_dir}"
        # )

        # print(
        #     f"{'=' * 70}"
        # )

        torch.save(
            trainable_state_dict,
            os.path.join(
                output_dir,
                "pytorch_model.bin",
            ),
        )

        torch.save(
            self.args,
            os.path.join(
                output_dir,
                "training_args.bin",
            ),
        )


    # ========================================================
    # 2. load_best_model_at_end 时，
    #    只加载保存的 trainable state
    # ========================================================
    def _load_best_model(self):

        print(
            f"\n👑 Loading best checkpoint:"
            f"\n   {self.state.best_model_checkpoint}"
        )

        checkpoint_file = os.path.join(
            self.state.best_model_checkpoint,
            "pytorch_model.bin",
        )

        if not os.path.exists(
            checkpoint_file
        ):
            raise FileNotFoundError(
                checkpoint_file
            )

        state_dict = torch.load(
            checkpoint_file,
            map_location="cpu",
            weights_only=False,
        )

        model = (
            self.model.module
            if hasattr(self.model, "module")
            else self.model
        )

        incompatible = model.load_state_dict(
            state_dict,
            strict=False,
        )

        # missing_keys 很多是正常的：
        # 它们都是 frozen base-model parameters
        #
        # 但 unexpected_keys 不应该存在
        if incompatible.unexpected_keys:

            raise RuntimeError(
                "Unexpected keys while loading "
                f"best checkpoint:\n"
                f"{incompatible.unexpected_keys}"
            )

        print(
            f"✅ Loaded "
            f"{len(state_dict)} "
            f"trainable tensors."
        )
# ============================================================
# 6. Collator
# ============================================================

class ParatopePureSFTCollator:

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

    @staticmethod
    def make_mask(
        tensors,
    ):

        masks = [
            torch.ones(
                len(x),
                dtype=torch.long,
            )
            for x in tensors
        ]

        return (
            torch.nn.utils.rnn.pad_sequence(
                masks,
                batch_first=True,
                padding_value=0,
            )
        )

    def __call__(
        self,
        batch,
    ):

        pre_list = [
            x["input_ids_pre"]
            for x in batch
        ]

        prefix_list = [
            x["input_ids_prefix"]
            for x in batch
        ]

        label_token_list = [
            x["label_token_ids"]
            for x in batch
        ]

        labels_list = [
            x["labels"]
            for x in batch
        ]

        esm_ids_list = [
            x["esm_seq_ids"]
            for x in batch
        ]

        esm_mask_list = [
            x["esm_seq_mask"]
            for x in batch
        ]

        input_ids_pre = (
            torch.nn.utils.rnn.pad_sequence(
                pre_list,
                batch_first=True,
                padding_value=self.qwen_pad_id,
            )
        )

        attention_mask_pre = (
            self.make_mask(
                pre_list
            )
        )

        input_ids_prefix = (
            torch.nn.utils.rnn.pad_sequence(
                prefix_list,
                batch_first=True,
                padding_value=self.qwen_pad_id,
            )
        )

        attention_mask_prefix = (
            self.make_mask(
                prefix_list
            )
        )

        label_token_ids = (
            torch.nn.utils.rnn.pad_sequence(
                label_token_list,
                batch_first=True,
                padding_value=self.qwen_pad_id,
            )
        )

        labels = (
            torch.nn.utils.rnn.pad_sequence(
                labels_list,
                batch_first=True,
                padding_value=-100,
            )
        )

        esm_seq_ids = (
            torch.nn.utils.rnn.pad_sequence(
                esm_ids_list,
                batch_first=True,
                padding_value=self.esm_pad_id,
            )
        )

        esm_seq_mask = (
            torch.nn.utils.rnn.pad_sequence(
                esm_mask_list,
                batch_first=True,
                padding_value=0,
            )
        )

        return {

            "input_ids_pre":
                input_ids_pre,

            "attention_mask_pre":
                attention_mask_pre,

            "input_ids_prefix":
                input_ids_prefix,

            "attention_mask_prefix":
                attention_mask_prefix,

            "label_token_ids":
                label_token_ids,

            "labels":
                labels,

            "esm_seq_ids":
                esm_seq_ids,

            "esm_seq_mask":
                esm_seq_mask,
        }


# ============================================================
# 7. Trainable parameters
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

    print("\n" + "=" * 70)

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
        f"{100.0 * trainable / total:.4f}%"
    )

    print("=" * 70)

    # 确保没有意外训练 embedding / lm_head
    dangerous = []

    for name, p in (
        model.named_parameters()
    ):

        if (
            p.requires_grad
            and (
                "embed_tokens" in name
                or "lm_head" in name
            )
        ):

            dangerous.append(
                name
            )

    if dangerous:

        print(
            "❌ Unexpected trainable "
            "embedding / lm_head:"
        )

        for name in dangerous:
            print(name)

        raise RuntimeError(
            "Embedding or LM head "
            "should remain frozen."
        )

    print(
        "✅ Qwen embedding and "
        "LM head are frozen."
    )


# ============================================================
# 8. Positive weight
# ============================================================

def calculate_pos_weight(
    hf_dataset,
):

    n_pos = 0
    n_neg = 0

    for item in hf_dataset:

        labels = item["label"]

        n_pos += sum(
            int(x) == 1
            for x in labels
        )

        n_neg += sum(
            int(x) == 0
            for x in labels
        )

    if n_pos == 0:
        raise RuntimeError(
            "No positive labels found."
        )

    weight = (
        n_neg / n_pos
    )

    print("\nTraining label statistics:")

    print(
        f"Positive residues : {n_pos}"
    )

    print(
        f"Negative residues : {n_neg}"
    )

    print(
        f"Positive weight   : "
        f"{weight:.4f}"
    )

    return weight


# ============================================================
# 9. Optimizer
# ============================================================

def create_optimizer(
    args,
    model,
):

    groups = [

        {
            "params": [
                p
                for p in
                model.projector.parameters()
                if p.requires_grad
            ],
            "lr":
                args.projector_lr,
        },

        {
            "params": [
                p
                for p in
                model.esm.parameters()
                if p.requires_grad
            ],
            "lr":
                args.esm_lr,
        },

        {
            "params": [
                p
                for p in
                model.qwen.parameters()
                if p.requires_grad
            ],
            "lr":
                args.qwen_lr,
        },
    ]

    return AdamW(
        groups,
        weight_decay=0.01,
    )


# ============================================================
# 10. Save only trainable parameters
# ============================================================


def compute_metrics(eval_preds):

    diffs = eval_preds.predictions
    y_true = eval_preds.label_ids

    if isinstance(diffs, (tuple, list)):
        diffs = diffs[0]

    # 加了 label_names=["labels"] 后，
    # 这里理论上不应该再是 tuple
    if isinstance(y_true, (tuple, list)):
        raise RuntimeError(
            f"Unexpected multiple label arrays: "
            f"{len(y_true)}"
        )

    diffs = np.asarray(diffs).reshape(-1)
    y_true = np.asarray(y_true).reshape(-1)

    # 只去掉 padding
    valid = (y_true != -100)

    y_true = y_true[valid]
    diffs = diffs[valid]

    # ========================================================
    # 强制检查 label
    # ========================================================

    unique_labels = np.unique(y_true)

    if not np.all(
        np.isin(
            unique_labels,
            [0, 1]
        )
    ):
        raise RuntimeError(
            f"Invalid evaluation labels: "
            f"{unique_labels}"
        )

    if len(y_true) == 0:
        raise RuntimeError(
            "No valid evaluation labels."
        )

    # logit(1) - logit(0)
    probs = 1.0 / (
        1.0 + np.exp(
            -np.clip(
                diffs,
                -50,
                50
            )
        )
    )

    auc = float(
        roc_auc_score(
            y_true,
            probs
        )
    )

    fpr, tpr, thresholds = roc_curve(
        y_true,
        probs
    )

    finite = np.isfinite(
        thresholds
    )

    fpr = fpr[finite]
    tpr = tpr[finite]
    thresholds = thresholds[finite]

    best_idx = np.argmax(
        tpr - fpr
    )

    best_thresh = float(
        thresholds[best_idx]
    )

    preds = (
        probs >= best_thresh
    ).astype(int)

    mcc = float(
        matthews_corrcoef(
            y_true,
            preds
        )
    )

    f1 = float(
        f1_score(
            y_true,
            preds,
            zero_division=0
        )
    )

    return {
        "auc": auc,
        "mcc": mcc,
        "f1": f1,
    }


# ============================================================
# 11. Main
# ============================================================

def main():

    args = parse_args()

    set_all_seeds(
        GLOBAL_SEED
    )

    # --------------------------------------------------------
    # Data
    # --------------------------------------------------------

    fold_path = os.path.join(
        args.data_base_dir,
        f"fold_{args.fold_idx}",
    )

    print(
        f"\nLoading Fold {args.fold_idx}:"
    )

    print(
        fold_path
    )

    ds_dict = load_from_disk(
        fold_path
    )

    if "train" not in ds_dict:
        raise RuntimeError(
            "Dataset has no train split."
        )

    # ========================================================
    # IMPORTANT:
    # test is NEVER used during training.
    # ========================================================

    raw_train = ds_dict["train"]
    raw_test = ds_dict["test"]

    # --------------------------------------------------------
    # Tokenizers
    # --------------------------------------------------------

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
    # Existing vocabulary tokens only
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

    print(
        f"'0' token IDs: {neg_ids}"
    )

    print(
        f"'1' token IDs: {pos_ids}"
    )

    if (
        len(neg_ids) != 1
        or len(pos_ids) != 1
    ):

        raise RuntimeError(
            "0/1 must each map to exactly "
            "one Qwen token."
        )

    neg_token_id = neg_ids[0]
    pos_token_id = pos_ids[0]

    if (
        neg_token_id
        == pos_token_id
    ):

        raise RuntimeError(
            "Positive / negative "
            "token IDs are identical."
        )

    # --------------------------------------------------------
    # positive class weight
    # --------------------------------------------------------

    if args.pos_weight > 0:

        pos_weight = (
            args.pos_weight
        )

    else:

        pos_weight = (
            calculate_pos_weight(
                raw_train
            )
        )

    # --------------------------------------------------------
    # Dataset wrappers
    # --------------------------------------------------------

    train_ds = (
        ParatopePureSFTDataset(
            raw_train,
            qwen_tokenizer,
            esm_tokenizer,
            neg_token_id,
            pos_token_id,
        )
    )

    eval_ds = ParatopePureSFTDataset(
    raw_test,
    qwen_tokenizer,
    esm_tokenizer,
    neg_token_id,
    pos_token_id,
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = ESMToQwenCleanSFT(
        args=args,
        qwen_tokenizer=qwen_tokenizer,
        neg_token_id=neg_token_id,
        pos_token_id=pos_token_id,
        pos_weight=pos_weight,
    )

    print_trainable_parameters(
        model
    )

    optimizer = create_optimizer(
        args,
        model,
    )

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    run_name = (
        f"pure_sft_clean_"
        f"fold{args.fold_idx}"
    )

    output_dir = os.path.join(
        args.output_base_dir,
        f"fold_{args.fold_idx}",
        run_name,
    )

    # --------------------------------------------------------
    # TrainingArguments
    # --------------------------------------------------------

    
    training_args = TrainingArguments(
    output_dir=output_dir,

    seed=GLOBAL_SEED,
    data_seed=GLOBAL_SEED,

    per_device_train_batch_size=args.batch_size,
    per_device_eval_batch_size=args.batch_size,
    gradient_accumulation_steps=args.grad_accum,

    num_train_epochs=args.epochs,

    warmup_ratio=0.05,
    lr_scheduler_type="cosine",

    bf16=True,
    max_grad_norm=1.0,

    logging_steps=10,

    eval_strategy="steps",
    eval_steps=20,

    save_strategy="steps",
    save_steps=20,

    save_total_limit=1,
    save_only_model=True,

    # 关键
    load_best_model_at_end=True,
    metric_for_best_model="eval_auc",
    greater_is_better=True,

    label_names=["labels"],

    # 最终保存为 pytorch_model.bin，而不是 safetensors
    save_safetensors=False,

    remove_unused_columns=False,
    report_to="none",

    ddp_find_unused_parameters=False,
    dataloader_num_workers=4,
)

    collator = (
        ParatopePureSFTCollator(
            qwen_pad_id=(
                qwen_tokenizer.pad_token_id
            ),
            esm_pad_id=(
                esm_tokenizer.pad_token_id
            ),
        )
    )

    trainer = TrainableOnlyTrainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    data_collator=collator,
    optimizers=(optimizer, None),
    compute_metrics=compute_metrics,
)

    # ========================================================
    # Train
    # ========================================================

    trainer.train()

    # ========================================================
    # Final save
    # ========================================================
    if trainer.args.process_index == 0:

        final_model_path = os.path.join(
            output_dir,
            "pytorch_model.bin"
        )

        torch.save(
            trainer.model.state_dict(),
            final_model_path
        )

        print(
            f"\n✅ Best model saved to:\n"
            f"{final_model_path}"
        )
if __name__ == "__main__":
    main()

    # chmod +x run_paratope_clean_10fold_train.sh
    # ./run_paratope_clean_10fold_train.sh