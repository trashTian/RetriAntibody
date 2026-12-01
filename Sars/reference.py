import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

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
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM, Trainer, TrainingArguments, set_seed
from peft import LoraConfig, get_peft_model, TaskType
from sklearn.metrics import roc_auc_score, roc_curve, matthews_corrcoef, f1_score, accuracy_score, precision_score, recall_score

SEED = 888


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold_idx", type=int, default=0)
    parser.add_argument("--qwen_path", type=str, default="/HARD-DRIVE/GPJ/drugDiscovery/LLMModels/Qwen3-0.6B")
    parser.add_argument("--esm_path", type=str, default="/HARD-DRIVE/GPJ/drugDiscovery/LLMModels/esm2_t33_650M_UR50D")
    parser.add_argument("--mlp_ckpt", type=str, default="/HARD-DRIVE/GPJ/drugDiscovery/sars/trained_models/pretrained/stage1_projector_weights.pt")
    parser.add_argument("--data_base_dir", type=str, default="/HARD-DRIVE/GPJ/drugDiscovery/sars/QAS/stage2_sft_sars_10fold_seed888_clean")
    parser.add_argument("--output_base_dir", type=str, default="/HARD-DRIVE/GPJ/drugDiscovery/sars/trained_models/sft/sft_sars_clean_seed888")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--projector_lr", type=float, default=1e-4)
    parser.add_argument("--esm_lr", type=float, default=5e-5)
    parser.add_argument("--qwen_lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    return parser.parse_args()


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_seed(seed)


class SwiGLUProjector(nn.Module):
    def __init__(self, esm_dim, llm_dim):
        super().__init__()
        self.gate_proj = nn.Linear(esm_dim, llm_dim, bias=False)
        self.up_proj = nn.Linear(esm_dim, llm_dim, bias=False)
        self.down_proj = nn.Linear(llm_dim, llm_dim, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class SARSModel(nn.Module):
    def __init__(self, args, tokenizer, neg_token_id, pos_token_id):
        super().__init__()
        self.args = args
        self.neg_token_id = int(neg_token_id)
        self.pos_token_id = int(pos_token_id)

        self.esm = AutoModel.from_pretrained(args.esm_path, torch_dtype=torch.bfloat16)
        self.esm.config.use_cache = False

        self.qwen = AutoModelForCausalLM.from_pretrained(
            args.qwen_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        )
        self.qwen.config.use_cache = False

        self.projector = SwiGLUProjector(
            self.esm.config.hidden_size,
            self.qwen.config.hidden_size
        ).to(dtype=torch.bfloat16)

        self._load_projector(args.mlp_ckpt)
        self._configure_esm()
        self._configure_qwen()

        for p in self.projector.parameters():
            p.requires_grad = True

        self.im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
        self.im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

        pre_text = (
            "user\n"
            "Task: SARS-CoV-2 Antibody Classification\n"
            "Antibody Sequence: "
        )

        post_text = (
            "\nLabel:\n"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

        self.pre_ids = [self.im_start_id] + tokenizer.encode(pre_text, add_special_tokens=False)
        self.post_ids = tokenizer.encode(post_text, add_special_tokens=False)

    def _load_projector(self, path):
        state = torch.load(path, map_location="cpu", weights_only=False)

        cleaned = {}
        for k, v in state.items():
            if k.startswith("module."):
                k = k[len("module."):]
            if k.startswith("projector."):
                k = k[len("projector."):]
            cleaned[k] = v

        incompatible = self.projector.load_state_dict(cleaned, strict=False)

        if incompatible.unexpected_keys:
            raise RuntimeError(f"Unexpected projector keys: {incompatible.unexpected_keys}")

        print("Projector loaded.")

    def _configure_esm(self):
        config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            target_modules=r".*\.(query|key|value|dense)",
            use_dora=True,
        )
        self.esm = get_peft_model(self.esm, config)

        if hasattr(self.esm, "pooler") and self.esm.pooler is not None:
            for p in self.esm.pooler.parameters():
                p.requires_grad = False

        if hasattr(self.esm, "contact_head") and self.esm.contact_head is not None:
            for p in self.esm.contact_head.parameters():
                p.requires_grad = False

    def _configure_qwen(self):
        config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=32,
            lora_alpha=64,
            lora_dropout=0.05,
            bias="none",
            target_modules=r".*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
        )
        self.qwen = get_peft_model(self.qwen, config)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        kwargs = gradient_checkpointing_kwargs or {}
        kwargs["use_reentrant"] = False
        self.qwen.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)

        if hasattr(self.qwen, "enable_input_require_grads"):
            self.qwen.enable_input_require_grads()

        self.esm.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=kwargs
        )

    def forward(self, esm_input_ids, esm_attention_mask, labels=None):
        device = esm_input_ids.device
        batch_size = esm_input_ids.shape[0]

        esm_outputs = self.esm(
            input_ids=esm_input_ids,
            attention_mask=esm_attention_mask
        )

        projected = self.projector(
            esm_outputs.last_hidden_state
        )

        embed = self.qwen.get_input_embeddings()
        qwen_dtype = embed.weight.dtype

        pre_ids = torch.tensor(
            self.pre_ids,
            dtype=torch.long,
            device=device
        ).unsqueeze(0).expand(batch_size, -1)

        post_ids = torch.tensor(
            self.post_ids,
            dtype=torch.long,
            device=device
        ).unsqueeze(0).expand(batch_size, -1)

        pre_emb = embed(pre_ids)
        post_emb = embed(post_ids)

        samples = []
        lengths = []

        for b in range(batch_size):
            esm_len = int(
                esm_attention_mask[b]
                .sum()
                .item()
            )

            protein_emb = projected[
                b,
                :esm_len,
                :
            ].to(qwen_dtype)

            sample_emb = torch.cat(
                [
                    pre_emb[b],
                    protein_emb,
                    post_emb[b],
                ],
                dim=0
            )

            samples.append(sample_emb)
            lengths.append(sample_emb.shape[0])

        max_len = max(lengths)
        hidden_dim = samples[0].shape[-1]

        inputs_embeds = torch.zeros(
            batch_size,
            max_len,
            hidden_dim,
            dtype=qwen_dtype,
            device=device
        )

        attention_mask = torch.zeros(
            batch_size,
            max_len,
            dtype=torch.long,
            device=device
        )

        for b, x in enumerate(samples):
            L = x.shape[0]
            inputs_embeds[b, :L] = x
            attention_mask[b, :L] = 1

        position_ids = attention_mask.cumsum(dim=-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 0)

        outputs = self.qwen(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False
        )

        # 最后一个 prompt token 预测 SARS/healthy
        last_positions = (
            torch.tensor(lengths, device=device) - 1
        )

        batch_indices = torch.arange(
            batch_size,
            device=device
        )

        final_logits = outputs.logits[
            batch_indices,
            last_positions,
            :
        ]

        neg_logits = final_logits[:, self.neg_token_id]
        pos_logits = final_logits[:, self.pos_token_id]

        # 连续 SARS score
        diff = (
            pos_logits - neg_logits
        ).float()

        loss = None

        if labels is not None:
            binary_logits = torch.stack(
                [neg_logits, pos_logits],
                dim=-1
            )

            # 不做 class weighting：
            # 严格保留 EATLM 当前 sequence distribution
            loss = F.cross_entropy(
                binary_logits.float(),
                labels.long()
            )

        return {
            "loss": loss,
            "logits": diff,
        }


class SARSDataset(Dataset):
    def __init__(self, hf_dataset):
        self.dataset = hf_dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]

        return {
            "sequence": str(item["sequence"]),
            "labels": int(item["label"]),
        }


class SARSCollator:
    def __init__(self, esm_tokenizer):
        self.esm_tokenizer = esm_tokenizer

    def __call__(self, batch):
        sequences = [
            x["sequence"]
            for x in batch
        ]

        encoded = self.esm_tokenizer(
            sequences,
            padding=True,
            truncation=False,
            return_tensors="pt"
        )

        labels = torch.tensor(
            [x["labels"] for x in batch],
            dtype=torch.long
        )

        return {
            "esm_input_ids": encoded["input_ids"],
            "esm_attention_mask": encoded["attention_mask"],
            "labels": labels,
        }


def compute_metrics(eval_preds):
    diffs = eval_preds.predictions
    y_true = eval_preds.label_ids

    if isinstance(diffs, (tuple, list)):
        diffs = diffs[0]

    diffs = np.asarray(diffs).reshape(-1)
    y_true = np.asarray(y_true).reshape(-1).astype(int)

    probs = 1.0 / (
        1.0 + np.exp(
            -np.clip(diffs, -50, 50)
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

    finite = np.isfinite(thresholds)
    fpr = fpr[finite]
    tpr = tpr[finite]
    thresholds = thresholds[finite]

    best_idx = int(
        np.argmax(tpr - fpr)
    )

    threshold = float(
        thresholds[best_idx]
    )

    pred = (
        probs >= threshold
    ).astype(int)

    return {
        "auc": auc,
        "mcc": float(
            matthews_corrcoef(
                y_true,
                pred
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                pred,
                zero_division=0
            )
        ),
        "accuracy": float(
            accuracy_score(
                y_true,
                pred
            )
        ),
        "precision": float(
            precision_score(
                y_true,
                pred,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                pred,
                zero_division=0
            )
        ),
    }


class SARSTrainer(Trainer):
    def __init__(
        self,
        *args,
        projector_lr,
        esm_lr,
        qwen_lr,
        weight_decay,
        **kwargs
    ):
        super().__init__(*args, **kwargs)

        self.projector_lr = projector_lr
        self.esm_lr = esm_lr
        self.qwen_lr = qwen_lr
        self.custom_weight_decay = weight_decay

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer

        projector = []
        esm = []
        qwen = []

        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue

            if name.startswith("projector."):
                projector.append(p)
            elif name.startswith("esm."):
                esm.append(p)
            elif name.startswith("qwen."):
                qwen.append(p)
            else:
                raise RuntimeError(
                    f"Unexpected trainable parameter: {name}"
                )

        groups = []

        if projector:
            groups.append({
                "params": projector,
                "lr": self.projector_lr,
                "weight_decay": self.custom_weight_decay
            })

        if esm:
            groups.append({
                "params": esm,
                "lr": self.esm_lr,
                "weight_decay": self.custom_weight_decay
            })

        if qwen:
            groups.append({
                "params": qwen,
                "lr": self.qwen_lr,
                "weight_decay": self.custom_weight_decay
            })

        self.optimizer = torch.optim.AdamW(
            groups,
            betas=(0.9, 0.999),
            eps=1e-8
        )

        return self.optimizer


def main():
    args = parse_args()
    set_all_seeds(SEED)

    fold = args.fold_idx

    data_path = os.path.join(
        args.data_base_dir,
        f"fold_{fold}"
    )

    output_dir = os.path.join(
        args.output_base_dir,
        f"fold_{fold}",
        f"pure_sft_sars_fold{fold}"
    )

    print("=" * 80)
    print(f"SARS PURE SFT — FOLD {fold}")
    print("=" * 80)
    print(f"Data   : {data_path}")
    print(f"Output : {output_dir}")

    qwen_tokenizer = AutoTokenizer.from_pretrained(
        args.qwen_path,
        trust_remote_code=True
    )

    if qwen_tokenizer.pad_token is None:
        qwen_tokenizer.pad_token = (
            qwen_tokenizer.eos_token
        )

    esm_tokenizer = AutoTokenizer.from_pretrained(
        args.esm_path
    )

    # ========================================================
    # 使用 Qwen 原生 single-token 0 / 1
    # ========================================================

    neg_ids = qwen_tokenizer.encode(
        "0",
        add_special_tokens=False
    )

    pos_ids = qwen_tokenizer.encode(
        "1",
        add_special_tokens=False
    )

    if len(neg_ids) != 1 or len(pos_ids) != 1:
        raise RuntimeError(
            "'0' and '1' must each be exactly one Qwen token."
        )

    neg_token_id = int(neg_ids[0])
    pos_token_id = int(pos_ids[0])

    print(f"Healthy token '0': {neg_token_id}")
    print(f"SARS token    '1': {pos_token_id}")

    ds_dict = load_from_disk(
        data_path
    )

    # 新数据集是 train / test
    train_raw = ds_dict["train"]
    test_raw = ds_dict["test"]

    print(
        f"Train samples: {len(train_raw)}"
    )
    print(
        f"Test samples : {len(test_raw)}"
    )

    print(
        f"Train positive rate: "
        f"{np.mean(train_raw['label']):.6f}"
    )

    print(
        f"Test positive rate : "
        f"{np.mean(test_raw['label']):.6f}"
    )

    train_dataset = SARSDataset(
        train_raw
    )

    test_dataset = SARSDataset(
        test_raw
    )

    collator = SARSCollator(
        esm_tokenizer
    )

    model = SARSModel(
        args,
        qwen_tokenizer,
        neg_token_id,
        pos_token_id
    )

    training_args = TrainingArguments(
        output_dir=output_dir,

        seed=SEED,
        data_seed=SEED,

        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,

        num_train_epochs=args.epochs,

        warmup_ratio=0.03,
        lr_scheduler_type="cosine",

        bf16=True,
        gradient_checkpointing=True,
        max_grad_norm=1.0,

        logging_steps=10,

        # EATLM fold 的 valid/test 用于评估和选 best checkpoint
        eval_strategy="steps",
        eval_steps=50,

        save_strategy="steps",
        save_steps=50,
        save_total_limit=3,

        load_best_model_at_end=True,
        metric_for_best_model="eval_auc",
        greater_is_better=True,

        label_names=["labels"],

        remove_unused_columns=False,
        report_to="none",

        ddp_find_unused_parameters=False,

        save_safetensors=False,
        save_only_model=True,

        dataloader_num_workers=4,
        dataloader_pin_memory=True,
    )

    trainer = SARSTrainer(
        model=model,
        args=training_args,

        train_dataset=train_dataset,
        eval_dataset=test_dataset,

        data_collator=collator,
        compute_metrics=compute_metrics,

        projector_lr=args.projector_lr,
        esm_lr=args.esm_lr,
        qwen_lr=args.qwen_lr,
        weight_decay=args.weight_decay,
    )

    trainer.train()

    trainer.accelerator.wait_for_everyone()

    if trainer.is_world_process_zero():
        print("\nBest checkpoint:")
        print(
            trainer.state.best_model_checkpoint
        )

        print(
            f"Best eval AUC: "
            f"{trainer.state.best_metric}"
        )

        os.makedirs(
            output_dir,
            exist_ok=True
        )

        final_path = os.path.join(
            output_dir,
            "pytorch_model.bin"
        )

        torch.save(
            trainer.model.state_dict(),
            final_path
        )

        # 只保留最终模型
        for name in os.listdir(
            output_dir
        ):
            path = os.path.join(
                output_dir,
                name
            )

            if (
                name.startswith("checkpoint-")
                and os.path.isdir(path)
            ):
                shutil.rmtree(path)

        print(
            f"\nSaved final best model:\n"
            f"{final_path}"
        )

    trainer.accelerator.wait_for_everyone()

    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()