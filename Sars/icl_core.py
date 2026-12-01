#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Core Same-Run ICL implementation for SARS-CoV-2 status prediction.

Provides the model, dataset, collator, tokenization, and inference utilities
used by the final K=2 Same-Run context pipeline.

Peer sequences are unlabeled context; supervision is applied only to the
query label.
"""

from __future__ import annotations

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import gc
import json
import random
import shutil
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from datasets import load_from_disk
from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed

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

# Historical module name/path retained only for checkpoint compatibility.
from reference import SARSModel as Task4PureModel


SEED = 888
ATTN_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj")


# =============================================================================
# 1. Arguments
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Task4 unlabeled repertoire-context Qwen ICL feasibility v1"
    )

    p.add_argument("--outer_fold", type=int, default=1)
    p.add_argument(
        "--crossfit_fold",
        type=int,
        default=1,
        help="0..4 = one development block; -1 = all five blocks.",
    )
    p.add_argument("--k_values", type=str, default="1,2,4")

    p.add_argument(
        "--qwen_path",
        type=str,
        default="/HARD-DRIVE/GPJ/drugDiscovery/LLMModels/Qwen3-0.6B",
    )
    p.add_argument(
        "--esm_path",
        type=str,
        default="/HARD-DRIVE/GPJ/drugDiscovery/LLMModels/esm2_t33_650M_UR50D",
    )
    p.add_argument(
        "--mlp_ckpt",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/trained_models/pretrained/"
            "stage1_projector_weights.pt"
        ),
    )

    p.add_argument(
        "--nested_train_data_root",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/QAS/"
            "task4_residual_diag_v1_nested_train_data"
        ),
    )
    p.add_argument(
        "--nested_oof_data_root",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/QAS/"
            "task4_residual_diag_v1_nested_oof_data"
        ),
    )
    p.add_argument(
        "--nested_model_root",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/trained_models/"
            "task4_residual_diag_v1_nested_oof"
        ),
    )
    p.add_argument(
        "--nested_result_root",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/results/"
            "task4_residual_diag_v1_nested_oof"
        ),
    )

    p.add_argument(
        "--output_root",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/results/"
            "task4_repertoire_context_icl_feasibility_v1_seed888"
        ),
    )
    p.add_argument(
        "--model_output_root",
        type=str,
        default=(
            "/HARD-DRIVE/GPJ/drugDiscovery/sars/trained_models/"
            "task4_repertoire_context_icl_feasibility_v1_seed888"
        ),
    )

    # Same common eligibility as the previous K=1/2/4/8 sparse-context audit:
    # Kmax=8 required at least 9 sequences per Run. Keeping 9 here ensures the
    # ICL evaluation is on the same kind of well-sampled repertoires.
    p.add_argument("--min_run_size", type=int, default=9)

    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--eval_batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--epochs", type=float, default=5.0)
    p.add_argument("--qwen_lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--num_workers", type=int, default=4)

    p.add_argument("--oof_context_repeats", type=int, default=20)
    p.add_argument("--oof_infer_batch_size", type=int, default=8)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--overwrite", action="store_true")

    # Historical SARSModel constructor compatibility.  Its LoRA hyperparameters
    # are defined by the original implementation; these fields specify strategy.
    p.add_argument("--esm_strategy", type=str, default="lora")
    p.add_argument("--qwen_strategy", type=str, default="lora")
    p.add_argument("--projector_lr", type=float, default=1e-4)
    p.add_argument("--esm_lr", type=float, default=5e-5)

    return p.parse_args()


def parse_k_values(x):
    vals = sorted(set(int(v.strip()) for v in str(x).split(",") if v.strip()))
    if not vals or any(v <= 0 for v in vals):
        raise ValueError("--k_values must contain positive integers.")
    return vals


# =============================================================================
# 2. Utilities / metrics
# =============================================================================

def set_all_seeds(seed=SEED):
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    set_seed(int(seed))


def dump_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=True)


def sigmoid_np(z):
    z = np.asarray(z, dtype=np.float64)
    z = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def youden_threshold(y, p):
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    fpr, tpr, th = roc_curve(y, p)
    good = np.isfinite(th)
    fpr, tpr, th = fpr[good], tpr[good], th[good]
    if len(th) == 0:
        return 0.5
    return float(th[int(np.argmax(tpr - fpr))])


def full_metrics(y, z):
    y = np.asarray(y, dtype=np.int64)
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    if len(np.unique(y)) != 2:
        raise RuntimeError("Both classes are required for metrics.")

    p = sigmoid_np(z)
    thr = youden_threshold(y, p)
    pred = (p >= thr).astype(np.int64)

    return {
        "AUC": float(roc_auc_score(y, z)),
        "PR_AUC": float(average_precision_score(y, z)),
        "YoudenThreshold": float(thr),
        "MCC_Youden": float(matthews_corrcoef(y, pred)),
        "F1_Youden": float(f1_score(y, pred, zero_division=0)),
        "Accuracy_Youden": float(accuracy_score(y, pred)),
        "Precision_Youden": float(precision_score(y, pred, zero_division=0)),
        "Recall_Youden": float(recall_score(y, pred, zero_division=0)),
    }


def compute_metrics(eval_preds):
    z = eval_preds.predictions
    y = eval_preds.label_ids
    if isinstance(z, (tuple, list)):
        z = z[0]
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    return {
        "auc": float(roc_auc_score(y, z)),
        "pr_auc": float(average_precision_score(y, z)),
    }


# =============================================================================
# 3. Existing artifact paths
# =============================================================================

def nested_train_path(args, cf):
    return Path(args.nested_train_data_root) / f"outer_{args.outer_fold}" / f"fold_{cf}"


def nested_oof_path(args, cf):
    return Path(args.nested_oof_data_root) / f"outer_{args.outer_fold}" / f"fold_{cf}"


def pure_checkpoint_path(args, cf):
    return (
        Path(args.nested_model_root)
        / f"outer_{args.outer_fold}"
        / f"fold_{cf}"
        / f"pure_sft_sars_fold{cf}"
        / "pytorch_model.bin"
    )


def pure_oof_prediction_path(args, cf):
    return (
        Path(args.nested_result_root)
        / f"outer_{args.outer_fold}"
        / f"fold_{cf}"
        / "sequence_predictions.csv"
    )


# =============================================================================
# 4. Tokenizers / strict Pure-SFT loading
# =============================================================================

def get_tokenizers(args):
    qtok = AutoTokenizer.from_pretrained(args.qwen_path, trust_remote_code=True)
    if qtok.pad_token is None:
        qtok.pad_token = qtok.eos_token
    etok = AutoTokenizer.from_pretrained(args.esm_path)

    zero = qtok.encode("0", add_special_tokens=False)
    one = qtok.encode("1", add_special_tokens=False)
    if len(zero) != 1 or len(one) != 1:
        raise RuntimeError("Native Qwen tokens '0' and '1' must each be one token.")

    return qtok, etok, int(zero[0]), int(one[0])


def strip_module_prefix(state):
    if isinstance(state, dict) and state and all(str(k).startswith("module.") for k in state):
        return {str(k)[len("module."):]: v for k, v in state.items()}
    return state


def load_clean_nested_pure(args, cf, qtok, neg_id, pos_id):
    path = pure_checkpoint_path(args, cf)
    if not path.exists():
        raise FileNotFoundError(
            f"Nested Pure-SFT checkpoint is missing:\n{path}\n\n"
            "This ICL audit must start from the clean nested model that never saw "
            "the OOF Runs. Do not substitute an outer model."
        )

    model = Task4PureModel(args, qtok, neg_id, pos_id)
    state = torch.load(path, map_location="cpu", weights_only=False)
    state = strip_module_prefix(state)
    model.load_state_dict(state, strict=True)

    print(f"Strictly loaded nested Pure-SFT initializer:\n  {path}")
    return model


# =============================================================================
# 5. Episodic same-Run / different-Run datasets
# =============================================================================

class RepertoireEpisodeDataset(Dataset):
    """One item = K context sequences followed by one query sequence."""

    def __init__(
        self,
        raw_ds,
        K,
        min_run_size,
        mode,
        train_mode,
        seed,
        context_repeat=0,
    ):
        super().__init__()
        self.raw = raw_ds
        self.K = int(K)
        self.min_run_size = int(min_run_size)
        self.mode = str(mode)
        self.train_mode = bool(train_mode)
        self.seed = int(seed)
        self.context_repeat = int(context_repeat)

        if self.mode not in {"same", "different"}:
            raise ValueError(f"Unknown context mode: {self.mode}")

        req = {"sample_id", "Run", "sequence", "label"}
        missing = req - set(raw_ds.column_names)
        if missing:
            raise RuntimeError(f"Dataset missing fields: {sorted(missing)}")

        runs = np.asarray([str(x) for x in raw_ds["Run"]], dtype=object)
        labels = np.asarray(raw_ds["label"], dtype=np.int64)

        rt = defaultdict(list)
        ry = {}
        for i, (r, y) in enumerate(zip(runs, labels)):
            rt[str(r)].append(int(i))
            if str(r) in ry and ry[str(r)] != int(y):
                raise RuntimeError(f"Run {r} has inconsistent labels.")
            ry[str(r)] = int(y)

        self.run_to_indices = {r: np.asarray(v, dtype=np.int64) for r, v in rt.items()}
        self.run_to_label = ry
        self.runs = runs

        needed = max(self.min_run_size, self.K + 1)
        self.eligible_runs = sorted(r for r, idx in self.run_to_indices.items() if len(idx) >= needed)
        eligible = set(self.eligible_runs)

        if len(self.eligible_runs) < 2:
            raise RuntimeError(f"Need >=2 eligible Runs with >= {needed} sequences.")

        self.query_indices = np.asarray(
            [i for i, r in enumerate(runs.tolist()) if str(r) in eligible],
            dtype=np.int64,
        )

        qy = labels[self.query_indices]
        if len(np.unique(qy)) != 2:
            raise RuntimeError("Eligible query set must contain both labels.")

    def __len__(self):
        return int(len(self.query_indices))

    def _rng(self, item_idx):
        if self.train_mode:
            seed = (
                int(torch.initial_seed())
                + self.seed
                + 104729 * int(item_idx)
            ) % (2**63 - 1)
        else:
            seed = (
                self.seed
                + 1000003 * self.context_repeat
                + 104729 * int(item_idx)
            ) % (2**63 - 1)
        return np.random.default_rng(seed)

    def __getitem__(self, item_idx):
        qidx = int(self.query_indices[int(item_idx)])
        q = self.raw[qidx]
        qrun = str(q["Run"])
        rng = self._rng(item_idx)

        if self.mode == "same":
            candidates = self.run_to_indices[qrun]
            candidates = candidates[candidates != qidx]
            if len(candidates) < self.K:
                raise RuntimeError(f"Run {qrun}: fewer than K query-excluded peers.")
            peer_idx = rng.choice(candidates, size=self.K, replace=False).astype(np.int64)
            donor_run = qrun
        else:
            donor_candidates = [r for r in self.eligible_runs if r != qrun]
            # Deliberately do NOT use query label for donor selection.
            donor_run = str(rng.choice(np.asarray(donor_candidates, dtype=object)))
            donor_idx = self.run_to_indices[donor_run]
            peer_idx = rng.choice(donor_idx, size=self.K, replace=False).astype(np.int64)

        peer_sequences = [str(self.raw[int(i)]["sequence"]) for i in peer_idx.tolist()]
        peer_ids = [int(self.raw[int(i)]["sample_id"]) for i in peer_idx.tolist()]

        return {
            "sequences": peer_sequences + [str(q["sequence"])],
            "labels": int(q["label"]),
            "query_sample_id": int(q["sample_id"]),
            "query_run": qrun,
            "donor_run": donor_run,
            "peer_sample_ids": peer_ids,
            "context_repeat": int(self.context_repeat),
        }


class RepertoireEpisodeCollator:
    def __init__(self, esm_tokenizer, include_metadata=False):
        self.tok = esm_tokenizer
        self.include_metadata = bool(include_metadata)

    def __call__(self, batch):
        if not batch:
            raise RuntimeError("Empty batch.")

        S = len(batch[0]["sequences"])
        if any(len(x["sequences"]) != S for x in batch):
            raise RuntimeError("Unequal episode sizes in one batch.")

        flat = [s for x in batch for s in x["sequences"]]
        enc = self.tok(flat, padding=True, truncation=False, return_tensors="pt")
        B, L = len(batch), enc["input_ids"].shape[1]

        out = {
            "esm_input_ids": enc["input_ids"].view(B, S, L),
            "esm_attention_mask": enc["attention_mask"].view(B, S, L),
            "labels": torch.tensor([int(x["labels"]) for x in batch], dtype=torch.long),
        }

        if self.include_metadata:
            out["query_sample_id"] = np.asarray([int(x["query_sample_id"]) for x in batch], dtype=np.int64)
            out["query_run"] = [str(x["query_run"]) for x in batch]
            out["donor_run"] = [str(x["donor_run"]) for x in batch]
            out["peer_sample_ids"] = [[int(v) for v in x["peer_sample_ids"]] for x in batch]
            out["context_repeat"] = np.asarray([int(x["context_repeat"]) for x in batch], dtype=np.int64)

        return out


# =============================================================================
# 6. Repertoire-context Qwen wrapper
# =============================================================================

class RepertoireContextICLModel(nn.Module):
    def __init__(self, pure_model, qtok, neg_id, pos_id, K):
        super().__init__()
        self.K = int(K)
        self.neg_token_id = int(neg_id)
        self.pos_token_id = int(pos_id)

        # Reuse exact adapted Pure-SFT modules.
        self.esm = pure_model.esm
        self.projector = pure_model.projector
        self.qwen = pure_model.qwen

        if hasattr(self.qwen, "config"):
            self.qwen.config.use_cache = False
        if hasattr(self.esm, "config"):
            self.esm.config.use_cache = False

        self._build_prompt_buffers(qtok)
        self._freeze_and_open_attention_lora()

    def _reg_ids(self, name, ids):
        self.register_buffer(name, torch.tensor(ids, dtype=torch.long), persistent=False)

    def _build_prompt_buffers(self, tok):
        im_start = tok.convert_tokens_to_ids("<|im_start|>")
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        if im_start is None or im_end is None or im_start < 0 or im_end < 0:
            raise RuntimeError("Qwen ChatML special tokens are unavailable.")

        user = tok.encode("user", add_special_tokens=False)
        assistant = tok.encode("assistant", add_special_tokens=False)
        nl = tok.encode("\n", add_special_tokens=False)

        intro = (
            f"You are given {self.K} unlabeled context sequence"
            + ("s" if self.K != 1 else "")
            + " from the same repertoire/profile as the query. "
              "Use the shared repertoire context together with the query sequence "
              "to predict the query class.\n"
        )

        self._reg_ids(
            "prefix_ids",
            [im_start] + user + nl + tok.encode(intro, add_special_tokens=False),
        )

        for j in range(self.K):
            self._reg_ids(
                f"context_marker_{j}_ids",
                tok.encode(f"\nUnlabeled context sequence {j + 1}:\n", add_special_tokens=False),
            )

        self._reg_ids(
            "query_marker_ids",
            tok.encode("\nQuery sequence:\n", add_special_tokens=False),
        )

        suffix = (
            tok.encode(
                "\nPredict the class of the query sequence. Return only the class token 0 or 1.",
                add_special_tokens=False,
            )
            + [im_end]
            + nl
            + [im_start]
            + assistant
            + nl
        )
        self._reg_ids("suffix_ids", suffix)

    def _freeze_and_open_attention_lora(self):
        for p in self.parameters():
            p.requires_grad = False

        opened = []
        for name, p in self.qwen.named_parameters():
            lname = name.lower()
            is_ab = ("lora_a" in lname or "lora_b" in lname)
            is_attn = any(x in lname for x in ATTN_NAMES)
            if is_ab and is_attn:
                p.requires_grad = True
                opened.append(name)

        if not opened:
            raise RuntimeError(
                "No Qwen attention LoRA A/B parameters were found. "
                "The local sft_sars_clean_seed888.py/checkpoint architecture may differ."
            )

        self.opened_trainable_names = opened
        n = sum(p.numel() for p in self.parameters() if p.requires_grad)

        print("\nRepertoire-Context ICL trainability")
        print("-" * 88)
        print("Frozen : adapted ESM + ESM LoRA")
        print("Frozen : projector")
        print("Frozen : Qwen base / embeddings / lm_head / MLP LoRA")
        print("Train  : Qwen q/k/v/o LoRA A/B only")
        print(f"Opened tensors       : {len(opened)}")
        print(f"Trainable parameters : {n:,}")
        print("-" * 88)

    def _qwen_body(self):
        causal_lm = self.qwen.get_base_model() if hasattr(self.qwen, "get_base_model") else self.qwen
        if not hasattr(causal_lm, "model"):
            raise RuntimeError(f"Unexpected Qwen causal-LM structure: {type(causal_lm)}")
        return causal_lm.model

    @staticmethod
    def _embed_ids(ids, embed):
        return embed(ids.to(embed.weight.device))

    @staticmethod
    def _valid_block(projected, mask):
        n = int(mask.sum().item())
        if n <= 0:
            raise RuntimeError("Empty ESM block.")
        return projected[:n]

    def forward(self, esm_input_ids, esm_attention_mask, labels=None):
        if esm_input_ids.ndim != 3:
            raise ValueError(f"Expected [B,K+1,L], got {tuple(esm_input_ids.shape)}")

        B, S, L = esm_input_ids.shape
        if S != self.K + 1:
            raise ValueError(f"Expected S={self.K + 1}, got {S}")

        flat_ids = esm_input_ids.reshape(B * S, L)
        flat_mask = esm_attention_mask.reshape(B * S, L)

        # Frozen biological branch.  Do not waste activation memory on gradients.
        with torch.no_grad():
            feats = self.esm(
                input_ids=flat_ids,
                attention_mask=flat_mask,
            ).last_hidden_state
            projected = self.projector(feats)

        H = projected.shape[-1]
        projected = projected.reshape(B, S, L, H)

        embed = self.qwen.get_input_embeddings()
        qdtype = embed.weight.dtype
        projected = projected.to(qdtype)

        prefix = self._embed_ids(self.prefix_ids, embed)
        qmark = self._embed_ids(self.query_marker_ids, embed)
        suffix = self._embed_ids(self.suffix_ids, embed)
        cmarks = [
            self._embed_ids(getattr(self, f"context_marker_{j}_ids"), embed)
            for j in range(self.K)
        ]

        packed = []
        lengths = []

        for b in range(B):
            chunks = [prefix]
            for j in range(self.K):
                chunks.append(cmarks[j])
                chunks.append(
                    self._valid_block(
                        projected[b, j],
                        esm_attention_mask[b, j],
                    )
                )

            chunks.append(qmark)
            chunks.append(
                self._valid_block(
                    projected[b, self.K],
                    esm_attention_mask[b, self.K],
                )
            )
            chunks.append(suffix)

            x = torch.cat(chunks, dim=0)
            packed.append(x)
            lengths.append(int(x.shape[0]))

        max_len = max(lengths)
        inputs_embeds = torch.zeros(
            (B, max_len, H),
            dtype=qdtype,
            device=embed.weight.device,
        )
        attention_mask = torch.zeros(
            (B, max_len),
            dtype=torch.long,
            device=embed.weight.device,
        )

        for b, x in enumerate(packed):
            n = x.shape[0]
            inputs_embeds[b, :n] = x
            attention_mask[b, :n] = 1

        position_ids = attention_mask.cumsum(dim=-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 0)

        out = self._qwen_body()(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
            return_dict=True,
        )

        row = torch.arange(B, device=out.last_hidden_state.device)
        last_pos = torch.tensor([n - 1 for n in lengths], dtype=torch.long, device=row.device)
        pred_hidden = out.last_hidden_state[row, last_pos]

        vocab_logits = self.qwen.get_output_embeddings()(pred_hidden)
        binary_logit = (
            vocab_logits[:, self.pos_token_id]
            - vocab_logits[:, self.neg_token_id]
        )

        loss = None
        if labels is not None:
            loss = F.binary_cross_entropy_with_logits(
                binary_logit.float(),
                labels.float(),
            )

        return {"loss": loss, "logits": binary_logit.unsqueeze(-1)}


# =============================================================================
# 7. Compact Trainer
# =============================================================================

class CompactICLTrainer(Trainer):
    """Save only trainable Qwen attention-LoRA deltas."""

    def _save(self, output_dir=None, state_dict=None):
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)

        model = self.accelerator.unwrap_model(self.model)
        trainable = {n for n, p in model.named_parameters() if p.requires_grad}
        full = model.state_dict()
        compact = {
            k: v.detach().cpu()
            for k, v in full.items()
            if k in trainable
        }
        if not compact:
            raise RuntimeError("Compact checkpoint would be empty.")

        if self.args.should_save:
            torch.save(compact, os.path.join(output_dir, "pytorch_model.bin"))
            dump_json(
                {
                    "num_trainable_tensors": len(compact),
                    "trainable_names": sorted(trainable),
                },
                Path(output_dir) / "trainable_state_info.json",
            )

    def _load_best_model(self):
        # HF's normal loader expects a full model.  This experiment stores a
        # trainable-only delta, so restore it explicitly with strict=False.
        if self.state.best_model_checkpoint is None:
            return

        path = Path(self.state.best_model_checkpoint) / "pytorch_model.bin"
        if not path.exists():
            raise FileNotFoundError(path)

        state = torch.load(path, map_location="cpu", weights_only=False)
        model = self.accelerator.unwrap_model(self.model)
        incompatible = model.load_state_dict(state, strict=False)
        if incompatible.unexpected_keys:
            raise RuntimeError(
                "Unexpected keys restoring compact best checkpoint: "
                f"{incompatible.unexpected_keys[:20]}"
            )
        print(f"Restored compact best checkpoint:\n  {path}")


# =============================================================================
# 8. Honest Pure-SFT OOF predictions + repeated ICL inference
# =============================================================================

def load_pure_oof_predictions(args, cf, oof_raw):
    path = pure_oof_prediction_path(args, cf)
    if not path.exists():
        raise FileNotFoundError(f"Nested OOF predictions missing:\n{path}")

    df = pd.read_csv(path)
    req = {"sample_id", "Run", "sequence", "label", "logit", "probability"}
    missing = req - set(df.columns)
    if missing:
        raise RuntimeError(f"{path} missing columns: {sorted(missing)}")

    raw_ids = np.asarray(oof_raw["sample_id"], dtype=np.int64)
    got_ids = df["sample_id"].to_numpy(np.int64)
    if not np.array_equal(raw_ids, got_ids):
        raise RuntimeError("Nested OOF prediction sample_id/order mismatch.")

    raw_runs = np.asarray([str(x) for x in oof_raw["Run"]], dtype=object)
    got_runs = df["Run"].astype(str).to_numpy(object)
    if not np.array_equal(raw_runs, got_runs):
        raise RuntimeError("Nested OOF prediction Run mismatch.")

    z = df["logit"].to_numpy(np.float64)
    p = df["probability"].to_numpy(np.float64)
    d = float(np.max(np.abs(sigmoid_np(z) - p)))
    if d > 1e-5:
        raise RuntimeError(f"Pure OOF sigmoid/logit mismatch: {d}")

    return df


@torch.inference_mode()
def infer_episode_dataset(
    model,
    dataset,
    collator,
    batch_size,
    device,
    pure_logit_by_id,
    num_workers,
):
    loader = DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=True,
        collate_fn=collator,
    )

    rows = []
    model.eval()

    for batch in loader:
        qids = batch.pop("query_sample_id")
        qruns = batch.pop("query_run")
        druns = batch.pop("donor_run")
        peer_ids = batch.pop("peer_sample_ids")
        reps = batch.pop("context_repeat")

        y_cpu = batch["labels"].cpu().numpy().astype(np.int64)
        x = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        z_model = model(**x)["logits"].detach().float().cpu().numpy().reshape(-1)

        for i in range(len(z_model)):
            qid = int(qids[i])
            peers = [int(v) for v in peer_ids[i]]
            zq = float(pure_logit_by_id[qid])
            zp = np.asarray([float(pure_logit_by_id[p]) for p in peers], dtype=np.float64)

            rows.append({
                "sample_id": qid,
                "Run": str(qruns[i]),
                "donor_Run": str(druns[i]),
                "label": int(y_cpu[i]),
                "context_repeat": int(reps[i]),
                "model_logit": float(z_model[i]),
                "pure_logit": zq,
                "arithmetic_logit": float((zq + float(zp.sum())) / float(len(peers) + 1)),
                "context_only_logit": float(zp.mean()),
                "peer_sample_ids": ",".join(str(v) for v in peers),
            })

    return pd.DataFrame(rows)


def aggregate_repeats(df):
    check = df.groupby("sample_id").agg(
        label_n=("label", "nunique"),
        run_n=("Run", "nunique"),
    )
    if not (check["label_n"] == 1).all() or not (check["run_n"] == 1).all():
        raise RuntimeError("Repeated context episode alignment failure.")

    return (
        df.groupby("sample_id", as_index=False)
        .agg(
            Run=("Run", "first"),
            label=("label", "first"),
            pure_logit=("pure_logit", "first"),
            model_logit=("model_logit", "mean"),
            arithmetic_logit=("arithmetic_logit", "mean"),
            context_only_logit=("context_only_logit", "mean"),
            n_context_repeats=("context_repeat", "nunique"),
        )
    )


# =============================================================================
# 9. One CF x one K experiment
# =============================================================================

def run_eligibility(raw_ds, K, min_run_size):
    runs = np.asarray([str(x) for x in raw_ds["Run"]], dtype=object)
    y = np.asarray(raw_ds["label"], dtype=np.int64)
    rows = []
    for run in sorted(np.unique(runs).tolist()):
        idx = np.flatnonzero(runs == run)
        ys = np.unique(y[idx])
        if len(ys) != 1:
            raise RuntimeError(f"Run {run} has inconsistent labels.")
        rows.append({
            "Run": str(run),
            "label": int(ys[0]),
            "n_sequences": int(len(idx)),
            "eligible": bool(len(idx) >= max(int(min_run_size), int(K) + 1)),
        })
    return pd.DataFrame(rows)


def train_one(args, cf, K, qtok, etok, neg_id, pos_id):
    set_all_seeds(SEED + 1000 * int(cf) + int(K))

    train_path = nested_train_path(args, cf)
    oof_path = nested_oof_path(args, cf)
    if not train_path.exists():
        raise FileNotFoundError(train_path)
    if not oof_path.exists():
        raise FileNotFoundError(oof_path)

    train_dd = load_from_disk(str(train_path))
    oof_dd = load_from_disk(str(oof_path))
    inner_train = train_dd["train"]
    inner_valid = train_dd["test"]
    oof_raw = oof_dd["test"]

    result_dir = (
        Path(args.output_root)
        / f"outer_{args.outer_fold}"
        / f"cf_{cf}"
        / f"K_{K}"
    )
    model_dir = (
        Path(args.model_output_root)
        / f"outer_{args.outer_fold}"
        / f"cf_{cf}"
        / f"K_{K}"
    )
    summary_path = result_dir / "summary.json"

    if summary_path.exists() and not args.overwrite:
        print(f"[SKIP] already complete: {summary_path}")
        return json.loads(summary_path.read_text(encoding="utf-8"))

    if args.overwrite:
        for d in (result_dir, model_dir):
            if d.exists():
                shutil.rmtree(d)

    result_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 132)
    print(f"REPERTOIRE-CONTEXT ICL | outer={args.outer_fold} cf={cf} K={K}")
    print("=" * 132)
    print("OUTER TEST    : NEVER READ")
    print(f"inner TRAIN   : {len(inner_train)}")
    print(f"inner VALID   : {len(inner_valid)}")
    print(f"untouched OOF : {len(oof_raw)}")

    audits = {}
    for name, raw in (("inner_train", inner_train), ("inner_valid", inner_valid), ("oof", oof_raw)):
        a = run_eligibility(raw, K, args.min_run_size)
        a.to_csv(result_dir / f"{name}_run_eligibility.csv", index=False)
        audits[name] = {
            "n_runs": int(len(a)),
            "n_eligible_runs": int(a["eligible"].sum()),
            "n_eligible_negative_runs": int((a["eligible"] & (a["label"] == 0)).sum()),
            "n_eligible_positive_runs": int((a["eligible"] & (a["label"] == 1)).sum()),
        }

    print("Eligible Runs : " + ", ".join(f"{k}={v['n_eligible_runs']}/{v['n_runs']}" for k, v in audits.items()))

    train_ds = RepertoireEpisodeDataset(
        inner_train, K, args.min_run_size, "same", True,
        seed=SEED + 10000 * cf + K,
    )
    valid_ds = RepertoireEpisodeDataset(
        inner_valid, K, args.min_run_size, "same", False,
        seed=SEED + 20000 * cf + K,
        context_repeat=0,
    )
    collator = RepertoireEpisodeCollator(etok, include_metadata=False)

    pure = load_clean_nested_pure(args, cf, qtok, neg_id, pos_id)
    model = RepertoireContextICLModel(pure, qtok, neg_id, pos_id, K)
    del pure
    gc.collect()

    targs = TrainingArguments(
        output_dir=str(model_dir),
        seed=SEED,
        data_seed=SEED,
        per_device_train_batch_size=int(args.batch_size),
        per_device_eval_batch_size=int(args.eval_batch_size),
        gradient_accumulation_steps=int(args.grad_accum),
        num_train_epochs=float(args.epochs),
        learning_rate=float(args.qwen_lr),
        weight_decay=float(args.weight_decay),
        warmup_ratio=float(args.warmup_ratio),
        lr_scheduler_type="cosine",
        bf16=True,
        gradient_checkpointing=False,
        max_grad_norm=1.0,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_auc",
        greater_is_better=True,
        label_names=["labels"],
        remove_unused_columns=False,
        report_to="none",
        ddp_find_unused_parameters=False,
        save_safetensors=False,
        save_only_model=False,
        dataloader_num_workers=int(args.num_workers),
        dataloader_pin_memory=True,
    )

    trainer = CompactICLTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    final_valid = trainer.evaluate(eval_dataset=valid_ds, metric_key_prefix="inner_valid")
    model = trainer.accelerator.unwrap_model(trainer.model)

    # Save final best trainable delta.
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    full_state = model.state_dict()
    best_delta = {k: v.detach().cpu() for k, v in full_state.items() if k in trainable}
    torch.save(best_delta, model_dir / "best_context_delta.bin")

    # ----------------------------- OOF evaluation -----------------------------
    pure_df = load_pure_oof_predictions(args, cf, oof_raw)
    pure_logit_by_id = {
        int(r.sample_id): float(r.logit)
        for r in pure_df.itertuples()
    }

    device = torch.device(args.device)
    model.to(device)
    model.eval()
    meta_collator = RepertoireEpisodeCollator(etok, include_metadata=True)

    same_frames = []
    diff_frames = []

    for rep in range(int(args.oof_context_repeats)):
        same_ds = RepertoireEpisodeDataset(
            oof_raw, K, args.min_run_size, "same", False,
            seed=SEED + 30000 * cf + 100 * K,
            context_repeat=rep,
        )
        diff_ds = RepertoireEpisodeDataset(
            oof_raw, K, args.min_run_size, "different", False,
            seed=SEED + 40000 * cf + 100 * K,
            context_repeat=rep,
        )

        same_frames.append(
            infer_episode_dataset(
                model, same_ds, meta_collator,
                args.oof_infer_batch_size, device,
                pure_logit_by_id, args.num_workers,
            )
        )
        diff_frames.append(
            infer_episode_dataset(
                model, diff_ds, meta_collator,
                args.oof_infer_batch_size, device,
                pure_logit_by_id, args.num_workers,
            )
        )
        print(f"OOF context repeat {rep + 1}/{args.oof_context_repeats}")

    same_episode = pd.concat(same_frames, ignore_index=True)
    diff_episode = pd.concat(diff_frames, ignore_index=True)

    same_episode.to_csv(
        result_dir / "oof_same_run_episode_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    diff_episode.to_csv(
        result_dir / "oof_different_run_control_episode_predictions.csv.gz",
        index=False,
        compression="gzip",
    )

    same = aggregate_repeats(same_episode)
    diff = aggregate_repeats(diff_episode)
    common = sorted(set(same["sample_id"].tolist()) & set(diff["sample_id"].tolist()))
    same = same.set_index("sample_id", drop=False).loc[common].reset_index(drop=True)
    diff = diff.set_index("sample_id", drop=False).loc[common].reset_index(drop=True)

    if not np.array_equal(same["label"].to_numpy(np.int64), diff["label"].to_numpy(np.int64)):
        raise RuntimeError("Same/different OOF label alignment failed.")

    y = same["label"].to_numpy(np.int64)
    metrics = {
        "PureSFT": full_metrics(y, same["pure_logit"].to_numpy(np.float64)),
        "ArithmeticSameRun": full_metrics(y, same["arithmetic_logit"].to_numpy(np.float64)),
        "ContextOnlyArithmetic": full_metrics(y, same["context_only_logit"].to_numpy(np.float64)),
        "RepertoireICL_SameRun": full_metrics(y, same["model_logit"].to_numpy(np.float64)),
        "RepertoireICL_DifferentRunControl": full_metrics(y, diff["model_logit"].to_numpy(np.float64)),
    }

    merged = same[
        [
            "sample_id", "Run", "label", "pure_logit", "arithmetic_logit",
            "context_only_logit", "model_logit", "n_context_repeats",
        ]
    ].rename(columns={"model_logit": "icl_same_run_logit"})
    merged["icl_different_run_logit"] = diff["model_logit"].to_numpy(np.float64)
    merged.to_csv(result_dir / "oof_query_aggregated_predictions.csv", index=False)

    pure_auc = metrics["PureSFT"]["AUC"]
    arithmetic_auc = metrics["ArithmeticSameRun"]["AUC"]
    same_auc = metrics["RepertoireICL_SameRun"]["AUC"]
    diff_auc = metrics["RepertoireICL_DifferentRunControl"]["AUC"]

    summary = {
        "experiment": "Task4 Repertoire-Context ICL Feasibility v1",
        "outer_fold": int(args.outer_fold),
        "crossfit_fold": int(cf),
        "K": int(K),
        "outer_test_read": False,
        "context_labels_used": False,
        "scope": "sparse same-repertoire-context protocol; NOT original sequence-only benchmark",
        "initializer": str(pure_checkpoint_path(args, cf)),
        "trainability": "Qwen attention LoRA A/B only; ESM/projector/Qwen base/head frozen",
        "eligibility": audits,
        "training": {
            "epochs": float(args.epochs),
            "batch_size": int(args.batch_size),
            "grad_accum": int(args.grad_accum),
            "qwen_lr": float(args.qwen_lr),
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "best_inner_valid_auc": None if trainer.state.best_metric is None else float(trainer.state.best_metric),
            "final_inner_valid_metrics": {
                k: float(v) if isinstance(v, (float, int, np.floating, np.integer)) else v
                for k, v in final_valid.items()
            },
        },
        "oof_context_repeats": int(args.oof_context_repeats),
        "oof_metrics": metrics,
        "oof_deltas": {
            "Arithmetic_minus_Pure_AUC": float(arithmetic_auc - pure_auc),
            "ICL_same_minus_Pure_AUC": float(same_auc - pure_auc),
            "ICL_same_minus_Arithmetic_AUC": float(same_auc - arithmetic_auc),
            "ICL_same_minus_ICL_diff_AUC": float(same_auc - diff_auc),
            "ICL_same_minus_Pure_PR": float(
                metrics["RepertoireICL_SameRun"]["PR_AUC"]
                - metrics["PureSFT"]["PR_AUC"]
            ),
            "ICL_same_minus_Arithmetic_PR": float(
                metrics["RepertoireICL_SameRun"]["PR_AUC"]
                - metrics["ArithmeticSameRun"]["PR_AUC"]
            ),
        },
        "interpretive_flags": {
            "qwen_uses_context": bool(same_auc > pure_auc and same_auc > diff_auc),
            "qwen_beats_arithmetic": bool(same_auc > arithmetic_auc),
        },
    }
    dump_json(summary, summary_path)

    print("\n" + "-" * 132)
    print(f"OOF PRIMARY RESULTS | cf={cf} K={K}")
    print("-" * 132)
    print(f"Pure-SFT                AUC={pure_auc:.6f} PR={metrics['PureSFT']['PR_AUC']:.6f}")
    print(
        f"Arithmetic same-Run     AUC={arithmetic_auc:.6f} "
        f"PR={metrics['ArithmeticSameRun']['PR_AUC']:.6f} | "
        f"dPure={arithmetic_auc - pure_auc:+.6f}"
    )
    print(
        f"Context-only arithmetic AUC={metrics['ContextOnlyArithmetic']['AUC']:.6f} "
        f"PR={metrics['ContextOnlyArithmetic']['PR_AUC']:.6f}"
    )
    print(
        f"Qwen ICL same-Run       AUC={same_auc:.6f} "
        f"PR={metrics['RepertoireICL_SameRun']['PR_AUC']:.6f} | "
        f"dPure={same_auc - pure_auc:+.6f}"
    )
    print(
        f"Qwen ICL different-Run  AUC={diff_auc:.6f} "
        f"PR={metrics['RepertoireICL_DifferentRunControl']['PR_AUC']:.6f}"
    )
    print(f"ICL same - Arithmetic   {same_auc - arithmetic_auc:+.6f}")
    print(f"ICL same - ICL diff     {same_auc - diff_auc:+.6f}")
    print(f"Qwen uses context?       {summary['interpretive_flags']['qwen_uses_context']}")
    print(f"Qwen beats arithmetic?   {summary['interpretive_flags']['qwen_beats_arithmetic']}")
    print("-" * 132)

    del trainer, model, train_ds, valid_ds
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary


# =============================================================================
# 10. Aggregate
# =============================================================================

def aggregate(args, summaries):
    rows = []
    for s in summaries:
        if s is None:
            continue
        m = s["oof_metrics"]
        d = s["oof_deltas"]
        rows.append({
            "crossfit_fold": int(s["crossfit_fold"]),
            "K": int(s["K"]),
            "Pure_AUC": float(m["PureSFT"]["AUC"]),
            "Arithmetic_AUC": float(m["ArithmeticSameRun"]["AUC"]),
            "ICL_Same_AUC": float(m["RepertoireICL_SameRun"]["AUC"]),
            "ICL_Diff_AUC": float(m["RepertoireICL_DifferentRunControl"]["AUC"]),
            "Arithmetic_minus_Pure_AUC": float(d["Arithmetic_minus_Pure_AUC"]),
            "ICL_same_minus_Pure_AUC": float(d["ICL_same_minus_Pure_AUC"]),
            "ICL_same_minus_Arithmetic_AUC": float(d["ICL_same_minus_Arithmetic_AUC"]),
            "ICL_same_minus_ICL_diff_AUC": float(d["ICL_same_minus_ICL_diff_AUC"]),
            "Pure_PR": float(m["PureSFT"]["PR_AUC"]),
            "Arithmetic_PR": float(m["ArithmeticSameRun"]["PR_AUC"]),
            "ICL_Same_PR": float(m["RepertoireICL_SameRun"]["PR_AUC"]),
            "ICL_Diff_PR": float(m["RepertoireICL_DifferentRunControl"]["PR_AUC"]),
        })

    table = pd.DataFrame(rows)
    out = Path(args.output_root) / f"outer_{args.outer_fold}"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "aggregate_results.csv", index=False)

    print("\n" + "=" * 144)
    print("TASK4 REPERTOIRE-CONTEXT ICL FEASIBILITY — AGGREGATE")
    print("=" * 144)
    for _, r in table.sort_values(["crossfit_fold", "K"]).iterrows():
        print(
            f"  cf={int(r['crossfit_fold'])} K={int(r['K'])} | "
            f"Pure={r['Pure_AUC']:.6f} | "
            f"Arithmetic={r['Arithmetic_AUC']:.6f} ({r['Arithmetic_minus_Pure_AUC']:+.6f}) | "
            f"ICL-same={r['ICL_Same_AUC']:.6f} "
            f"({r['ICL_same_minus_Pure_AUC']:+.6f} vs Pure; "
            f"{r['ICL_same_minus_Arithmetic_AUC']:+.6f} vs Arithmetic) | "
            f"ICL-diff={r['ICL_Diff_AUC']:.6f} | "
            f"same-diff={r['ICL_same_minus_ICL_diff_AUC']:+.6f}"
        )

    if len(table) and len(table["crossfit_fold"].unique()) == 5:
        print("\nMEAN OVER 5 SAME-MODEL DEVELOPMENT BLOCKS")
        for K in sorted(table["K"].unique().tolist()):
            g = table[table["K"] == int(K)]
            print(
                f"  K={int(K)} | Pure={g['Pure_AUC'].mean():.6f} | "
                f"Arithmetic={g['Arithmetic_AUC'].mean():.6f} | "
                f"ICL={g['ICL_Same_AUC'].mean():.6f} | "
                f"dPure={g['ICL_same_minus_Pure_AUC'].mean():+.6f} "
                f"({int(np.sum(g['ICL_same_minus_Pure_AUC'].to_numpy() > 0))}/5+) | "
                f"dArithmetic={g['ICL_same_minus_Arithmetic_AUC'].mean():+.6f} "
                f"({int(np.sum(g['ICL_same_minus_Arithmetic_AUC'].to_numpy() > 0))}/5+) | "
                f"same-diff={g['ICL_same_minus_ICL_diff_AUC'].mean():+.6f} "
                f"({int(np.sum(g['ICL_same_minus_ICL_diff_AUC'].to_numpy() > 0))}/5+)"
            )

    print("\nSCOPE: extra same-Run sequences are supplied at inference; this is not the original sequence-only protocol.")
    print("=" * 144)


# =============================================================================
# 11. Main
# =============================================================================

def main():
    args = parse_args()

    # v1 intentionally supports one process / one GPU.  This avoids subtle
    # custom compact-checkpoint/DDP behavior in the first feasibility test.
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size != 1:
        raise RuntimeError(
            "v1 is deliberately single-process. Run with one visible GPU, e.g. "
            "CUDA_VISIBLE_DEVICES=0 python ... --device cuda:0"
        )

    ks = parse_k_values(args.k_values)
    if args.min_run_size < max(ks) + 1:
        raise ValueError("--min_run_size must be >= max(K)+1.")
    if args.oof_context_repeats < 1:
        raise ValueError("--oof_context_repeats must be >=1.")

    if args.crossfit_fold == -1:
        cfs = list(range(5))
    else:
        if not 0 <= args.crossfit_fold <= 4:
            raise ValueError("--crossfit_fold must be -1 or 0..4")
        cfs = [int(args.crossfit_fold)]

    print("=" * 144)
    print("TASK4 REPERTOIRE-CONTEXT ICL FEASIBILITY TRAINING v1")
    print("=" * 144)
    print(f"outer TRAIN universe  : fold {args.outer_fold}")
    print(f"development blocks    : {cfs}")
    print(f"K values              : {ks}")
    print(f"minimum Run size      : {args.min_run_size}")
    print(f"OOF context repeats   : {args.oof_context_repeats}")
    print("context labels         : NEVER PASSED TO MODEL")
    print("outer TEST             : NEVER READ")
    print("trainable              : Qwen attention LoRA A/B only")
    print("context representation : full frozen P0 ESM->projector token blocks")
    print("=" * 144)

    qtok, etok, neg_id, pos_id = get_tokenizers(args)

    summaries = []
    for cf in cfs:
        for K in ks:
            summaries.append(
                train_one(
                    args=args,
                    cf=cf,
                    K=K,
                    qtok=qtok,
                    etok=etok,
                    neg_id=neg_id,
                    pos_id=pos_id,
                )
            )

    aggregate(args, summaries)
    print("\nDONE.")


if __name__ == "__main__":
    main()
