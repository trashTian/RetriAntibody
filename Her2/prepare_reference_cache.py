#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Prepare frozen HER2 reference-predictor artifacts.

For seeds 42, 888, and 2026, this script extracts CDR-H3 retrieval
representations from the trained reference predictor and stores the
training/validation manifests and validation predictions used by the
downstream ICL and LMF experiments.

The test partition is not accessed.
"""
from __future__ import annotations

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from datasets import load_from_disk
from transformers import AutoTokenizer

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
)


# =============================================================================
# Defaults
# =============================================================================

DEFAULT_DATA_PATH = (
    "/data1/gpj/AIDD/unifyllm/QAs/"
    "stage2_sft_her2_fullseq_retrieval_v1"
)

DEFAULT_TRAIN_SCRIPT = (
    "/data1/gpj/AIDD/unifyllm/scripts/"
    "train_her2_discriminative_sft_v1.py"
)

DEFAULT_QWEN_PATH = (
    "/data1/gpj/LLMModels/models/models/"
    "Qwen--Qwen3-0.6B/snapshots/master"
)

DEFAULT_ESM_PATH = (
    "/data1/gpj/LLMModels/models/facebook/"
    "esm2_t33_650M_UR50D"
)

DEFAULT_PROJECTOR = (
    "/data1/gpj/AIDD/unifyllm/trained_models/pretrained/"
    "stage1_projector_weights.pt"
)

DEFAULT_OUTPUT_DIR = (
    "/data1/gpj/AIDD/unifyllm/analysis/"
    "her2_final_3seed_v1/stage_h05_puresft_frozen_cache"
)

DEFAULT_CHECKPOINTS = {
    42: (
        "/data1/gpj/AIDD/unifyllm/trained_models/sft/"
        "her2_discriminative_sft_v1_921/"
        "her2_fullseq_native01_binaryce_esm650M_qwen0.6B_seed42/"
        "checkpoint-710/pytorch_model.bin"
    ),
    888: (
        "/data1/gpj/AIDD/unifyllm/trained_models/sft/"
        "her2_discriminative_sft_v1_921/"
        "her2_fullseq_native01_binaryce_esm650M_qwen0.6B_seed888/"
        "checkpoint-700/pytorch_model.bin"
    ),
    2026: (
        "/data1/gpj/AIDD/unifyllm/trained_models/sft/"
        "her2_discriminative_sft_v1_921/"
        "her2_fullseq_native01_binaryce_esm650M_qwen0.6B_seed2026/"
        "checkpoint-730/pytorch_model.bin"
    ),
}

EPS = 1e-12


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Prepare frozen HER2 3-seed Pure-SFT retrieval embeddings and "
            "validation scores. TEST is never read."
        )
    )

    p.add_argument("--data_path", default=DEFAULT_DATA_PATH)
    p.add_argument("--train_script", default=DEFAULT_TRAIN_SCRIPT)
    p.add_argument("--qwen_path", default=DEFAULT_QWEN_PATH)
    p.add_argument("--esm_path", default=DEFAULT_ESM_PATH)
    p.add_argument("--mlp_ckpt", default=DEFAULT_PROJECTOR)
    p.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)

    p.add_argument("--seeds", default="42,888,2026")
    p.add_argument("--devices", default="0,1,2")
    p.add_argument("--sequential", action="store_true")

    p.add_argument("--checkpoint_42", default=DEFAULT_CHECKPOINTS[42])
    p.add_argument("--checkpoint_888", default=DEFAULT_CHECKPOINTS[888])
    p.add_argument("--checkpoint_2026", default=DEFAULT_CHECKPOINTS[2026])

    # 32 matches the original HER2 trainer default eval batch size.
    p.add_argument("--validation_batch_size", type=int, default=32)
    p.add_argument("--embedding_batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--max_seq_length", type=int, default=256)

    # Small bf16 AUC differences are not architecture failures.
    p.add_argument("--repro_warn_tolerance", type=float, default=5e-4)
    p.add_argument("--repro_fail_tolerance", type=float, default=2e-3)
    p.add_argument(
        "--strict_reproduction",
        action="store_true",
        help=(
            "Fail once AUC drift exceeds repro_warn_tolerance. Normally leave "
            "off; checkpoint/config mismatches are checked independently."
        ),
    )

    p.add_argument("--fallback_esm_lora_alpha", type=int, default=128)
    p.add_argument("--fallback_qwen_lora_alpha", type=int, default=128)

    p.add_argument("--skip_checkpoint_sha256", action="store_true")
    p.add_argument("--overwrite", action="store_true")

    # Worker mode (normally set by the master launcher).
    p.add_argument("--worker_seed", type=int, default=None)
    p.add_argument("--worker_checkpoint", default=None)
    p.add_argument("--device", default="cuda:0")

    return p.parse_args()


# =============================================================================
# Generic helpers
# =============================================================================

def parse_ints(text: str) -> List[int]:
    vals = [int(x.strip()) for x in str(text).split(",") if x.strip()]
    if not vals:
        raise ValueError("No seeds supplied")
    return vals


def parse_strs(text: str) -> List[str]:
    vals = [x.strip() for x in str(text).split(",") if x.strip()]
    if not vals:
        raise ValueError("No devices supplied")
    return vals


def dump_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def sigmoid_np(z):
    z = np.clip(np.asarray(z, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sequence_sha256(seq: str) -> str:
    return hashlib.sha256(str(seq).encode("utf-8")).hexdigest()


def resolve_checkpoint_file(path_str: str) -> Path:
    p = Path(path_str).expanduser().resolve()
    if p.is_file():
        return p
    if not p.is_dir():
        raise FileNotFoundError(f"Checkpoint path does not exist: {p}")
    for name in ("pytorch_model.bin", "model.safetensors"):
        q = p / name
        if q.exists():
            return q.resolve()
    raise FileNotFoundError(f"No model file directly under {p}")


def find_upward(checkpoint_file: Path, filename: str) -> Optional[Path]:
    start = checkpoint_file.parent
    for candidate in (start, start.parent, start.parent.parent):
        p = candidate / filename
        if p.exists():
            return p.resolve()
    return None


def load_json_optional(path: Optional[Path]):
    if path is None:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_checkpoint_state(path: Path) -> Dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(str(path), map_location="cpu", weights_only=False)

    if isinstance(state, dict):
        for key in ("state_dict", "model"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break

    if not isinstance(state, dict):
        raise TypeError(f"Unexpected checkpoint object type: {type(state)}")

    cleaned = {}
    for k, v in state.items():
        kk = k[len("module."):] if k.startswith("module.") else k
        cleaned[kk] = v
    return cleaned


def import_training_module(path_str: str):
    path = Path(path_str).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Training script not found: {path}")

    spec = importlib.util.spec_from_file_location(
        "her2_puresft_exact_train_module",
        str(path),
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import training script: {path}")

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    needed = [
        "HER2DiscriminativeModel",
        "HER2DiscriminativeDataset",
        "HER2Collator",
    ]
    missing = [x for x in needed if not hasattr(mod, x)]
    if missing:
        raise RuntimeError(f"Training module missing symbols: {missing}")
    return mod, path


# =============================================================================
# Exact checkpoint architecture reconstruction
# =============================================================================

def _infer_lora_rank(state, prefix: str) -> int:
    ranks = set()
    for k, v in state.items():
        if not k.startswith(prefix):
            continue
        if "lora_A" not in k:
            continue
        if not hasattr(v, "shape") or len(v.shape) != 2:
            continue
        ranks.add(int(v.shape[0]))
    if not ranks:
        raise RuntimeError(f"No {prefix} LoRA-A tensors found")
    if len(ranks) != 1:
        raise RuntimeError(f"Ambiguous {prefix} LoRA ranks: {sorted(ranks)}")
    return int(next(iter(ranks)))


def inspect_checkpoint_architecture(state):
    esm_dora = any(
        k.startswith("esm.") and "lora_magnitude_vector" in k
        for k in state
    )
    qwen_dora = any(
        k.startswith("qwen.") and "lora_magnitude_vector" in k
        for k in state
    )
    if esm_dora != qwen_dora:
        raise RuntimeError("Checkpoint has inconsistent ESM/Qwen DoRA status")

    qwen_modules_to_save = any(
        k.startswith("qwen.") and "modules_to_save" in k
        for k in state
    )

    return {
        "esm_lora_r": _infer_lora_rank(state, "esm."),
        "qwen_lora_r": _infer_lora_rank(state, "qwen."),
        "use_dora": bool(esm_dora),
        "qwen_modules_to_save": bool(qwen_modules_to_save),
    }


def reconstruct_model_args(cli, meta, state):
    inferred = inspect_checkpoint_architecture(state)
    esm_lora = meta.get("esm_lora", {}) if meta else {}
    qwen_lora = meta.get("qwen_lora", {}) if meta else {}

    if esm_lora.get("r") is not None:
        if int(esm_lora["r"]) != inferred["esm_lora_r"]:
            raise RuntimeError("Metadata/checkpoint ESM LoRA rank mismatch")
    if qwen_lora.get("r") is not None:
        if int(qwen_lora["r"]) != inferred["qwen_lora_r"]:
            raise RuntimeError("Metadata/checkpoint Qwen LoRA rank mismatch")
    if meta and "use_dora" in meta:
        if bool(meta["use_dora"]) != inferred["use_dora"]:
            raise RuntimeError("Metadata/checkpoint DoRA mismatch")

    freeze_embed_lm_head = not bool(inferred["qwen_modules_to_save"])
    if meta and "historical_her2_embed_lm_head_training" in meta:
        meta_freeze = not bool(meta["historical_her2_embed_lm_head_training"])
        if meta_freeze != freeze_embed_lm_head:
            raise RuntimeError("Metadata/checkpoint embed/lm_head wrapper mismatch")

    freeze_norms = False
    if meta and "historical_her2_norm_unfreezing" in meta:
        freeze_norms = not bool(meta["historical_her2_norm_unfreezing"])

    model_args = SimpleNamespace(
        qwen_path=cli.qwen_path,
        esm_path=cli.esm_path,
        mlp_ckpt=cli.mlp_ckpt,
        esm_strategy="lora",
        qwen_strategy="lora",
        use_dora=bool(inferred["use_dora"]),
        freeze_norms=bool(freeze_norms),
        freeze_embed_lm_head=bool(freeze_embed_lm_head),
        esm_lora_r=int(inferred["esm_lora_r"]),
        esm_lora_alpha=int(
            esm_lora.get("alpha", cli.fallback_esm_lora_alpha)
        ),
        esm_lora_dropout=float(esm_lora.get("dropout", 0.0)),
        qwen_lora_r=int(inferred["qwen_lora_r"]),
        qwen_lora_alpha=int(
            qwen_lora.get("alpha", cli.fallback_qwen_lora_alpha)
        ),
        qwen_lora_dropout=float(qwen_lora.get("dropout", 0.01)),
    )

    provenance = {
        "metadata_available": bool(meta),
        "checkpoint_inferred": inferred,
        "effective_config": {
            "use_dora": model_args.use_dora,
            "freeze_norms": model_args.freeze_norms,
            "freeze_embed_lm_head": model_args.freeze_embed_lm_head,
            "esm_lora_r": model_args.esm_lora_r,
            "esm_lora_alpha": model_args.esm_lora_alpha,
            "esm_lora_dropout": model_args.esm_lora_dropout,
            "qwen_lora_r": model_args.qwen_lora_r,
            "qwen_lora_alpha": model_args.qwen_lora_alpha,
            "qwen_lora_dropout": model_args.qwen_lora_dropout,
        },
        "alpha_source": (
            "run_metadata"
            if (
                meta
                and esm_lora.get("alpha") is not None
                and qwen_lora.get("alpha") is not None
            )
            else "original_trainer_defaults_or_cli_fallback"
        ),
    }
    return model_args, provenance


def load_lightweight_state(model, checkpoint_file: Path, state):
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(
            "Unexpected checkpoint keys => real architecture/config mismatch:\n"
            + "\n".join(incompatible.unexpected_keys[:100])
        )
    print(
        f"[checkpoint] loaded {len(state):,} tensors from {checkpoint_file}\n"
        f"[checkpoint] expected missing frozen/base keys: "
        f"{len(incompatible.missing_keys):,}",
        flush=True,
    )


# =============================================================================
# Data contract and fingerprints
# =============================================================================

def validate_dataset_contract(ds):
    # Do not even require a test split: H0-cache never reads it.
    for split in ("train", "validation"):
        if split not in ds:
            raise RuntimeError(f"Dataset missing split: {split}")

        cols = set(ds[split].column_names)
        required = {
            "sequence",
            "label",
            "sample_id",
            "cdr_sequence",
            "cdr_start",
            "cdr_end",
        }
        missing = required - cols
        if missing:
            raise RuntimeError(
                f"{split}: missing retrieval-ready fields: {sorted(missing)}"
            )

        labels = np.asarray(ds[split]["label"], dtype=np.int64)
        bad = np.setdiff1d(np.unique(labels), np.asarray([0, 1]))
        if len(bad):
            raise RuntimeError(f"{split}: non-binary labels: {bad.tolist()}")

        seqs = ds[split]["sequence"]
        cdrs = ds[split]["cdr_sequence"]
        starts = ds[split]["cdr_start"]
        ends = ds[split]["cdr_end"]

        for i, (seq, cdr, s, e) in enumerate(
            zip(seqs, cdrs, starts, ends)
        ):
            seq = str(seq)
            cdr = str(cdr)
            s, e = int(s), int(e)
            if not (0 <= s < e <= len(seq)):
                raise RuntimeError(
                    f"{split}[{i}] invalid CDR span [{s},{e}) for L={len(seq)}"
                )
            if seq[s:e] != cdr:
                raise RuntimeError(
                    f"{split}[{i}] sequence[cdr_start:cdr_end] != cdr_sequence"
                )


def split_fingerprint(hf_split) -> str:
    h = hashlib.sha256()
    for i in range(len(hf_split)):
        row = hf_split[i]
        text = (
            f"{i}\t{row['sample_id']}\t{int(row['label'])}\t"
            f"{int(row['cdr_start'])}\t{int(row['cdr_end'])}\t"
            f"{row['sequence']}\t{row['cdr_sequence']}\n"
        )
        h.update(text.encode("utf-8"))
    return h.hexdigest()


def build_manifest(hf_split):
    rows = []
    for i in range(len(hf_split)):
        x = hf_split[i]
        seq = str(x["sequence"])
        cdr = str(x["cdr_sequence"])
        rows.append(
            {
                "embedding_row": int(i),
                "sample_id": str(x["sample_id"]),
                "label": int(x["label"]),
                "cdr3": cdr,
                "cdr_start": int(x["cdr_start"]),
                "cdr_end": int(x["cdr_end"]),
                "sequence_length": len(seq),
                "cdr3_length": len(cdr),
                "full_sequence_sha256": sequence_sha256(seq),
                "cdr3_sha256": sequence_sha256(cdr),
            }
        )
    return pd.DataFrame(rows)


# =============================================================================
# Metrics and reproduction audit
# =============================================================================

def evaluate_binary(y, p):
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    pred = (p >= 0.5).astype(np.int64)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "mcc_05": float(matthews_corrcoef(y, pred)),
        "f1_05": float(f1_score(y, pred, zero_division=0)),
        "accuracy_05": float(accuracy_score(y, pred)),
        "precision_05": float(precision_score(y, pred, zero_division=0)),
        "recall_05": float(recall_score(y, pred, zero_division=0)),
    }


def audit_reproduction(
    saved_auc,
    reconstructed_auc,
    warn_tolerance,
    fail_tolerance,
    strict=False,
):
    out = {
        "saved_best_validation_auc": (
            None if saved_auc is None else float(saved_auc)
        ),
        "reconstructed_validation_auc": float(reconstructed_auc),
        "absolute_auc_difference": None,
        "warn_tolerance": float(warn_tolerance),
        "fail_tolerance": float(fail_tolerance),
        "strict": bool(strict),
        "status": "reference_unavailable",
        "passed": True,
    }

    if saved_auc is None:
        return out

    diff = abs(float(reconstructed_auc) - float(saved_auc))
    out["absolute_auc_difference"] = float(diff)

    if diff <= 1e-4:
        out["status"] = "near_exact"
        return out

    if diff <= float(warn_tolerance):
        out["status"] = "close_bf16_reproduction"
        print(
            "[reproduction] close bf16 reproduction: "
            f"saved={float(saved_auc):.10f}, "
            f"reconstructed={float(reconstructed_auc):.10f}, "
            f"|delta|={diff:.10g}",
            flush=True,
        )
        return out

    if strict:
        out["status"] = "failed_strict_reproduction"
        out["passed"] = False
        raise RuntimeError(
            "VALID AUC reproduction failed in strict mode.\n"
            f"saved={float(saved_auc):.10f}\n"
            f"reconstructed={float(reconstructed_auc):.10f}\n"
            f"|delta|={diff:.10g}\n"
            f"strict tolerance={float(warn_tolerance):.10g}"
        )

    if diff <= float(fail_tolerance):
        out["status"] = "warning_small_numeric_drift"
        print(
            "[reproduction WARNING] small numeric drift, continuing: "
            f"saved={float(saved_auc):.10f}, "
            f"reconstructed={float(reconstructed_auc):.10f}, "
            f"|delta|={diff:.10g}",
            flush=True,
        )
        return out

    out["status"] = "failed_suspicious_drift"
    out["passed"] = False
    raise RuntimeError(
        "VALID AUC drift is too large and is suspicious.\n"
        f"saved={float(saved_auc):.10f}\n"
        f"reconstructed={float(reconstructed_auc):.10f}\n"
        f"|delta|={diff:.10g}\n"
        f"hard failure tolerance={float(fail_tolerance):.10g}"
    )


# =============================================================================
# Exact validation prediction using ORIGINAL model.forward()
# =============================================================================

class IndexedDataset(Dataset):
    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x = dict(self.base[idx])
        x["_row_index"] = int(idx)
        return x


class IndexedCollator:
    def __init__(self, base_collator):
        self.base = base_collator

    def __call__(self, batch):
        idx = torch.tensor(
            [int(x["_row_index"]) for x in batch],
            dtype=torch.long,
        )
        stripped = []
        for x in batch:
            y = dict(x)
            y.pop("_row_index")
            stripped.append(y)
        out = self.base(stripped)
        out["_row_index"] = idx
        return out


@torch.inference_mode()
def predict_validation_exact(
    model,
    hf_split,
    train_module,
    qwen_tokenizer,
    esm_tokenizer,
    max_seq_length,
    batch_size,
    num_workers,
    device,
):
    base = train_module.HER2DiscriminativeDataset(
        hf_split,
        qwen_tokenizer,
        esm_tokenizer,
        int(max_seq_length),
    )
    ds = IndexedDataset(base)
    base_collator = train_module.HER2Collator(
        qwen_tokenizer.pad_token_id,
        esm_tokenizer.pad_token_id,
    )
    collator = IndexedCollator(base_collator)

    loader = DataLoader(
        ds,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=True,
        collate_fn=collator,
    )

    all_idx, all_y, all_z = [], [], []
    model.eval()

    for step, batch in enumerate(loader, start=1):
        idx = batch.pop("_row_index").numpy().astype(np.int64)
        labels = batch.pop("labels").numpy().astype(np.int64)
        batch = {
            k: v.to(device, non_blocking=True)
            for k, v in batch.items()
        }

        # Crucial fix: do NOT manually reconstruct the Qwen path here.
        # Call the exact original forward implementation.
        out = model(**batch, labels=None)
        z = out["logits"].detach().float().cpu().numpy().reshape(-1)

        all_idx.append(idx)
        all_y.append(labels)
        all_z.append(z)

        if step % 20 == 0 or step == len(loader):
            done = min(step * int(batch_size), len(ds))
            print(
                f"[validation-pred] {done:,}/{len(ds):,} | "
                f"batch {step}/{len(loader)}",
                flush=True,
            )

    idx = np.concatenate(all_idx)
    y = np.concatenate(all_y).astype(np.int64)
    z = np.concatenate(all_z).astype(np.float32)

    expected = np.arange(len(hf_split), dtype=np.int64)
    if not np.array_equal(idx, expected):
        raise RuntimeError("Validation DataLoader order mismatch")
    if not np.array_equal(y, np.asarray(hf_split["label"], dtype=np.int64)):
        raise RuntimeError("Validation label order mismatch")

    return {
        "row_index": idx,
        "label": y,
        "logit_diff": z,
        "pred_prob": sigmoid_np(z),
    }


# =============================================================================
# ESM-only retrieval embedding extraction
# =============================================================================

class RetrievalEmbeddingDataset(Dataset):
    def __init__(self, hf_split):
        self.ds = hf_split

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        x = self.ds[idx]
        return {
            "row_index": int(idx),
            "sample_id": str(x["sample_id"]),
            "sequence": str(x["sequence"]),
            "cdr_sequence": str(x["cdr_sequence"]),
            "cdr_start": int(x["cdr_start"]),
            "cdr_end": int(x["cdr_end"]),
            "label": int(x["label"]),
        }


class RetrievalEmbeddingCollator:
    def __init__(self, tokenizer, max_seq_length):
        self.tokenizer = tokenizer
        self.max_seq_length = int(max_seq_length)

    def __call__(self, batch):
        seqs = [x["sequence"] for x in batch]
        enc = self.tokenizer(
            seqs,
            padding=True,
            truncation=True,
            max_length=self.max_seq_length,
            return_tensors="pt",
        )
        return {
            "row_index": np.asarray([x["row_index"] for x in batch], dtype=np.int64),
            "sample_id": [x["sample_id"] for x in batch],
            "sequence": seqs,
            "cdr_sequence": [x["cdr_sequence"] for x in batch],
            "cdr_start": np.asarray([x["cdr_start"] for x in batch], dtype=np.int64),
            "cdr_end": np.asarray([x["cdr_end"] for x in batch], dtype=np.int64),
            "label": np.asarray([x["label"] for x in batch], dtype=np.int64),
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
        }


@torch.inference_mode()
def extract_retrieval_embeddings(
    model,
    hf_split,
    split_name,
    esm_tokenizer,
    max_seq_length,
    batch_size,
    num_workers,
    device,
):
    ds = RetrievalEmbeddingDataset(hf_split)
    loader = DataLoader(
        ds,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=True,
        collate_fn=RetrievalEmbeddingCollator(
            esm_tokenizer,
            max_seq_length,
        ),
    )

    all_idx, all_y, raw_list, norm_list = [], [], [], []
    model.eval()

    for step, batch in enumerate(loader, start=1):
        idx = batch["row_index"]
        labels = batch["label"]
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)

        h = model.esm(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state

        residue_counts = attention_mask.sum(dim=1).long() - 2
        means = []

        for bi in range(len(idx)):
            seq = batch["sequence"][bi]
            cdr = batch["cdr_sequence"][bi]
            s = int(batch["cdr_start"][bi])
            e = int(batch["cdr_end"][bi])
            token_len = int(residue_counts[bi].item())

            if token_len != len(seq):
                raise RuntimeError(
                    f"{split_name}/{batch['sample_id'][bi]}: ESM residue token "
                    f"count={token_len}, sequence length={len(seq)}. "
                    "Increase --max_seq_length or inspect tokenization."
                )
            if seq[s:e] != cdr:
                raise RuntimeError(
                    f"{split_name}/{batch['sample_id'][bi]}: CDR span mismatch"
                )

            # ESM2: token 0 = BOS/CLS; residues begin at token 1.
            cdr_h = h[bi, 1 + s:1 + e].float()
            if cdr_h.shape[0] != (e - s):
                raise RuntimeError(
                    f"{split_name}/{batch['sample_id'][bi]}: CDR token count mismatch"
                )
            means.append(cdr_h.mean(dim=0))

        raw = torch.stack(means, dim=0).float()
        norm = F.normalize(raw, p=2, dim=1, eps=EPS)

        all_idx.append(idx.copy())
        all_y.append(labels.copy())
        raw_list.append(raw.cpu().numpy().astype(np.float32))
        norm_list.append(norm.cpu().numpy().astype(np.float32))

        if step % 20 == 0 or step == len(loader):
            done = min(step * int(batch_size), len(ds))
            print(
                f"[{split_name}-emb] {done:,}/{len(ds):,} | "
                f"batch {step}/{len(loader)}",
                flush=True,
            )

    idx = np.concatenate(all_idx)
    y = np.concatenate(all_y).astype(np.int64)
    raw = np.concatenate(raw_list).astype(np.float32)
    norm = np.concatenate(norm_list).astype(np.float32)

    expected = np.arange(len(hf_split), dtype=np.int64)
    if not np.array_equal(idx, expected):
        raise RuntimeError(f"{split_name}: embedding row order mismatch")
    if not np.array_equal(y, np.asarray(hf_split["label"], dtype=np.int64)):
        raise RuntimeError(f"{split_name}: embedding label order mismatch")
    if not np.all(np.isfinite(raw)) or not np.all(np.isfinite(norm)):
        raise RuntimeError(f"{split_name}: non-finite embedding values")

    norms = np.linalg.norm(norm, axis=1)
    max_err = float(np.max(np.abs(norms - 1.0)))
    if max_err > 5e-4:
        raise RuntimeError(
            f"{split_name}: L2 normalization failed; max |norm-1|={max_err}"
        )

    return raw, norm


# =============================================================================
# Saving
# =============================================================================

def save_embedding_split(seed_dir, split_name, hf_split, raw, norm):
    manifest = build_manifest(hf_split)
    manifest_path = seed_dir / f"{split_name}_manifest.csv"
    raw_path = seed_dir / f"{split_name}_cdr3_esm_mean_raw.npy"
    norm_path = seed_dir / f"{split_name}_retrieval_embeddings.npy"

    manifest.to_csv(manifest_path, index=False)
    np.save(raw_path, raw.astype(np.float32))
    np.save(norm_path, norm.astype(np.float32))

    # Reload audit.
    a = np.load(raw_path, mmap_mode="r")
    b = np.load(norm_path, mmap_mode="r")
    if a.shape != b.shape:
        raise RuntimeError(f"{split_name}: raw/normalized shape mismatch")
    if a.shape[0] != len(manifest):
        raise RuntimeError(f"{split_name}: embedding/manifest length mismatch")

    return {
        "manifest": str(manifest_path),
        "raw_embedding": str(raw_path),
        "retrieval_embedding": str(norm_path),
        "n": int(len(manifest)),
        "shape": [int(x) for x in b.shape],
    }


def save_validation_predictions(seed_dir, hf_split, pred):
    df = pd.DataFrame(
        {
            "row_index": pred["row_index"],
            "sample_id": [str(x) for x in hf_split["sample_id"]],
            "cdr3": [str(x) for x in hf_split["cdr_sequence"]],
            "label": pred["label"],
            "logit_diff": pred["logit_diff"],
            "pred_prob": pred["pred_prob"],
        }
    )
    path = seed_dir / "validation_predictions.csv"
    df.to_csv(path, index=False)
    return str(path)


# =============================================================================
# Worker
# =============================================================================

def run_worker(args):
    seed = int(args.worker_seed)
    if args.worker_checkpoint is None:
        raise ValueError("--worker_checkpoint is required in worker mode")

    checkpoint_file = resolve_checkpoint_file(args.worker_checkpoint)
    metadata_path = find_upward(checkpoint_file, "run_metadata.json")
    trainer_state_path = find_upward(checkpoint_file, "trainer_state.json")
    run_meta = load_json_optional(metadata_path)
    trainer_state = load_json_optional(trainer_state_path)

    if run_meta.get("seed") is not None and int(run_meta["seed"]) != seed:
        raise RuntimeError(
            f"Requested seed={seed}, but run_metadata seed={run_meta['seed']}"
        )

    # If trainer_state records the best checkpoint, audit that the user supplied it.
    recorded_best = trainer_state.get("best_model_checkpoint", None)
    best_checkpoint_match = None
    if recorded_best:
        best_name = Path(str(recorded_best)).name
        actual_name = checkpoint_file.parent.name
        best_checkpoint_match = (best_name == actual_name)
        if not best_checkpoint_match:
            raise RuntimeError(
                "Supplied checkpoint does not match trainer_state best checkpoint.\n"
                f"trainer_state best: {best_name}\n"
                f"supplied checkpoint: {actual_name}"
            )

    seed_dir = Path(args.output_dir).expanduser().resolve() / f"seed_{seed}"
    done_path = seed_dir / "cache_meta.json"

    if done_path.exists() and not args.overwrite:
        print(f"[seed {seed}] existing cache found, skipping: {done_path}")
        return

    if seed_dir.exists() and args.overwrite:
        for p in seed_dir.iterdir():
            if p.name == "worker.log":
                continue
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
    seed_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.cuda.set_device(device)

    print("=" * 118)
    print(f"HER2 H0-CACHE | seed={seed}")
    print("=" * 118)
    print(f"checkpoint      : {checkpoint_file}")
    print(f"run metadata    : {metadata_path}")
    print(f"trainer state   : {trainer_state_path}")
    print(f"data            : {args.data_path}")
    print(f"device          : {device}")
    print(f"val batch       : {args.validation_batch_size}")
    print(f"embedding batch : {args.embedding_batch_size}")
    print("TEST            : NEVER READ")
    print("=" * 118, flush=True)

    # Only TRAIN and VALIDATION are touched.
    ds = load_from_disk(str(args.data_path))
    validate_dataset_contract(ds)
    train_hf = ds["train"]
    valid_hf = ds["validation"]

    train_fp = split_fingerprint(train_hf)
    valid_fp = split_fingerprint(valid_hf)

    train_module, train_script_path = import_training_module(args.train_script)

    qwen_tokenizer = AutoTokenizer.from_pretrained(
        args.qwen_path,
        trust_remote_code=True,
    )
    if qwen_tokenizer.pad_token is None:
        qwen_tokenizer.pad_token = qwen_tokenizer.eos_token

    neg_ids = qwen_tokenizer.encode("0", add_special_tokens=False)
    pos_ids = qwen_tokenizer.encode("1", add_special_tokens=False)
    if len(neg_ids) != 1 or len(pos_ids) != 1:
        raise RuntimeError("Native Qwen '0'/'1' must each be one token")
    neg_id, pos_id = int(neg_ids[0]), int(pos_ids[0])

    esm_tokenizer = AutoTokenizer.from_pretrained(args.esm_path)

    state = load_checkpoint_state(checkpoint_file)
    model_args, reconstruction = reconstruct_model_args(args, run_meta, state)
    print(
        "[reconstruction] "
        + json.dumps(reconstruction["effective_config"], sort_keys=True),
        flush=True,
    )

    model = train_module.HER2DiscriminativeModel(
        model_args,
        qwen_tokenizer,
        neg_id,
        pos_id,
    )
    load_lightweight_state(model, checkpoint_file, state)
    del state

    model.to(device)
    model.eval()

    # 1) Exact VALID prediction via original forward.
    valid_pred = predict_validation_exact(
        model=model,
        hf_split=valid_hf,
        train_module=train_module,
        qwen_tokenizer=qwen_tokenizer,
        esm_tokenizer=esm_tokenizer,
        max_seq_length=args.max_seq_length,
        batch_size=args.validation_batch_size,
        num_workers=args.num_workers,
        device=device,
    )
    valid_metrics = evaluate_binary(
        valid_pred["label"],
        valid_pred["pred_prob"],
    )

    saved_auc = run_meta.get("best_validation_auc", None)
    reference_source = "run_metadata"
    if saved_auc is None:
        saved_auc = trainer_state.get("best_metric", None)
        reference_source = "trainer_state" if saved_auc is not None else "none"

    reproduction = audit_reproduction(
        saved_auc=saved_auc,
        reconstructed_auc=valid_metrics["roc_auc"],
        warn_tolerance=args.repro_warn_tolerance,
        fail_tolerance=args.repro_fail_tolerance,
        strict=args.strict_reproduction,
    )
    reproduction["reference_source"] = reference_source
    reproduction["best_checkpoint_match"] = best_checkpoint_match

    val_pred_path = save_validation_predictions(
        seed_dir,
        valid_hf,
        valid_pred,
    )

    # 2) Seed-specific adapted-ESM retrieval embeddings.
    train_raw, train_emb = extract_retrieval_embeddings(
        model=model,
        hf_split=train_hf,
        split_name="train",
        esm_tokenizer=esm_tokenizer,
        max_seq_length=args.max_seq_length,
        batch_size=args.embedding_batch_size,
        num_workers=args.num_workers,
        device=device,
    )
    valid_raw, valid_emb = extract_retrieval_embeddings(
        model=model,
        hf_split=valid_hf,
        split_name="validation",
        esm_tokenizer=esm_tokenizer,
        max_seq_length=args.max_seq_length,
        batch_size=args.embedding_batch_size,
        num_workers=args.num_workers,
        device=device,
    )

    train_files = save_embedding_split(
        seed_dir, "train", train_hf, train_raw, train_emb
    )
    valid_files = save_embedding_split(
        seed_dir, "validation", valid_hf, valid_raw, valid_emb
    )

    ckpt_sha = None
    if not args.skip_checkpoint_sha256:
        print("[provenance] computing checkpoint SHA256...", flush=True)
        ckpt_sha = sha256_file(checkpoint_file)

    metrics_obj = {
        "seed": seed,
        "validation": valid_metrics,
        "reproduction_audit": reproduction,
        "test_read": False,
    }
    dump_json(metrics_obj, seed_dir / "metrics.json")

    cache_meta = {
        "version": "her2_h0_cache_3seed_v1_fixed",
        "created_unix_time": time.time(),
        "seed": seed,
        "checkpoint": str(checkpoint_file),
        "checkpoint_sha256": ckpt_sha,
        "run_metadata": str(metadata_path) if metadata_path else None,
        "trainer_state": str(trainer_state_path) if trainer_state_path else None,
        "train_script": str(train_script_path),
        "model_reconstruction": reconstruction,
        "data_path": str(Path(args.data_path).expanduser().resolve()),
        "qwen_path": str(Path(args.qwen_path).expanduser().resolve()),
        "esm_path": str(Path(args.esm_path).expanduser().resolve()),
        "mlp_ckpt": str(Path(args.mlp_ckpt).expanduser().resolve()),
        "validation_batch_size": int(args.validation_batch_size),
        "embedding_batch_size": int(args.embedding_batch_size),
        "max_seq_length": int(args.max_seq_length),
        "binary_label_tokens": {"0": neg_id, "1": pos_id},
        "prediction_score": "original_model_forward: logit_1_minus_logit_0",
        "retrieval_representation": {
            "source": "seed-specific Pure-SFT adapted ESM final hidden state",
            "sequence_input": "full aligned antibody sequence",
            "span": "dataset cdr_start:cdr_end for CDR-H3",
            "pooling": "mean over CDR-H3 residue hidden states",
            "normalization": "L2 normalized; raw mean also saved",
            "qwen_hidden_state_used": False,
            "labels_used_in_embedding": False,
        },
        "data_fingerprints": {
            "train": train_fp,
            "validation": valid_fp,
        },
        "files": {
            "validation_predictions": val_pred_path,
            "train": train_files,
            "validation": valid_files,
            "metrics": str(seed_dir / "metrics.json"),
        },
        "protocol": {
            "test_read": False,
            "train_qwen_logits_computed": False,
            "retrieval_neighbors_built": False,
            "lmf_built": False,
            "icl_context_built": False,
            "dataset_order_preserved": True,
        },
        "run_metadata_snapshot": run_meta if run_meta else None,
        "trainer_state_best_metric": trainer_state.get("best_metric", None),
    }
    dump_json(cache_meta, done_path)

    print("\n" + "=" * 118)
    print(f"SEED {seed} COMPLETE")
    print("=" * 118)
    print(
        f"VALID: AUC={valid_metrics['roc_auc']:.6f} "
        f"PR={valid_metrics['pr_auc']:.6f} "
        f"MCC@0.5={valid_metrics['mcc_05']:.6f} "
        f"F1@0.5={valid_metrics['f1_05']:.6f}"
    )
    if reproduction["absolute_auc_difference"] is not None:
        print(
            f"reproduction: {reproduction['status']} | "
            f"|ΔAUC|={reproduction['absolute_auc_difference']:.10g}"
        )
    print(f"output: {seed_dir}")
    print("TEST: NOT READ")
    print("=" * 118, flush=True)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =============================================================================
# Master launcher + aggregate
# =============================================================================

def checkpoint_for_seed(args, seed: int) -> str:
    mapping = {
        42: args.checkpoint_42,
        888: args.checkpoint_888,
        2026: args.checkpoint_2026,
    }
    if seed not in mapping:
        raise ValueError(f"Unsupported final seed: {seed}")
    return mapping[seed]


def worker_command(args, seed: int, checkpoint: str):
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker_seed", str(seed),
        "--worker_checkpoint", str(checkpoint),
        "--device", "cuda:0",
        "--data_path", str(args.data_path),
        "--train_script", str(args.train_script),
        "--qwen_path", str(args.qwen_path),
        "--esm_path", str(args.esm_path),
        "--mlp_ckpt", str(args.mlp_ckpt),
        "--output_dir", str(args.output_dir),
        "--validation_batch_size", str(args.validation_batch_size),
        "--embedding_batch_size", str(args.embedding_batch_size),
        "--num_workers", str(args.num_workers),
        "--max_seq_length", str(args.max_seq_length),
        "--repro_warn_tolerance", str(args.repro_warn_tolerance),
        "--repro_fail_tolerance", str(args.repro_fail_tolerance),
        "--fallback_esm_lora_alpha", str(args.fallback_esm_lora_alpha),
        "--fallback_qwen_lora_alpha", str(args.fallback_qwen_lora_alpha),
    ]
    if args.strict_reproduction:
        cmd.append("--strict_reproduction")
    if args.skip_checkpoint_sha256:
        cmd.append("--skip_checkpoint_sha256")
    if args.overwrite:
        cmd.append("--overwrite")
    return cmd


def tail_text(path: Path, n=80):
    if not path.exists():
        return "<missing log>"
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-n:])


def aggregate_outputs(args, seeds: Sequence[int]):
    root = Path(args.output_dir).expanduser().resolve()
    rows = []
    metas = {}

    for seed in seeds:
        seed_dir = root / f"seed_{seed}"
        metrics_path = seed_dir / "metrics.json"
        meta_path = seed_dir / "cache_meta.json"
        if not metrics_path.exists() or not meta_path.exists():
            raise FileNotFoundError(f"Seed {seed} cache is incomplete")

        m = load_json_optional(metrics_path)
        meta = load_json_optional(meta_path)
        metas[int(seed)] = meta

        row = {"seed": int(seed)}
        for k, v in m["validation"].items():
            row[k] = float(v)
        row["reproduction_status"] = m["reproduction_audit"]["status"]
        row["reproduction_abs_auc_diff"] = (
            np.nan
            if m["reproduction_audit"]["absolute_auc_difference"] is None
            else float(m["reproduction_audit"]["absolute_auc_difference"])
        )
        rows.append(row)

    train_fps = {metas[s]["data_fingerprints"]["train"] for s in seeds}
    valid_fps = {metas[s]["data_fingerprints"]["validation"] for s in seeds}
    if len(train_fps) != 1 or len(valid_fps) != 1:
        raise RuntimeError("Cross-seed data fingerprint mismatch; do not aggregate")

    # Embedding dimensions must match across seeds.
    train_shapes = {tuple(metas[s]["files"]["train"]["shape"]) for s in seeds}
    valid_shapes = {tuple(metas[s]["files"]["validation"]["shape"]) for s in seeds}
    if len(train_shapes) != 1 or len(valid_shapes) != 1:
        raise RuntimeError("Cross-seed embedding shape mismatch")

    df = pd.DataFrame(rows).sort_values("seed").reset_index(drop=True)
    df.to_csv(root / "aggregate_validation_metrics.csv", index=False)

    metric_cols = [
        "roc_auc",
        "pr_auc",
        "mcc_05",
        "f1_05",
        "accuracy_05",
        "precision_05",
        "recall_05",
    ]
    agg = {}
    for c in metric_cols:
        vals = df[c].to_numpy(dtype=np.float64)
        agg[c] = {
            "mean": float(vals.mean()),
            "std_sample": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "per_seed": {
                str(int(seed)): float(v)
                for seed, v in zip(df["seed"].tolist(), vals.tolist())
            },
        }

    first = int(seeds[0])
    shared = {
        "version": "her2_h0_cache_shared_manifest_v1_fixed",
        "seeds": [int(x) for x in seeds],
        "data_path": metas[first]["data_path"],
        "train_fingerprint": next(iter(train_fps)),
        "validation_fingerprint": next(iter(valid_fps)),
        "train_embedding_shape": list(next(iter(train_shapes))),
        "validation_embedding_shape": list(next(iter(valid_shapes))),
        "retrieval_representation": metas[first]["retrieval_representation"],
        "test_read": False,
    }
    dump_json(shared, root / "shared_data_manifest.json")

    summary = {
        "version": "her2_h0_cache_3seed_aggregate_v1_fixed",
        "seeds": [int(x) for x in seeds],
        "aggregation": "mean +/- sample SD across model seeds",
        "validation": agg,
        "test_read": False,
    }
    dump_json(summary, root / "aggregate_summary.json")

    print("\n" + "=" * 118)
    print("HER2 H0-CACHE — 3-SEED VALIDATION AGGREGATE")
    print("=" * 118)
    show = ["seed"] + metric_cols + [
        "reproduction_status",
        "reproduction_abs_auc_diff",
    ]
    print(df[show].to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("-" * 118)
    for c in ("roc_auc", "pr_auc", "mcc_05", "f1_05", "accuracy_05"):
        print(
            f"{c:12s}: {agg[c]['mean']:.6f} ± {agg[c]['std_sample']:.6f}"
        )
    print("=" * 118)
    print(f"output: {root}")
    print("TEST: NOT READ")
    print("=" * 118)


def run_master(args):
    seeds = parse_ints(args.seeds)
    devices = parse_strs(args.devices)
    root = Path(args.output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)

    print("=" * 118)
    print("HER2 H0-CACHE — MASTER LAUNCHER")
    print("=" * 118)
    print(f"seeds      : {seeds}")
    print(f"devices    : {devices}")
    print(f"parallel   : {not args.sequential}")
    print(f"output     : {root}")
    print("TEST       : NEVER READ")
    print("=" * 118)

    if args.sequential:
        physical = devices[0]
        for seed in seeds:
            checkpoint = checkpoint_for_seed(args, seed)
            seed_dir = root / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            log_path = seed_dir / "worker.log"
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(physical)
            cmd = worker_command(args, seed, checkpoint)
            print(f"[launch] seed={seed} -> physical GPU {physical}")
            with open(log_path, "w", encoding="utf-8") as logf:
                proc = subprocess.run(
                    cmd,
                    env=env,
                    stdout=logf,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            if proc.returncode != 0:
                print(f"\n[FAILED] seed={seed}; tail of {log_path}:\n")
                print(tail_text(log_path))
                raise SystemExit(proc.returncode)
            print(f"[done] seed={seed}")
    else:
        if len(devices) < len(seeds):
            raise ValueError(
                f"Need >= {len(seeds)} devices for parallel mode; got {devices}"
            )

        jobs = []
        for seed, physical in zip(seeds, devices):
            checkpoint = checkpoint_for_seed(args, seed)
            seed_dir = root / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            log_path = seed_dir / "worker.log"
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(physical)
            cmd = worker_command(args, seed, checkpoint)
            logf = open(log_path, "w", encoding="utf-8")
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=logf,
                stderr=subprocess.STDOUT,
                text=True,
            )
            jobs.append((seed, physical, proc, logf, log_path))
            print(
                f"[launch] seed={seed} -> physical GPU {physical} | "
                f"pid={proc.pid} | log={log_path}"
            )

        failures = []
        for seed, physical, proc, logf, log_path in jobs:
            code = proc.wait()
            logf.close()
            if code != 0:
                failures.append((seed, code, log_path))
            else:
                print(f"[done] seed={seed} on GPU {physical}")

        if failures:
            for seed, code, log_path in failures:
                print(
                    f"\n[FAILED] seed={seed} exit={code}; tail of {log_path}:\n"
                )
                print(tail_text(log_path))
            raise SystemExit(1)

    aggregate_outputs(args, seeds)


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()
    if args.worker_seed is not None:
        run_worker(args)
    else:
        run_master(args)


if __name__ == "__main__":
    main()
