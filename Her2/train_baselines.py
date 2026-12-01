#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Standalone predictors for HER2 binding.

Trains ESM2-650M, AbLang-H, and AntiBERTy on the predefined HER2 split
using seeds 42, 888, and 2026.

Checkpoint selection uses validation ROC-AUC. The classification threshold
is selected on validation data and fixed before test evaluation.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import json
import math
import os
import queue
import random
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


# ======================================================================================
# Frozen defaults
# ======================================================================================

DEFAULT_DATA_DIR = "/data1/gpj/AIDD/unifyllm/QAs/stage2_sft_her2_fullseq_retrieval_v1"
DEFAULT_ESM2_PATH = "/data1/gpj/LLMModels/models/facebook/esm2_t33_650M_UR50D"
DEFAULT_OUT_DIR = "/data1/gpj/AIDD/unifyllm/analysis/her2_independent_baselines_final"

DEFAULT_SEEDS = (42, 888, 2026)
MODEL_ORDER = ("esm2", "ablang", "antiberty")
MODEL_DISPLAY = {
    "esm2": "ESM2-650M",
    "ablang": "AbLang-H",
    "antiberty": "AntiBERTy",
}
EXPECTED_COUNTS = {
    "train": 15128,
    "validation": 3242,
    "test": 3242,
}


# ======================================================================================
# Reproducibility
# ======================================================================================

def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ======================================================================================
# Data
# ======================================================================================

def normalize_sequence(seq: str) -> str:
    seq = "".join(str(seq).split()).upper()
    if not seq:
        raise ValueError("Encountered empty sequence")
    return seq


def parse_binary_label(value) -> int:
    if isinstance(value, (bool, np.bool_)):
        return int(value)

    if isinstance(value, (int, np.integer)):
        x = int(value)
        if x in (0, 1):
            return x

    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        x = int(value)
        if x in (0, 1):
            return x

    s = str(value).strip().lower()
    if s in {"0", "false", "negative", "nonbinder", "non-binder", "non_binding",
             "non-binding", "not bind", "not_bind", "no"}:
        return 0
    if s in {"1", "true", "positive", "binder", "binding", "bind", "yes"}:
        return 1

    raise ValueError(f"Cannot map label to binary 0/1: {value!r}")


def resolve_dataset_splits(ds):
    keys = set(ds.keys())

    train_key = "train" if "train" in keys else None
    val_key = None
    for k in ("validation", "valid", "val"):
        if k in keys:
            val_key = k
            break
    test_key = "test" if "test" in keys else None

    if train_key is None or val_key is None or test_key is None:
        raise RuntimeError(
            f"Expected train/validation/test splits. Found: {sorted(keys)}"
        )
    return train_key, val_key, test_key


def dataset_to_rows(split, split_name: str) -> List[dict]:
    if "sequence" not in split.column_names:
        raise KeyError(
            f"{split_name}: missing 'sequence'. columns={split.column_names}"
        )
    if "label" not in split.column_names:
        raise KeyError(
            f"{split_name}: missing 'label'. columns={split.column_names}"
        )

    rows = []
    for i in range(len(split)):
        r = split[i]
        rows.append({
            "sequence": normalize_sequence(r["sequence"]),
            "label": parse_binary_label(r["label"]),
            "_index": i,
        })
    return rows


def load_her2_data(data_dir: str) -> Tuple[List[dict], List[dict], List[dict]]:
    from datasets import load_from_disk

    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"HER2 dataset directory not found: {data_dir}")

    ds = load_from_disk(data_dir)
    train_key, val_key, test_key = resolve_dataset_splits(ds)

    train_rows = dataset_to_rows(ds[train_key], "train")
    val_rows = dataset_to_rows(ds[val_key], "validation")
    test_rows = dataset_to_rows(ds[test_key], "test")

    return train_rows, val_rows, test_rows


def validate_rows(rows: List[dict], split_name: str, expected_n: int) -> None:
    if len(rows) != expected_n:
        raise RuntimeError(
            f"{split_name}: expected {expected_n:,} rows, found {len(rows):,}. "
            "Refusing to continue on an unexpected HER2 split."
        )

    labels = Counter(int(r["label"]) for r in rows)
    lengths = np.asarray([len(r["sequence"]) for r in rows], dtype=np.int64)

    bad = [k for k in labels if k not in (0, 1)]
    if bad:
        raise RuntimeError(f"{split_name}: non-binary labels: {bad}")

    print(
        f"[{split_name:10s}] N={len(rows):5d} | "
        f"label0={labels.get(0,0):5d} label1={labels.get(1,0):5d} | "
        f"length min/median/mean/max="
        f"{lengths.min()}/{np.median(lengths):.1f}/{lengths.mean():.1f}/{lengths.max()}"
    )


class HER2Dataset(Dataset):
    def __init__(self, rows: List[dict]):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        return r["sequence"], int(r["label"]), idx


def collate_records(batch):
    seqs = [x[0] for x in batch]
    labels = torch.tensor([x[1] for x in batch], dtype=torch.long)
    idxs = [x[2] for x in batch]
    return seqs, labels, idxs


# ======================================================================================
# Metrics -- no sklearn
# ======================================================================================

def _average_ranks(values: np.ndarray) -> np.ndarray:
    n = len(values)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        v = values[order[i]]
        while j < n and values[order[j]] == v:
            j += 1
        avg_rank = ((i + 1) + j) / 2.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def roc_auc_binary(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos = y == 1
    neg = y == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _average_ranks(s)
    sum_pos = ranks[pos].sum()
    return float(
        (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    )


def average_precision_binary(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys == 1)
    ranks = np.arange(1, len(ys) + 1, dtype=np.float64)
    precision = tp / ranks
    return float(precision[ys == 1].sum() / n_pos)


def confusion_at_threshold(
    y_true: Sequence[int],
    y_score: Sequence[float],
    threshold: float,
) -> Tuple[int, int, int, int]:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pred = (s >= threshold).astype(np.int64)

    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return tp, tn, fp, fn


def accuracy_binary(y_true, y_score, threshold: float) -> float:
    tp, tn, fp, fn = confusion_at_threshold(y_true, y_score, threshold)
    denom = tp + tn + fp + fn
    return float((tp + tn) / denom) if denom else float("nan")


def f1_binary(y_true, y_score, threshold: float) -> float:
    tp, tn, fp, fn = confusion_at_threshold(y_true, y_score, threshold)
    denom = 2 * tp + fp + fn
    return float(0.0 if denom == 0 else (2 * tp) / denom)


def mcc_binary(y_true, y_score, threshold: float) -> float:
    tp, tn, fp, fn = confusion_at_threshold(y_true, y_score, threshold)
    denom = math.sqrt(
        (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    )
    return float(
        0.0 if denom == 0 else ((tp * tn - fp * fn) / denom)
    )


def select_youden_threshold(
    y_true: Sequence[int],
    y_score: Sequence[float],
) -> float:
    """
    Validation-only threshold selection by maximizing
    sensitivity + specificity - 1.
    """
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)

    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    ss = s[order]

    tp = 0
    fp = 0
    best_j = -float("inf")
    best_thr = 0.5
    i = 0
    n = len(y)

    while i < n:
        score = ss[i]
        j = i
        while j < n and ss[j] == score:
            if ys[j] == 1:
                tp += 1
            else:
                fp += 1
            j += 1

        tpr = tp / n_pos
        fpr = fp / n_neg
        youden = tpr - fpr

        if youden > best_j:
            best_j = youden
            best_thr = float(score)
        i = j

    return best_thr


def compute_metrics(
    y_true: Sequence[int],
    y_score: Sequence[float],
    threshold: float,
) -> Dict[str, float]:
    return {
        "roc_auc": roc_auc_binary(y_true, y_score),
        "pr_auc": average_precision_binary(y_true, y_score),
        "accuracy": accuracy_binary(y_true, y_score, threshold),
        "f1": f1_binary(y_true, y_score, threshold),
        "mcc": mcc_binary(y_true, y_score, threshold),
        "threshold": float(threshold),
    }


# ======================================================================================
# Models -- deliberately identical to the validated independent-baseline protocol
# ======================================================================================

def _mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(hidden.dtype)
    denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    return (hidden * mask.unsqueeze(-1)).sum(dim=1) / denom


class ESM2Classifier(nn.Module):
    def __init__(self, model_path: str, max_length: int = 512):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        print(f"[ESM2] loading from: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True,
        )
        self.encoder = AutoModel.from_pretrained(
            model_path,
            local_files_only=True,
        )
        self.hidden_size = int(self.encoder.config.hidden_size)
        self.classifier = nn.Linear(self.hidden_size, 2)
        self.max_length = int(max_length)

    def forward(self, seqs: List[str]) -> torch.Tensor:
        device = next(self.parameters()).device

        batch = self.tokenizer(
            seqs,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
            return_special_tokens_mask=True,
        )
        special = batch.pop("special_tokens_mask").to(device)
        batch = {k: v.to(device) for k, v in batch.items()}

        out = self.encoder(**batch)
        hidden = out.last_hidden_state
        mask = batch["attention_mask"].bool() & (~special.bool())
        pooled = _mean_pool(hidden, mask)

        return self.classifier(pooled)


class AbLangHClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        import ablang

        print("[AbLang-H] loading official heavy-chain weights")
        wrapper = ablang.pretrained("heavy", device="cpu")

        self.tokenizer = wrapper.tokenizer
        self.encoder = wrapper.AbRep
        self.hidden_size = int(wrapper.hparams.hidden_size)
        self.classifier = nn.Linear(self.hidden_size, 2)

    @staticmethod
    def _prepare(seqs: List[str]) -> List[str]:
        # Native AbLang uses '*' for unresolved/masked residues.
        return [s.replace("X", "*") for s in seqs]

    def forward(self, seqs: List[str]) -> torch.Tensor:
        device = next(self.parameters()).device
        seqs2 = self._prepare(seqs)

        tokens = self.tokenizer(
            seqs2,
            pad=True,
            device=device,
        )
        out = self.encoder(tokens)
        hidden = out.last_hidden_states

        # Match AbLang native sequence coding: average biological residues only.
        mask = torch.zeros(
            tokens.shape,
            dtype=torch.bool,
            device=device,
        )
        for i, s in enumerate(seqs2):
            L = min(len(s), hidden.shape[1] - 2)
            if L > 0:
                mask[i, 1:1 + L] = True

        pooled = _mean_pool(hidden, mask)
        return self.classifier(pooled)


class AntiBERTyClassifier(nn.Module):
    def __init__(self, max_length: int = 512):
        super().__init__()

        import antiberty
        import transformers
        from transformers import AutoModelForSequenceClassification

        pkg = os.path.dirname(os.path.realpath(antiberty.__file__))
        trained_dir = os.path.join(pkg, "trained_models")
        model_dir = os.path.join(
            trained_dir,
            "AntiBERTy_md_smooth",
        )
        vocab_file = os.path.join(
            trained_dir,
            "vocab.txt",
        )

        if not os.path.isdir(model_dir):
            raise FileNotFoundError(
                f"AntiBERTy model directory not found: {model_dir}"
            )
        if not os.path.isfile(vocab_file):
            raise FileNotFoundError(
                f"AntiBERTy vocab not found: {vocab_file}"
            )

        print(f"[AntiBERTy] loading from: {model_dir}")

        self.tokenizer = transformers.BertTokenizer(
            vocab_file=vocab_file,
            do_lower_case=False,
        )

        full = AutoModelForSequenceClassification.from_pretrained(
            model_dir,
            num_labels=2,
        )
        if not hasattr(full, "bert"):
            raise RuntimeError(
                "Loaded AntiBERTy checkpoint has no .bert encoder"
            )

        self.encoder = full.bert
        self.hidden_size = int(self.encoder.config.hidden_size)
        self.classifier = nn.Linear(self.hidden_size, 2)
        self.max_length = int(max_length)

        del full

    @staticmethod
    def _space_residues(seq: str) -> str:
        # Required by the bundled residue-level AntiBERTy vocabulary.
        return " ".join(list(seq))

    def forward(self, seqs: List[str]) -> torch.Tensor:
        device = next(self.parameters()).device
        spaced = [self._space_residues(s) for s in seqs]

        batch = self.tokenizer(
            spaced,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
            return_special_tokens_mask=True,
        )
        special = batch.pop("special_tokens_mask").to(device)
        batch = {k: v.to(device) for k, v in batch.items()}

        out = self.encoder(**batch)
        hidden = out.last_hidden_state
        mask = batch["attention_mask"].bool() & (~special.bool())
        pooled = _mean_pool(hidden, mask)

        return self.classifier(pooled)


def discover_esm2_path(user_path: str | None) -> str:
    candidates = []

    if user_path:
        candidates.append(user_path)
    if os.environ.get("ESM2_PATH"):
        candidates.append(os.environ["ESM2_PATH"])

    candidates.extend([
        DEFAULT_ESM2_PATH,
        "/HARD-DATA/GPJ/LLMModels/models/facebook/esm2_t33_650M_UR50D",
        "/HARD-DRIVE/GPJ/LLMModels/models/facebook/esm2_t33_650M_UR50D",
        "/HARD-DRIVE/GPJ/drugDiscovery/LLMModels/esm2_t33_650M_UR50D",
    ])

    for p in candidates:
        if (
            p
            and os.path.isdir(p)
            and os.path.isfile(os.path.join(p, "config.json"))
        ):
            return p

    try:
        from transformers import AutoConfig

        model_id = "facebook/esm2_t33_650M_UR50D"
        AutoConfig.from_pretrained(
            model_id,
            local_files_only=True,
        )
        return model_id
    except Exception:
        pass

    raise FileNotFoundError(
        "Could not locate local ESM2-650M. "
        "Pass --esm2_path explicitly. No network download is attempted."
    )


def build_model(
    model_name: str,
    esm2_path: str | None,
    max_length: int,
) -> nn.Module:
    if model_name == "esm2":
        return ESM2Classifier(
            discover_esm2_path(esm2_path),
            max_length=max_length,
        )
    if model_name == "ablang":
        return AbLangHClassifier()
    if model_name == "antiberty":
        return AntiBERTyClassifier(
            max_length=max_length,
        )
    raise ValueError(model_name)


# ======================================================================================
# Training / prediction
# ======================================================================================

def model_batch_config(model_name: str, args) -> Tuple[int, int, int]:
    """
    Return:
      train micro-batch,
      gradient accumulation,
      evaluation batch.

    Default effective training batch = 64 for all three models.
    """
    if model_name == "esm2":
        return (
            args.esm2_batch_size,
            args.esm2_grad_accum,
            args.esm2_eval_batch_size,
        )
    if model_name == "ablang":
        return (
            args.ablang_batch_size,
            args.ablang_grad_accum,
            args.ablang_eval_batch_size,
        )
    if model_name == "antiberty":
        return (
            args.antiberty_batch_size,
            args.antiberty_grad_accum,
            args.antiberty_eval_batch_size,
        )
    raise ValueError(model_name)


def make_loader(
    rows: List[dict],
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)

    return DataLoader(
        HER2Dataset(rows),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_records,
        generator=g,
        drop_last=False,
        persistent_workers=(num_workers > 0),
    )


def amp_context(
    device: torch.device,
    use_amp: bool,
    amp_dtype,
):
    if device.type == "cuda" and use_amp:
        return torch.autocast(
            device_type="cuda",
            dtype=amp_dtype,
        )
    return contextlib.nullcontext()


@torch.no_grad()
def predict(
    model: nn.Module,
    rows: List[dict],
    batch_size: int,
    device: torch.device,
    num_workers: int,
    use_amp: bool,
    amp_dtype,
) -> np.ndarray:
    model.eval()

    loader = make_loader(
        rows,
        batch_size=batch_size,
        shuffle=False,
        seed=0,
        num_workers=num_workers,
    )

    probs = np.zeros(len(rows), dtype=np.float64)

    for seqs, labels, idxs in loader:
        with amp_context(
            device,
            use_amp,
            amp_dtype,
        ):
            logits = model(seqs)
            p = torch.softmax(
                logits.float(),
                dim=-1,
            )[:, 1]

        p = p.detach().cpu().numpy()

        for idx, value in zip(idxs, p):
            probs[int(idx)] = float(value)

    return probs


def save_predictions(
    path: str,
    rows: List[dict],
    probs: Sequence[float],
    threshold: float,
) -> None:
    Path(path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        w = csv.writer(f)
        w.writerow([
            "index",
            "label",
            "prob",
            "pred",
            "sequence",
        ])

        for i, (r, p) in enumerate(
            zip(rows, probs)
        ):
            w.writerow([
                i,
                int(r["label"]),
                f"{float(p):.10f}",
                int(float(p) >= threshold),
                r["sequence"],
            ])


def safe_torch_load(path: str, map_location):
    try:
        return torch.load(
            path,
            map_location=map_location,
            weights_only=False,
        )
    except TypeError:
        return torch.load(
            path,
            map_location=map_location,
        )


def run_one(
    model_name: str,
    seed: int,
    train_rows: List[dict],
    val_rows: List[dict],
    test_rows: List[dict],
    args,
    device: torch.device,
) -> dict:
    display = MODEL_DISPLAY[model_name]

    run_dir = os.path.join(
        args.out_dir,
        model_name,
        f"seed{seed}",
    )
    os.makedirs(
        run_dir,
        exist_ok=True,
    )

    metrics_path = os.path.join(
        run_dir,
        "metrics.json",
    )
    ckpt_path = os.path.join(
        run_dir,
        "best_model.pt",
    )

    if (
        os.path.isfile(metrics_path)
        and not args.force
    ):
        print(
            f"[SKIP] {display} seed={seed}: "
            f"{metrics_path}"
        )
        with open(
            metrics_path,
            "r",
            encoding="utf-8",
        ) as f:
            return json.load(f)

    print("\n" + "=" * 112)
    print(
        f"HER2 FROZEN-TEST BASELINE | "
        f"{display} | seed={seed}"
    )
    print("=" * 112)

    set_seed(seed)

    train_bs, grad_accum, eval_bs = model_batch_config(
        model_name,
        args,
    )

    print(
        f"train micro-batch={train_bs} | "
        f"grad_accum={grad_accum} | "
        f"effective_batch={train_bs * grad_accum}"
    )
    print(
        f"eval batch={eval_bs} | "
        f"epochs={args.epochs} | "
        f"lr={args.lr}"
    )

    model = build_model(
        model_name,
        args.esm2_path,
        args.max_length,
    )
    model.to(device)

    # Full encoder fine-tuning for all baselines.
    for p in model.parameters():
        p.requires_grad_(True)

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )
    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        f"parameters total={total_params/1e6:.2f}M | "
        f"trainable={trainable_params/1e6:.2f}M"
    )

    train_loader = make_loader(
        train_rows,
        batch_size=train_bs,
        shuffle=True,
        seed=seed,
        num_workers=args.num_workers,
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    steps_per_epoch = math.ceil(
        len(train_loader) / grad_accum
    )
    total_steps = steps_per_epoch * args.epochs

    try:
        from transformers import get_linear_schedule_with_warmup

        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=0,
            num_training_steps=total_steps,
        )
    except Exception:
        scheduler = None

    use_amp = (
        device.type == "cuda"
        and not args.no_amp
    )

    if (
        use_amp
        and hasattr(torch.cuda, "is_bf16_supported")
        and torch.cuda.is_bf16_supported()
    ):
        amp_dtype = torch.bfloat16
        use_scaler = False
    elif use_amp:
        amp_dtype = torch.float16
        use_scaler = True
    else:
        amp_dtype = torch.float32
        use_scaler = False

    scaler = torch.cuda.amp.GradScaler(
        enabled=use_scaler,
    )

    print(
        f"AMP={use_amp} | "
        f"dtype={amp_dtype} | "
        f"grad_scaler={use_scaler}"
    )

    best_val_auc = -float("inf")
    best_epoch = -1
    history = []

    for epoch in range(
        1,
        args.epochs + 1,
    ):
        model.train()
        optimizer.zero_grad(
            set_to_none=True,
        )

        running_loss = 0.0
        n_seen = 0
        t0 = time.time()

        for step, (
            seqs,
            labels,
            idxs,
        ) in enumerate(
            train_loader,
            1,
        ):
            labels = labels.to(
                device,
                non_blocking=True,
            )

            with amp_context(
                device,
                use_amp,
                amp_dtype,
            ):
                logits = model(seqs)
                loss = criterion(
                    logits,
                    labels,
                )
                loss_for_backward = (
                    loss / grad_accum
                )

            if use_scaler:
                scaler.scale(
                    loss_for_backward
                ).backward()
            else:
                loss_for_backward.backward()

            do_step = (
                step % grad_accum == 0
                or step == len(train_loader)
            )

            if do_step:
                if use_scaler:
                    scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    args.max_grad_norm,
                )

                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                optimizer.zero_grad(
                    set_to_none=True,
                )

                if scheduler is not None:
                    scheduler.step()

            running_loss += (
                float(loss.detach().cpu())
                * len(seqs)
            )
            n_seen += len(seqs)

        train_loss = (
            running_loss
            / max(1, n_seen)
        )

        val_probs = predict(
            model,
            val_rows,
            eval_bs,
            device,
            args.num_workers,
            use_amp,
            amp_dtype,
        )
        val_y = [
            int(r["label"])
            for r in val_rows
        ]

        # Threshold is selected on validation only.
        val_threshold = select_youden_threshold(
            val_y,
            val_probs,
        )
        val_metrics = compute_metrics(
            val_y,
            val_probs,
            val_threshold,
        )

        elapsed = time.time() - t0

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation": val_metrics,
            "elapsed_sec": elapsed,
        })

        print(
            f"epoch={epoch:02d} | "
            f"loss={train_loss:.6f} | "
            f"VAL AUC={val_metrics['roc_auc']:.6f} | "
            f"PR={val_metrics['pr_auc']:.6f} | "
            f"F1={val_metrics['f1']:.6f} | "
            f"MCC={val_metrics['mcc']:.6f} | "
            f"thr={val_threshold:.6f} | "
            f"{elapsed:.1f}s"
        )

        if (
            val_metrics["roc_auc"]
            > best_val_auc
        ):
            best_val_auc = float(
                val_metrics["roc_auc"]
            )
            best_epoch = epoch

            torch.save({
                "experiment": "her2_independent_baselines_final",
                "model_name": model_name,
                "display_name": display,
                "seed": seed,
                "epoch": epoch,
                "validation_roc_auc": best_val_auc,
                "model_state": model.state_dict(),
            }, ckpt_path)

            print(
                "  -> saved validation-best "
                f"checkpoint: {ckpt_path}"
            )

        with open(
            os.path.join(
                run_dir,
                "history.json",
            ),
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                history,
                f,
                indent=2,
            )

    if (
        best_epoch < 0
        or not os.path.isfile(ckpt_path)
    ):
        raise RuntimeError(
            "No validation-best checkpoint was saved"
        )

    print(
        f"\nReloading validation-best checkpoint: "
        f"epoch={best_epoch}, "
        f"VAL AUC={best_val_auc:.6f}"
    )

    ckpt = safe_torch_load(
        ckpt_path,
        map_location=device,
    )
    model.load_state_dict(
        ckpt["model_state"],
        strict=True,
    )
    model.eval()

    # Freeze all decisions on validation.
    val_probs = predict(
        model,
        val_rows,
        eval_bs,
        device,
        args.num_workers,
        use_amp,
        amp_dtype,
    )
    val_y = [
        int(r["label"])
        for r in val_rows
    ]

    frozen_threshold = select_youden_threshold(
        val_y,
        val_probs,
    )
    val_metrics = compute_metrics(
        val_y,
        val_probs,
        frozen_threshold,
    )

    # One-shot frozen TEST evaluation.
    test_probs = predict(
        model,
        test_rows,
        eval_bs,
        device,
        args.num_workers,
        use_amp,
        amp_dtype,
    )
    test_y = [
        int(r["label"])
        for r in test_rows
    ]
    test_metrics = compute_metrics(
        test_y,
        test_probs,
        frozen_threshold,
    )

    save_predictions(
        os.path.join(
            run_dir,
            "validation_predictions.csv",
        ),
        val_rows,
        val_probs,
        frozen_threshold,
    )
    save_predictions(
        os.path.join(
            run_dir,
            "test_predictions.csv",
        ),
        test_rows,
        test_probs,
        frozen_threshold,
    )

    result = {
        "experiment": "her2_independent_baselines_final",
        "model": model_name,
        "display_name": display,
        "seed": seed,
        "best_epoch": best_epoch,
        "selection_metric": "validation ROC-AUC",
        "threshold_source": "validation Youden J",
        "threshold": frozen_threshold,
        "protocol": {
            "full_encoder_finetuning": True,
            "head": "mean pooling + linear 2-class head",
            "epochs": args.epochs,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "max_grad_norm": args.max_grad_norm,
            "test_tuning": "NONE",
        },
        "data": {
            "train": len(train_rows),
            "validation": len(val_rows),
            "test": len(test_rows),
        },
        "validation": val_metrics,
        "independent_test": test_metrics,
    }

    with open(
        metrics_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            result,
            f,
            indent=2,
        )

    print("\n" + "-" * 112)
    print(
        f"FINAL FROZEN TEST | "
        f"{display} | seed={seed}"
    )
    print("-" * 112)
    print(
        json.dumps(
            test_metrics,
            indent=2,
        )
    )
    print(f"Saved: {metrics_path}")

    del model, optimizer, scheduler, scaler
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


# ======================================================================================
# Summary
# ======================================================================================

def summarize(
    out_dir: str,
    models: Sequence[str],
    seeds: Sequence[int],
) -> dict:
    metric_names = [
        "roc_auc",
        "pr_auc",
        "accuracy",
        "f1",
        "mcc",
    ]

    summary = {}
    csv_rows = []

    for model_name in models:
        results = []

        for seed in seeds:
            path = os.path.join(
                out_dir,
                model_name,
                f"seed{seed}",
                "metrics.json",
            )

            if os.path.isfile(path):
                with open(
                    path,
                    "r",
                    encoding="utf-8",
                ) as f:
                    results.append(
                        json.load(f)
                    )

        if not results:
            continue

        model_summary = {
            "display_name": MODEL_DISPLAY[model_name],
            "n_seeds": len(results),
            "seeds": [r["seed"] for r in results],
            "test": {},
        }

        for metric in metric_names:
            vals = [
                float(
                    r["independent_test"][metric]
                )
                for r in results
            ]

            mean = float(
                statistics.mean(vals)
            )
            sd = (
                float(statistics.stdev(vals))
                if len(vals) >= 2
                else float("nan")
            )

            model_summary["test"][metric] = {
                "mean": mean,
                "sd": sd,
                "values": vals,
            }

            csv_rows.append({
                "model": MODEL_DISPLAY[model_name],
                "metric": metric,
                "mean": mean,
                "sd": sd,
                "n_seeds": len(vals),
                "values": ";".join(
                    f"{v:.10f}"
                    for v in vals
                ),
            })

        summary[model_name] = model_summary

    os.makedirs(
        out_dir,
        exist_ok=True,
    )

    with open(
        os.path.join(
            out_dir,
            "summary.json",
        ),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            summary,
            f,
            indent=2,
        )

    with open(
        os.path.join(
            out_dir,
            "summary.csv",
        ),
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "metric",
                "mean",
                "sd",
                "n_seeds",
                "values",
            ],
        )
        w.writeheader()
        w.writerows(csv_rows)

    print("\n" + "=" * 112)
    print("HER2 FROZEN-TEST BASELINES — 3-SEED SUMMARY")
    print("=" * 112)

    for model_name in models:
        if model_name not in summary:
            continue

        s = summary[model_name]["test"]

        print(
            f"{MODEL_DISPLAY[model_name]:12s} | "
            f"ROC-AUC {s['roc_auc']['mean']:.6f} ± {s['roc_auc']['sd']:.6f} | "
            f"PR-AUC {s['pr_auc']['mean']:.6f} ± {s['pr_auc']['sd']:.6f} | "
            f"F1 {s['f1']['mean']:.6f} ± {s['f1']['sd']:.6f} | "
            f"MCC {s['mcc']['mean']:.6f} ± {s['mcc']['sd']:.6f} | "
            f"ACC {s['accuracy']['mean']:.6f} ± {s['accuracy']['sd']:.6f}"
        )

    print(
        "\nSaved:",
        os.path.join(
            out_dir,
            "summary.csv",
        ),
    )
    print(
        "Saved:",
        os.path.join(
            out_dir,
            "summary.json",
        ),
    )
    print("=" * 112)

    return summary


# ======================================================================================
# Preflight
# ======================================================================================

def check_dependencies(
    models: Sequence[str],
    args,
) -> Dict[str, dict]:
    status = {}

    try:
        import datasets
        status["datasets"] = {
            "ok": True,
            "version": getattr(
                datasets,
                "__version__",
                "unknown",
            ),
        }
    except Exception as e:
        status["datasets"] = {
            "ok": False,
            "error": repr(e),
        }

    try:
        import transformers
        status["transformers"] = {
            "ok": True,
            "version": getattr(
                transformers,
                "__version__",
                "unknown",
            ),
        }
    except Exception as e:
        status["transformers"] = {
            "ok": False,
            "error": repr(e),
        }

    if "ablang" in models:
        try:
            import ablang
            status["ablang"] = {
                "ok": True,
                "version": getattr(
                    ablang,
                    "__version__",
                    "unknown",
                ),
            }
        except Exception as e:
            status["ablang"] = {
                "ok": False,
                "error": repr(e),
            }

    if "antiberty" in models:
        try:
            import antiberty

            pkg = os.path.dirname(
                os.path.realpath(
                    antiberty.__file__
                )
            )
            model_dir = os.path.join(
                pkg,
                "trained_models",
                "AntiBERTy_md_smooth",
            )
            vocab = os.path.join(
                pkg,
                "trained_models",
                "vocab.txt",
            )

            status["antiberty"] = {
                "ok": (
                    os.path.isdir(model_dir)
                    and os.path.isfile(vocab)
                ),
                "package_dir": pkg,
                "model_dir": model_dir,
                "vocab": vocab,
            }
        except Exception as e:
            status["antiberty"] = {
                "ok": False,
                "error": repr(e),
            }

    if "esm2" in models:
        try:
            p = discover_esm2_path(
                args.esm2_path
            )
            status["esm2"] = {
                "ok": True,
                "path": p,
            }
        except Exception as e:
            status["esm2"] = {
                "ok": False,
                "error": repr(e),
            }

    return status


def preflight(
    models: Sequence[str],
    args,
    device: torch.device,
) -> None:
    print("\n" + "=" * 112)
    print("HER2 INDEPENDENT BASELINES — PREFLIGHT")
    print("=" * 112)

    deps = check_dependencies(
        models,
        args,
    )

    print(json.dumps(
        deps,
        indent=2,
    ))

    failed = {
        k: v
        for k, v in deps.items()
        if not v.get("ok", False)
    }
    if failed:
        raise RuntimeError(
            "Dependency/model preflight failure:\n"
            + json.dumps(
                failed,
                indent=2,
            )
        )

    train_rows, val_rows, test_rows = load_her2_data(
        args.data_dir
    )

    print("\nDATA")
    validate_rows(
        train_rows,
        "train",
        EXPECTED_COUNTS["train"],
    )
    validate_rows(
        val_rows,
        "validation",
        EXPECTED_COUNTS["validation"],
    )
    validate_rows(
        test_rows,
        "test",
        EXPECTED_COUNTS["test"],
    )

    # Ensure TEST is not accidentally duplicated wholesale.
    train_seq = {
        r["sequence"]
        for r in train_rows
    }
    val_seq = {
        r["sequence"]
        for r in val_rows
    }
    test_seq = {
        r["sequence"]
        for r in test_rows
    }

    print(
        f"exact sequence overlap | "
        f"train∩val={len(train_seq & val_seq)} | "
        f"train∩test={len(train_seq & test_seq)} | "
        f"val∩test={len(val_seq & test_seq)}"
    )
    print(
        "NOTE: overlap is reported diagnostically only; "
        "the predefined ATUE/Mason split is not modified."
    )

    smoke = [
        train_rows[0]["sequence"],
        train_rows[1]["sequence"],
    ]

    print("\nMODEL FORWARD/BACKWARD SMOKE TESTS")

    for name in models:
        print(
            f"\n[preflight] "
            f"{MODEL_DISPLAY[name]}"
        )

        model = build_model(
            name,
            args.esm2_path,
            args.max_length,
        ).to(device)

        model.train()

        logits = model(smoke)
        target = torch.tensor(
            [0, 1],
            dtype=torch.long,
            device=device,
        )
        loss = nn.CrossEntropyLoss()(
            logits,
            target,
        )
        loss.backward()

        print(
            f"  logits={tuple(logits.shape)} | "
            f"loss={float(loss.detach().cpu()):.6f} | "
            "backward=PASS"
        )

        del model, logits, loss, target
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    manifest = {
        "experiment": "her2_independent_baselines_final",
        "status": "PASS",
        "data_dir": args.data_dir,
        "expected_counts": EXPECTED_COUNTS,
        "models": list(models),
        "seeds": list(args.seeds),
        "dependencies": deps,
        "protocol": {
            "full_encoder_finetuning": True,
            "linear_head": True,
            "epochs": args.epochs,
            "lr": args.lr,
            "checkpoint_selection": "validation ROC-AUC",
            "threshold_selection": "validation Youden J",
            "test_tuning": "NONE",
        },
    }

    os.makedirs(
        args.out_dir,
        exist_ok=True,
    )

    with open(
        os.path.join(
            args.out_dir,
            "preflight_manifest.json",
        ),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            manifest,
            f,
            indent=2,
        )

    print("\nPREFLIGHT PASS")
    print(
        "Next: --stage launch --devices 0,1,2"
    )
    print("=" * 112)


# ======================================================================================
# Multi-GPU launcher
# ======================================================================================

def _launch_worker(
    gpu: str,
    jobs: "queue.Queue[Tuple[str, int]]",
    args,
    failures: list,
):
    while True:
        try:
            model_name, seed = jobs.get_nowait()
        except queue.Empty:
            return

        log_dir = os.path.join(
            args.out_dir,
            "logs",
        )
        os.makedirs(
            log_dir,
            exist_ok=True,
        )
        log_path = os.path.join(
            log_dir,
            f"{model_name}_seed{seed}.log",
        )

        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--stage", "run",
            "--models", model_name,
            "--seeds", str(seed),
            "--data_dir", args.data_dir,
            "--out_dir", args.out_dir,
            "--epochs", str(args.epochs),
            "--lr", str(args.lr),
            "--weight_decay", str(args.weight_decay),
            "--max_grad_norm", str(args.max_grad_norm),
            "--max_length", str(args.max_length),
            "--num_workers", str(args.num_workers),
            "--esm2_batch_size", str(args.esm2_batch_size),
            "--esm2_grad_accum", str(args.esm2_grad_accum),
            "--esm2_eval_batch_size", str(args.esm2_eval_batch_size),
            "--ablang_batch_size", str(args.ablang_batch_size),
            "--ablang_grad_accum", str(args.ablang_grad_accum),
            "--ablang_eval_batch_size", str(args.ablang_eval_batch_size),
            "--antiberty_batch_size", str(args.antiberty_batch_size),
            "--antiberty_grad_accum", str(args.antiberty_grad_accum),
            "--antiberty_eval_batch_size", str(args.antiberty_eval_batch_size),
        ]

        if args.esm2_path:
            cmd += [
                "--esm2_path",
                args.esm2_path,
            ]
        if args.no_amp:
            cmd += ["--no_amp"]
        if args.force:
            cmd += ["--force"]

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)

        print(
            f"[launch] GPU {gpu} -> "
            f"{MODEL_DISPLAY[model_name]} seed={seed} | "
            f"log={log_path}"
        )

        with open(
            log_path,
            "w",
            encoding="utf-8",
        ) as logf:
            proc = subprocess.run(
                cmd,
                stdout=logf,
                stderr=subprocess.STDOUT,
                env=env,
            )

        if proc.returncode != 0:
            failures.append({
                "gpu": gpu,
                "model": model_name,
                "seed": seed,
                "returncode": proc.returncode,
                "log": log_path,
            })

        jobs.task_done()


def launch_jobs(args):
    devices = [
        x.strip()
        for x in args.devices.split(",")
        if x.strip()
    ]
    if not devices:
        raise ValueError(
            "--devices must contain at least one GPU id"
        )

    jobs = queue.Queue()

    # Put ESM2 first because it is the slowest/heaviest.
    ordered_models = [
        m
        for m in ("esm2", "ablang", "antiberty")
        if m in args.models
    ]

    for model_name in ordered_models:
        for seed in args.seeds:
            metrics_path = os.path.join(
                args.out_dir,
                model_name,
                f"seed{seed}",
                "metrics.json",
            )
            if (
                os.path.isfile(metrics_path)
                and not args.force
            ):
                print(
                    f"[launch skip] "
                    f"{MODEL_DISPLAY[model_name]} "
                    f"seed={seed}: already complete"
                )
                continue

            jobs.put(
                (model_name, seed)
            )

    if jobs.empty():
        print(
            "No pending jobs. "
            "All requested model/seed runs already have metrics.json."
        )
        return

    failures = []
    threads = []

    for gpu in devices:
        t = threading.Thread(
            target=_launch_worker,
            args=(
                gpu,
                jobs,
                args,
                failures,
            ),
            daemon=False,
        )
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

    print("\n" + "=" * 112)
    print("LAUNCH COMPLETE")

    if failures:
        print(
            json.dumps(
                failures,
                indent=2,
            )
        )
        raise RuntimeError(
            f"{len(failures)} launched jobs failed. "
            "Inspect the listed log files."
        )

    print("All launched jobs completed successfully.")
    print(
        "Next: python "
        f"{os.path.basename(__file__)} "
        "--stage summarize"
    )
    print("=" * 112)


# ======================================================================================
# CLI
# ======================================================================================

def parse_args():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    p.add_argument(
        "--stage",
        choices=[
            "preflight",
            "run",
            "launch",
            "summarize",
            "all",
        ],
        default="preflight",
    )

    p.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_ORDER,
        default=list(MODEL_ORDER),
    )
    p.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_SEEDS),
    )

    p.add_argument(
        "--data_dir",
        default=DEFAULT_DATA_DIR,
    )
    p.add_argument(
        "--out_dir",
        default=DEFAULT_OUT_DIR,
    )
    p.add_argument(
        "--esm2_path",
        default=DEFAULT_ESM2_PATH,
    )

    p.add_argument(
        "--device",
        default="cuda",
    )
    p.add_argument(
        "--devices",
        default="0,1,2",
        help="comma-separated GPU ids used by --stage launch",
    )

    p.add_argument(
        "--epochs",
        type=int,
        default=10,
    )
    p.add_argument(
        "--lr",
        type=float,
        default=1e-5,
    )
    p.add_argument(
        "--weight_decay",
        type=float,
        default=0.01,
    )
    p.add_argument(
        "--max_grad_norm",
        type=float,
        default=1.0,
    )
    p.add_argument(
        "--max_length",
        type=int,
        default=512,
    )
    p.add_argument(
        "--num_workers",
        type=int,
        default=2,
    )

    p.add_argument(
        "--no_amp",
        action="store_true",
    )
    p.add_argument(
        "--force",
        action="store_true",
    )

    # Defaults match the validated independent-baseline trainer:
    # effective training batch = 64.
    # These are safe defaults for large-memory GPUs.
    p.add_argument(
        "--esm2_batch_size",
        type=int,
        default=32,
    )
    p.add_argument(
        "--esm2_grad_accum",
        type=int,
        default=2,
    )
    p.add_argument(
        "--esm2_eval_batch_size",
        type=int,
        default=64,
    )

    p.add_argument(
        "--ablang_batch_size",
        type=int,
        default=64,
    )
    p.add_argument(
        "--ablang_grad_accum",
        type=int,
        default=1,
    )
    p.add_argument(
        "--ablang_eval_batch_size",
        type=int,
        default=128,
    )

    p.add_argument(
        "--antiberty_batch_size",
        type=int,
        default=64,
    )
    p.add_argument(
        "--antiberty_grad_accum",
        type=int,
        default=1,
    )
    p.add_argument(
        "--antiberty_eval_batch_size",
        type=int,
        default=128,
    )

    return p.parse_args()


def main():
    args = parse_args()

    if args.stage == "summarize":
        summarize(
            args.out_dir,
            args.models,
            args.seeds,
        )
        return

    if args.stage == "launch":
        launch_jobs(args)
        return

    if (
        args.device.startswith("cuda")
        and not torch.cuda.is_available()
    ):
        raise RuntimeError(
            "CUDA requested but torch.cuda.is_available() is False"
        )

    device = torch.device(args.device)

    if args.stage in ("preflight", "all"):
        preflight(
            args.models,
            args,
            device,
        )
        if args.stage == "preflight":
            return

    train_rows, val_rows, test_rows = load_her2_data(
        args.data_dir
    )

    validate_rows(
        train_rows,
        "train",
        EXPECTED_COUNTS["train"],
    )
    validate_rows(
        val_rows,
        "validation",
        EXPECTED_COUNTS["validation"],
    )
    validate_rows(
        test_rows,
        "test",
        EXPECTED_COUNTS["test"],
    )

    if args.stage in ("run", "all"):
        for model_name in args.models:
            for seed in args.seeds:
                run_one(
                    model_name,
                    seed,
                    train_rows,
                    val_rows,
                    test_rows,
                    args,
                    device,
                )

    if args.stage == "all":
        summarize(
            args.out_dir,
            args.models,
            args.seeds,
        )


if __name__ == "__main__":
    main()
