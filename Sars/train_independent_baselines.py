#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Task4 independent-evaluation baselines (3-seed, standalone)

Models:
  1) ESM2-650M
  2) AbLang-H
  3) AntiBERTy

Protocol:
  - frozen Task4 independent split:
      train.jsonl / val.jsonl / test.jsonl
  - binary sequence classifier trained from profile disease labels
  - full encoder fine-tuning + the same linear 2-class head for all models
  - 10 epochs, AdamW, lr=1e-5, linear LR decay
  - best checkpoint selected ONLY by validation sequence ROC-AUC
  - sequence decision threshold selected ONLY on validation sequences by Youden J
  - profile decision threshold selected ONLY on validation profiles by Youden J
  - profile score = sorted symmetric trimmed mean of sequence probabilities
    (default 5% from each tail, matching the frozen Task4 pipeline)
  - final test evaluated once from the validation-selected checkpoint/thresholds
  - no sklearn dependency

Outputs:
  results/task4_independent_baselines_v1/<model>/seed<seed>/
      best_model.pt
      history.json
      val_sequence_predictions.csv
      val_profile_predictions.csv
      test_sequence_predictions.csv
      test_profile_predictions.csv
      metrics.json
  results/task4_independent_baselines_v1/summary.csv
  results/task4_independent_baselines_v1/summary.json
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import glob
import json
import math
import os
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


# ======================================================================================
# Defaults
# ======================================================================================

DEFAULT_DATA_DIR = "/HARD-DRIVE/GPJ/drugDiscovery/sars/datas/task4_independent_v1"
DEFAULT_OUT_DIR = "/HARD-DRIVE/GPJ/drugDiscovery/sars/results/task4_independent_baselines_v1"
DEFAULT_SEEDS = (42, 888, 2026)
MODEL_ORDER = ("esm2", "ablang", "antiberty")
MODEL_DISPLAY = {
    "esm2": "ESM2-650M",
    "ablang": "AbLang-H",
    "antiberty": "AntiBERTy",
}
EXPECTED_COUNTS = {
    "train": 20100,
    "val": 4603,
    "test": 5076,
}
EXPECTED_PROFILES = {
    "train": 148,
    "val": 32,
    "test": 40,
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
    # Determinism where practical. We deliberately do not force
    # torch.use_deterministic_algorithms(True), because some transformer kernels may fail.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ======================================================================================
# Data
# ======================================================================================

def read_jsonl(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception as e:
                raise RuntimeError(f"Bad JSON at {path}:{line_no}: {e}") from e
            rows.append(obj)
    return rows


def disease_to_label(value) -> int:
    if value is None:
        return 0
    s = str(value).strip().lower()
    if s in {"", "none", "healthy", "health", "control", "0", "false", "negative"}:
        return 0
    if s in {"sars-cov-2", "sars_cov_2", "sarscov2", "covid", "covid-19", "1", "true", "positive"}:
        return 1
    # The frozen Task4 independent set is binary (healthy vs SARS-CoV-2).
    # Treat any non-healthy disease label as positive, matching the original EATLM convention.
    return 1


def normalize_sequence(seq: str) -> str:
    """Minimal normalization shared across models: uppercase and remove whitespace only."""
    seq = "".join(str(seq).split()).upper()
    if not seq:
        raise ValueError("Encountered an empty antibody sequence")
    return seq


def prepare_rows(rows: List[dict], split_name: str) -> List[dict]:
    out = []
    for i, r in enumerate(rows):
        if "sequence" not in r:
            raise KeyError(f"{split_name} row {i} has no 'sequence' field")
        if "Run" not in r:
            raise KeyError(f"{split_name} row {i} has no 'Run' field")
        if "Disease" not in r:
            raise KeyError(f"{split_name} row {i} has no 'Disease' field")
        rr = dict(r)
        rr["sequence"] = normalize_sequence(rr["sequence"])
        rr["label"] = disease_to_label(rr["Disease"])
        rr["_index"] = i
        out.append(rr)
    return out


def validate_split(rows: List[dict], split_name: str, expected_n: int | None = None,
                   expected_profiles: int | None = None) -> None:
    if expected_n is not None and len(rows) != expected_n:
        raise RuntimeError(
            f"{split_name}: expected {expected_n} sequences, found {len(rows)}. "
            "Refusing to train on an unexpected split."
        )
    runs = defaultdict(list)
    for r in rows:
        runs[str(r["Run"])].append(int(r["label"]))
    if expected_profiles is not None and len(runs) != expected_profiles:
        raise RuntimeError(
            f"{split_name}: expected {expected_profiles} profiles/Runs, found {len(runs)}."
        )
    inconsistent = [k for k, ys in runs.items() if len(set(ys)) != 1]
    if inconsistent:
        raise RuntimeError(f"{split_name}: inconsistent labels inside Runs, e.g. {inconsistent[:5]}")
    counts = Counter(int(r["label"]) for r in rows)
    print(
        f"[{split_name}] sequences={len(rows)} profiles={len(runs)} "
        f"label0={counts.get(0,0)} label1={counts.get(1,0)}"
    )


class Task4Dataset(Dataset):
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
# Metrics (no sklearn)
# ======================================================================================

def _average_ranks(values: np.ndarray) -> np.ndarray:
    """1-based average ranks with exact tie handling."""
    n = len(values)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        v = values[order[i]]
        while j < n and values[order[j]] == v:
            j += 1
        # sorted positions i..j-1 correspond to 1-based ranks i+1..j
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
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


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


def confusion_at_threshold(y_true, y_score, threshold: float) -> Tuple[int, int, int, int]:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pred = (s >= threshold).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return tp, tn, fp, fn


def f1_binary(y_true, y_score, threshold: float) -> float:
    tp, tn, fp, fn = confusion_at_threshold(y_true, y_score, threshold)
    denom = 2 * tp + fp + fn
    return float(0.0 if denom == 0 else (2 * tp) / denom)


def mcc_binary(y_true, y_score, threshold: float) -> float:
    tp, tn, fp, fn = confusion_at_threshold(y_true, y_score, threshold)
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float(0.0 if denom == 0 else ((tp * tn - fp * fn) / denom))


def accuracy_binary(y_true, y_score, threshold: float) -> float:
    tp, tn, fp, fn = confusion_at_threshold(y_true, y_score, threshold)
    total = tp + tn + fp + fn
    return float((tp + tn) / total) if total else float("nan")


def select_youden_threshold(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Choose threshold on validation data only by maximizing sensitivity + specificity - 1."""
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


def compute_metrics(y_true, y_score, threshold: float) -> Dict[str, float]:
    return {
        "roc_auc": roc_auc_binary(y_true, y_score),
        "pr_auc": average_precision_binary(y_true, y_score),
        "accuracy": accuracy_binary(y_true, y_score, threshold),
        "f1": f1_binary(y_true, y_score, threshold),
        "mcc": mcc_binary(y_true, y_score, threshold),
        "threshold": float(threshold),
    }


def trimmed_mean(values: Sequence[float], fraction: float) -> float:
    x = np.sort(np.asarray(values, dtype=np.float64))
    if len(x) == 0:
        return float("nan")
    k = int(math.floor(len(x) * fraction))
    if k <= 0:
        return float(x.mean())
    if 2 * k >= len(x):
        return float(x.mean())
    return float(x[k:len(x)-k].mean())


def aggregate_profiles(rows: List[dict], probs: Sequence[float], trim_fraction: float):
    by_run = defaultdict(lambda: {"label": None, "disease": None, "probs": []})
    for r, p in zip(rows, probs):
        run = str(r["Run"])
        y = int(r["label"])
        if by_run[run]["label"] is None:
            by_run[run]["label"] = y
            by_run[run]["disease"] = r.get("Disease", "")
        elif by_run[run]["label"] != y:
            raise RuntimeError(f"Conflicting labels within Run={run}")
        by_run[run]["probs"].append(float(p))

    profile_rows = []
    for run in sorted(by_run.keys()):
        item = by_run[run]
        score = trimmed_mean(item["probs"], trim_fraction)
        profile_rows.append({
            "Run": run,
            "Disease": item["disease"],
            "label": int(item["label"]),
            "n_sequences": len(item["probs"]),
            "prob": score,
        })
    return profile_rows


# ======================================================================================
# Models
# ======================================================================================

def _mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(hidden.dtype)
    denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    return (hidden * mask.unsqueeze(-1)).sum(dim=1) / denom


class ESM2Classifier(nn.Module):
    def __init__(self, model_path: str, max_length: int = 512, gradient_checkpointing: bool = True):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        print(f"[ESM2] loading from: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.encoder = AutoModel.from_pretrained(model_path, local_files_only=True)
        if gradient_checkpointing:
            if hasattr(self.encoder, "gradient_checkpointing_enable"):
                try:
                    self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                except TypeError:
                    self.encoder.gradient_checkpointing_enable()
                print("[ESM2] gradient checkpointing: ENABLED")
            else:
                raise RuntimeError("Loaded ESM2 model does not expose gradient_checkpointing_enable().")
        if hasattr(self.encoder.config, "use_cache"):
            self.encoder.config.use_cache = False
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
        # Load on CPU first, then the outer training code moves the nn.Module to GPU.
        wrapper = ablang.pretrained("heavy", device="cpu")
        self.tokenizer = wrapper.tokenizer
        self.encoder = wrapper.AbRep
        self.hidden_size = int(wrapper.hparams.hidden_size)
        self.pad_token_id = int(wrapper.hparams.pad_token_id)
        self.classifier = nn.Linear(self.hidden_size, 2)

    @staticmethod
    def _prepare(seqs: List[str]) -> List[str]:
        # AbLang uses '*' for unresolved/masked residues in its native API.
        # Task4 sequences are normally standard heavy-chain amino acids; map X to '*'
        # only for compatibility with AbLang's native vocabulary.
        return [s.replace("X", "*") for s in seqs]

    def forward(self, seqs: List[str]) -> torch.Tensor:
        device = next(self.parameters()).device
        seqs2 = self._prepare(seqs)
        tokens = self.tokenizer(seqs2, pad=True, device=device)
        out = self.encoder(tokens)
        hidden = out.last_hidden_states
        # Native AbLang seqcoding averages positions [1 : 1+len(sequence)],
        # excluding start/end/padding tokens.
        mask = torch.zeros(tokens.shape, dtype=torch.bool, device=device)
        for i, s in enumerate(seqs2):
            L = min(len(s), hidden.shape[1] - 2)
            if L > 0:
                mask[i, 1:1+L] = True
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
        model_dir = os.path.join(trained_dir, "AntiBERTy_md_smooth")
        vocab_file = os.path.join(trained_dir, "vocab.txt")
        if not os.path.isdir(model_dir):
            raise FileNotFoundError(f"AntiBERTy model directory not found: {model_dir}")
        if not os.path.isfile(vocab_file):
            raise FileNotFoundError(f"AntiBERTy vocab not found: {vocab_file}")

        print(f"[AntiBERTy] model: {model_dir}")
        self.tokenizer = transformers.BertTokenizer(
            vocab_file=vocab_file,
            do_lower_case=False,
        )
        # This loading path is compatible with the bundled AntiBERTy 0.1.3 checkpoint.
        full = AutoModelForSequenceClassification.from_pretrained(
            model_dir,
            num_labels=2,
        )
        if not hasattr(full, "bert"):
            raise RuntimeError("Loaded AntiBERTy checkpoint has no .bert encoder")
        self.encoder = full.bert
        self.hidden_size = int(self.encoder.config.hidden_size)
        self.classifier = nn.Linear(self.hidden_size, 2)
        self.max_length = int(max_length)
        # release the temporary pretrained classification head
        del full

    @staticmethod
    def _space_residues(seq: str) -> str:
        # Old AntiBERTy uses a residue-level BERT vocab and expects space-separated AAs.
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
        "/HARD-DRIVE/GPJ/drugDiscovery/LLMModels/esm2_t33_650M_UR50D",
        
    ])
    for p in candidates:
        if p and os.path.isdir(p) and os.path.isfile(os.path.join(p, "config.json")):
            return p

    # Last resort: check local Hugging Face cache only; never trigger a network download.
    try:
        from transformers import AutoConfig
        model_id = "facebook/esm2_t33_650M_UR50D"
        cfg = AutoConfig.from_pretrained(model_id, local_files_only=True)
        # If config exists in cache, allow transformers to resolve the rest locally.
        return model_id
    except Exception:
        pass

    raise FileNotFoundError(
        "Could not locate local ESM2-650M. Pass --esm2_path /path/to/esm2_t33_650M_UR50D "
        "or export ESM2_PATH=/path/to/model. No network download is attempted."
    )


def build_model(model_name: str, esm2_path: str | None, max_length: int, esm2_gradient_checkpointing: bool = True) -> nn.Module:
    if model_name == "esm2":
        return ESM2Classifier(
            discover_esm2_path(esm2_path),
            max_length=max_length,
            gradient_checkpointing=esm2_gradient_checkpointing,
        )
    if model_name == "ablang":
        return AbLangHClassifier()
    if model_name == "antiberty":
        return AntiBERTyClassifier(max_length=max_length)
    raise ValueError(model_name)


# ======================================================================================
# Training / evaluation
# ======================================================================================

def model_batch_config(model_name: str, args) -> Tuple[int, int, int]:
    """micro train batch, grad accumulation, eval batch."""
    if model_name == "esm2":
        return args.esm2_batch_size, args.esm2_grad_accum, args.esm2_eval_batch_size
    if model_name == "ablang":
        return args.ablang_batch_size, args.ablang_grad_accum, args.ablang_eval_batch_size
    if model_name == "antiberty":
        return args.antiberty_batch_size, args.antiberty_grad_accum, args.antiberty_eval_batch_size
    raise ValueError(model_name)


def make_loader(rows: List[dict], batch_size: int, shuffle: bool, seed: int, num_workers: int) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        Task4Dataset(rows),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_records,
        generator=g,
        drop_last=False,
        persistent_workers=(num_workers > 0),
    )


def amp_context(device: torch.device, use_amp: bool, amp_dtype):
    if device.type == "cuda" and use_amp:
        return torch.autocast(device_type="cuda", dtype=amp_dtype)
    return contextlib.nullcontext()


@torch.no_grad()
def predict(model: nn.Module, rows: List[dict], batch_size: int, device: torch.device,
            num_workers: int, use_amp: bool, amp_dtype) -> np.ndarray:
    model.eval()
    loader = make_loader(rows, batch_size, shuffle=False, seed=0, num_workers=num_workers)
    probs = np.zeros(len(rows), dtype=np.float64)
    for seqs, labels, idxs in loader:
        with amp_context(device, use_amp, amp_dtype):
            logits = model(seqs)
            p = torch.softmax(logits.float(), dim=-1)[:, 1]
        p = p.detach().cpu().numpy()
        for idx, value in zip(idxs, p):
            probs[int(idx)] = float(value)
    return probs


def save_sequence_predictions(path: str, rows: List[dict], probs: Sequence[float], threshold: float) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["index", "Run", "Author", "Subject", "Disease", "label", "prob", "pred", "sequence"])
        for i, (r, p) in enumerate(zip(rows, probs)):
            w.writerow([
                i,
                r.get("Run", ""),
                r.get("Author", ""),
                r.get("Subject", ""),
                r.get("Disease", ""),
                int(r["label"]),
                f"{float(p):.10f}",
                int(float(p) >= threshold),
                r["sequence"],
            ])


def save_profile_predictions(path: str, profile_rows: List[dict], threshold: float) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Run", "Disease", "label", "n_sequences", "prob", "pred"])
        for r in profile_rows:
            w.writerow([
                r["Run"], r["Disease"], int(r["label"]), int(r["n_sequences"]),
                f"{float(r['prob']):.10f}", int(float(r["prob"]) >= threshold)
            ])


def safe_torch_load(path: str, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def run_one(model_name: str, seed: int, train_rows: List[dict], val_rows: List[dict],
            test_rows: List[dict], args, device: torch.device) -> dict:
    display = MODEL_DISPLAY[model_name]
    run_dir = os.path.join(args.out_dir, model_name, f"seed{seed}")
    os.makedirs(run_dir, exist_ok=True)
    metrics_path = os.path.join(run_dir, "metrics.json")
    ckpt_path = os.path.join(run_dir, "best_model.pt")

    if os.path.isfile(metrics_path) and not args.force:
        print(f"\n[SKIP] {display} seed={seed}: metrics already exist: {metrics_path}")
        with open(metrics_path, "r", encoding="utf-8") as f:
            return json.load(f)

    print("\n" + "=" * 110)
    print(f"TASK4 INDEPENDENT BASELINE | {display} | seed={seed}")
    print("=" * 110)
    set_seed(seed)

    train_bs, grad_accum, eval_bs = model_batch_config(model_name, args)
    print(f"train micro-batch={train_bs} | grad_accum={grad_accum} | effective_batch={train_bs * grad_accum}")
    print(f"eval batch={eval_bs} | epochs={args.epochs} | lr={args.lr}")

    if device.type == "cuda":
        torch.cuda.empty_cache()
    model = build_model(
        model_name, args.esm2_path, args.max_length,
        esm2_gradient_checkpointing=(args.esm2_gradient_checkpointing if model_name == "esm2" else False),
    )
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(True)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"parameters total={total_params/1e6:.2f}M trainable={trainable_params/1e6:.2f}M")

    train_loader = make_loader(
        train_rows, train_bs, shuffle=True, seed=seed, num_workers=args.num_workers
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        foreach=False,  # lower peak memory than CUDA foreach AdamW for large models
    )

    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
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

    use_amp = (device.type == "cuda" and not args.no_amp)
    if use_amp and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
        use_scaler = False
    elif use_amp:
        amp_dtype = torch.float16
        use_scaler = True
    else:
        amp_dtype = torch.float32
        use_scaler = False

    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    print(f"AMP={use_amp} dtype={amp_dtype} grad_scaler={use_scaler}")

    best_val_auc = -float("inf")
    best_epoch = -1
    history = []
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_seen = 0
        t0 = time.time()

        for step, (seqs, labels, idxs) in enumerate(train_loader, 1):
            labels = labels.to(device, non_blocking=True)
            with amp_context(device, use_amp, amp_dtype):
                logits = model(seqs)
                loss = criterion(logits, labels)
                loss_for_backward = loss / grad_accum

            if use_scaler:
                scaler.scale(loss_for_backward).backward()
            else:
                loss_for_backward.backward()

            do_step = (step % grad_accum == 0) or (step == len(train_loader))
            if do_step:
                if use_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()
                global_step += 1

            running_loss += float(loss.detach().cpu()) * len(seqs)
            n_seen += len(seqs)

        train_loss = running_loss / max(1, n_seen)

        val_probs = predict(
            model, val_rows, eval_bs, device, args.num_workers, use_amp, amp_dtype
        )
        val_y = [int(r["label"]) for r in val_rows]
        val_thr = select_youden_threshold(val_y, val_probs)
        val_seq_metrics = compute_metrics(val_y, val_probs, val_thr)

        val_profiles = aggregate_profiles(val_rows, val_probs, args.trim_fraction)
        val_prof_y = [r["label"] for r in val_profiles]
        val_prof_p = [r["prob"] for r in val_profiles]
        val_prof_thr = select_youden_threshold(val_prof_y, val_prof_p)
        val_prof_metrics = compute_metrics(val_prof_y, val_prof_p, val_prof_thr)

        elapsed = time.time() - t0
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_sequence": val_seq_metrics,
            "val_profile": val_prof_metrics,
            "elapsed_sec": elapsed,
        }
        history.append(row)
        print(
            f"epoch={epoch:02d} loss={train_loss:.6f} | "
            f"VAL seq AUC={val_seq_metrics['roc_auc']:.6f} PR={val_seq_metrics['pr_auc']:.6f} "
            f"MCC={val_seq_metrics['mcc']:.6f} F1={val_seq_metrics['f1']:.6f} thr={val_thr:.6f} | "
            f"profile AUC={val_prof_metrics['roc_auc']:.6f} MCC={val_prof_metrics['mcc']:.6f} "
            f"thr={val_prof_thr:.6f} | {elapsed:.1f}s"
        )

        if val_seq_metrics["roc_auc"] > best_val_auc:
            best_val_auc = float(val_seq_metrics["roc_auc"])
            best_epoch = epoch
            ckpt = {
                "model_name": model_name,
                "display_name": display,
                "seed": seed,
                "epoch": epoch,
                "val_sequence_roc_auc": best_val_auc,
                "model_state": model.state_dict(),
            }
            torch.save(ckpt, ckpt_path)
            print(f"  -> saved new validation-best checkpoint: {ckpt_path}")

        with open(os.path.join(run_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    if best_epoch < 0 or not os.path.isfile(ckpt_path):
        raise RuntimeError("No best checkpoint was saved")

    print(f"\nReloading validation-best checkpoint: epoch={best_epoch}, seq AUC={best_val_auc:.6f}")
    ckpt = safe_torch_load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()

    # ---- Freeze all model-selection decisions on validation ----
    val_probs = predict(model, val_rows, eval_bs, device, args.num_workers, use_amp, amp_dtype)
    val_y = [int(r["label"]) for r in val_rows]
    seq_threshold = select_youden_threshold(val_y, val_probs)
    val_seq_metrics = compute_metrics(val_y, val_probs, seq_threshold)

    val_profiles = aggregate_profiles(val_rows, val_probs, args.trim_fraction)
    val_prof_y = [r["label"] for r in val_profiles]
    val_prof_p = [r["prob"] for r in val_profiles]
    profile_threshold = select_youden_threshold(val_prof_y, val_prof_p)
    val_profile_metrics = compute_metrics(val_prof_y, val_prof_p, profile_threshold)

    # ---- One-shot independent test ----
    test_probs = predict(model, test_rows, eval_bs, device, args.num_workers, use_amp, amp_dtype)
    test_y = [int(r["label"]) for r in test_rows]
    test_seq_metrics = compute_metrics(test_y, test_probs, seq_threshold)

    test_profiles = aggregate_profiles(test_rows, test_probs, args.trim_fraction)
    test_prof_y = [r["label"] for r in test_profiles]
    test_prof_p = [r["prob"] for r in test_profiles]
    test_profile_metrics = compute_metrics(test_prof_y, test_prof_p, profile_threshold)

    save_sequence_predictions(
        os.path.join(run_dir, "val_sequence_predictions.csv"),
        val_rows, val_probs, seq_threshold,
    )
    save_profile_predictions(
        os.path.join(run_dir, "val_profile_predictions.csv"),
        val_profiles, profile_threshold,
    )
    save_sequence_predictions(
        os.path.join(run_dir, "test_sequence_predictions.csv"),
        test_rows, test_probs, seq_threshold,
    )
    save_profile_predictions(
        os.path.join(run_dir, "test_profile_predictions.csv"),
        test_profiles, profile_threshold,
    )

    result = {
        "experiment": "task4_independent_baselines_v1",
        "model": model_name,
        "display_name": display,
        "seed": seed,
        "best_epoch": best_epoch,
        "selection_metric": "validation sequence ROC-AUC",
        "trim_fraction_each_tail": args.trim_fraction,
        "sequence_threshold_source": "validation Youden J",
        "profile_threshold_source": "validation Youden J",
        "sequence_threshold": seq_threshold,
        "profile_threshold": profile_threshold,
        "data": {
            "train_sequences": len(train_rows),
            "val_sequences": len(val_rows),
            "test_sequences": len(test_rows),
            "train_profiles": len({r['Run'] for r in train_rows}),
            "val_profiles": len({r['Run'] for r in val_rows}),
            "test_profiles": len({r['Run'] for r in test_rows}),
        },
        "validation": {
            "sequence": val_seq_metrics,
            "profile": val_profile_metrics,
        },
        "independent_test": {
            "sequence": test_seq_metrics,
            "profile": test_profile_metrics,
        },
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("\n" + "-" * 110)
    print(f"FINAL INDEPENDENT TEST | {display} | seed={seed}")
    print("-" * 110)
    print("Sequence-level:")
    print(json.dumps(test_seq_metrics, indent=2))
    print("Profile-level:")
    print(json.dumps(test_profile_metrics, indent=2))
    print(f"Saved: {metrics_path}")

    del model, optimizer, scheduler, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


# ======================================================================================
# Summary
# ======================================================================================

def summarize(out_dir: str, models: Sequence[str], seeds: Sequence[int]) -> dict:
    rows = []
    summary = {}
    metric_names = ["roc_auc", "pr_auc", "accuracy", "f1", "mcc"]

    for model_name in models:
        results = []
        for seed in seeds:
            p = os.path.join(out_dir, model_name, f"seed{seed}", "metrics.json")
            if os.path.isfile(p):
                with open(p, "r", encoding="utf-8") as f:
                    results.append(json.load(f))
        if not results:
            continue

        model_summary = {
            "display_name": MODEL_DISPLAY[model_name],
            "n_seeds": len(results),
            "seeds": [r["seed"] for r in results],
            "sequence": {},
            "profile": {},
        }

        for level in ["sequence", "profile"]:
            for metric in metric_names:
                vals = [float(r["independent_test"][level][metric]) for r in results]
                mean = float(statistics.mean(vals))
                sd = float(statistics.stdev(vals)) if len(vals) >= 2 else float("nan")
                model_summary[level][metric] = {
                    "mean": mean,
                    "sd": sd,
                    "values": vals,
                }
                rows.append({
                    "model": MODEL_DISPLAY[model_name],
                    "level": level,
                    "metric": metric,
                    "mean": mean,
                    "sd": sd,
                    "n_seeds": len(vals),
                    "values": ";".join(f"{v:.10f}" for v in vals),
                })
        summary[model_name] = model_summary

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "level", "metric", "mean", "sd", "n_seeds", "values"])
        w.writeheader()
        w.writerows(rows)

    print("\n" + "=" * 110)
    print("TASK4 INDEPENDENT BASELINES — SUMMARY")
    print("=" * 110)
    for model_name in models:
        if model_name not in summary:
            continue
        s = summary[model_name]
        print(f"\n{s['display_name']}  (n={s['n_seeds']})")
        for level in ["sequence", "profile"]:
            x = s[level]
            print(
                f"  {level:8s} | "
                f"ROC-AUC {x['roc_auc']['mean']:.6f} ± {x['roc_auc']['sd']:.6f} | "
                f"PR-AUC {x['pr_auc']['mean']:.6f} ± {x['pr_auc']['sd']:.6f} | "
                f"F1 {x['f1']['mean']:.6f} ± {x['f1']['sd']:.6f} | "
                f"MCC {x['mcc']['mean']:.6f} ± {x['mcc']['sd']:.6f}"
            )
    print(f"\nSaved: {os.path.join(out_dir, 'summary.csv')}")
    print(f"Saved: {os.path.join(out_dir, 'summary.json')}")
    return summary


# ======================================================================================
# Preflight / main
# ======================================================================================

def preflight_models(models: Sequence[str], args, device: torch.device) -> None:
    smoke = [
        "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAR",
        "QVQLVQSGAEVKKPGSSVKVSCKASGGTFSSYAISWVRQAPGQGLEWMGGIIPIFGTANYAQKFQGRVTITADESTSTAYMELSSLRSEDTAVYYCAR",
    ]
    print("\n" + "=" * 110)
    print("MODEL PREFLIGHT")
    print("=" * 110)
    for name in models:
        print(f"\n[preflight] {MODEL_DISPLAY[name]}")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        model = build_model(
            name, args.esm2_path, args.max_length,
            esm2_gradient_checkpointing=(args.esm2_gradient_checkpointing if name == "esm2" else False),
        ).to(device)
        model.train()
        logits = model(smoke)
        loss = nn.CrossEntropyLoss()(logits, torch.tensor([0, 1], device=device))
        loss.backward()
        print(f"  logits shape={tuple(logits.shape)} loss={float(loss.detach().cpu()):.6f} backward=PASS")
        del model, logits, loss
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print("\nMODEL PREFLIGHT: PASS")


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--stage", choices=["all", "smoke", "train", "summarize"], default="all")
    p.add_argument("--models", nargs="+", choices=MODEL_ORDER, default=list(MODEL_ORDER))
    p.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    p.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
    p.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--esm2_path", default=None)
    p.add_argument("--device", default="cuda")

    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--trim_fraction", type=float, default=0.05,
                   help="fraction removed from EACH tail before profile-level mean")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--force", action="store_true")

    # 24-GB-safe ESM2 defaults; effective train batch remains 64.
    p.add_argument("--esm2_batch_size", type=int, default=1)
    p.add_argument("--esm2_grad_accum", type=int, default=64)
    p.add_argument("--esm2_eval_batch_size", type=int, default=4)
    p.add_argument(
        "--esm2_gradient_checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable HF gradient checkpointing for ESM2 (recommended on 24-GB GPUs).",
    )

    p.add_argument("--ablang_batch_size", type=int, default=64)
    p.add_argument("--ablang_grad_accum", type=int, default=1)
    p.add_argument("--ablang_eval_batch_size", type=int, default=128)

    p.add_argument("--antiberty_batch_size", type=int, default=64)
    p.add_argument("--antiberty_grad_accum", type=int, default=1)
    p.add_argument("--antiberty_eval_batch_size", type=int, default=128)
    return p.parse_args()


def main():
    args = parse_args()
    if not (0.0 <= args.trim_fraction < 0.5):
        raise ValueError("--trim_fraction must be in [0, 0.5)")

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    device = torch.device(args.device)

    print("=" * 110)
    print("TASK4 INDEPENDENT BASELINES v1")
    print("=" * 110)
    print("models       :", args.models)
    print("seeds        :", args.seeds)
    print("device       :", device)
    print("data_dir     :", args.data_dir)
    print("out_dir      :", args.out_dir)
    print("trim each tail:", args.trim_fraction)
    if device.type == "cuda":
        print("GPU          :", torch.cuda.get_device_name(device))
        props = torch.cuda.get_device_properties(device)
        print(f"GPU memory   : {props.total_memory / 1024**3:.1f} GiB")

    # Summary-only should not require model/data loading beyond metrics files.
    if args.stage == "summarize":
        summarize(args.out_dir, args.models, args.seeds)
        return

    train_path = os.path.join(args.data_dir, "train.jsonl")
    val_path = os.path.join(args.data_dir, "val.jsonl")
    test_path = os.path.join(args.data_dir, "test.jsonl")
    for pth in [train_path, val_path, test_path]:
        if not os.path.isfile(pth):
            raise FileNotFoundError(pth)

    train_rows = prepare_rows(read_jsonl(train_path), "train")
    val_rows = prepare_rows(read_jsonl(val_path), "val")
    test_rows = prepare_rows(read_jsonl(test_path), "test")

    validate_split(train_rows, "train", EXPECTED_COUNTS["train"], EXPECTED_PROFILES["train"])
    validate_split(val_rows, "val", EXPECTED_COUNTS["val"], EXPECTED_PROFILES["val"])
    validate_split(test_rows, "test", EXPECTED_COUNTS["test"], EXPECTED_PROFILES["test"])

    # Run-level disjointness sanity check.
    train_runs = {str(r["Run"]) for r in train_rows}
    val_runs = {str(r["Run"]) for r in val_rows}
    test_runs = {str(r["Run"]) for r in test_rows}
    if (train_runs & val_runs) or (train_runs & test_runs) or (val_runs & test_runs):
        raise RuntimeError("Run/profile overlap detected across train/val/test")

    if args.stage in {"all", "smoke"}:
        preflight_models(args.models, args, device)
        if args.stage == "smoke":
            return

    if args.stage in {"all", "train"}:
        for model_name in args.models:
            for seed in args.seeds:
                run_one(
                    model_name=model_name,
                    seed=seed,
                    train_rows=train_rows,
                    val_rows=val_rows,
                    test_rows=test_rows,
                    args=args,
                    device=device,
                )
        summarize(args.out_dir, args.models, args.seeds)


if __name__ == "__main__":
    main()
