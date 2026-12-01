#!/usr/bin/env python3
# -*- coding: utf-8 -*-




from __future__ import annotations

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import gc
import json
import math
import random
import shutil
import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch

from datasets import Dataset
from transformers import AutoTokenizer, TrainingArguments, set_seed

# Exact frozen Task4 implementation.
from reference import (
    SARSModel,
    SARSDataset,
    SARSCollator,
    SARSTrainer,
)

# Reuse the already-tested independent-split utilities/metrics.
from train_independent_baselines import (
    read_jsonl,
    prepare_rows,
    validate_split,
    roc_auc_binary,
    average_precision_binary,
    select_youden_threshold,
    compute_metrics as binary_metrics,
    aggregate_profiles,
)


EXPECTED = {
    "train": (20100, 148),
    "val":   (4603, 32),
    "test":  (5076, 40),
}


def parse_args():
    p = argparse.ArgumentParser("Task4 independent Pure-SFT v1")

    p.add_argument("--stage", choices=["run", "summarize"], default="run")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument(
        "--data_dir",
        type=str,
        default="/HARD-DRIVE/GPJ/drugDiscovery/sars/datas/task4_independent_v1",
    )
    p.add_argument(
        "--model_root",
        type=str,
        default="/HARD-DRIVE/GPJ/drugDiscovery/sars/trained_models/task4_independent_puresft_v1",
    )
    p.add_argument(
        "--result_root",
        type=str,
        default="/HARD-DRIVE/GPJ/drugDiscovery/sars/results/task4_independent_puresft_v1",
    )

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
        default="/HARD-DRIVE/GPJ/drugDiscovery/sars/trained_models/pretrained/stage1_projector_weights.pt",
    )

    # Frozen Task4 Pure-SFT recipe.
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--eval_batch_size", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--epochs", type=int, default=5)

    p.add_argument("--projector_lr", type=float, default=1e-4)
    p.add_argument("--esm_lr", type=float, default=5e-5)
    p.add_argument("--qwen_lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)

    p.add_argument("--eval_steps", type=int, default=50)
    p.add_argument("--save_steps", type=int, default=50)
    p.add_argument("--trim_fraction", type=float, default=0.05)
    p.add_argument("--num_workers", type=int, default=4)

    return p.parse_args()


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_seed(seed)


def rows_to_hf(rows):
    # Keep metadata, even though SARSDataset consumes only sequence/label.
    return Dataset.from_list([
        {
            "sequence": r["sequence"],
            "label": int(r["label"]),
            "Run": str(r["Run"]),
            "Disease": str(r.get("Disease", "")),
        }
        for r in rows
    ])


def sigmoid_np(z):
    z = np.asarray(z, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))


def trainer_compute_metrics(eval_pred):
    pred = eval_pred.predictions
    y = np.asarray(eval_pred.label_ids).reshape(-1).astype(np.int64)

    if isinstance(pred, (tuple, list)):
        pred = pred[0]

    logits = np.asarray(pred).reshape(-1)
    probs = sigmoid_np(logits)

    # Only AUC is used for checkpoint selection.
    return {"auc": roc_auc_binary(y, probs)}


def profile_metrics(profile_rows, threshold):
    y = np.asarray([int(r["label"]) for r in profile_rows], dtype=np.int64)
    p = np.asarray([float(r["prob"]) for r in profile_rows], dtype=np.float64)
    return binary_metrics(y, p, threshold)


def save_sequence_predictions(path, rows, logits, probs, threshold):
    out = []
    for r, z, p in zip(rows, logits, probs):
        out.append({
            "Run": str(r["Run"]),
            "Author": r.get("Author", ""),
            "Subject": r.get("Subject", ""),
            "Disease": r.get("Disease", ""),
            "sequence": r["sequence"],
            "label": int(r["label"]),
            "logit": float(z),
            "probability": float(p),
            "prediction": int(float(p) >= float(threshold)),
        })
    pd.DataFrame(out).to_csv(path, index=False)


def save_profile_predictions(path, profile_rows, threshold):
    rows = []
    for r in profile_rows:
        rr = dict(r)
        rr["prediction"] = int(float(rr["prob"]) >= float(threshold))
        rows.append(rr)
    pd.DataFrame(rows).to_csv(path, index=False)


def train_and_evaluate(args):
    seed = int(args.seed)
    set_all_seeds(seed)

    data_dir = Path(args.data_dir)
    model_dir = Path(args.model_root) / f"seed{seed}"
    result_dir = Path(args.result_root) / f"seed{seed}"
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = result_dir / "metrics.json"
    if metrics_path.exists():
        print(f"[SKIP] seed={seed}: {metrics_path} already exists")
        return

    train_rows = prepare_rows(read_jsonl(str(data_dir / "train.jsonl")), "train")
    val_rows = prepare_rows(read_jsonl(str(data_dir / "val.jsonl")), "val")
    test_rows = prepare_rows(read_jsonl(str(data_dir / "test.jsonl")), "test")

    validate_split(train_rows, "train", *EXPECTED["train"])
    validate_split(val_rows, "val", *EXPECTED["val"])
    validate_split(test_rows, "test", *EXPECTED["test"])

    print("\n" + "=" * 110)
    print(f"TASK4 INDEPENDENT PURE-SFT | seed={seed}")
    print("=" * 110)
    print(f"train micro-batch={args.batch_size}")
    print(f"grad_accum      ={args.grad_accum}")
    print(f"effective batch ={args.batch_size * args.grad_accum}")
    print(f"epochs          ={args.epochs}")
    print(f"projector lr    ={args.projector_lr}")
    print(f"ESM lr          ={args.esm_lr}")
    print(f"Qwen lr         ={args.qwen_lr}")
    print(f"trim each tail  ={args.trim_fraction}")

    qwen_tokenizer = AutoTokenizer.from_pretrained(
        args.qwen_path,
        trust_remote_code=True,
    )
    if qwen_tokenizer.pad_token is None:
        qwen_tokenizer.pad_token = qwen_tokenizer.eos_token

    esm_tokenizer = AutoTokenizer.from_pretrained(args.esm_path)

    neg_ids = qwen_tokenizer.encode("0", add_special_tokens=False)
    pos_ids = qwen_tokenizer.encode("1", add_special_tokens=False)
    if len(neg_ids) != 1 or len(pos_ids) != 1:
        raise RuntimeError("'0' and '1' must each be exactly one Qwen token.")

    neg_token_id = int(neg_ids[0])
    pos_token_id = int(pos_ids[0])

    train_hf = rows_to_hf(train_rows)
    val_hf = rows_to_hf(val_rows)
    test_hf = rows_to_hf(test_rows)

    train_ds = SARSDataset(train_hf)
    val_ds = SARSDataset(val_hf)
    test_ds = SARSDataset(test_hf)
    collator = SARSCollator(esm_tokenizer)

    # SARSModel consumes args.qwen_path / esm_path / mlp_ckpt.
    model = SARSModel(
        args,
        qwen_tokenizer,
        neg_token_id,
        pos_token_id,
    )

    training_args = TrainingArguments(
        output_dir=str(model_dir),

        seed=seed,
        data_seed=seed,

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

        eval_strategy="steps",
        eval_steps=args.eval_steps,

        save_strategy="steps",
        save_steps=args.save_steps,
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

        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=True,
    )

    trainer = SARSTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        compute_metrics=trainer_compute_metrics,

        projector_lr=args.projector_lr,
        esm_lr=args.esm_lr,
        qwen_lr=args.qwen_lr,
        weight_decay=args.weight_decay,
    )

    trainer.train()

    print("\nBest checkpoint:", trainer.state.best_model_checkpoint)
    print("Best validation sequence AUC:", trainer.state.best_metric)

    final_model_path = model_dir / "pytorch_model.bin"
    torch.save(trainer.model.state_dict(), final_model_path)

    # Best model is already loaded by Trainer. Do final val/test prediction now.
    trainer.compute_metrics = None

    val_pred = trainer.predict(val_ds)
    test_pred = trainer.predict(test_ds)

    val_logits = np.asarray(val_pred.predictions).reshape(-1)
    test_logits = np.asarray(test_pred.predictions).reshape(-1)

    val_y = np.asarray(val_pred.label_ids).reshape(-1).astype(np.int64)
    test_y = np.asarray(test_pred.label_ids).reshape(-1).astype(np.int64)

    expected_val_y = np.asarray([r["label"] for r in val_rows], dtype=np.int64)
    expected_test_y = np.asarray([r["label"] for r in test_rows], dtype=np.int64)
    if not np.array_equal(val_y, expected_val_y):
        raise RuntimeError("Validation prediction order/labels mismatch.")
    if not np.array_equal(test_y, expected_test_y):
        raise RuntimeError("Test prediction order/labels mismatch.")

    val_prob = sigmoid_np(val_logits)
    test_prob = sigmoid_np(test_logits)

    # ------------------------------------------------------------------
    # Validation-only threshold selection.
    # ------------------------------------------------------------------
    seq_thr = select_youden_threshold(val_y, val_prob)

    val_seq_metrics = binary_metrics(val_y, val_prob, seq_thr)
    test_seq_metrics = binary_metrics(test_y, test_prob, seq_thr)

    val_profiles = aggregate_profiles(val_rows, val_prob, args.trim_fraction)
    test_profiles = aggregate_profiles(test_rows, test_prob, args.trim_fraction)

    val_profile_y = [r["label"] for r in val_profiles]
    val_profile_p = [r["prob"] for r in val_profiles]
    profile_thr = select_youden_threshold(val_profile_y, val_profile_p)

    val_profile_metrics = profile_metrics(val_profiles, profile_thr)
    test_profile_metrics = profile_metrics(test_profiles, profile_thr)

    save_sequence_predictions(
        result_dir / "val_sequence_predictions.csv",
        val_rows, val_logits, val_prob, seq_thr,
    )
    save_sequence_predictions(
        result_dir / "test_sequence_predictions.csv",
        test_rows, test_logits, test_prob, seq_thr,
    )
    save_profile_predictions(
        result_dir / "val_profile_predictions.csv",
        val_profiles, profile_thr,
    )
    save_profile_predictions(
        result_dir / "test_profile_predictions.csv",
        test_profiles, profile_thr,
    )

    metrics = {
        "experiment": "task4_independent_puresft_v1",
        "seed": seed,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_validation_sequence_auc": float(trainer.state.best_metric),
        "sequence_threshold_selected_on_validation": float(seq_thr),
        "profile_threshold_selected_on_validation": float(profile_thr),
        "trim_fraction": float(args.trim_fraction),
        "training": {
            "epochs": float(args.epochs),
            "batch_size": int(args.batch_size),
            "grad_accum": int(args.grad_accum),
            "effective_batch_size": int(args.batch_size * args.grad_accum),
            "projector_lr": float(args.projector_lr),
            "esm_lr": float(args.esm_lr),
            "qwen_lr": float(args.qwen_lr),
            "weight_decay": float(args.weight_decay),
        },
        "validation": {
            "sequence": val_seq_metrics,
            "profile": val_profile_metrics,
        },
        "independent_test": {
            "sequence": test_seq_metrics,
            "profile": test_profile_metrics,
        },
        "counts": {
            "train_sequences": len(train_rows),
            "val_sequences": len(val_rows),
            "test_sequences": len(test_rows),
            "train_profiles": len(set(r["Run"] for r in train_rows)),
            "val_profiles": len(set(r["Run"] for r in val_rows)),
            "test_profiles": len(set(r["Run"] for r in test_rows)),
        },
    }

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    # Save compact training state.
    with open(result_dir / "training_state.json", "w", encoding="utf-8") as f:
        json.dump({
            "seed": seed,
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "best_metric": float(trainer.state.best_metric),
            "global_step": int(trainer.state.global_step),
        }, f, indent=2)

    # Remove intermediate checkpoint directories after successful final save.
    for p in model_dir.glob("checkpoint-*"):
        if p.is_dir():
            shutil.rmtree(p)

    print("\n" + "=" * 110)
    print("FINAL INDEPENDENT TEST")
    print("=" * 110)
    print(
        "sequence | "
        f"ROC-AUC {test_seq_metrics['roc_auc']:.6f} | "
        f"PR-AUC {test_seq_metrics['pr_auc']:.6f} | "
        f"F1 {test_seq_metrics['f1']:.6f} | "
        f"MCC {test_seq_metrics['mcc']:.6f}"
    )
    print(
        "profile  | "
        f"ROC-AUC {test_profile_metrics['roc_auc']:.6f} | "
        f"PR-AUC {test_profile_metrics['pr_auc']:.6f} | "
        f"F1 {test_profile_metrics['f1']:.6f} | "
        f"MCC {test_profile_metrics['mcc']:.6f}"
    )
    print("Saved:", metrics_path)

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()


def summarize(args):
    root = Path(args.result_root)
    seeds = [42, 888, 2026]

    records = []
    for seed in seeds:
        p = root / f"seed{seed}" / "metrics.json"
        if not p.exists():
            print(f"[MISSING] {p}")
            continue

        with open(p, "r", encoding="utf-8") as f:
            m = json.load(f)

        for level in ["sequence", "profile"]:
            vals = m["independent_test"][level]
            records.append({
                "seed": seed,
                "level": level,
                **{k: float(vals[k]) for k in ["roc_auc", "pr_auc", "accuracy", "f1", "mcc"]},
            })

    if not records:
        raise RuntimeError("No completed metrics.json files found.")

    df = pd.DataFrame(records)
    df.to_csv(root / "per_seed_metrics.csv", index=False)

    summary_rows = []
    print("\n" + "=" * 110)
    print("TASK4 INDEPENDENT PURE-SFT — 3-SEED SUMMARY")
    print("=" * 110)

    for level in ["sequence", "profile"]:
        g = df[df["level"] == level]
        if len(g) == 0:
            continue

        out = {}
        for metric in ["roc_auc", "pr_auc", "accuracy", "f1", "mcc"]:
            x = g[metric].to_numpy(np.float64)
            mean = float(np.mean(x))
            sd = float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")
            out[metric] = (mean, sd)
            summary_rows.append({
                "model": "Pure-SFT",
                "level": level,
                "metric": metric,
                "mean": mean,
                "sd": sd,
                "n_seeds": int(len(x)),
                "values": ";".join(f"{v:.10f}" for v in x),
            })

        print(
            f"{level:<8s} | "
            f"ROC-AUC {out['roc_auc'][0]:.6f} ± {out['roc_auc'][1]:.6f} | "
            f"PR-AUC {out['pr_auc'][0]:.6f} ± {out['pr_auc'][1]:.6f} | "
            f"F1 {out['f1'][0]:.6f} ± {out['f1'][1]:.6f} | "
            f"MCC {out['mcc'][0]:.6f} ± {out['mcc'][1]:.6f}"
        )

    pd.DataFrame(summary_rows).to_csv(root / "summary.csv", index=False)
    with open(root / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2)

    print("\nSaved:")
    print(" ", root / "per_seed_metrics.csv")
    print(" ", root / "summary.csv")
    print(" ", root / "summary.json")


def main():
    args = parse_args()

    print("=" * 110)
    print("TASK4 INDEPENDENT PURE-SFT v1")
    print("=" * 110)
    print("stage      :", args.stage)
    print("seed       :", args.seed)
    print("data_dir   :", args.data_dir)
    print("model_root :", args.model_root)
    print("result_root:", args.result_root)

    if torch.cuda.is_available():
        print("GPU        :", torch.cuda.get_device_name(0))
        print("GPU memory :", f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")

    if args.stage == "run":
        train_and_evaluate(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
