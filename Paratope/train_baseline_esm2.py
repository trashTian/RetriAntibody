#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
train_paratope_esm2_baseline_v1.py

Reproducible ESM2-650M baseline for ATUE Paratope.

Protocol
--------
Input:
    full VH/VL variable-domain sequence

Prediction:
    residue-level binary paratope labeling

Loss:
    CrossEntropy only over the current CDR span
    (-100 outside current CDR)

Training:
    full ESM2 encoder fine-tuning
    + Linear(hidden_size, 2) residue head

Model selection:
    INTERNAL valid ROC-AUC only

External evaluation:
    performed ONCE after loading the best internal-valid checkpoint
    fixed threshold = 0.5
    NO external tuning
    NO external checkpoint selection

Outputs:
    best_model.pt
    training_history.json
    valid_predictions.csv
    external_predictions.csv
    metrics.json
"""

import argparse
import csv
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import (
    Dataset,
    DataLoader,
)

from transformers import (
    AutoTokenizer,
    EsmModel,
    get_polynomial_decay_schedule_with_warmup,
)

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
# Reproducibility
# =============================================================================

SEED = 888
FIXED_THRESHOLD = 0.5


def set_seed(seed=SEED):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =============================================================================
# Arguments
# =============================================================================

def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--fold_idx",
        type=int,
        default=0,
    )

    p.add_argument(
        "--data_root",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/QAs/"
            "atue_paratope_reproducible_baselines_v2"
        ),
    )

    p.add_argument(
        "--model_path",
        default=(
            "/HARD-DATA/GPJ/LLMModels/models/facebook/"
            "esm2_t33_650M_UR50D"
        ),
    )

    p.add_argument(
        "--output_root",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/"
            "trained_models/reproducible_baselines/"
            "paratope_esm2_650m_v1"
        ),
    )

    p.add_argument(
        "--device",
        default="cuda:0",
    )

    p.add_argument(
        "--epochs",
        type=int,
        default=20,
    )

    p.add_argument(
        "--train_batch_size",
        type=int,
        default=32,
    )

    p.add_argument(
        "--eval_batch_size",
        type=int,
        default=128,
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
        "--warmup_steps",
        type=int,
        default=100,
    )

    # EATLM released config uses total_steps=12000.
    p.add_argument(
        "--scheduler_total_steps",
        type=int,
        default=12000,
    )

    p.add_argument(
        "--num_workers",
        type=int,
        default=4,
    )

    p.add_argument(
        "--max_grad_norm",
        type=float,
        default=1.0,
    )

    p.add_argument(
        "--gradient_checkpointing",
        action="store_true",
    )

    p.add_argument(
        "--precision",
        choices=[
            "bf16",
            "fp32",
        ],
        default="bf16",
    )

    return p.parse_args()


# =============================================================================
# IO
# =============================================================================

def load_jsonl(path):

    rows = []

    with open(
        path,
        encoding="utf-8",
    ) as f:

        for line_no, line in enumerate(
            f,
            1,
        ):

            line = line.strip()

            if not line:
                continue

            try:
                rows.append(
                    json.loads(line)
                )

            except Exception as exc:
                raise RuntimeError(
                    f"{path}, line {line_no}: {exc}"
                )

    return rows


def save_json(
    path,
    obj,
):

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            obj,
            f,
            indent=2,
            ensure_ascii=False,
        )


# =============================================================================
# Dataset
# =============================================================================

class ParatopeDataset(Dataset):

    def __init__(
        self,
        rows,
    ):

        self.rows = rows

        required = {
            "sample_id",
            "sequence",
            "cdr_sequence",
            "cdr_start",
            "cdr_end",
            "cdr_label",
            "token_labels",
            "cdr_type",
        }

        for i, row in enumerate(
            self.rows
        ):

            missing = (
                required
                - set(row)
            )

            if missing:

                raise RuntimeError(
                    f"row {i}: missing "
                    f"{sorted(missing)}"
                )

            seq = str(
                row["sequence"]
            )

            cdr = str(
                row["cdr_sequence"]
            )

            s = int(
                row["cdr_start"]
            )

            e = int(
                row["cdr_end"]
            )

            labels = [
                int(x)
                for x
                in row["cdr_label"]
            ]

            token_labels = [
                int(x)
                for x
                in row["token_labels"]
            ]

            if not (
                0 <= s < e <= len(seq)
            ):

                raise RuntimeError(
                    f"row {i}: bad CDR span "
                    f"[{s},{e}) / len={len(seq)}"
                )

            if seq[s:e] != cdr:

                raise RuntimeError(
                    f"row {i}: CDR span mismatch"
                )

            if (
                len(cdr)
                != len(labels)
            ):

                raise RuntimeError(
                    f"row {i}: CDR label length mismatch"
                )

            if (
                len(token_labels)
                != len(seq)
            ):

                raise RuntimeError(
                    f"row {i}: token_labels length mismatch"
                )

            if (
                token_labels[s:e]
                != labels
            ):

                raise RuntimeError(
                    f"row {i}: active token labels mismatch"
                )

            outside = (
                token_labels[:s]
                +
                token_labels[e:]
            )

            if any(
                x != -100
                for x in outside
            ):

                raise RuntimeError(
                    f"row {i}: labels active outside CDR"
                )

    def __len__(self):
        return len(
            self.rows
        )

    def __getitem__(
        self,
        idx,
    ):
        return self.rows[idx]


# =============================================================================
# Collator
# =============================================================================

class ParatopeCollator:

    def __init__(
        self,
        tokenizer,
    ):
        self.tokenizer = tokenizer

    def __call__(
        self,
        batch,
    ):

        sequences = [
            x["sequence"]
            for x
            in batch
        ]

        encoded = self.tokenizer(
            sequences,
            padding=True,
            truncation=False,
            return_tensors="pt",
            return_special_tokens_mask=True,
        )

        input_ids = encoded[
            "input_ids"
        ]

        attention_mask = encoded[
            "attention_mask"
        ]

        special_mask = encoded[
            "special_tokens_mask"
        ]

        labels = torch.full(
            input_ids.shape,
            -100,
            dtype=torch.long,
        )

        # Maps each protein residue to exactly one non-special ESM token.
        for b, row in enumerate(
            batch
        ):

            seq = row[
                "sequence"
            ]

            token_positions = torch.nonzero(
                (
                    attention_mask[b]
                    == 1
                )
                &
                (
                    special_mask[b]
                    == 0
                ),
                as_tuple=False,
            ).reshape(-1)

            if (
                len(token_positions)
                != len(seq)
            ):

                raise RuntimeError(
                    f"{row['sample_id']}: "
                    f"ESM token/residue mismatch: "
                    f"{len(token_positions)} tokens "
                    f"vs {len(seq)} residues"
                )

            residue_labels = torch.tensor(
                row[
                    "token_labels"
                ],
                dtype=torch.long,
            )

            labels[
                b,
                token_positions,
            ] = residue_labels

        return {
            "input_ids":
                input_ids,

            "attention_mask":
                attention_mask,

            "labels":
                labels,

            # Keep metadata on CPU as ordinary Python.
            "rows":
                batch,
        }


# =============================================================================
# Model
# =============================================================================

class ESM2ParatopeModel(nn.Module):

    def __init__(
        self,
        model_path,
        gradient_checkpointing=False,
    ):

        super().__init__()

        self.encoder = (
            EsmModel.from_pretrained(
                model_path,
            )
        )

        hidden = int(
            self.encoder.config.hidden_size
        )

        self.classifier = nn.Linear(
            hidden,
            2,
        )

        nn.init.normal_(
            self.classifier.weight,
            mean=0.0,
            std=0.02,
        )

        nn.init.zeros_(
            self.classifier.bias
        )

        if gradient_checkpointing:

            self.encoder.gradient_checkpointing_enable()

        # Explicitly ensure whole encoder is trainable.
        for p in self.encoder.parameters():
            p.requires_grad = True

    def forward(
        self,
        input_ids,
        attention_mask,
    ):

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )

        logits = self.classifier(
            outputs.last_hidden_state
        )

        return logits


# =============================================================================
# Metrics
# =============================================================================

def calculate_metrics(
    y_true,
    y_prob,
    threshold=FIXED_THRESHOLD,
):

    y_true = np.asarray(
        y_true,
        dtype=np.int64,
    )

    y_prob = np.asarray(
        y_prob,
        dtype=np.float64,
    )

    pred = (
        y_prob >= threshold
    ).astype(
        np.int64
    )

    return {
        "ROC_AUC":
            float(
                roc_auc_score(
                    y_true,
                    y_prob,
                )
            ),

        "PR_AUC":
            float(
                average_precision_score(
                    y_true,
                    y_prob,
                )
            ),

        "MCC":
            float(
                matthews_corrcoef(
                    y_true,
                    pred,
                )
            ),

        "F1":
            float(
                f1_score(
                    y_true,
                    pred,
                    zero_division=0,
                )
            ),

        "ACC":
            float(
                accuracy_score(
                    y_true,
                    pred,
                )
            ),

        "Precision":
            float(
                precision_score(
                    y_true,
                    pred,
                    zero_division=0,
                )
            ),

        "Recall":
            float(
                recall_score(
                    y_true,
                    pred,
                    zero_division=0,
                )
            ),

        "Threshold":
            float(
                threshold
            ),

        "N_residues":
            int(
                len(y_true)
            ),

        "Positive_rate":
            float(
                np.mean(
                    y_true
                )
            ),
    }


# =============================================================================
# Evaluation
# =============================================================================

@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    use_bf16,
    save_predictions=None,
):

    model.eval()

    all_true = []
    all_prob = []

    prediction_rows = []

    for batch in loader:

        input_ids = (
            batch[
                "input_ids"
            ].to(
                device,
                non_blocking=True,
            )
        )

        attention_mask = (
            batch[
                "attention_mask"
            ].to(
                device,
                non_blocking=True,
            )
        )

        labels = (
            batch[
                "labels"
            ].to(
                device,
                non_blocking=True,
            )
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=use_bf16,
        ):

            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

        probs = torch.softmax(
            logits.float(),
            dim=-1,
        )[..., 1]

        active = (
            labels != -100
        )

        y_true = labels[
            active
        ].detach().cpu().numpy()

        y_prob = probs[
            active
        ].detach().cpu().numpy()

        all_true.append(
            y_true
        )

        all_prob.append(
            y_prob
        )

        # ------------------------------------------------------------
        # Save residue-level predictions in biological coordinates.
        # ------------------------------------------------------------

        if save_predictions is not None:

            rows = batch[
                "rows"
            ]

            probs_cpu = (
                probs.detach()
                .cpu()
            )

            attention_cpu = (
                batch[
                    "attention_mask"
                ]
            )

            labels_cpu = (
                batch[
                    "labels"
                ]
            )

            for b, row in enumerate(
                rows
            ):

                active_token_positions = (
                    torch.nonzero(
                        labels_cpu[b]
                        != -100,
                        as_tuple=False,
                    )
                    .reshape(-1)
                    .tolist()
                )

                cdr_start = int(
                    row[
                        "cdr_start"
                    ]
                )

                cdr_end = int(
                    row[
                        "cdr_end"
                    ]
                )

                cdr_sequence = (
                    row[
                        "cdr_sequence"
                    ]
                )

                if (
                    len(active_token_positions)
                    != len(cdr_sequence)
                ):

                    raise RuntimeError(
                        f"{row['sample_id']}: "
                        "active prediction count "
                        "does not equal CDR length"
                    )

                for offset, token_pos in enumerate(
                    active_token_positions
                ):

                    truth = int(
                        labels_cpu[
                            b,
                            token_pos,
                        ].item()
                    )

                    prob = float(
                        probs_cpu[
                            b,
                            token_pos,
                        ].item()
                    )

                    full_residue_index = (
                        cdr_start
                        + offset
                    )

                    pred_row = {
                        "sample_id":
                            row[
                                "sample_id"
                            ],

                        "antibody_id":
                            row.get(
                                "antibody_id"
                            ),

                        "source":
                            row.get(
                                "source"
                            ),

                        "parent_id":
                            row.get(
                                "parent_id"
                            ),

                        "sabdab_instance_id":
                            row.get(
                                "sabdab_instance_id"
                            ),

                        "chain":
                            row.get(
                                "chain"
                            ),

                        "cdr_type":
                            row[
                                "cdr_type"
                            ],

                        "cdr_offset":
                            int(
                                offset
                            ),

                        "full_residue_index":
                            int(
                                full_residue_index
                            ),

                        "aa":
                            cdr_sequence[
                                offset
                            ],

                        "label":
                            truth,

                        "prob":
                            prob,

                        "pred_0p5":
                            int(
                                prob
                                >= FIXED_THRESHOLD
                            ),
                    }

                    prediction_rows.append(
                        pred_row
                    )

    y_true = np.concatenate(
        all_true
    )

    y_prob = np.concatenate(
        all_prob
    )

    metrics = calculate_metrics(
        y_true,
        y_prob,
        threshold=FIXED_THRESHOLD,
    )

    if save_predictions is not None:

        with open(
            save_predictions,
            "w",
            newline="",
            encoding="utf-8",
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=list(
                    prediction_rows[
                        0
                    ].keys()
                ),
            )

            writer.writeheader()

            writer.writerows(
                prediction_rows
            )

    return (
        metrics,
        y_true,
        y_prob,
    )


# =============================================================================
# Training
# =============================================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    device,
    use_bf16,
    max_grad_norm,
):

    model.train()

    loss_fn = nn.CrossEntropyLoss(
        ignore_index=-100,
    )

    total_loss = 0.0
    total_active = 0

    for step, batch in enumerate(
        loader,
        1,
    ):

        input_ids = (
            batch[
                "input_ids"
            ].to(
                device,
                non_blocking=True,
            )
        )

        attention_mask = (
            batch[
                "attention_mask"
            ].to(
                device,
                non_blocking=True,
            )
        )

        labels = (
            batch[
                "labels"
            ].to(
                device,
                non_blocking=True,
            )
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=use_bf16,
        ):

            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            loss = loss_fn(
                logits.reshape(
                    -1,
                    2,
                ),
                labels.reshape(
                    -1
                ),
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_grad_norm,
        )

        optimizer.step()

        scheduler.step()

        active_n = int(
            torch.sum(
                labels != -100
            ).item()
        )

        total_loss += (
            float(
                loss.item()
            )
            * active_n
        )

        total_active += (
            active_n
        )

        if (
            step == 1
            or step % 20 == 0
            or step == len(loader)
        ):

            print(
                f"    step "
                f"{step:4d}/{len(loader):4d} "
                f"loss={loss.item():.6f} "
                f"lr="
                f"{optimizer.param_groups[0]['lr']:.3e}",
                flush=True,
            )

    return (
        total_loss
        / max(
            total_active,
            1,
        )
    )


# =============================================================================
# Checkpoint
# =============================================================================

def save_checkpoint(
    path,
    model,
    epoch,
    valid_metrics,
    args,
):

    payload = {
        "epoch":
            int(
                epoch
            ),

        "valid_metrics":
            valid_metrics,

        "model_state":
            model.state_dict(),

        "args":
            vars(
                args
            ),
    }

    torch.save(
        payload,
        path,
    )


def load_checkpoint(
    path,
    model,
):

    payload = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    model.load_state_dict(
        payload[
            "model_state"
        ],
        strict=True,
    )

    return payload


# =============================================================================
# Main
# =============================================================================

def main():

    args = parse_args()

    set_seed(
        SEED
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required."
        )

    device = torch.device(
        args.device
    )

    use_bf16 = (
        args.precision == "bf16"
    )

    if (
        use_bf16
        and not torch.cuda.is_bf16_supported()
    ):

        print(
            "[WARN] BF16 unsupported; "
            "falling back to FP32."
        )

        use_bf16 = False

    fold_dir = (
        Path(
            args.data_root
        )
        / f"fold_{args.fold_idx}"
    )

    train_path = (
        fold_dir
        / "train.jsonl"
    )

    valid_path = (
        fold_dir
        / "valid.jsonl"
    )

    external_path = (
        fold_dir
        / "external.jsonl"
    )

    for p in (
        train_path,
        valid_path,
        external_path,
    ):

        if not p.is_file():
            raise FileNotFoundError(
                p
            )

    train_rows = load_jsonl(
        train_path
    )

    valid_rows = load_jsonl(
        valid_path
    )

    external_rows = load_jsonl(
        external_path
    )

    print(
        "=" * 100
    )

    print(
        "PARATOPE ESM2-650M BASELINE"
    )

    print(
        "=" * 100
    )

    print(
        f"Fold            : "
        f"{args.fold_idx}"
    )

    print(
        f"Train records   : "
        f"{len(train_rows)}"
    )

    print(
        f"Valid records   : "
        f"{len(valid_rows)}"
    )

    print(
        f"External records: "
        f"{len(external_rows)}"
    )

    print(
        f"Model           : "
        f"{args.model_path}"
    )

    print(
        "Encoder tuning  : FULL"
    )

    print(
        "External tuning : NONE"
    )

    print(
        "=" * 100
    )

    if len(train_rows) != 1495:
        raise RuntimeError(
            f"Expected 1495 train rows, "
            f"found {len(train_rows)}"
        )

    if len(valid_rows) != 167:
        raise RuntimeError(
            f"Expected 167 valid rows, "
            f"found {len(valid_rows)}"
        )

    if len(external_rows) != 1188:
        raise RuntimeError(
            f"Expected 1188 external rows, "
            f"found {len(external_rows)}"
        )

    output_dir = (
        Path(
            args.output_root
        )
        / f"fold_{args.fold_idx}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    tokenizer = (
        AutoTokenizer.from_pretrained(
            args.model_path,
        )
    )

    train_dataset = (
        ParatopeDataset(
            train_rows
        )
    )

    valid_dataset = (
        ParatopeDataset(
            valid_rows
        )
    )

    external_dataset = (
        ParatopeDataset(
            external_rows
        )
    )

    collator = (
        ParatopeCollator(
            tokenizer
        )
    )

    generator = torch.Generator()

    generator.manual_seed(
        SEED
        + args.fold_idx
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collator,
        generator=generator,
        persistent_workers=(
            args.num_workers > 0
        ),
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collator,
        persistent_workers=(
            args.num_workers > 0
        ),
    )

    external_loader = DataLoader(
        external_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collator,
        persistent_workers=(
            args.num_workers > 0
        ),
    )

    model = ESM2ParatopeModel(
        args.model_path,
        gradient_checkpointing=(
            args.gradient_checkpointing
        ),
    )

    model.to(
        device
    )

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
        f"Total parameters    : "
        f"{total_params:,}"
    )

    print(
        f"Trainable parameters: "
        f"{trainable_params:,}"
    )

    if (
        total_params
        != trainable_params
    ):

        raise RuntimeError(
            "Not all ESM2 parameters "
            "are trainable."
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(
            0.9,
            0.98,
        ),
        eps=1e-6,
        weight_decay=(
            args.weight_decay
        ),
    )

    scheduler = (
        get_polynomial_decay_schedule_with_warmup(
            optimizer,
            num_warmup_steps=(
                args.warmup_steps
            ),
            num_training_steps=(
                args.scheduler_total_steps
            ),
            lr_end=0.0,
            power=1.0,
        )
    )

    history = []

    best_auc = (
        -float(
            "inf"
        )
    )

    best_epoch = None

    best_path = (
        output_dir
        / "best_model.pt"
    )

    # =========================================================================
    # Train only against INTERNAL train/valid.
    # External data is not accessed here.
    # =========================================================================

    for epoch in range(
        1,
        args.epochs + 1,
    ):

        print(
            "\n"
            + "=" * 100
        )

        print(
            f"EPOCH "
            f"{epoch}/{args.epochs}"
        )

        print(
            "=" * 100
        )

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            use_bf16=use_bf16,
            max_grad_norm=(
                args.max_grad_norm
            ),
        )

        valid_metrics, _, _ = evaluate(
            model=model,
            loader=valid_loader,
            device=device,
            use_bf16=use_bf16,
            save_predictions=None,
        )

        row = {
            "epoch":
                int(
                    epoch
                ),

            "train_loss":
                float(
                    train_loss
                ),

            "valid":
                valid_metrics,
        }

        history.append(
            row
        )

        print(
            f"\nTrain loss : "
            f"{train_loss:.6f}"
        )

        print(
            "VALID      : "
            f"AUC={valid_metrics['ROC_AUC']:.6f} | "
            f"PR={valid_metrics['PR_AUC']:.6f} | "
            f"MCC={valid_metrics['MCC']:.6f} | "
            f"F1={valid_metrics['F1']:.6f}"
        )

        if (
            valid_metrics[
                "ROC_AUC"
            ]
            > best_auc
        ):

            best_auc = (
                valid_metrics[
                    "ROC_AUC"
                ]
            )

            best_epoch = (
                epoch
            )

            save_checkpoint(
                best_path,
                model,
                epoch,
                valid_metrics,
                args,
            )

            print(
                f"[BEST] epoch={epoch} "
                f"valid AUC="
                f"{best_auc:.6f}"
            )

        save_json(
            output_dir
            / "training_history.json",
            history,
        )

    # =========================================================================
    # Reload checkpoint selected ONLY on internal valid.
    # =========================================================================

    print(
        "\n"
        + "=" * 100
    )

    print(
        "RELOAD BEST INTERNAL-VALID CHECKPOINT"
    )

    print(
        "=" * 100
    )

    best_payload = (
        load_checkpoint(
            best_path,
            model,
        )
    )

    model.to(
        device
    )

    print(
        f"Best epoch     : "
        f"{best_payload['epoch']}"
    )

    print(
        f"Best valid AUC : "
        f"{best_payload['valid_metrics']['ROC_AUC']:.6f}"
    )

    # =========================================================================
    # Final internal valid predictions
    # =========================================================================

    valid_metrics, _, _ = evaluate(
        model=model,
        loader=valid_loader,
        device=device,
        use_bf16=use_bf16,
        save_predictions=(
            output_dir
            / "valid_predictions.csv"
        ),
    )

    # =========================================================================
    # FIRST/ONLY frozen external evaluation for this checkpoint.
    # =========================================================================

    print(
        "\n"
        + "=" * 100
    )

    print(
        "FROZEN INDEPENDENT EXTERNAL EVALUATION"
    )

    print(
        "External training        : NO"
    )

    print(
        "External model selection : NO"
    )

    print(
        "External threshold tuning: NO"
    )

    print(
        "Threshold                : 0.5"
    )

    print(
        "=" * 100
    )

    external_metrics, _, _ = evaluate(
        model=model,
        loader=external_loader,
        device=device,
        use_bf16=use_bf16,
        save_predictions=(
            output_dir
            / "external_predictions.csv"
        ),
    )

    result = {
        "experiment":
            "paratope_esm2_650m_baseline_v1",

        "fold_idx":
            int(
                args.fold_idx
            ),

        "seed":
            SEED,

        "backbone":
            "facebook/esm2_t33_650M_UR50D",

        "hidden_size":
            int(
                model.encoder.config.hidden_size
            ),

        "encoder_fully_finetuned":
            True,

        "head":
            "Linear(hidden_size, 2)",

        "training_protocol": {
            "epochs":
                args.epochs,

            "lr":
                args.lr,

            "adam_beta1":
                0.9,

            "adam_beta2":
                0.98,

            "adam_eps":
                1e-6,

            "weight_decay":
                args.weight_decay,

            "warmup_steps":
                args.warmup_steps,

            "scheduler_total_steps":
                args.scheduler_total_steps,

            "best_checkpoint_selected_by":
                "internal_valid_ROC_AUC",
        },

        "data": {
            "train_records":
                len(
                    train_rows
                ),

            "valid_records":
                len(
                    valid_rows
                ),

            "external_records":
                len(
                    external_rows
                ),

            "external_antibodies":
                198,
        },

        "best_epoch":
            int(
                best_epoch
            ),

        "valid_metrics":
            valid_metrics,

        "external_metrics":
            external_metrics,

        "external_protocol": {
            "used_for_training":
                False,

            "used_for_checkpoint_selection":
                False,

            "used_for_hyperparameter_selection":
                False,

            "threshold":
                FIXED_THRESHOLD,
        },
    }

    save_json(
        output_dir
        / "metrics.json",
        result,
    )

    print(
        "\n"
        + "=" * 100
    )

    print(
        "FINAL RESULTS"
    )

    print(
        "=" * 100
    )

    print(
        "\nINTERNAL VALID"
    )

    for k in (
        "ROC_AUC",
        "PR_AUC",
        "MCC",
        "F1",
    ):

        print(
            f"{k:<8s}: "
            f"{valid_metrics[k]:.6f}"
        )

    print(
        "\nINDEPENDENT EXTERNAL"
    )

    for k in (
        "ROC_AUC",
        "PR_AUC",
        "MCC",
        "F1",
    ):

        print(
            f"{k:<8s}: "
            f"{external_metrics[k]:.6f}"
        )

    print(
        f"\nBest epoch: "
        f"{best_epoch}"
    )

    print(
        f"Saved to  : "
        f"{output_dir}"
    )

    print(
        "=" * 100
    )


if __name__ == "__main__":
    main()