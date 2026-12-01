#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import importlib.metadata as importlib_metadata
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import antiberty

from transformers import (
    BertTokenizer,
    AutoModelForTokenClassification,
    get_linear_schedule_with_warmup,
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


SEED = 888
FIXED_THRESHOLD = 0.5


# ============================================================
# Arguments
# ============================================================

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
        "--output_root",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/"
            "trained_models/reproducible_baselines/"
            "paratope_antiberty_v2"
        ),
    )

    p.add_argument(
        "--device",
        default="cuda:0",
    )

    p.add_argument(
        "--epochs",
        type=int,
        default=10,
    )

    p.add_argument(
        "--train_batch_size",
        type=int,
        default=64,
    )

    p.add_argument(
        "--eval_batch_size",
        type=int,
        default=256,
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
        "--warmup_ratio",
        type=float,
        default=0.10,
    )

    p.add_argument(
        "--max_grad_norm",
        type=float,
        default=1.0,
    )

    p.add_argument(
        "--num_workers",
        type=int,
        default=0,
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


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# IO
# ============================================================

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


# ============================================================
# Locate bundled AntiBERTy 0.1.x assets
# ============================================================

def locate_antiberty_assets():

    package_dir = Path(
        os.path.realpath(
            antiberty.__file__
        )
    ).parent

    trained_dir = (
        package_dir
        / "trained_models"
    )

    model_dir = (
        trained_dir
        / "AntiBERTy_md_smooth"
    )

    vocab_path = (
        trained_dir
        / "vocab.txt"
    )

    if not model_dir.is_dir():

        raise FileNotFoundError(
            "\nBundled AntiBERTy model directory "
            "was not found:\n"
            f"{model_dir}\n\n"
            "This script is intended for the "
            "bundled-weight AntiBERTy package "
            "(e.g. antiberty==0.1.3)."
        )

    if not vocab_path.is_file():

        raise FileNotFoundError(
            "\nBundled AntiBERTy vocabulary "
            "was not found:\n"
            f"{vocab_path}"
        )

    config_path = (
        model_dir
        / "config.json"
    )

    if not config_path.is_file():

        raise FileNotFoundError(
            f"Missing config:\n{config_path}"
        )

    weight_candidates = [
        model_dir
        / "pytorch_model.bin",

        model_dir
        / "model.safetensors",
    ]

    if not any(
        path.is_file()
        for path
        in weight_candidates
    ):

        raise FileNotFoundError(
            "\nNo bundled AntiBERTy weights "
            "were found in:\n"
            f"{model_dir}\n"
        )

    return (
        package_dir,
        model_dir,
        vocab_path,
    )


# ============================================================
# Dataset
# ============================================================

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
            rows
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
                row[
                    "sequence"
                ]
            ).strip().upper()

            cdr = str(
                row[
                    "cdr_sequence"
                ]
            ).strip().upper()

            start = int(
                row[
                    "cdr_start"
                ]
            )

            end = int(
                row[
                    "cdr_end"
                ]
            )

            cdr_label = [
                int(x)
                for x
                in row[
                    "cdr_label"
                ]
            ]

            token_labels = [
                int(x)
                for x
                in row[
                    "token_labels"
                ]
            ]

            if not (
                0
                <= start
                < end
                <= len(seq)
            ):

                raise RuntimeError(
                    f"row {i}: invalid "
                    f"CDR span [{start},{end})"
                )

            if (
                seq[
                    start:end
                ]
                != cdr
            ):

                raise RuntimeError(
                    f"row {i}: "
                    "sequence/CDR span mismatch"
                )

            if (
                len(cdr)
                != len(
                    cdr_label
                )
            ):

                raise RuntimeError(
                    f"row {i}: "
                    "CDR/label length mismatch"
                )

            if (
                len(
                    token_labels
                )
                != len(seq)
            ):

                raise RuntimeError(
                    f"row {i}: "
                    "token_labels/sequence "
                    "length mismatch"
                )

            if (
                token_labels[
                    start:end
                ]
                != cdr_label
            ):

                raise RuntimeError(
                    f"row {i}: "
                    "token_labels do not "
                    "match CDR labels"
                )

            outside = (
                token_labels[
                    :start
                ]
                +
                token_labels[
                    end:
                ]
            )

            if any(
                x != -100
                for x
                in outside
            ):

                raise RuntimeError(
                    f"row {i}: "
                    "active labels outside "
                    "current CDR"
                )

    def __len__(self):

        return len(
            self.rows
        )

    def __getitem__(
        self,
        idx,
    ):

        return self.rows[
            idx
        ]


# ============================================================
# AntiBERTy tokenizer collator
# ============================================================

class AntiBERTyCollator:

    def __init__(
        self,
        tokenizer,
    ):

        self.tokenizer = (
            tokenizer
        )

    @staticmethod
    def format_sequence(
        sequence,
    ):

        sequence = (
            sequence
            .strip()
            .upper()
        )

        # AntiBERTy 0.1.x uses a BERT vocabulary
        # containing individual amino-acid tokens.
        #
        # Therefore:
        # EVQL -> "E V Q L"
        #
        # Otherwise BertTokenizer may interpret the
        # complete antibody sequence as one unknown token.

        return " ".join(
            list(
                sequence
            )
        )

    def __call__(
        self,
        batch,
    ):

        sequences = [
            str(
                row[
                    "sequence"
                ]
            )
            .strip()
            .upper()
            for row
            in batch
        ]

        formatted = [
            self.format_sequence(
                sequence
            )
            for sequence
            in sequences
        ]

        encoded = (
            self.tokenizer(
                formatted,
                padding=True,
                truncation=False,
                add_special_tokens=True,
                return_attention_mask=True,
                return_tensors="pt",
            )
        )

        input_ids = (
            encoded[
                "input_ids"
            ]
        )

        attention_mask = (
            encoded[
                "attention_mask"
            ]
        )

        labels = torch.full(
            input_ids.shape,
            -100,
            dtype=torch.long,
        )

        for b, row in enumerate(
            batch
        ):

            sequence = (
                sequences[b]
            )

            valid_tokens = int(
                attention_mask[
                    b
                ].sum().item()
            )

            expected_tokens = (
                len(sequence)
                + 2
            )

            if (
                valid_tokens
                != expected_tokens
            ):

                tokens = (
                    self.tokenizer
                    .convert_ids_to_tokens(
                        input_ids[
                            b,
                            :valid_tokens,
                        ].tolist()
                    )
                )

                raise RuntimeError(
                    f"{row['sample_id']}: "
                    "AntiBERTy token/residue "
                    "alignment failed.\n"
                    f"valid_tokens="
                    f"{valid_tokens}\n"
                    f"expected="
                    f"{expected_tokens}\n"
                    f"tokens="
                    f"{tokens[:30]}"
                )

            residue_labels = (
                torch.tensor(
                    [
                        int(x)
                        for x
                        in row[
                            "token_labels"
                        ]
                    ],
                    dtype=torch.long,
                )
            )

            # ------------------------------------------------
            # Token positions:
            #
            # 0        : [CLS]
            # 1 ... L  : residues
            # L+1      : [SEP]
            #
            # ------------------------------------------------

            labels[
                b,
                1:
                1 + len(sequence),
            ] = residue_labels

        return {
            "input_ids":
                input_ids,

            "attention_mask":
                attention_mask,

            "labels":
                labels,

            "rows":
                batch,
        }


# ============================================================
# Metrics
# ============================================================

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

    y_pred = (
        y_prob
        >= threshold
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
                    y_pred,
                )
            ),

        "F1":
            float(
                f1_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                )
            ),

        "ACC":
            float(
                accuracy_score(
                    y_true,
                    y_pred,
                )
            ),

        "Precision":
            float(
                precision_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                )
            ),

        "Recall":
            float(
                recall_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                )
            ),

        "Threshold":
            float(
                threshold
            ),

        "N_residues":
            int(
                len(
                    y_true
                )
            ),

        "Positive_rate":
            float(
                np.mean(
                    y_true
                )
            ),
    }


# ============================================================
# Evaluation
# ============================================================

@torch.inference_mode()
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
            ]
            .to(
                device,
                non_blocking=True,
            )
        )

        attention_mask = (
            batch[
                "attention_mask"
            ]
            .to(
                device,
                non_blocking=True,
            )
        )

        labels = (
            batch[
                "labels"
            ]
            .to(
                device,
                non_blocking=True,
            )
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=use_bf16,
        ):

            outputs = model(
                input_ids=input_ids,
                attention_mask=
                    attention_mask,
            )

            logits = (
                outputs.logits
            )

        probs = torch.softmax(
            logits.float(),
            dim=-1,
        )[..., 1]

        active = (
            labels
            != -100
        )

        all_true.append(
            labels[
                active
            ]
            .detach()
            .cpu()
            .numpy()
        )

        all_prob.append(
            probs[
                active
            ]
            .detach()
            .cpu()
            .numpy()
        )

        if (
            save_predictions
            is not None
        ):

            probs_cpu = (
                probs
                .detach()
                .cpu()
            )

            labels_cpu = (
                batch[
                    "labels"
                ]
            )

            rows = (
                batch[
                    "rows"
                ]
            )

            for b, row in enumerate(
                rows
            ):

                sequence = (
                    str(
                        row[
                            "sequence"
                        ]
                    )
                    .strip()
                    .upper()
                )

                cdr = (
                    str(
                        row[
                            "cdr_sequence"
                        ]
                    )
                    .strip()
                    .upper()
                )

                cdr_start = int(
                    row[
                        "cdr_start"
                    ]
                )

                active_positions = (
                    torch.nonzero(
                        labels_cpu[
                            b
                        ]
                        != -100,
                        as_tuple=False,
                    )
                    .reshape(-1)
                    .tolist()
                )

                if (
                    len(
                        active_positions
                    )
                    != len(cdr)
                ):

                    raise RuntimeError(
                        f"{row['sample_id']}: "
                        "active predictions "
                        f"{len(active_positions)} "
                        "!= CDR length "
                        f"{len(cdr)}"
                    )

                for (
                    offset,
                    token_pos,
                ) in enumerate(
                    active_positions
                ):

                    full_idx = (
                        cdr_start
                        + offset
                    )

                    # [CLS] causes +1 shift.
                    if (
                        token_pos
                        != full_idx + 1
                    ):

                        raise RuntimeError(
                            f"{row['sample_id']}: "
                            "token mapping drift: "
                            f"token={token_pos}, "
                            f"residue={full_idx}"
                        )

                    prob = float(
                        probs_cpu[
                            b,
                            token_pos,
                        ].item()
                    )

                    truth = int(
                        labels_cpu[
                            b,
                            token_pos,
                        ].item()
                    )

                    prediction_rows.append(
                        {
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
                                    full_idx
                                ),

                            "aa":
                                sequence[
                                    full_idx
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
        threshold=
            FIXED_THRESHOLD,
    )

    if (
        save_predictions
        is not None
    ):

        if not prediction_rows:

            raise RuntimeError(
                "No prediction rows generated."
            )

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

    return metrics


# ============================================================
# Training
# ============================================================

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

    loss_fn = (
        nn.CrossEntropyLoss(
            ignore_index=-100,
        )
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
            ]
            .to(
                device,
                non_blocking=True,
            )
        )

        attention_mask = (
            batch[
                "attention_mask"
            ]
            .to(
                device,
                non_blocking=True,
            )
        )

        labels = (
            batch[
                "labels"
            ]
            .to(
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

            outputs = model(
                input_ids=input_ids,
                attention_mask=
                    attention_mask,
            )

            logits = (
                outputs.logits
            )

            loss = loss_fn(
                logits.reshape(
                    -1,
                    2,
                ),
                labels.reshape(
                    -1,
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
            (
                labels
                != -100
            )
            .sum()
            .item()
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
                f"{step:4d}/"
                f"{len(loader):4d} | "
                f"loss="
                f"{loss.item():.6f} | "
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


# ============================================================
# Checkpoint
# ============================================================

def save_checkpoint(
    path,
    model,
    epoch,
    valid_metrics,
    args,
    metadata,
):

    torch.save(
        {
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

            "metadata":
                metadata,
        },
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


# ============================================================
# Main
# ============================================================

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
        args.precision
        == "bf16"
    )

    if (
        use_bf16
        and not torch.cuda.is_bf16_supported()
    ):

        print(
            "[WARN] BF16 unsupported. "
            "Falling back to FP32."
        )

        use_bf16 = False

    # ========================================================
    # Locate bundled model
    # ========================================================

    package_version = (
        importlib_metadata
        .version(
            "antiberty"
        )
    )

    (
        package_dir,
        model_dir,
        vocab_path,
    ) = locate_antiberty_assets()

    print(
        "=" * 100
    )

    print(
        "PARATOPE ANTIBERTY BASELINE V2"
    )

    print(
        "=" * 100
    )

    print(
        f"AntiBERTy version : "
        f"{package_version}"
    )

    print(
        f"Package directory : "
        f"{package_dir}"
    )

    print(
        f"Model directory   : "
        f"{model_dir}"
    )

    print(
        f"Vocabulary        : "
        f"{vocab_path}"
    )

    print(
        "Network download  : DISABLED"
    )

    print(
        f"Epochs            : "
        f"{args.epochs}"
    )

    print(
        "=" * 100
    )

    # ========================================================
    # Dataset
    # ========================================================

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

    for path in (
        train_path,
        valid_path,
        external_path,
    ):

        if not path.is_file():

            raise FileNotFoundError(
                path
            )

    train_rows = load_jsonl(
        train_path
    )

    valid_rows = load_jsonl(
        valid_path
    )

    external_rows = (
        load_jsonl(
            external_path
        )
    )

    if (
        len(
            train_rows
        )
        != 1495
    ):

        raise RuntimeError(
            "Expected 1495 train "
            f"rows, found "
            f"{len(train_rows)}"
        )

    if (
        len(
            valid_rows
        )
        != 167
    ):

        raise RuntimeError(
            "Expected 167 valid "
            f"rows, found "
            f"{len(valid_rows)}"
        )

    if (
        len(
            external_rows
        )
        != 1188
    ):

        raise RuntimeError(
            "Expected 1188 external "
            f"rows, found "
            f"{len(external_rows)}"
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

    # ========================================================
    # Tokenizer
    #
    # IMPORTANT:
    # local vocab from pip-installed AntiBERTy package.
    # No AntiBERTyRunner.
    # No HuggingFace network.
    # ========================================================

    tokenizer = (
        BertTokenizer(
            vocab_file=str(
                vocab_path
            ),
            do_lower_case=False,
        )
    )

    print(
        "\n[AntiBERTy] loading bundled "
        "checkpoint locally..."
    )

    # ========================================================
    # Token classification model
    #
    # This mirrors the established AntiBERTy fine-tuning
    # pattern, but uses a residue-level classification head.
    # ========================================================

    model = (
        AutoModelForTokenClassification
        .from_pretrained(
            str(
                model_dir
            ),
            num_labels=2,
            local_files_only=True,
        )
    )

    # Full fine-tuning.
    for param in (
        model.parameters()
    ):

        param.requires_grad = True

    model.to(
        device
    )

    hidden_size = int(
        model.config.hidden_size
    )

    num_layers = int(
        model.config.num_hidden_layers
    )

    print(
        f"[AntiBERTy] hidden size : "
        f"{hidden_size}"
    )

    print(
        f"[AntiBERTy] layers      : "
        f"{num_layers}"
    )

    print(
        f"[AntiBERTy] model type  : "
        f"{model.config.model_type}"
    )

    total_params = sum(
        p.numel()
        for p
        in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p
        in model.parameters()
        if p.requires_grad
    )

    print(
        f"Total parameters     : "
        f"{total_params:,}"
    )

    print(
        f"Trainable parameters : "
        f"{trainable_params:,}"
    )

    if (
        total_params
        != trainable_params
    ):

        raise RuntimeError(
            "Not all AntiBERTy "
            "parameters are trainable."
        )

    # ========================================================
    # DataLoaders
    # ========================================================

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
        AntiBERTyCollator(
            tokenizer
        )
    )

    generator = (
        torch.Generator()
    )

    generator.manual_seed(
        SEED
        + args.fold_idx
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=
            args.train_batch_size,
        shuffle=True,
        num_workers=
            args.num_workers,
        pin_memory=True,
        collate_fn=
            collator,
        generator=
            generator,
        persistent_workers=(
            args.num_workers
            > 0
        ),
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=
            args.eval_batch_size,
        shuffle=False,
        num_workers=
            args.num_workers,
        pin_memory=True,
        collate_fn=
            collator,
        persistent_workers=(
            args.num_workers
            > 0
        ),
    )

    external_loader = DataLoader(
        external_dataset,
        batch_size=
            args.eval_batch_size,
        shuffle=False,
        num_workers=
            args.num_workers,
        pin_memory=True,
        collate_fn=
            collator,
        persistent_workers=(
            args.num_workers
            > 0
        ),
    )

    # ========================================================
    # Optimizer
    # ========================================================

    optimizer = (
        torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            betas=(
                0.9,
                0.98,
            ),
            eps=1e-6,
            weight_decay=
                args.weight_decay,
        )
    )

    total_train_steps = (
        args.epochs
        * len(
            train_loader
        )
    )

    warmup_steps = int(
        round(
            args.warmup_ratio
            * total_train_steps
        )
    )

    scheduler = (
        get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=
                warmup_steps,
            num_training_steps=
                total_train_steps,
        )
    )

    metadata = {
        "antiberty_version":
            package_version,

        "package_dir":
            str(
                package_dir
            ),

        "bundled_model_dir":
            str(
                model_dir
            ),

        "bundled_vocab":
            str(
                vocab_path
            ),

        "network_download":
            False,

        "hidden_size":
            hidden_size,

        "num_layers":
            num_layers,

        "model_type":
            model.config.model_type,
    }

    # ========================================================
    # Training
    # ========================================================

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
            f"{epoch}/"
            f"{args.epochs}"
        )

        print(
            "=" * 100
        )

        train_loss = (
            train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                scheduler=scheduler,
                device=device,
                use_bf16=use_bf16,
                max_grad_norm=
                    args.max_grad_norm,
            )
        )

        valid_metrics = (
            evaluate(
                model=model,
                loader=valid_loader,
                device=device,
                use_bf16=use_bf16,
            )
        )

        history.append(
            {
                "epoch":
                    epoch,

                "train_loss":
                    float(
                        train_loss
                    ),

                "valid":
                    valid_metrics,
            }
        )

        save_json(
            output_dir
            / "training_history.json",
            history,
        )

        print(
            f"\nTrain loss : "
            f"{train_loss:.6f}"
        )

        print(
            "VALID      : "
            f"AUC="
            f"{valid_metrics['ROC_AUC']:.6f} | "
            f"PR="
            f"{valid_metrics['PR_AUC']:.6f} | "
            f"MCC="
            f"{valid_metrics['MCC']:.6f} | "
            f"F1="
            f"{valid_metrics['F1']:.6f}"
        )

        if (
            valid_metrics[
                "ROC_AUC"
            ]
            > best_auc
        ):

            best_auc = float(
                valid_metrics[
                    "ROC_AUC"
                ]
            )

            best_epoch = int(
                epoch
            )

            save_checkpoint(
                best_path,
                model,
                epoch,
                valid_metrics,
                args,
                metadata,
            )

            print(
                f"[BEST] epoch="
                f"{best_epoch} "
                f"valid AUC="
                f"{best_auc:.6f}"
            )

    # ========================================================
    # Reload best internal checkpoint
    # ========================================================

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

    valid_metrics = (
        evaluate(
            model=model,
            loader=valid_loader,
            device=device,
            use_bf16=use_bf16,
            save_predictions=(
                output_dir
                / "valid_predictions.csv"
            ),
        )
    )

    # ========================================================
    # Frozen independent external test
    # ========================================================

    print(
        "\n"
        + "=" * 100
    )

    print(
        "FROZEN INDEPENDENT EXTERNAL EVALUATION"
    )

    print(
        "=" * 100
    )

    print(
        "External training          : NO"
    )

    print(
        "External checkpoint select : NO"
    )

    print(
        "External hyperparam tuning : NO"
    )

    print(
        "External threshold tuning  : NO"
    )

    print(
        "Decision threshold         : 0.5"
    )

    external_metrics = (
        evaluate(
            model=model,
            loader=external_loader,
            device=device,
            use_bf16=use_bf16,
            save_predictions=(
                output_dir
                / "external_predictions.csv"
            ),
        )
    )

    # ========================================================
    # Save result
    # ========================================================

    result = {
        "experiment":
            "paratope_antiberty_baseline_v2",

        "fold_idx":
            int(
                args.fold_idx
            ),

        "seed":
            SEED,

        "backbone":
            "AntiBERTy",

        "antiberty_version":
            package_version,

        "loading_mode":
            (
                "bundled local "
                "pip-package assets"
            ),

        "network_download":
            False,

        "encoder_fully_finetuned":
            True,

        "head":
            (
                "token classification "
                "linear head, 2 classes"
            ),

        "training_protocol": {
            "epochs":
                int(
                    args.epochs
                ),

            "lr":
                float(
                    args.lr
                ),

            "weight_decay":
                float(
                    args.weight_decay
                ),

            "warmup_ratio":
                float(
                    args.warmup_ratio
                ),

            "total_train_steps":
                int(
                    total_train_steps
                ),

            "warmup_steps":
                int(
                    warmup_steps
                ),

            "checkpoint_selection":
                (
                    "internal_valid_"
                    "ROC_AUC"
                ),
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

        "model_metadata":
            metadata,
    }

    save_json(
        output_dir
        / "metrics.json",
        result,
    )

    # ========================================================
    # Console summary
    # ========================================================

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

    for metric in (
        "ROC_AUC",
        "PR_AUC",
        "MCC",
        "F1",
    ):

        print(
            f"{metric:<8s}: "
            f"{valid_metrics[metric]:.6f}"
        )

    print(
        "\nINDEPENDENT EXTERNAL"
    )

    for metric in (
        "ROC_AUC",
        "PR_AUC",
        "MCC",
        "F1",
    ):

        print(
            f"{metric:<8s}: "
            f"{external_metrics[metric]:.6f}"
        )

    print(
        f"\nBest epoch : "
        f"{best_epoch}"
    )

    print(
        f"Saved to   : "
        f"{output_dir}"
    )

    print(
        "=" * 100
    )


if __name__ == "__main__":

    main()