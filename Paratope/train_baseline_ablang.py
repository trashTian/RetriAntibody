#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
train_paratope_ablang_baseline_v1.py

Input-matched AbLang baseline for Paratope prediction.

Protocol
--------
Input:
    current CDR only

Heavy CDRs:
    H1/H2/H3 -> official AbLang-heavy

Light CDRs:
    L1/L2/L3 -> official AbLang-light

Model:
    AbLang-heavy AbRep -> Linear(768, 2)
    AbLang-light AbRep -> Linear(768, 2)

Both pretrained encoders are FULLY fine-tuned.

Training:
    10 epochs
    AdamW
    lr = 1e-5
    best checkpoint selected by INTERNAL valid ROC-AUC only

External:
    frozen 198-antibody / 1188-CDR test
    no training
    no checkpoint selection
    no hyperparameter tuning
    threshold = 0.5

Requires:
    pip install ablang
"""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import (
    Dataset,
    DataLoader,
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

from transformers import (
    get_linear_schedule_with_warmup,
)

import ablang


SEED = 888
FIXED_THRESHOLD = 0.5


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
            "atue_paratope_reproducible_baselines_cdr_only_v1"
        ),
    )

    p.add_argument(
        "--output_root",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/"
            "trained_models/reproducible_baselines/"
            "paratope_ablang_cdr_only_v1"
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
        default="fp32",
    )

    return p.parse_args()


# =============================================================================
# Seed
# =============================================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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
                    f"{path}, line={line_no}: {exc}"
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
            "cdr_label",
            "token_labels",
            "chain",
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
                    f"row {i}: "
                    f"missing fields "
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

            labels = [
                int(v)
                for v
                in row[
                    "cdr_label"
                ]
            ]

            token_labels = [
                int(v)
                for v
                in row[
                    "token_labels"
                ]
            ]

            chain = str(
                row[
                    "chain"
                ]
            ).upper()

            if chain not in {
                "H",
                "L",
            }:

                raise RuntimeError(
                    f"row {i}: "
                    f"invalid chain={chain}"
                )

            # CDR-only protocol.
            if seq != cdr:

                raise RuntimeError(
                    f"row {i}: "
                    "sequence != cdr_sequence. "
                    "This trainer requires "
                    "CDR-only baseline data."
                )

            if (
                len(seq)
                != len(labels)
            ):

                raise RuntimeError(
                    f"row {i}: "
                    "sequence/label length mismatch"
                )

            if (
                token_labels
                != labels
            ):

                raise RuntimeError(
                    f"row {i}: "
                    "token_labels != cdr_label"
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


# =============================================================================
# Collator
# =============================================================================

class AbLangParatopeCollator:

    """
    AbLang tokenizer automatically adds:

        < RESIDUES >

    Therefore residue r maps to token r+1.

    Heavy and light samples are grouped because they use
    different pretrained tokenizers / encoders.
    """

    def __init__(
        self,
        heavy_tokenizer,
        light_tokenizer,
    ):

        self.heavy_tokenizer = (
            heavy_tokenizer
        )

        self.light_tokenizer = (
            light_tokenizer
        )

    def _build_group(
        self,
        rows,
        tokenizer,
    ):

        if not rows:

            return None

        seqs = [
            str(
                row[
                    "sequence"
                ]
            ).strip().upper()
            for row
            in rows
        ]

        # Official AbLang tokenizer.
        tokens = tokenizer(
            seqs,
            pad=True,
            device="cpu",
        )

        labels = torch.full(
            tokens.shape,
            -100,
            dtype=torch.long,
        )

        for b, (
            row,
            seq,
        ) in enumerate(
            zip(
                rows,
                seqs,
            )
        ):

            # AbLang tokens:
            #   0     = <
            #   1:L+1 = residues
            #   L+1   = >
            #
            # Padding follows afterward.

            expected_min_length = (
                len(seq)
                + 2
            )

            if (
                tokens.shape[1]
                < expected_min_length
            ):

                raise RuntimeError(
                    f"{row['sample_id']}: "
                    "AbLang token length shorter "
                    "than sequence + 2."
                )

            residue_labels = torch.tensor(
                row[
                    "cdr_label"
                ],
                dtype=torch.long,
            )

            labels[
                b,
                1:
                1 + len(seq),
            ] = residue_labels

        return {
            "tokens":
                tokens,

            "labels":
                labels,

            "rows":
                rows,
        }

    def __call__(
        self,
        batch,
    ):

        heavy_rows = [
            row
            for row
            in batch
            if str(
                row[
                    "chain"
                ]
            ).upper()
            == "H"
        ]

        light_rows = [
            row
            for row
            in batch
            if str(
                row[
                    "chain"
                ]
            ).upper()
            == "L"
        ]

        return {
            "heavy":
                self._build_group(
                    heavy_rows,
                    self.heavy_tokenizer,
                ),

            "light":
                self._build_group(
                    light_rows,
                    self.light_tokenizer,
                ),
        }


# =============================================================================
# Model
# =============================================================================

class AbLangParatopeModel(nn.Module):

    def __init__(
        self,
        heavy_encoder,
        light_encoder,
        hidden_size,
    ):

        super().__init__()

        self.heavy_encoder = (
            heavy_encoder
        )

        self.light_encoder = (
            light_encoder
        )

        self.heavy_classifier = (
            nn.Linear(
                hidden_size,
                2,
            )
        )

        self.light_classifier = (
            nn.Linear(
                hidden_size,
                2,
            )
        )

        nn.init.normal_(
            self.heavy_classifier.weight,
            mean=0.0,
            std=0.02,
        )

        nn.init.zeros_(
            self.heavy_classifier.bias
        )

        nn.init.normal_(
            self.light_classifier.weight,
            mean=0.0,
            std=0.02,
        )

        nn.init.zeros_(
            self.light_classifier.bias
        )

        # Full fine-tuning.
        for p in (
            self.heavy_encoder.parameters()
        ):
            p.requires_grad = True

        for p in (
            self.light_encoder.parameters()
        ):
            p.requires_grad = True

    def forward_chain(
        self,
        chain,
        tokens,
    ):

        if chain == "H":

            output = (
                self.heavy_encoder(
                    tokens
                )
            )

            hidden = (
                output
                .last_hidden_states
            )

            logits = (
                self.heavy_classifier(
                    hidden
                )
            )

        elif chain == "L":

            output = (
                self.light_encoder(
                    tokens
                )
            )

            hidden = (
                output
                .last_hidden_states
            )

            logits = (
                self.light_classifier(
                    hidden
                )
            )

        else:

            raise ValueError(
                f"Unknown chain={chain}"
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


# =============================================================================
# One group forward
# =============================================================================

def forward_group(
    model,
    group,
    chain,
    device,
    use_bf16,
):

    if group is None:

        return None

    tokens = (
        group[
            "tokens"
        ]
        .to(
            device,
            non_blocking=True,
        )
    )

    labels = (
        group[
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

        logits = (
            model.forward_chain(
                chain,
                tokens,
            )
        )

    return {
        "logits":
            logits,

        "labels":
            labels,

        "rows":
            group[
                "rows"
            ],
    }


# =============================================================================
# Train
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

    loss_fn = (
        nn.CrossEntropyLoss(
            ignore_index=-100,
            reduction="sum",
        )
    )

    total_loss_sum = 0.0
    total_active = 0

    for step, batch in enumerate(
        loader,
        1,
    ):

        optimizer.zero_grad(
            set_to_none=True
        )

        loss_sum = None
        active_count = 0

        # -----------------------------------------------------
        # Heavy
        # -----------------------------------------------------

        heavy = forward_group(
            model,
            batch[
                "heavy"
            ],
            "H",
            device,
            use_bf16,
        )

        if heavy is not None:

            heavy_loss = loss_fn(
                heavy[
                    "logits"
                ].reshape(
                    -1,
                    2,
                ),
                heavy[
                    "labels"
                ].reshape(
                    -1,
                ),
            )

            heavy_active = int(
                (
                    heavy[
                        "labels"
                    ]
                    != -100
                )
                .sum()
                .item()
            )

            loss_sum = (
                heavy_loss
                if loss_sum is None
                else loss_sum
                + heavy_loss
            )

            active_count += (
                heavy_active
            )

        # -----------------------------------------------------
        # Light
        # -----------------------------------------------------

        light = forward_group(
            model,
            batch[
                "light"
            ],
            "L",
            device,
            use_bf16,
        )

        if light is not None:

            light_loss = loss_fn(
                light[
                    "logits"
                ].reshape(
                    -1,
                    2,
                ),
                light[
                    "labels"
                ].reshape(
                    -1,
                ),
            )

            light_active = int(
                (
                    light[
                        "labels"
                    ]
                    != -100
                )
                .sum()
                .item()
            )

            loss_sum = (
                light_loss
                if loss_sum is None
                else loss_sum
                + light_loss
            )

            active_count += (
                light_active
            )

        if (
            loss_sum is None
            or active_count == 0
        ):

            raise RuntimeError(
                "Batch contains no "
                "supervised residues."
            )

        # Mean CE across all residues,
        # independent of H/L composition.
        loss = (
            loss_sum
            / active_count
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_grad_norm,
        )

        optimizer.step()

        scheduler.step()

        total_loss_sum += float(
            loss_sum
            .detach()
            .item()
        )

        total_active += (
            active_count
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
        total_loss_sum
        / max(
            total_active,
            1,
        )
    )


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

        for (
            chain_key,
            chain_code,
        ) in (
            (
                "heavy",
                "H",
            ),
            (
                "light",
                "L",
            ),
        ):

            result = forward_group(
                model,
                batch[
                    chain_key
                ],
                chain_code,
                device,
                use_bf16,
            )

            if result is None:
                continue

            labels = (
                result[
                    "labels"
                ]
            )

            logits = (
                result[
                    "logits"
                ]
            )

            probs = torch.softmax(
                logits.float(),
                dim=-1,
            )[..., 1]

            active = (
                labels
                != -100
            )

            y_true = (
                labels[
                    active
                ]
                .detach()
                .cpu()
                .numpy()
            )

            y_prob = (
                probs[
                    active
                ]
                .detach()
                .cpu()
                .numpy()
            )

            all_true.append(
                y_true
            )

            all_prob.append(
                y_prob
            )

            # -------------------------------------------------
            # Prediction export
            # -------------------------------------------------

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
                    labels
                    .detach()
                    .cpu()
                )

                rows = (
                    result[
                        "rows"
                    ]
                )

                for b, row in enumerate(
                    rows
                ):

                    seq = str(
                        row[
                            "sequence"
                        ]
                    ).strip().upper()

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
                        != len(seq)
                    ):

                        raise RuntimeError(
                            f"{row['sample_id']}: "
                            "active AbLang tokens "
                            "!= CDR length"
                        )

                    for (
                        offset,
                        token_pos,
                    ) in enumerate(
                        active_positions
                    ):

                        # Start token < occupies position 0.
                        if (
                            token_pos
                            != offset + 1
                        ):

                            raise RuntimeError(
                                f"{row['sample_id']}: "
                                "AbLang token/residue "
                                "mapping drift."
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
                                    row[
                                        "chain"
                                    ],

                                "cdr_type":
                                    row[
                                        "cdr_type"
                                    ],

                                "cdr_offset":
                                    int(
                                        offset
                                    ),

                                "aa":
                                    seq[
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
                        )

    if not all_true:

        raise RuntimeError(
            "No evaluation predictions."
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
        threshold=(
            FIXED_THRESHOLD
        ),
    )

    if (
        save_predictions
        is not None
    ):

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
        },
        path,
    )


def load_checkpoint(
    path,
    model,
):

    ckpt = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    model.load_state_dict(
        ckpt[
            "model_state"
        ],
        strict=True,
    )

    return ckpt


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
        args.precision
        == "bf16"
    )

    if (
        use_bf16
        and not torch.cuda.is_bf16_supported()
    ):

        print(
            "[WARN] BF16 unsupported; "
            "using FP32."
        )

        use_bf16 = False

    # =========================================================================
    # Data
    # =========================================================================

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

    if len(train_rows) != 1495:

        raise RuntimeError(
            f"train={len(train_rows)}, "
            "expected 1495"
        )

    if len(valid_rows) != 167:

        raise RuntimeError(
            f"valid={len(valid_rows)}, "
            "expected 167"
        )

    if len(external_rows) != 1188:

        raise RuntimeError(
            f"external={len(external_rows)}, "
            "expected 1188"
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

    # =========================================================================
    # Official AbLang
    # =========================================================================

    print(
        "=" * 100
    )

    print(
        "PARATOPE ABLANG CDR-ONLY BASELINE"
    )

    print(
        "=" * 100
    )

    print(
        f"Fold             : "
        f"{args.fold_idx}"
    )

    print(
        f"Train records    : "
        f"{len(train_rows)}"
    )

    print(
        f"Valid records    : "
        f"{len(valid_rows)}"
    )

    print(
        f"External records : "
        f"{len(external_rows)}"
    )

    print(
        "Input            : CDR ONLY"
    )

    print(
        "H chains         : AbLang-heavy"
    )

    print(
        "L chains         : AbLang-light"
    )

    print(
        "Encoder tuning   : FULL"
    )

    print(
        f"Epochs           : "
        f"{args.epochs}"
    )

    print(
        "External tuning  : NONE"
    )

    print(
        "=" * 100
    )

    print(
        "\n[AbLang] loading heavy model..."
    )

    heavy_pretrained = (
        ablang.pretrained(
            "heavy",
            device=args.device,
        )
    )

    print(
        "[AbLang] loading light model..."
    )

    light_pretrained = (
        ablang.pretrained(
            "light",
            device=args.device,
        )
    )

    heavy_tokenizer = (
        heavy_pretrained.tokenizer
    )

    light_tokenizer = (
        light_pretrained.tokenizer
    )

    heavy_encoder = (
        heavy_pretrained.AbRep
    )

    light_encoder = (
        light_pretrained.AbRep
    )

    heavy_hidden = int(
        heavy_pretrained
        .hparams
        .hidden_size
    )

    light_hidden = int(
        light_pretrained
        .hparams
        .hidden_size
    )

    if (
        heavy_hidden
        != light_hidden
    ):

        raise RuntimeError(
            "Heavy/light AbLang "
            "hidden sizes differ: "
            f"{heavy_hidden} vs "
            f"{light_hidden}"
        )

    hidden_size = (
        heavy_hidden
    )

    print(
        f"[AbLang] hidden size = "
        f"{hidden_size}"
    )

    # Keep only the pretrained encoders and tokenizers.
    del heavy_pretrained
    del light_pretrained

    # =========================================================================
    # Model
    # =========================================================================

    model = (
        AbLangParatopeModel(
            heavy_encoder=
                heavy_encoder,

            light_encoder=
                light_encoder,

            hidden_size=
                hidden_size,
        )
    )

    model.to(
        device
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
            "Not all AbLang encoder "
            "parameters are trainable."
        )

    # =========================================================================
    # DataLoaders
    # =========================================================================

    collator = (
        AbLangParatopeCollator(
            heavy_tokenizer=
                heavy_tokenizer,

            light_tokenizer=
                light_tokenizer,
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
        ParatopeDataset(
            train_rows
        ),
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
    )

    valid_loader = DataLoader(
        ParatopeDataset(
            valid_rows
        ),
        batch_size=
            args.eval_batch_size,
        shuffle=False,
        num_workers=
            args.num_workers,
        pin_memory=True,
        collate_fn=
            collator,
    )

    external_loader = DataLoader(
        ParatopeDataset(
            external_rows
        ),
        batch_size=
            args.eval_batch_size,
        shuffle=False,
        num_workers=
            args.num_workers,
        pin_memory=True,
        collate_fn=
            collator,
    )

    # =========================================================================
    # Optimizer
    # =========================================================================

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

    total_steps = (
        args.epochs
        * len(
            train_loader
        )
    )

    warmup_steps = int(
        round(
            args.warmup_ratio
            * total_steps
        )
    )

    scheduler = (
        get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=
                warmup_steps,
            num_training_steps=
                total_steps,
        )
    )

    # =========================================================================
    # Training
    # =========================================================================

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
                use_bf16=
                    use_bf16,
                max_grad_norm=
                    args.max_grad_norm,
            )
        )

        valid_metrics = (
            evaluate(
                model=model,
                loader=valid_loader,
                device=device,
                use_bf16=
                    use_bf16,
            )
        )

        history.append(
            {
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
            )

            print(
                f"[BEST] epoch="
                f"{best_epoch} "
                f"valid AUC="
                f"{best_auc:.6f}"
            )

    # =========================================================================
    # Reload best internal-valid checkpoint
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

    checkpoint = (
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
        f"{checkpoint['epoch']}"
    )

    print(
        f"Best valid AUC : "
        f"{checkpoint['valid_metrics']['ROC_AUC']:.6f}"
    )

    # =========================================================================
    # Final valid
    # =========================================================================

    valid_metrics = (
        evaluate(
            model=model,
            loader=valid_loader,
            device=device,
            use_bf16=
                use_bf16,
            save_predictions=(
                output_dir
                / "valid_predictions.csv"
            ),
        )
    )

    # =========================================================================
    # Frozen external
    # =========================================================================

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
            use_bf16=
                use_bf16,
            save_predictions=(
                output_dir
                / "external_predictions.csv"
            ),
        )
    )

    # =========================================================================
    # Save result
    # =========================================================================

    result = {
        "experiment":
            "paratope_ablang_cdr_only_v1",

        "fold_idx":
            int(
                args.fold_idx
            ),

        "seed":
            SEED,

        "backbone":
            "AbLang",

        "heavy_backbone":
            "AbLang-heavy",

        "light_backbone":
            "AbLang-light",

        "input_scope":
            "CDR-only",

        "hidden_size":
            hidden_size,

        "encoder_fully_finetuned":
            True,

        "heads": {
            "heavy":
                (
                    f"Linear("
                    f"{hidden_size},2)"
                ),

            "light":
                (
                    f"Linear("
                    f"{hidden_size},2)"
                ),
        },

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

            "checkpoint_selection":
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

    # =========================================================================
    # Console
    # =========================================================================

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