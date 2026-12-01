#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
train_bcell_reproducible_baseline_v1.py

Input-matched reproducible baselines for B-cell maturation RQ4.

Supported:
    esm2
    antiberty
    ablang

Protocol
--------
- full antibody sequence input
- 6-class classification
- entire pretrained encoder fine-tuned
- linear 6-class head
- 10 epochs
- validation ACC selects best checkpoint
- FINAL TEST evaluated ONCE after best checkpoint is restored
- final test NEVER selects epoch / hyperparameters

Seeds:
    42 / 888 / 2026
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

from datasets import load_from_disk

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
)

from transformers import (
    AutoTokenizer,
    AutoModel,
    get_cosine_schedule_with_warmup,
)


CLASS_NAMES = [
    "immature_b_cell",
    "transitional_b_cell",
    "mature_b_cell",
    "plasmacytes_PC",
    "memory_IgD-",
    "memory_IgD+",
]

LABEL_TO_ID = {
    x: i
    for i, x
    in enumerate(CLASS_NAMES)
}

NUM_CLASSES = 6


def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--model",
        required=True,
        choices=[
            "esm2",
            "antiberty",
            "ablang",
        ],
    )

    p.add_argument(
        "--seed",
        type=int,
        required=True,
    )

    p.add_argument(
        "--data_path",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/QAs/"
            "stage2_sft_bcell_independent_final"
        ),
    )

    p.add_argument(
        "--output_root",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/"
            "trained_models/reproducible_baselines/"
            "bcell_independent_v1"
        ),
    )

    p.add_argument(
        "--esm_path",
        default=(
            "/HARD-DATA/GPJ/LLMModels/models/facebook/"
            "esm2_t33_650M_UR50D"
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
        "--train_batch_size",
        type=int,
        default=0,
        help="0 = model-specific default",
    )

    p.add_argument(
        "--eval_batch_size",
        type=int,
        default=0,
    )

    p.add_argument(
        "--max_length",
        type=int,
        default=256,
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


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class BCellDataset(Dataset):

    def __init__(self, hf_dataset):

        self.ds = hf_dataset

    def __len__(self):

        return len(self.ds)

    def __getitem__(self, idx):

        row = self.ds[idx]

        label = str(
            row["label"]
        )

        if label not in LABEL_TO_ID:

            raise ValueError(
                f"Unknown label: {label}"
            )

        return {
            "sequence":
                str(
                    row["sequence"]
                ).strip().upper(),

            "label":
                LABEL_TO_ID[label],

            "sample_id":
                str(
                    row["sample_id"]
                ),
        }


def collate_rows(batch):

    return {
        "sequences":
            [
                x["sequence"]
                for x in batch
            ],

        "labels":
            torch.tensor(
                [
                    x["label"]
                    for x in batch
                ],
                dtype=torch.long,
            ),

        "sample_ids":
            [
                x["sample_id"]
                for x in batch
            ],
    }


def residue_mean_pool(
    hidden,
    attention_mask,
):

    """
    Remove first special token and the last valid special token.
    Then mean-pool physical residue representations.
    """

    mask = (
        attention_mask
        .bool()
        .clone()
    )

    batch_size = (
        mask.shape[0]
    )

    mask[:, 0] = False

    lengths = (
        attention_mask
        .sum(dim=1)
        .long()
    )

    rows = torch.arange(
        batch_size,
        device=hidden.device,
    )

    last = torch.clamp(
        lengths - 1,
        min=0,
    )

    mask[
        rows,
        last,
    ] = False

    denom = (
        mask
        .sum(dim=1)
        .clamp_min(1)
        .unsqueeze(-1)
    )

    pooled = (
        (
            hidden
            * mask.unsqueeze(-1)
        )
        .sum(dim=1)
        /
        denom
    )

    return pooled


class ESM2Classifier(nn.Module):

    def __init__(
        self,
        model_path,
    ):

        super().__init__()

        self.tokenizer = (
            AutoTokenizer
            .from_pretrained(
                model_path,
                local_files_only=True,
            )
        )

        self.encoder = (
            AutoModel
            .from_pretrained(
                model_path,
                local_files_only=True,
            )
        )

        hidden = int(
            self.encoder.config.hidden_size
        )

        self.classifier = nn.Linear(
            hidden,
            NUM_CLASSES,
        )

    def encode(
        self,
        sequences,
        device,
        max_length,
    ):

        batch = self.tokenizer(
            sequences,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

        batch = {
            k: v.to(device)
            for k, v
            in batch.items()
        }

        out = self.encoder(
            input_ids=
                batch["input_ids"],

            attention_mask=
                batch["attention_mask"],
        )

        return residue_mean_pool(
            out.last_hidden_state,
            batch["attention_mask"],
        )

    def forward(
        self,
        sequences,
        device,
        max_length,
    ):

        pooled = self.encode(
            sequences,
            device,
            max_length,
        )

        return self.classifier(
            pooled
        )



class AntiBERTyClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        from antiberty import AntiBERTyRunner
        import inspect

        print(
            "[AntiBERTy] loading official model..."
        )

        print(
            "[AntiBERTy] runner signature:",
            inspect.signature(
                AntiBERTyRunner.__init__
            )
        )

        # Legacy antiberty 0.1.x compatible.
        runner = AntiBERTyRunner()

        self.encoder = runner.model
        self.tokenizer = runner.tokenizer

        hidden = int(
            getattr(
                self.encoder.config,
                "hidden_size",
                512,
            )
        )

        print(
            f"[AntiBERTy] hidden size={hidden}"
        )

        print(
            "[AntiBERTy] tokenizer type:",
            type(self.tokenizer)
        )

        self.classifier = nn.Linear(
            hidden,
            NUM_CLASSES,
        )

    @staticmethod
    def _legacy_antiberty_text(sequence):
        """
        AntiBERTy 0.1.x uses a BertTokenizer whose vocabulary
        contains individual amino-acid symbols.

        Raw:
            EVQLV...

        must therefore be passed as:
            E V Q L V ...

        X is intentionally retained. Since X is not one of the
        20 standard amino-acid vocabulary tokens, the tokenizer
        maps it to [UNK], which is the appropriate representation
        for unresolved residues.
        """

        sequence = (
            str(sequence)
            .strip()
            .upper()
        )

        return " ".join(
            list(sequence)
        )

    def forward(
        self,
        sequences,
        device,
        max_length,
    ):

        # -----------------------------------------------------
        # CRITICAL:
        #
        # antiberty 0.1.x must receive residue-separated text.
        # Without this conversion:
        #
        #   EVQLVES...
        #
        # becomes one [UNK] token.
        # -----------------------------------------------------

        tokenization_inputs = [
            self._legacy_antiberty_text(seq)
            for seq in sequences
        ]

        # max_length includes [CLS] and [SEP].
        batch = self.tokenizer(
            tokenization_inputs,
            padding=True,
            truncation=True,
            max_length=max_length,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )

        input_ids = (
            batch["input_ids"]
            .to(
                device=device,
                dtype=torch.long,
            )
        )

        attention_mask = (
            batch["attention_mask"]
            .to(
                device=device,
                dtype=torch.long,
            )
        )

        # -----------------------------------------------------
        # Strong runtime guard.
        #
        # Our B-cell sequences are ~130 aa.
        # If tokenized length is only 3, something is wrong.
        # -----------------------------------------------------

        if input_ids.shape[1] <= 3:

            raise RuntimeError(
                "AntiBERTy tokenization failure: "
                f"tokenized width={input_ids.shape[1]}. "
                "Expected approximately sequence_length + 2. "
                "The sequence may have been collapsed to [UNK]."
            )

        # Another guard: ensure at least two samples differ
        # whenever the original sequences differ.
        if (
            len(sequences) >= 2
            and sequences[0] != sequences[1]
            and torch.equal(
                input_ids[0],
                input_ids[1],
            )
        ):

            raise RuntimeError(
                "AntiBERTy tokenization failure: "
                "different antibody sequences produced "
                "identical token IDs."
            )

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )

        hidden_states = (
            outputs.hidden_states
        )

        if hidden_states is None:

            raise RuntimeError(
                "AntiBERTy encoder did not return "
                "hidden states."
            )

        hidden = (
            hidden_states[-1]
        )

        # [CLS] residues [SEP] [PAD]
        pooled = residue_mean_pool(
            hidden,
            attention_mask,
        )

        logits = self.classifier(
            pooled
        )

        return logits

class AbLangClassifier(nn.Module):

    def __init__(
        self,
        device,
    ):

        super().__init__()

        import ablang

        print(
            "[AbLang] loading official heavy model..."
        )

        pretrained = (
            ablang.pretrained(
                "heavy",
                device=device,
            )
        )

        self.tokenizer = (
            pretrained.tokenizer
        )

        self.encoder = (
            pretrained.AbRep
        )

        hidden = int(
            pretrained.hparams.hidden_size
        )

        self.classifier = nn.Linear(
            hidden,
            NUM_CLASSES,
        )

        del pretrained

    def forward(
        self,
        sequences,
        device,
        max_length,
    ):

        # AbLang tokenizer accepts the 20 standard residues
        # plus "*" as the mask symbol, but not X.
        #
        # The original X positions are therefore represented
        # using AbLang's native mask token.
        seqs = [
            x[: max_length - 2]
            .replace("X", "*")
            for x in sequences
        ]

        tokens = self.tokenizer(
            seqs,
            pad=True,
            device="cpu",
        ).to(device)

        out = self.encoder(
            tokens
        )

        hidden = (
            out.last_hidden_states
        )

        attention_mask = (
            tokens
            != self.tokenizer.pad_token
        ).long()

        pooled = residue_mean_pool(
            hidden,
            attention_mask,
        )

        return self.classifier(
            pooled
        )


def metrics_from_logits(
    logits,
    labels,
):

    pred = np.argmax(
        logits,
        axis=1,
    )

    return {
        "accuracy":
            float(
                accuracy_score(
                    labels,
                    pred,
                )
            ),

        "macro_f1":
            float(
                f1_score(
                    labels,
                    pred,
                    average="macro",
                    zero_division=0,
                )
            ),

        "weighted_f1":
            float(
                f1_score(
                    labels,
                    pred,
                    average="weighted",
                    zero_division=0,
                )
            ),

        "balanced_accuracy":
            float(
                balanced_accuracy_score(
                    labels,
                    pred,
                )
            ),

        "mcc":
            float(
                matthews_corrcoef(
                    labels,
                    pred,
                )
            ),
    }


def train_one_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    device,
    max_length,
    use_bf16,
):

    model.train()

    loss_fn = (
        nn.CrossEntropyLoss()
    )

    total_loss = 0.0
    total_n = 0

    for step, batch in enumerate(
        loader,
        1,
    ):

        optimizer.zero_grad(
            set_to_none=True
        )

        labels = (
            batch["labels"]
            .to(device)
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=use_bf16,
        ):

            logits = model(
                batch["sequences"],
                device,
                max_length,
            )

            loss = loss_fn(
                logits,
                labels,
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0,
        )

        optimizer.step()

        scheduler.step()

        n = int(
            labels.shape[0]
        )

        total_loss += (
            float(loss.item())
            * n
        )

        total_n += n

        if (
            step == 1
            or step % 50 == 0
            or step == len(loader)
        ):

            print(
                f"  step "
                f"{step:4d}/"
                f"{len(loader):4d} "
                f"loss={loss.item():.6f}"
            )

    return (
        total_loss
        / total_n
    )


@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    max_length,
    use_bf16,
    save_predictions=None,
):

    model.eval()

    all_logits = []
    all_labels = []
    all_ids = []

    for batch in loader:

        labels = (
            batch["labels"]
            .to(device)
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=use_bf16,
        ):

            logits = model(
                batch["sequences"],
                device,
                max_length,
            )

        all_logits.append(
            logits.float()
            .cpu()
            .numpy()
        )

        all_labels.append(
            labels.cpu()
            .numpy()
        )

        all_ids.extend(
            batch["sample_ids"]
        )

    logits = np.concatenate(
        all_logits,
        axis=0,
    )

    labels = np.concatenate(
        all_labels,
        axis=0,
    )

    metrics = metrics_from_logits(
        logits,
        labels,
    )

    if save_predictions:

        probs = (
            torch.softmax(
                torch.tensor(
                    logits
                ),
                dim=-1,
            )
            .numpy()
        )

        pred = np.argmax(
            probs,
            axis=1,
        )

        with open(
            save_predictions,
            "w",
            newline="",
            encoding="utf-8",
        ) as f:

            fieldnames = [
                "sample_id",
                "label",
                "prediction",
            ] + [
                f"prob_{i}"
                for i
                in range(NUM_CLASSES)
            ]

            w = csv.DictWriter(
                f,
                fieldnames=fieldnames,
            )

            w.writeheader()

            for i in range(
                len(labels)
            ):

                row = {
                    "sample_id":
                        all_ids[i],

                    "label":
                        int(
                            labels[i]
                        ),

                    "prediction":
                        int(
                            pred[i]
                        ),
                }

                for c in range(
                    NUM_CLASSES
                ):

                    row[
                        f"prob_{c}"
                    ] = float(
                        probs[i, c]
                    )

                w.writerow(
                    row
                )

    return metrics


def main():

    args = parse_args()

    set_seed(
        args.seed
    )

    device = torch.device(
        args.device
    )

    use_bf16 = (
        args.precision
        == "bf16"
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
    )

    ds = load_from_disk(
        args.data_path
    )

    for split in (
        "train",
        "validation",
        "test",
    ):

        if split not in ds:

            raise RuntimeError(
                f"Dataset missing split: {split}"
            )

    print("=" * 100)
    print("B-CELL REPRODUCIBLE BASELINE")
    print("=" * 100)

    print(
        f"Model      : {args.model}"
    )

    print(
        f"Seed       : {args.seed}"
    )

    print(
        f"Train      : {len(ds['train']):,}"
    )

    print(
        f"Validation : {len(ds['validation']):,}"
    )

    print(
        f"Final test : {len(ds['test']):,}"
    )

    print(
        "Test tuning: NONE"
    )

    print("=" * 100)

    if args.model == "esm2":

        model = ESM2Classifier(
            args.esm_path
        )

        train_bs = (
            args.train_batch_size
            or 32
        )

        eval_bs = (
            args.eval_batch_size
            or 128
        )

    elif args.model == "antiberty":

        model = (
            AntiBERTyClassifier()
        )

        train_bs = (
            args.train_batch_size
            or 256
        )

        eval_bs = (
            args.eval_batch_size
            or 512
        )

    else:

        model = (
            AbLangClassifier(
                args.device
            )
        )

        train_bs = (
            args.train_batch_size
            or 256
        )

        eval_bs = (
            args.eval_batch_size
            or 512
        )

    model.to(
        device
    )

    total = sum(
        p.numel()
        for p
        in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p
        in model.parameters()
        if p.requires_grad
    )

    print(
        f"Parameters       : {total:,}"
    )

    print(
        f"Trainable        : {trainable:,}"
    )

    print(
        f"Trainable %      : "
        f"{100*trainable/total:.4f}%"
    )

    train_set = BCellDataset(
        ds["train"]
    )

    val_set = BCellDataset(
        ds["validation"]
    )

    test_set = BCellDataset(
        ds["test"]
    )

    generator = torch.Generator()

    generator.manual_seed(
        args.seed
    )

    train_loader = DataLoader(
        train_set,
        batch_size=train_bs,
        shuffle=True,
        num_workers=
            args.num_workers,
        pin_memory=True,
        collate_fn=collate_rows,
        generator=generator,
    )

    val_loader = DataLoader(
        val_set,
        batch_size=eval_bs,
        shuffle=False,
        num_workers=
            args.num_workers,
        pin_memory=True,
        collate_fn=collate_rows,
    )

    test_loader = DataLoader(
        test_set,
        batch_size=eval_bs,
        shuffle=False,
        num_workers=
            args.num_workers,
        pin_memory=True,
        collate_fn=collate_rows,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=
            args.weight_decay,
    )

    total_steps = (
        args.epochs
        * len(train_loader)
    )

    warmup_steps = int(
        total_steps
        * args.warmup_ratio
    )

    scheduler = (
        get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=
                warmup_steps,
            num_training_steps=
                total_steps,
        )
    )

    output_dir = (
        Path(args.output_root)
        / args.model
        / f"seed{args.seed}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_acc = -1.0
    best_epoch = -1

    checkpoint_path = (
        output_dir
        / "best_model.pt"
    )

    history = []

    for epoch in range(
        1,
        args.epochs + 1,
    ):

        print(
            "\n"
            + "=" * 100
        )

        print(
            f"EPOCH {epoch}/{args.epochs}"
        )

        print(
            "=" * 100
        )

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            device,
            args.max_length,
            use_bf16,
        )

        val_metrics = evaluate(
            model,
            val_loader,
            device,
            args.max_length,
            use_bf16,
        )

        print(
            f"\nTrain loss : "
            f"{train_loss:.6f}"
        )

        print(
            "VALID      : "
            f"ACC="
            f"{val_metrics['accuracy']:.6f} | "
            f"MacroF1="
            f"{val_metrics['macro_f1']:.6f} | "
            f"BalACC="
            f"{val_metrics['balanced_accuracy']:.6f}"
        )

        history.append(
            {
                "epoch":
                    epoch,

                "train_loss":
                    train_loss,

                "validation":
                    val_metrics,
            }
        )

        with open(
            output_dir
            / "training_history.json",
            "w",
        ) as f:

            json.dump(
                history,
                f,
                indent=2,
            )

        if (
            val_metrics[
                "accuracy"
            ]
            > best_acc
        ):

            best_acc = float(
                val_metrics[
                    "accuracy"
                ]
            )

            best_epoch = epoch

            torch.save(
                {
                    "epoch":
                        epoch,

                    "model_state":
                        model.state_dict(),

                    "validation_metrics":
                        val_metrics,

                    "model":
                        args.model,

                    "seed":
                        args.seed,
                },
                checkpoint_path,
            )

            print(
                f"[BEST] epoch="
                f"{epoch} "
                f"ACC="
                f"{best_acc:.6f}"
            )

    print(
        "\nReloading best "
        "validation checkpoint..."
    )

    ckpt = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    model.load_state_dict(
        ckpt[
            "model_state"
        ],
        strict=True,
    )

    model.to(
        device
    )

    # ---------------------------------------------------------
    # Re-evaluate validation.
    # ---------------------------------------------------------

    val_metrics = evaluate(
        model,
        val_loader,
        device,
        args.max_length,
        use_bf16,
        save_predictions=(
            output_dir
            / "validation_predictions.csv"
        ),
    )

    # ---------------------------------------------------------
    # FINAL TEST — accessed only now.
    # ---------------------------------------------------------

    print(
        "\n"
        + "=" * 100
    )

    print(
        "FROZEN FINAL TEST"
    )

    print(
        "=" * 100
    )

    test_metrics = evaluate(
        model,
        test_loader,
        device,
        args.max_length,
        use_bf16,
        save_predictions=(
            output_dir
            / "final_test_predictions.csv"
        ),
    )

    result = {
        "model":
            args.model,

        "seed":
            args.seed,

        "epochs":
            args.epochs,

        "best_epoch":
            best_epoch,

        "selection_metric":
            "validation_accuracy",

        "validation_metrics":
            val_metrics,

        "final_test_metrics":
            test_metrics,

        "final_test_policy": {
            "used_for_training":
                False,

            "used_for_checkpoint_selection":
                False,

            "used_for_hyperparameter_tuning":
                False,
        },
    }

    with open(
        output_dir
        / "metrics.json",
        "w",
    ) as f:

        json.dump(
            result,
            f,
            indent=2,
        )

    print(
        "\nFINAL RESULTS"
    )

    print(
        "-" * 100
    )

    print(
        f"Best epoch : "
        f"{best_epoch}"
    )

    print(
        "\nVALIDATION"
    )

    for k, v in (
        val_metrics.items()
    ):

        print(
            f"{k:<20s}: "
            f"{v:.6f}"
        )

    print(
        "\nINDEPENDENT FINAL TEST"
    )

    for k, v in (
        test_metrics.items()
    ):

        print(
            f"{k:<20s}: "
            f"{v:.6f}"
        )

    print(
        "\nSaved to:"
    )

    print(
        output_dir
    )


if __name__ == "__main__":
    main()