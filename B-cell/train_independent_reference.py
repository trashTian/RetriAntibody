#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
sft_bcell_independent_highcap_v4_final.py
==========================================

FINAL frozen B-cell independent Pure-SFT experiment.

TRAIN
-----
Exactly 3 GPUs / seed.

    batch / GPU      = 32
    grad accumulation = 1
    global batch      = 96
    epochs            = 12

Model:
    ESM2-650M
    Stage-1 projector
    Qwen3-0.6B

DoRA:
    ESM  r=128, alpha=256
    Qwen r=128, alpha=256

Other frozen settings:
    max_seq_length = 156
    NEFTune         = 5.0
    label smoothing = 0
    gradient checkpointing = OFF

Data:
    TRAIN      -> parameter optimization
    VALIDATION -> checkpoint selection
    TEST       -> NEVER used during --stage train

The final independent TEST is evaluated only through:

    --stage test

after the training checkpoint has been frozen.

Seeds:
    42 / 888 / 2026
"""

from __future__ import annotations

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import csv
import gc
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from datasets import load_from_disk

from transformers import (
    AutoTokenizer,
    TrainingArguments,
)

from transformers.trainer_utils import (
    get_last_checkpoint,
)


# =============================================================================
# Paths
# =============================================================================

ROOT = Path(
    "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM"
)

BASE_SCRIPT = (
    ROOT
    / "scripts/BCell/core"
    / "sft_bcell_native_highcap_v3.py"
)

DATA_PATH = (
    ROOT
    / "QAs"
    / "stage2_sft_bcell_independent_final_3split"
    / "fold_0"
)

OUTPUT_ROOT = (
    ROOT
    / "trained_models/SFT"
    / "sft_bcell_independent_highcap_v4_final"
)

QWEN_PATH = (
    "/HARD-DATA/GPJ/LLMModels/models/"
    "Qwen/Qwen3-0.6B"
)

ESM_PATH = (
    "/HARD-DATA/GPJ/LLMModels/models/"
    "facebook/esm2_t33_650M_UR50D"
)

PROJECTOR_PATH = (
    "/HARD-DATA/GPJ/AIDD_4_immune/"
    "ImuneLLM_V1/trained_models/Pretrain/"
    "pretrained717/stage1_projector_weights.pt"
)


# =============================================================================
# Frozen recipe
# =============================================================================

TRAIN_BS = 24
EVAL_BS = 128

GRAD_ACCUM = 2
EPOCHS = 12

PROJECTOR_LR = 1e-4
ESM_LR = 5e-5
QWEN_LR = 1e-4

WEIGHT_DECAY = 0.01

ESM_LORA_R = 128
ESM_LORA_ALPHA = 256

QWEN_LORA_R = 128
QWEN_LORA_ALPHA = 256

MAX_SEQ_LENGTH = 156

NEFTUNE_ALPHA = 5.0
LABEL_SMOOTHING = 0.0

GRADIENT_CHECKPOINTING = False
USE_FLASH_ATTN = False

NUM_WORKERS = 8

EXPECTED = {
    "train": 50657,
    "validation": 5629,
    "test": 3737,
}

NUM_CLASSES = 6


# =============================================================================
# CLI
# =============================================================================

def parse_args():

    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--stage",
        required=True,
        choices=[
            "train",
            "test",
        ],
    )

    parser.add_argument(
        "--seed",
        required=True,
        type=int,
        choices=[
            42,
            888,
            2026,
        ],
    )

    parser.add_argument(
        "--resume",
        default=None,
        help=(
            "TRAIN stage only. "
            "Use 'auto' to resume from the latest complete "
            "HuggingFace checkpoint, or provide an explicit "
            "checkpoint path."
        ),
    )

    return parser.parse_args()


# =============================================================================
# Base HighCap-v3
# =============================================================================

def load_base_module():

    if not BASE_SCRIPT.is_file():

        raise FileNotFoundError(
            f"Base HighCap-v3 script not found:\n"
            f"{BASE_SCRIPT}"
        )

    spec = importlib.util.spec_from_file_location(
        "bcell_highcap_v3_base",
        str(BASE_SCRIPT),
    )

    if (
        spec is None
        or spec.loader is None
    ):

        raise RuntimeError(
            f"Could not import:\n{BASE_SCRIPT}"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    required = [
        "BCellDataset",
        "BCellCollator",
        "BCellNativeHighCapModel",
        "BCellTrainer",
        "compute_metrics",
        "get_label_token_ids",
        "print_trainable_params",
        "set_all_seeds",
    ]

    missing = [
        name
        for name in required
        if not hasattr(
            module,
            name,
        )
    ]

    if missing:

        raise RuntimeError(
            "Base HighCap-v3 script is missing:\n"
            f"{missing}"
        )

    return module


# =============================================================================
# Attach frozen model settings
# =============================================================================

def attach_frozen_args(args):

    args.qwen_path = str(
        QWEN_PATH
    )

    args.esm_path = str(
        ESM_PATH
    )

    args.mlp_ckpt = str(
        PROJECTOR_PATH
    )

    args.batch_size = TRAIN_BS
    args.eval_batch_size = EVAL_BS

    args.grad_accum = GRAD_ACCUM
    args.epochs = EPOCHS

    args.projector_lr = PROJECTOR_LR
    args.esm_lr = ESM_LR
    args.qwen_lr = QWEN_LR

    args.weight_decay = WEIGHT_DECAY

    args.esm_lora_r = ESM_LORA_R
    args.esm_lora_alpha = ESM_LORA_ALPHA

    args.qwen_lora_r = QWEN_LORA_R
    args.qwen_lora_alpha = QWEN_LORA_ALPHA

    args.max_seq_length = MAX_SEQ_LENGTH

    args.neftune_noise_alpha = (
        NEFTUNE_ALPHA
    )

    args.label_smoothing = (
        LABEL_SMOOTHING
    )

    args.gradient_checkpointing = (
        GRADIENT_CHECKPOINTING
    )

    args.use_flash_attn = (
        USE_FLASH_ATTN
    )

    args.num_workers = NUM_WORKERS

    return args


# =============================================================================
# Dataset
# =============================================================================

def validate_dataset(ds):

    required = {
        "train",
        "validation",
        "test",
    }

    actual = set(
        ds.keys()
    )

    if actual != required:

        raise RuntimeError(
            f"Unexpected DatasetDict splits:\n"
            f"{sorted(actual)}"
        )

    for split, expected_n in EXPECTED.items():

        actual_n = len(
            ds[split]
        )

        if actual_n != expected_n:

            raise RuntimeError(
                f"{split}: expected "
                f"{expected_n:,}, "
                f"got {actual_n:,}"
            )

        columns = set(
            ds[split].column_names
        )

        required_columns = {
            "sequence",
            "label",
            "sample_id",
        }

        missing = (
            required_columns
            - columns
        )

        if missing:

            raise RuntimeError(
                f"{split}: missing columns "
                f"{sorted(missing)}"
            )


# =============================================================================
# Components
# =============================================================================

def build_components(
    base,
    args,
):

    qwen_tokenizer = (
        AutoTokenizer.from_pretrained(
            str(QWEN_PATH),
            trust_remote_code=True,
        )
    )

    if (
        qwen_tokenizer.pad_token_id
        is None
    ):

        qwen_tokenizer.pad_token = (
            qwen_tokenizer.eos_token
        )

    esm_tokenizer = (
        AutoTokenizer.from_pretrained(
            str(ESM_PATH)
        )
    )

    label_token_ids = (
        base.get_label_token_ids(
            qwen_tokenizer
        )
    )

    model = (
        base.BCellNativeHighCapModel(
            args=args,
            qwen_tokenizer=
                qwen_tokenizer,
            label_token_ids=
                label_token_ids,
        )
    )

    collator = (
        base.BCellCollator(
            esm_tokenizer=
                esm_tokenizer,
            max_seq_length=
                MAX_SEQ_LENGTH,
        )
    )

    return (
        model,
        collator,
    )


# =============================================================================
# Helpers
# =============================================================================

def jsonify_metrics(metrics):

    result = {}

    for key, value in metrics.items():

        if isinstance(
            value,
            (
                float,
                np.floating,
            ),
        ):

            result[key] = float(
                value
            )

        elif isinstance(
            value,
            (
                int,
                np.integer,
            ),
        ):

            result[key] = int(
                value
            )

        else:

            result[key] = value

    return result


def softmax_np(logits):

    logits = np.asarray(
        logits,
        dtype=np.float64,
    )

    logits = (
        logits
        - np.max(
            logits,
            axis=1,
            keepdims=True,
        )
    )

    exp = np.exp(
        logits
    )

    return (
        exp
        /
        np.sum(
            exp,
            axis=1,
            keepdims=True,
        )
    )


def save_predictions(
    path,
    raw_test,
    prediction_output,
):

    logits = (
        prediction_output.predictions
    )

    if isinstance(
        logits,
        (
            tuple,
            list,
        ),
    ):

        logits = logits[0]

    logits = np.asarray(
        logits
    )

    probs = softmax_np(
        logits
    )

    pred = np.argmax(
        probs,
        axis=1,
    )

    labels = np.asarray(
        prediction_output.label_ids,
        dtype=np.int64,
    )

    path = Path(
        path
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        fields = [
            "sample_id",
            "true_label",
            "pred_label",
        ]

        fields += [
            f"prob_{i}"
            for i in range(
                NUM_CLASSES
            )
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        writer.writeheader()

        for i in range(
            len(labels)
        ):

            row = {
                "sample_id":
                    str(
                        raw_test[i][
                            "sample_id"
                        ]
                    ),

                "true_label":
                    int(
                        labels[i]
                    ),

                "pred_label":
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
                    probs[
                        i,
                        c,
                    ]
                )

            writer.writerow(
                row
            )


# =============================================================================
# TRAIN
# =============================================================================

def run_train(
    base,
    args,
):

    seed = int(
        args.seed
    )

    # -------------------------------------------------------------------------
    # Strict 3-GPU DDP guard
    # -------------------------------------------------------------------------

    world_size = int(
        os.environ.get(
            "WORLD_SIZE",
            "1",
        )
    )

    rank = int(
        os.environ.get(
            "RANK",
            "0",
        )
    )

    local_rank = int(
        os.environ.get(
            "LOCAL_RANK",
            "0",
        )
    )

    if world_size != 2:

        raise RuntimeError(
            "\nFINAL B-CELL TRAINING REQUIRES "
            "EXACTLY 2 DDP PROCESSES.\n\n"
            f"WORLD_SIZE={world_size}\n\n"
            "Launch with:\n"
            "CUDA_VISIBLE_DEVICES=0,1,2 "
            "torchrun --standalone "
            "--nproc_per_node=3 "
            "sft_bcell_independent_highcap_v4_final.py "
            "--stage train --seed SEED"
        )

    effective_batch = (
        TRAIN_BS
        *
        GRAD_ACCUM
        *
        world_size
    )

    if effective_batch != 96:

        raise RuntimeError(
            f"Expected global batch 96, "
            f"got {effective_batch}"
        )

    # -------------------------------------------------------------------------
    # DDP-SAFE output directory.
    #
    # IMPORTANT:
    # All torchrun ranks execute this Python script.
    # Therefore seed_dir existence is NOT an error:
    # another rank may simply have created it first.
    #
    # Fresh-run / archive / resume policy is handled by
    # run_bcell_independent_puresft_v4_final_bg.sh.
    # -------------------------------------------------------------------------

    seed_dir = (
        OUTPUT_ROOT
        / f"seed{seed}"
    )

    seed_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -------------------------------------------------------------------------
    # Seed
    # -------------------------------------------------------------------------

    base.SEED = seed

    base.set_all_seeds(
        seed
    )

    # -------------------------------------------------------------------------
    # Dataset
    # -------------------------------------------------------------------------

    ds = load_from_disk(
        str(DATA_PATH)
    )

    validate_dataset(
        ds
    )

    train_raw = (
        ds["train"]
    )

    validation_raw = (
        ds["validation"]
    )

    # Do NOT use test during training.
    train_dataset = (
        base.BCellDataset(
            train_raw
        )
    )

    validation_dataset = (
        base.BCellDataset(
            validation_raw
        )
    )

    if rank == 0:

        print(
            "\n"
            + "=" * 110
        )

        print(
            "B-CELL FINAL PURE-SFT — TRAIN"
        )

        print(
            "=" * 110
        )

        print(
            f"Seed               : "
            f"{seed}"
        )

        print(
            f"World size         : "
            f"{world_size}"
        )

        print(
            f"Rank               : "
            f"{rank}"
        )

        print(
            f"Local rank         : "
            f"{local_rank}"
        )

        print(
            f"Train N            : "
            f"{len(train_raw):,}"
        )

        print(
            f"Validation N       : "
            f"{len(validation_raw):,}"
        )

        print(
            "Final test accessed: NO"
        )

        print(
            f"Batch/GPU          : "
            f"{TRAIN_BS}"
        )

        print(
            f"Grad accumulation  : "
            f"{GRAD_ACCUM}"
        )

        print(
            f"Global batch       : "
            f"{effective_batch}"
        )

        print(
            f"ESM DoRA           : "
            f"{ESM_LORA_R}/"
            f"{ESM_LORA_ALPHA}"
        )

        print(
            f"Qwen DoRA          : "
            f"{QWEN_LORA_R}/"
            f"{QWEN_LORA_ALPHA}"
        )

        print(
            f"Max length         : "
            f"{MAX_SEQ_LENGTH}"
        )

        print(
            f"NEFTune            : "
            f"{NEFTUNE_ALPHA}"
        )

        print(
            f"Gradient checkpoint: "
            f"{GRADIENT_CHECKPOINTING}"
        )

        print(
            "=" * 110
        )

    # -------------------------------------------------------------------------
    # Model
    # -------------------------------------------------------------------------

    (
        model,
        collator,
    ) = build_components(
        base,
        args,
    )

    if rank == 0:

        base.print_trainable_params(
            model
        )

    # -------------------------------------------------------------------------
    # TrainingArguments
    # -------------------------------------------------------------------------

    training_args = (
        TrainingArguments(

            output_dir=
                str(seed_dir),

            seed=
                seed,

            data_seed=
                seed,

            per_device_train_batch_size=
                TRAIN_BS,

            per_device_eval_batch_size=
                EVAL_BS,

            gradient_accumulation_steps=
                GRAD_ACCUM,

            num_train_epochs=
                EPOCHS,

            learning_rate=
                PROJECTOR_LR,

            warmup_ratio=
                0.03,

            lr_scheduler_type=
                "cosine",

            bf16=
                True,

            gradient_checkpointing=
                GRADIENT_CHECKPOINTING,

            max_grad_norm=
                1.0,

            neftune_noise_alpha=
                NEFTUNE_ALPHA,

            eval_strategy=
                "epoch",

            save_strategy=
                "epoch",

            logging_strategy=
                "steps",

            logging_steps=
                20,

            load_best_model_at_end=
                True,

            metric_for_best_model=
                "eval_accuracy",

            greater_is_better=
                True,

            # ---------------------------------------------------------
            # IMPORTANT:
            # Keep optimizer / scheduler / RNG states so interrupted
            # training can be resumed exactly.
            # ---------------------------------------------------------

            save_only_model=
                False,

            save_total_limit=
                3,

            save_safetensors=
                False,

            label_names=[
                "labels"
            ],

            remove_unused_columns=
                False,

            report_to=
                "none",

            ddp_find_unused_parameters=
                False,

            dataloader_num_workers=
                NUM_WORKERS,

            dataloader_pin_memory=
                True,

            dataloader_persistent_workers=
                True,
        )
    )

    # -------------------------------------------------------------------------
    # Trainer
    # -------------------------------------------------------------------------

    trainer = (
        base.BCellTrainer(

            model=
                model,

            args=
                training_args,

            train_dataset=
                train_dataset,

            eval_dataset=
                validation_dataset,

            data_collator=
                collator,

            compute_metrics=
                base.compute_metrics,

            projector_lr=
                PROJECTOR_LR,

            esm_lr=
                ESM_LR,

            qwen_lr=
                QWEN_LR,

            weight_decay=
                WEIGHT_DECAY,
        )
    )

    # -------------------------------------------------------------------------
    # Resume
    # -------------------------------------------------------------------------

    resume_checkpoint = None

    if args.resume is not None:

        if args.resume == "auto":

            resume_checkpoint = (
                get_last_checkpoint(
                    str(seed_dir)
                )
            )

            if (
                resume_checkpoint
                is None
            ):

                raise RuntimeError(
                    "\n--resume auto was requested "
                    "but no checkpoint-* directory "
                    "was found."
                )

        else:

            resume_checkpoint = str(
                Path(
                    args.resume
                ).expanduser().resolve()
            )

            if not Path(
                resume_checkpoint
            ).is_dir():

                raise FileNotFoundError(
                    resume_checkpoint
                )

        if rank == 0:

            print(
                "\n"
                + "=" * 110
            )

            print(
                "RESUME TRAINING"
            )

            print(
                "=" * 110
            )

            print(
                f"Checkpoint:\n"
                f"{resume_checkpoint}"
            )

            print(
                "=" * 110
            )

    # -------------------------------------------------------------------------
    # Train
    # -------------------------------------------------------------------------

    train_result = (
        trainer.train(
            resume_from_checkpoint=
                resume_checkpoint
        )
    )

    trainer.accelerator.wait_for_everyone()

    # load_best_model_at_end=True means the best validation
    # checkpoint has now been restored.

    validation_metrics = (
        trainer.evaluate(
            eval_dataset=
                validation_dataset,

            metric_key_prefix=
                "validation",
        )
    )

    trainer.accelerator.wait_for_everyone()

    # -------------------------------------------------------------------------
    # Save frozen BEST validation model.
    # Only global rank 0 writes files.
    # -------------------------------------------------------------------------

    if trainer.is_world_process_zero():

        unwrapped_model = (
            trainer.accelerator
            .unwrap_model(
                trainer.model
            )
        )

        torch.save(
            unwrapped_model.state_dict(),
            seed_dir
            / "best_validation_model.pt",
        )

        metadata = {

            "experiment":
                (
                    "bcell_independent_"
                    "highcap_v4_final"
                ),

            "status":
                (
                    "TRAIN_COMPLETE_"
                    "TEST_UNTOUCHED"
                ),

            "seed":
                seed,

            "world_size":
                world_size,

            "train_n":
                len(
                    train_raw
                ),

            "validation_n":
                len(
                    validation_raw
                ),

            "test_accessed":
                False,

            "selection_metric":
                "validation_accuracy",

            "best_checkpoint":
                trainer.state
                .best_model_checkpoint,

            "best_validation_accuracy":
                float(
                    trainer.state
                    .best_metric
                ),

            "validation_metrics":
                jsonify_metrics(
                    validation_metrics
                ),

            "train_metrics":
                jsonify_metrics(
                    train_result.metrics
                ),

            "frozen_recipe": {

                "batch_per_gpu":
                    TRAIN_BS,

                "grad_accum":
                    GRAD_ACCUM,

                "world_size":
                    world_size,

                "global_batch":
                    effective_batch,

                "epochs":
                    EPOCHS,

                "esm_lora_r":
                    ESM_LORA_R,

                "esm_lora_alpha":
                    ESM_LORA_ALPHA,

                "qwen_lora_r":
                    QWEN_LORA_R,

                "qwen_lora_alpha":
                    QWEN_LORA_ALPHA,

                "max_seq_length":
                    MAX_SEQ_LENGTH,

                "neftune":
                    NEFTUNE_ALPHA,

                "label_smoothing":
                    LABEL_SMOOTHING,

                "gradient_checkpointing":
                    GRADIENT_CHECKPOINTING,

                "projector_lr":
                    PROJECTOR_LR,

                "esm_lr":
                    ESM_LR,

                "qwen_lr":
                    QWEN_LR,

                "weight_decay":
                    WEIGHT_DECAY,
            },
        }

        with (
            seed_dir
            / "train_metadata.json"
        ).open(
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                metadata,
                f,
                indent=2,
                ensure_ascii=False,
            )

        print(
            "\n"
            + "=" * 110
        )

        print(
            "TRAIN COMPLETE — TEST UNTOUCHED"
        )

        print(
            "=" * 110
        )

        print(
            f"Seed         : "
            f"{seed}"
        )

        print(
            f"Best val ACC : "
            f"{float(trainer.state.best_metric):.6f}"
        )

        print(
            f"Best ckpt    : "
            f"{trainer.state.best_model_checkpoint}"
        )

        print(
            f"Frozen model : "
            f"{seed_dir / 'best_validation_model.pt'}"
        )

        print(
            "=" * 110
        )

    trainer.accelerator.wait_for_everyone()

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()


# =============================================================================
# TEST
# =============================================================================

def run_test(
    base,
    args,
):

    seed = int(
        args.seed
    )

    world_size = int(
        os.environ.get(
            "WORLD_SIZE",
            "1",
        )
    )

    # Final test intentionally uses one process.
    if world_size != 1:

        raise RuntimeError(
            "\nTEST stage must be run using "
            "a single Python process.\n"
            "Do not launch --stage test with torchrun."
        )

    seed_dir = (
        OUTPUT_ROOT
        / f"seed{seed}"
    )

    model_path = (
        seed_dir
        / "best_validation_model.pt"
    )

    metadata_path = (
        seed_dir
        / "train_metadata.json"
    )

    if not model_path.is_file():

        raise FileNotFoundError(
            f"Frozen best model missing:\n"
            f"{model_path}"
        )

    if not metadata_path.is_file():

        raise FileNotFoundError(
            f"Training metadata missing:\n"
            f"{metadata_path}"
        )

    with metadata_path.open(
        "r",
        encoding="utf-8",
    ) as f:

        train_metadata = (
            json.load(f)
        )

    if (
        train_metadata.get(
            "status"
        )
        !=
        "TRAIN_COMPLETE_TEST_UNTOUCHED"
    ):

        raise RuntimeError(
            "Training run is not in the "
            "required frozen state."
        )

    if train_metadata.get(
        "test_accessed"
    ) is not False:

        raise RuntimeError(
            "Training metadata indicates "
            "that TEST was accessed."
        )

    # -------------------------------------------------------------------------
    # Reconstruct exact frozen model.
    # -------------------------------------------------------------------------

    base.SEED = seed

    base.set_all_seeds(
        seed
    )

    ds = load_from_disk(
        str(DATA_PATH)
    )

    validate_dataset(
        ds
    )

    test_raw = (
        ds["test"]
    )

    test_dataset = (
        base.BCellDataset(
            test_raw
        )
    )

    (
        model,
        collator,
    ) = build_components(
        base,
        args,
    )

    state_dict = torch.load(
        model_path,
        map_location="cpu",
    )

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    # -------------------------------------------------------------------------
    # Inference-only Trainer.
    # -------------------------------------------------------------------------

    test_runtime_dir = (
        seed_dir
        / "_test_runtime"
    )

    test_runtime_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    test_args = (
        TrainingArguments(

            output_dir=
                str(
                    test_runtime_dir
                ),

            per_device_eval_batch_size=
                EVAL_BS,

            bf16=
                True,

            report_to=
                "none",

            remove_unused_columns=
                False,

            label_names=[
                "labels"
            ],

            dataloader_num_workers=
                NUM_WORKERS,

            dataloader_pin_memory=
                True,

            dataloader_persistent_workers=
                True,

            save_strategy=
                "no",
        )
    )

    trainer = (
        base.BCellTrainer(

            model=
                model,

            args=
                test_args,

            data_collator=
                collator,

            compute_metrics=
                base.compute_metrics,

            projector_lr=
                PROJECTOR_LR,

            esm_lr=
                ESM_LR,

            qwen_lr=
                QWEN_LR,

            weight_decay=
                WEIGHT_DECAY,
        )
    )

    print(
        "\n"
        + "=" * 110
    )

    print(
        "FROZEN INDEPENDENT FINAL TEST"
    )

    print(
        "=" * 110
    )

    print(
        f"Seed     : {seed}"
    )

    print(
        f"Test N   : {len(test_raw):,}"
    )

    print(
        "Training : NO"
    )

    print(
        "Tuning   : NO"
    )

    print(
        "=" * 110
    )

    prediction_output = (
        trainer.predict(

            test_dataset=
                test_dataset,

            metric_key_prefix=
                "test",
        )
    )

    test_metrics = (
        jsonify_metrics(
            prediction_output.metrics
        )
    )

    save_predictions(
        seed_dir
        / "final_test_predictions.csv",

        test_raw,

        prediction_output,
    )

    final_metrics = {

        "seed":
            seed,

        "best_validation_accuracy":
            train_metadata[
                "best_validation_accuracy"
            ],

        "validation_metrics":
            train_metadata[
                "validation_metrics"
            ],

        "final_test_metrics":
            test_metrics,

        "status":
            "FROZEN_FINAL_TEST_COMPLETE",
    }

    with (
        seed_dir
        / "metrics.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            final_metrics,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(
        "\nFINAL TEST METRICS"
    )

    print(
        "-" * 90
    )

    for key, value in sorted(
        test_metrics.items()
    ):

        if isinstance(
            value,
            (
                float,
                int,
            ),
        ):

            print(
                f"{key:<35s}: "
                f"{float(value):.6f}"
            )

    print(
        "=" * 110
    )

    print(
        "FROZEN FINAL TEST: PASS"
    )

    print(
        "=" * 110
    )

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()


# =============================================================================
# Main
# =============================================================================

def main():

    args = parse_args()

    args = attach_frozen_args(
        args
    )

    base = load_base_module()

    if args.stage == "train":

        run_train(
            base,
            args,
        )

    else:

        run_test(
            base,
            args,
        )


if __name__ == "__main__":

    main()