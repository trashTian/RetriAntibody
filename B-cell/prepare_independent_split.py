#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
prepare_bcell_independent_test_final.py
=======================================

FINAL frozen B-cell RQ4 dataset preparation.

IMPORTANT
---------
This script DOES NOT reconstruct the independent test set.

It takes the already-audited v2 dataset:

    development pool:
        v2/train.jsonl
        n = 56,286

    frozen independent test:
        v2/independent_test.jsonl
        n = 3,737

and performs ONLY:

    development pool
        -> stratified 90% training
        -> stratified 10% validation

The frozen final test is copied unchanged.

The script then re-runs a CD-HIT-2D audit of:

    full development pool (train + validation)
        vs
    frozen final test

and requires every final-test sequence to survive.

Final protocol
--------------
TRAIN
    - used for Pure-SFT parameter optimization
    - ONLY split allowed as RAG retrieval memory

VALIDATION
    - used for checkpoint selection
    - NOT retrieval memory
    - NOT used for final reporting

FINAL TEST
    - frozen independent evaluation only
    - NOT training
    - NOT retrieval memory
    - NOT checkpoint selection
    - NOT hyperparameter tuning
    - NOT threshold tuning

Expected sizes
--------------
development pool : 56,286
training         : ~50,657
validation       : ~5,629
final test       : 3,737

Final test was previously constructed by:
    exact conflicting-label removal
    same-label exact deduplication
    stratified candidate holdout
    >=95% full-sequence homology filtering using CD-HIT-2D
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split


# =============================================================================
# Frozen configuration
# =============================================================================

DEFAULT_V2_ROOT = (
    "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/results/"
    "bcell_independent_test_v2"
)

DEFAULT_OUTPUT = (
    "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/results/"
    "bcell_independent_test_final"
)

SEED = 888

VALIDATION_FRACTION_OF_DEVELOPMENT = 0.10

IDENTITY_THRESHOLD = 0.95

COVERAGE_THRESHOLD = 0.95

EXPECTED_DEVELOPMENT = 56286

EXPECTED_FINAL_TEST = 3737


LABEL_ORDER = [
    "immature_b_cell",
    "transitional_b_cell",
    "mature_b_cell",
    "plasmacytes_PC",
    "memory_IgD-",
    "memory_IgD+",
]

LABEL_TO_ID = {
    label: idx
    for idx, label in enumerate(LABEL_ORDER)
}


# =============================================================================
# Arguments
# =============================================================================

def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--v2_root",
        default=DEFAULT_V2_ROOT,
    )

    p.add_argument(
        "--out_dir",
        default=DEFAULT_OUTPUT,
    )

    p.add_argument(
        "--seed",
        type=int,
        default=SEED,
    )

    p.add_argument(
        "--validation_fraction",
        type=float,
        default=VALIDATION_FRACTION_OF_DEVELOPMENT,
    )

    p.add_argument(
        "--identity",
        type=float,
        default=IDENTITY_THRESHOLD,
    )

    p.add_argument(
        "--coverage",
        type=float,
        default=COVERAGE_THRESHOLD,
    )

    p.add_argument(
        "--threads",
        type=int,
        default=16,
    )

    p.add_argument(
        "--cdhit_memory_mb",
        type=int,
        default=0,
    )

    p.add_argument(
        "--expected_development",
        type=int,
        default=EXPECTED_DEVELOPMENT,
    )

    p.add_argument(
        "--expected_final_test",
        type=int,
        default=EXPECTED_FINAL_TEST,
    )

    p.add_argument(
        "--overwrite",
        action="store_true",
    )

    return p.parse_args()


# =============================================================================
# IO
# =============================================================================

def load_jsonl(path):

    rows = []

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as f:

        for line_no, line in enumerate(f, 1):

            line = line.strip()

            if not line:
                continue

            try:
                rows.append(
                    json.loads(line)
                )

            except Exception as exc:

                raise RuntimeError(
                    f"Failed parsing "
                    f"{path}:{line_no}: {exc}"
                )

    return rows


def save_jsonl(path, rows):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as f:

        for row in rows:

            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )


def save_json(path, obj):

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
# Validation
# =============================================================================

def normalize_sequence(x):

    return str(x).strip().upper()


def validate_rows(rows, split_name):

    required = {
        "sequence",
        "label",
        "independent_sample_id",
    }

    ids = set()

    for i, row in enumerate(rows):

        missing = required - set(row)

        if missing:

            raise RuntimeError(
                f"{split_name} row {i}: "
                f"missing fields {sorted(missing)}"
            )

        sequence = normalize_sequence(
            row["sequence"]
        )

        if not sequence:

            raise RuntimeError(
                f"{split_name} row {i}: "
                "empty sequence"
            )

        label = str(
            row["label"]
        ).strip()

        if label not in LABEL_TO_ID:

            raise RuntimeError(
                f"{split_name} row {i}: "
                f"unexpected label {label!r}"
            )

        sid = str(
            row["independent_sample_id"]
        )

        if sid in ids:

            raise RuntimeError(
                f"{split_name}: duplicate "
                f"sample ID {sid}"
            )

        ids.add(sid)


# =============================================================================
# Frozen-content fingerprint
# =============================================================================

def fingerprint(rows):

    """
    Fingerprint only the biologically meaningful frozen fields.

    Added metadata such as final_split does not change the fingerprint.
    """

    h = hashlib.sha256()

    for row in rows:

        text = (
            f"{row['independent_sample_id']}\t"
            f"{normalize_sequence(row['sequence'])}\t"
            f"{row['label']}\n"
        )

        h.update(
            text.encode("utf-8")
        )

    return h.hexdigest()


# =============================================================================
# Class counts
# =============================================================================

def class_counts(rows):

    c = Counter(
        str(row["label"]).strip()
        for row in rows
    )

    return {
        label: int(
            c.get(label, 0)
        )
        for label in LABEL_ORDER
    }


# =============================================================================
# Exact-overlap audit
# =============================================================================

def sequence_set(rows):

    return {
        normalize_sequence(
            row["sequence"]
        )
        for row in rows
    }


def exact_overlap(rows_a, rows_b):

    return (
        sequence_set(rows_a)
        &
        sequence_set(rows_b)
    )


# =============================================================================
# Stratified development split
# =============================================================================

def split_development(
    development_rows,
    validation_fraction,
    seed,
):

    indices = np.arange(
        len(development_rows),
        dtype=np.int64,
    )

    labels = np.asarray(
        [
            LABEL_TO_ID[
                str(row["label"]).strip()
            ]
            for row in development_rows
        ],
        dtype=np.int64,
    )

    train_idx, valid_idx = train_test_split(
        indices,
        test_size=validation_fraction,
        random_state=seed,
        shuffle=True,
        stratify=labels,
    )

    train_idx = sorted(
        int(x)
        for x in train_idx
    )

    valid_idx = sorted(
        int(x)
        for x in valid_idx
    )

    train_rows = []

    validation_rows = []

    for i in train_idx:

        row = dict(
            development_rows[i]
        )

        row[
            "final_split"
        ] = "train"

        row[
            "retrieval_memory_eligible"
        ] = True

        train_rows.append(row)

    for i in valid_idx:

        row = dict(
            development_rows[i]
        )

        row[
            "final_split"
        ] = "validation"

        row[
            "retrieval_memory_eligible"
        ] = False

        validation_rows.append(row)

    return (
        train_rows,
        validation_rows,
    )


# =============================================================================
# Final test preparation
# =============================================================================

def prepare_final_test(rows):

    output = []

    for row in rows:

        x = dict(row)

        x[
            "final_split"
        ] = "final_test"

        x[
            "retrieval_memory_eligible"
        ] = False

        output.append(x)

    return output


# =============================================================================
# FASTA / CD-HIT audit
# =============================================================================

def find_cdhit2d():

    exe = shutil.which(
        "cd-hit-2d"
    )

    if exe is None:

        raise RuntimeError(
            "\nCould not find cd-hit-2d.\n\n"
            "Run:\n"
            "export PATH=/HARD-DATA/GPJ/"
            "miniforge3/envs/cdhit_env/bin:$PATH\n"
        )

    return exe


def write_fasta(path, rows):

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as f:

        for row in rows:

            sid = row[
                "independent_sample_id"
            ]

            sequence = normalize_sequence(
                row["sequence"]
            )

            f.write(
                f">{sid}\n"
            )

            f.write(
                sequence + "\n"
            )


def read_fasta_ids(path):

    ids = set()

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as f:

        for line in f:

            if line.startswith(">"):

                sid = (
                    line[1:]
                    .strip()
                    .split()[0]
                )

                ids.add(sid)

    return ids


def run_final_homology_audit(
    development_rows,
    final_test_rows,
    out_dir,
    executable,
    identity,
    coverage,
    threads,
    memory_mb,
):

    homology_dir = (
        Path(out_dir)
        / "homology_audit"
    )

    homology_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    development_fasta = (
        homology_dir
        / "development_pool.fasta"
    )

    final_test_fasta = (
        homology_dir
        / "final_test.fasta"
    )

    survivor_fasta = (
        homology_dir
        / "final_test_nonhomologous.fasta"
    )

    write_fasta(
        development_fasta,
        development_rows,
    )

    write_fasta(
        final_test_fasta,
        final_test_rows,
    )

    cmd = [
        executable,

        "-i",
        str(development_fasta),

        "-i2",
        str(final_test_fasta),

        "-o",
        str(survivor_fasta),

        "-c",
        str(identity),

        "-n",
        "5",

        "-G",
        "1",

        "-aS",
        str(coverage),

        "-aL",
        str(coverage),

        "-g",
        "1",

        "-d",
        "0",

        "-T",
        str(threads),

        "-M",
        str(memory_mb),
    ]

    print(
        "\n[FINAL CD-HIT-2D AUDIT]"
    )

    print(
        " ".join(cmd)
    )

    subprocess.run(
        cmd,
        check=True,
    )

    expected_ids = {
        row[
            "independent_sample_id"
        ]
        for row in final_test_rows
    }

    surviving_ids = (
        read_fasta_ids(
            survivor_fasta
        )
    )

    residual_homologs = (
        expected_ids
        -
        surviving_ids
    )

    if residual_homologs:

        raise RuntimeError(
            "\nFINAL TEST HOMOLOGY AUDIT FAILED\n"
            f"Final test              : "
            f"{len(expected_ids)}\n"
            f"Nonhomologous survivors : "
            f"{len(surviving_ids)}\n"
            f"Residual homologs       : "
            f"{len(residual_homologs)}"
        )

    if (
        surviving_ids
        != expected_ids
    ):

        raise RuntimeError(
            "Unexpected CD-HIT audit "
            "ID mismatch."
        )

    return {
        "development_sequences":
            len(development_rows),

        "final_test_sequences":
            len(final_test_rows),

        "survivors":
            len(surviving_ids),

        "residual_homologs":
            0,

        "status":
            "PASS",
    }


# =============================================================================
# Class-count CSV
# =============================================================================

def save_class_counts(
    path,
    development_rows,
    train_rows,
    validation_rows,
    final_test_rows,
):

    development = class_counts(
        development_rows
    )

    train = class_counts(
        train_rows
    )

    validation = class_counts(
        validation_rows
    )

    test = class_counts(
        final_test_rows
    )

    rows = []

    for label in LABEL_ORDER:

        rows.append(
            {
                "class":
                    label,

                "label_id":
                    LABEL_TO_ID[label],

                "development_pool":
                    development[label],

                "train":
                    train[label],

                "validation":
                    validation[label],

                "final_test":
                    test[label],

                "train_fraction_of_development":
                    (
                        train[label]
                        /
                        development[label]
                    ),

                "validation_fraction_of_development":
                    (
                        validation[label]
                        /
                        development[label]
                    ),
            }
        )

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()

        writer.writerows(rows)


# =============================================================================
# Main
# =============================================================================

def main():

    args = parse_args()

    np.random.seed(
        args.seed
    )

    v2_root = Path(
        args.v2_root
    )

    out_dir = Path(
        args.out_dir
    )

    source_development = (
        v2_root
        / "train.jsonl"
    )

    source_final_test = (
        v2_root
        / "independent_test.jsonl"
    )

    source_summary = (
        v2_root
        / "split_summary.json"
    )

    for p in (
        source_development,
        source_final_test,
        source_summary,
    ):

        if not p.is_file():

            raise FileNotFoundError(p)

    if (
        out_dir.exists()
        and any(
            out_dir.iterdir()
        )
        and not args.overwrite
    ):

        raise RuntimeError(
            "\nOutput directory exists "
            "and is not empty:\n"
            f"{out_dir}\n\n"
            "Use a new directory or "
            "--overwrite."
        )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # =========================================================================
    # Load frozen v2 source
    # =========================================================================

    development_rows = load_jsonl(
        source_development
    )

    frozen_test_rows = load_jsonl(
        source_final_test
    )

    validate_rows(
        development_rows,
        "development_pool",
    )

    validate_rows(
        frozen_test_rows,
        "frozen_final_test",
    )

    with open(
        source_summary,
        "r",
        encoding="utf-8",
    ) as f:

        v2_summary = json.load(f)

    print(
        "=" * 112
    )

    print(
        "B-CELL RQ4 — FINAL TRAIN / "
        "VALIDATION / TEST SPLIT"
    )

    print(
        "=" * 112
    )

    print(
        f"Frozen v2 root      : "
        f"{v2_root}"
    )

    print(
        f"Output              : "
        f"{out_dir}"
    )

    print(
        f"Seed                : "
        f"{args.seed}"
    )

    print(
        f"Validation fraction : "
        f"{args.validation_fraction:.1%} "
        f"of development pool"
    )

    print(
        "=" * 112
    )

    # =========================================================================
    # Hard guards: make sure we are using THE frozen v2 dataset.
    # =========================================================================

    if (
        len(development_rows)
        != args.expected_development
    ):

        raise RuntimeError(
            "Frozen development pool size drifted:\n"
            f"expected={args.expected_development:,}\n"
            f"actual={len(development_rows):,}"
        )

    if (
        len(frozen_test_rows)
        != args.expected_final_test
    ):

        raise RuntimeError(
            "Frozen final test size drifted:\n"
            f"expected={args.expected_final_test:,}\n"
            f"actual={len(frozen_test_rows):,}"
        )

    source_test_fingerprint = (
        fingerprint(
            frozen_test_rows
        )
    )

    development_fingerprint = (
        fingerprint(
            development_rows
        )
    )

    # =========================================================================
    # Existing exact-sequence audit
    # =========================================================================

    dev_test_exact = exact_overlap(
        development_rows,
        frozen_test_rows,
    )

    if dev_test_exact:

        raise RuntimeError(
            "Frozen v2 dataset contains "
            f"{len(dev_test_exact)} exact "
            "development/test overlaps."
        )

    # =========================================================================
    # Split development 90/10
    # =========================================================================

    (
        train_rows,
        validation_rows,
    ) = split_development(
        development_rows=
            development_rows,

        validation_fraction=
            args.validation_fraction,

        seed=
            args.seed,
    )

    final_test_rows = (
        prepare_final_test(
            frozen_test_rows
        )
    )

    # =========================================================================
    # Exact overlap audit across all final splits
    # =========================================================================

    train_val_overlap = (
        exact_overlap(
            train_rows,
            validation_rows,
        )
    )

    train_test_overlap = (
        exact_overlap(
            train_rows,
            final_test_rows,
        )
    )

    val_test_overlap = (
        exact_overlap(
            validation_rows,
            final_test_rows,
        )
    )

    if train_val_overlap:

        raise RuntimeError(
            f"Train/validation exact overlap: "
            f"{len(train_val_overlap)}"
        )

    if train_test_overlap:

        raise RuntimeError(
            f"Train/test exact overlap: "
            f"{len(train_test_overlap)}"
        )

    if val_test_overlap:

        raise RuntimeError(
            f"Validation/test exact overlap: "
            f"{len(val_test_overlap)}"
        )

    # =========================================================================
    # Verify frozen final test did not change.
    # =========================================================================

    final_test_fingerprint = (
        fingerprint(
            final_test_rows
        )
    )

    if (
        final_test_fingerprint
        != source_test_fingerprint
    ):

        raise RuntimeError(
            "Frozen final-test fingerprint "
            "changed during finalization."
        )

    # =========================================================================
    # Save splits
    # =========================================================================

    save_jsonl(
        out_dir
        / "train.jsonl",
        train_rows,
    )

    save_jsonl(
        out_dir
        / "validation.jsonl",
        validation_rows,
    )

    save_jsonl(
        out_dir
        / "final_test.jsonl",
        final_test_rows,
    )

    # Keep a frozen copy of the original development pool for provenance.
    save_jsonl(
        out_dir
        / "development_pool.jsonl",
        development_rows,
    )

    # =========================================================================
    # Homology audit:
    #
    # Entire development pool vs frozen final test.
    #
    # This is stricter than testing only final training because validation
    # is also part of model development/checkpoint selection.
    # =========================================================================

    cdhit2d = find_cdhit2d()

    homology_audit = (
        run_final_homology_audit(
            development_rows=
                development_rows,

            final_test_rows=
                final_test_rows,

            out_dir=
                out_dir,

            executable=
                cdhit2d,

            identity=
                args.identity,

            coverage=
                args.coverage,

            threads=
                args.threads,

            memory_mb=
                args.cdhit_memory_mb,
        )
    )

    # =========================================================================
    # Class-count guards
    # =========================================================================

    train_counts = class_counts(
        train_rows
    )

    validation_counts = class_counts(
        validation_rows
    )

    final_test_counts = class_counts(
        final_test_rows
    )

    for label in LABEL_ORDER:

        if train_counts[label] == 0:

            raise RuntimeError(
                f"No TRAIN samples for {label}"
            )

        if validation_counts[label] == 0:

            raise RuntimeError(
                f"No VALIDATION samples "
                f"for {label}"
            )

        if final_test_counts[label] == 0:

            raise RuntimeError(
                f"No FINAL TEST samples "
                f"for {label}"
            )

    save_class_counts(
        out_dir
        / "class_counts.csv",

        development_rows,
        train_rows,
        validation_rows,
        final_test_rows,
    )

    # =========================================================================
    # Fingerprints
    # =========================================================================

    fingerprints = {
        "source_v2_development":
            development_fingerprint,

        "source_v2_final_test":
            source_test_fingerprint,

        "train":
            fingerprint(
                train_rows
            ),

        "validation":
            fingerprint(
                validation_rows
            ),

        "final_test":
            final_test_fingerprint,
    }

    save_json(
        out_dir
        / "fingerprints.json",
        fingerprints,
    )

    # =========================================================================
    # Final summary
    # =========================================================================

    summary = {
        "experiment":
            "bcell_independent_test_final",

        "status":
            "FROZEN_READY_FOR_TRAINING",

        "provenance": {
            "source_v2_root":
                str(
                    v2_root
                ),

            "source_v2_summary":
                str(
                    source_summary
                ),

            "source_v2_status":
                v2_summary.get(
                    "status",
                    "UNKNOWN",
                ),

            "frozen_final_test_fingerprint":
                source_test_fingerprint,
        },

        "split_protocol": {
            "seed":
                int(
                    args.seed
                ),

            "development_pool":
                len(
                    development_rows
                ),

            "validation_fraction_of_development":
                float(
                    args.validation_fraction
                ),

            "split_method":
                (
                    "stratified random split "
                    "of frozen development pool"
                ),

            "train_samples":
                len(
                    train_rows
                ),

            "validation_samples":
                len(
                    validation_rows
                ),

            "final_test_samples":
                len(
                    final_test_rows
                ),
        },

        "homology_control": {
            "final_test_filtered_against":
                (
                    "entire development pool "
                    "(train + validation)"
                ),

            "global_identity_threshold":
                float(
                    args.identity
                ),

            "minimum_alignment_coverage_both_sequences":
                float(
                    args.coverage
                ),

            "cdhit2d_final_audit":
                homology_audit,

            "exact_train_test_overlap":
                0,

            "exact_validation_test_overlap":
                0,

            "exact_train_validation_overlap":
                0,
        },

        "usage_policy": {
            "train": {
                "parameter_training":
                    True,

                "checkpoint_selection":
                    False,

                "retrieval_memory":
                    True,

                "final_metric_reporting":
                    False,
            },

            "validation": {
                "parameter_training":
                    False,

                "checkpoint_selection":
                    True,

                "retrieval_memory":
                    False,

                "final_metric_reporting":
                    False,
            },

            "final_test": {
                "parameter_training":
                    False,

                "checkpoint_selection":
                    False,

                "retrieval_memory":
                    False,

                "hyperparameter_tuning":
                    False,

                "retrieval_parameter_tuning":
                    False,

                "threshold_tuning":
                    False,

                "final_metric_reporting":
                    True,
            },
        },

        "class_counts": {
            "train":
                train_counts,

            "validation":
                validation_counts,

            "final_test":
                final_test_counts,
        },

        "fingerprints":
            fingerprints,

        "files": {
            "train":
                str(
                    out_dir
                    / "train.jsonl"
                ),

            "validation":
                str(
                    out_dir
                    / "validation.jsonl"
                ),

            "final_test":
                str(
                    out_dir
                    / "final_test.jsonl"
                ),

            "development_pool":
                str(
                    out_dir
                    / "development_pool.jsonl"
                ),
        },
    }

    save_json(
        out_dir
        / "split_summary.json",
        summary,
    )

    # =========================================================================
    # Console
    # =========================================================================

    print(
        "\n"
        + "=" * 112
    )

    print(
        "B-CELL RQ4 — FINAL DATASET SUMMARY"
    )

    print(
        "=" * 112
    )

    print(
        f"Frozen development pool : "
        f"{len(development_rows):,}"
    )

    print(
        f"TRAIN                   : "
        f"{len(train_rows):,}"
    )

    print(
        f"VALIDATION              : "
        f"{len(validation_rows):,}"
    )

    print(
        f"FINAL TEST              : "
        f"{len(final_test_rows):,}"
    )

    print(
        "\nFINAL TEST CLASS COUNTS"
    )

    for label in LABEL_ORDER:

        print(
            f"  {label:<24s}: "
            f"{final_test_counts[label]:,}"
        )

    print(
        "\nVALIDATION CLASS COUNTS"
    )

    for label in LABEL_ORDER:

        print(
            f"  {label:<24s}: "
            f"{validation_counts[label]:,}"
        )

    print(
        "\nSTRICT FINAL AUDIT"
    )

    print(
        "  Train / validation exact overlap : 0"
    )

    print(
        "  Train / final-test exact overlap : 0"
    )

    print(
        "  Val / final-test exact overlap   : 0"
    )

    print(
        f"  Development / final-test "
        f">={args.identity:.2f} identity      : 0"
    )

    print(
        "  CD-HIT-2D final audit             : PASS"
    )

    print(
        "\nUSAGE POLICY"
    )

    print(
        "  TRAIN      -> model training + RAG memory"
    )

    print(
        "  VALIDATION -> checkpoint selection only"
    )

    print(
        "  FINAL TEST -> final evaluation only"
    )

    print(
        "\nFrozen final-test SHA256:"
    )

    print(
        f"  {source_test_fingerprint}"
    )

    print(
        "\n"
        + "=" * 112
    )

    print(
        "B-CELL FINAL SPLIT: FROZEN_READY_FOR_TRAINING"
    )

    print(
        "=" * 112
    )

    print(
        f"Saved to:\n  {out_dir}"
    )


if __name__ == "__main__":

    main()