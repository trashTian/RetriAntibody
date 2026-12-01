#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
build_bcell_independent_puresft_dataset_final.py
================================================

Build the FINAL three-split Hugging Face DatasetDict for the
B-cell independent evaluation experiment.

Source frozen splits
--------------------
<source_root>/
    train.jsonl         50,657
    validation.jsonl     5,629
    final_test.jsonl     3,737

Output
------
<output_root>/fold_0/

DatasetDict:
    train
    validation
    test

Important
---------
The output is generated ONCE and reused for all subsequent experiments.

TRAIN:
    - Pure-SFT parameter optimization
    - future RAG retrieval memory

VALIDATION:
    - checkpoint selection only
    - never retrieval memory

TEST:
    - frozen independent final evaluation only
    - never training
    - never checkpoint selection
    - never retrieval-memory construction
    - never hyperparameter / threshold tuning

Pure-SFT label convention
-------------------------
0 = Immature B cell
1 = Transitional B cell
2 = Mature B cell
3 = Plasmacytes PC
4 = Memory IgD-
5 = Memory IgD+

The existing HighCap-v3 Pure-SFT trainer consumes:
    sequence : str
    label    : int (0..5)

Additional fields are retained for provenance / retrieval / auditing.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from datasets import (
    Dataset,
    DatasetDict,
    Features,
    Value,
)


# =============================================================================
# Frozen configuration
# =============================================================================

ROOT = Path(
    "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM"
)

DEFAULT_SOURCE_ROOT = (
    ROOT
    / "results"
    / "bcell_independent_test_final"
)

DEFAULT_OUTPUT_ROOT = (
    ROOT
    / "QAs"
    / "stage2_sft_bcell_independent_final_3split"
)


EXPECTED_COUNTS = {
    "train": 50657,
    "validation": 5629,
    "test": 3737,
}


LABEL_NAMES = [
    "immature_b_cell",
    "transitional_b_cell",
    "mature_b_cell",
    "plasmacytes_PC",
    "memory_IgD-",
    "memory_IgD+",
]


LABEL_TO_ID = {
    name: idx
    for idx, name
    in enumerate(LABEL_NAMES)
}


ID_TO_LABEL = {
    idx: name
    for name, idx
    in LABEL_TO_ID.items()
}


DISPLAY_NAMES = {
    0: "Immature B cell",
    1: "Transitional B cell",
    2: "Mature B cell",
    3: "Plasmacytes PC",
    4: "Memory IgD-",
    5: "Memory IgD+",
}


HOOK_TOKEN = (
    "<|reserved_special_token_70|>"
)


QUESTION = (
    "Task: B Cell Maturation Classification\n"
    "Class labels:\n"
    "0 = Immature B cell\n"
    "1 = Transitional B cell\n"
    "2 = Mature B cell\n"
    "3 = Plasmacytes PC\n"
    "4 = Memory IgD-\n"
    "5 = Memory IgD+\n"
    "Classify the maturation stage of the B cell "
    "based on the full antibody sequence.\n"
    f"Antibody Sequence: {HOOK_TOKEN}\n"
    "Output ONLY one label from [0, 1, 2, 3, 4, 5].\n"
    "Prediction:"
)


# =============================================================================
# CLI
# =============================================================================

def parse_args():

    p = argparse.ArgumentParser(
        formatter_class=
            argparse.ArgumentDefaultsHelpFormatter,
    )

    p.add_argument(
        "--source_root",
        type=str,
        default=str(
            DEFAULT_SOURCE_ROOT
        ),
    )

    p.add_argument(
        "--output_root",
        type=str,
        default=str(
            DEFAULT_OUTPUT_ROOT
        ),
    )

    p.add_argument(
        "--fold_name",
        type=str,
        default="fold_0",
        help=(
            "Keep fold_0 directory for compatibility "
            "with existing B-cell scripts."
        ),
    )

    p.add_argument(
        "--overwrite",
        action="store_true",
    )

    return p.parse_args()


# =============================================================================
# Generic helpers
# =============================================================================

def normalize_sequence(x):

    return "".join(
        str(x)
        .strip()
        .upper()
        .split()
    )


def load_jsonl(path):

    rows = []

    with open(
        path,
        "r",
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

                row = json.loads(
                    line
                )

            except Exception as exc:

                raise RuntimeError(
                    f"JSON parse error:\n"
                    f"  file={path}\n"
                    f"  line={line_no}\n"
                    f"  error={exc}"
                )

            rows.append(
                row
            )

    return rows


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


def fingerprint_rows(rows):

    """
    Stable biological-content fingerprint.

    Uses:
        sample_id
        sequence
        label
    """

    h = hashlib.sha256()

    for row in rows:

        text = (
            f"{row['sample_id']}\t"
            f"{row['sequence']}\t"
            f"{row['label']}\n"
        )

        h.update(
            text.encode(
                "utf-8"
            )
        )

    return h.hexdigest()


# =============================================================================
# Convert one split
# =============================================================================

def get_original_id(
    row,
    fallback_index,
):

    if (
        "original_id" in row
        and row["original_id"] is not None
    ):

        try:
            return int(
                row["original_id"]
            )
        except Exception:
            pass

    source_indices = row.get(
        "original_source_indices"
    )

    if (
        isinstance(
            source_indices,
            list,
        )
        and len(source_indices) > 0
    ):

        try:
            return int(
                source_indices[0]
            )
        except Exception:
            pass

    return int(
        fallback_index
    )


def convert_split(
    source_rows,
    split_name,
):

    output = []

    seen_ids = set()

    for idx, row in enumerate(
        source_rows
    ):

        # -----------------------------------------------------
        # Sequence
        # -----------------------------------------------------

        sequence = normalize_sequence(
            row.get(
                "sequence",
                "",
            )
        )

        if not sequence:

            raise RuntimeError(
                f"{split_name} row {idx}: "
                "empty sequence"
            )

        # -----------------------------------------------------
        # Original biological class name
        # -----------------------------------------------------

        label_name = str(
            row.get(
                "label",
                "",
            )
        ).strip()

        if (
            label_name
            not in LABEL_TO_ID
        ):

            raise RuntimeError(
                f"{split_name} row {idx}: "
                f"unknown label={label_name!r}"
            )

        label_id = int(
            LABEL_TO_ID[
                label_name
            ]
        )

        # -----------------------------------------------------
        # Stable ID
        # -----------------------------------------------------

        sample_id = str(
            row.get(
                "independent_sample_id",
                row.get(
                    "sample_id",
                    "",
                ),
            )
        ).strip()

        if not sample_id:

            sample_id = (
                f"bcell_independent_"
                f"{split_name}_"
                f"{idx:06d}"
            )

        if sample_id in seen_ids:

            raise RuntimeError(
                f"{split_name}: duplicate "
                f"sample_id={sample_id}"
            )

        seen_ids.add(
            sample_id
        )

        # -----------------------------------------------------
        # Provenance
        # -----------------------------------------------------

        original_id = get_original_id(
            row,
            idx,
        )

        seq_index = str(
            row.get(
                "seq_index",
                original_id,
            )
        )

        # -----------------------------------------------------
        # Retrieval eligibility
        #
        # Only TRAIN is allowed to become RAG memory.
        # -----------------------------------------------------

        retrieval_memory_eligible = (
            split_name == "train"
        )

        # -----------------------------------------------------
        # Final record
        #
        # `label` MUST be integer because current HighCap-v3
        # performs:
        #
        #     y = int(item["label"])
        #
        # -----------------------------------------------------

        record = {
            "sample_id":
                sample_id,

            "original_id":
                int(
                    original_id
                ),

            "seq_index":
                seq_index,

            "sequence":
                sequence,

            "label":
                label_id,

            "label_name":
                label_name,

            "label_display":
                DISPLAY_NAMES[
                    label_id
                ],

            "task_type":
                "bcell_classification",

            "question":
                QUESTION,

            # Native HighCap-v3 verbalizer.
            "answer":
                str(
                    label_id
                ),

            "split":
                split_name,

            "retrieval_memory_eligible":
                bool(
                    retrieval_memory_eligible
                ),
        }

        output.append(
            record
        )

    return output


# =============================================================================
# Audits
# =============================================================================

def class_counts(rows):

    counter = Counter(
        int(
            x["label"]
        )
        for x in rows
    )

    return {
        str(i):
            int(
                counter.get(
                    i,
                    0,
                )
            )
        for i in range(6)
    }


def sequence_set(rows):

    return {
        x["sequence"]
        for x in rows
    }


def id_set(rows):

    return {
        x["sample_id"]
        for x in rows
    }


def audit_disjoint(
    train,
    validation,
    test,
):

    checks = {}

    # ---------------------------------------------------------
    # Sample-ID overlap
    # ---------------------------------------------------------

    train_ids = id_set(
        train
    )

    val_ids = id_set(
        validation
    )

    test_ids = id_set(
        test
    )

    checks[
        "train_validation_id_overlap"
    ] = len(
        train_ids
        & val_ids
    )

    checks[
        "train_test_id_overlap"
    ] = len(
        train_ids
        & test_ids
    )

    checks[
        "validation_test_id_overlap"
    ] = len(
        val_ids
        & test_ids
    )

    # ---------------------------------------------------------
    # Exact biological input overlap
    # ---------------------------------------------------------

    train_seq = sequence_set(
        train
    )

    val_seq = sequence_set(
        validation
    )

    test_seq = sequence_set(
        test
    )

    checks[
        "train_validation_sequence_overlap"
    ] = len(
        train_seq
        & val_seq
    )

    checks[
        "train_test_sequence_overlap"
    ] = len(
        train_seq
        & test_seq
    )

    checks[
        "validation_test_sequence_overlap"
    ] = len(
        val_seq
        & test_seq
    )

    # ---------------------------------------------------------
    # Internal uniqueness
    # ---------------------------------------------------------

    checks[
        "train_duplicate_sequences"
    ] = (
        len(train)
        -
        len(train_seq)
    )

    checks[
        "validation_duplicate_sequences"
    ] = (
        len(validation)
        -
        len(val_seq)
    )

    checks[
        "test_duplicate_sequences"
    ] = (
        len(test)
        -
        len(test_seq)
    )

    bad = {
        k: v
        for k, v
        in checks.items()
        if v != 0
    }

    if bad:

        raise RuntimeError(
            "Dataset disjointness audit FAILED:\n"
            + json.dumps(
                bad,
                indent=2,
            )
        )

    return checks


# =============================================================================
# Manifest
# =============================================================================

def save_manifest(
    path,
    train,
    validation,
    test,
):

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        fieldnames = [
            "sample_id",
            "original_id",
            "seq_index",
            "split",
            "label",
            "label_name",
            "sequence_length",
            "retrieval_memory_eligible",
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=
                fieldnames,
        )

        writer.writeheader()

        for rows in (
            train,
            validation,
            test,
        ):

            for row in rows:

                writer.writerow(
                    {
                        "sample_id":
                            row[
                                "sample_id"
                            ],

                        "original_id":
                            row[
                                "original_id"
                            ],

                        "seq_index":
                            row[
                                "seq_index"
                            ],

                        "split":
                            row[
                                "split"
                            ],

                        "label":
                            row[
                                "label"
                            ],

                        "label_name":
                            row[
                                "label_name"
                            ],

                        "sequence_length":
                            len(
                                row[
                                    "sequence"
                                ]
                            ),

                        "retrieval_memory_eligible":
                            row[
                                "retrieval_memory_eligible"
                            ],
                    }
                )


# =============================================================================
# Main
# =============================================================================

def main():

    args = parse_args()

    source_root = Path(
        args.source_root
    ).expanduser().resolve()

    output_root = Path(
        args.output_root
    ).expanduser().resolve()

    output_dir = (
        output_root
        / args.fold_name
    )

    train_file = (
        source_root
        / "train.jsonl"
    )

    validation_file = (
        source_root
        / "validation.jsonl"
    )

    test_file = (
        source_root
        / "final_test.jsonl"
    )

    summary_file = (
        source_root
        / "split_summary.json"
    )

    # =========================================================
    # Source checks
    # =========================================================

    for path in (
        train_file,
        validation_file,
        test_file,
        summary_file,
    ):

        if not path.is_file():

            raise FileNotFoundError(
                path
            )

    print(
        "=" * 110
    )

    print(
        "B-CELL INDEPENDENT PURE-SFT DATASET — FINAL 3-SPLIT"
    )

    print(
        "=" * 110
    )

    print(
        f"Source root : {source_root}"
    )

    print(
        f"Output      : {output_dir}"
    )

    print(
        "Splits      : train / validation / test"
    )

    print(
        "Test source : frozen final independent test"
    )

    print(
        "=" * 110
    )

    # =========================================================
    # Read source summary and require previous homology audit.
    # =========================================================

    with open(
        summary_file,
        "r",
        encoding="utf-8",
    ) as f:

        source_summary = json.load(
            f
        )

    source_status = (
        source_summary.get(
            "status"
        )
    )

    if (
        source_status
        != "FROZEN_READY_FOR_TRAINING"
    ):

        raise RuntimeError(
            "Unexpected source dataset status:\n"
            f"{source_status}"
        )

    homology = (
        source_summary.get(
            "homology_control",
            {}
        )
    )

    cdhit_audit = (
        homology.get(
            "cdhit2d_final_audit",
            {}
        )
    )

    if (
        cdhit_audit.get(
            "status"
        )
        != "PASS"
    ):

        raise RuntimeError(
            "Source final-test CD-HIT-2D audit "
            "is not PASS."
        )

    if int(
        cdhit_audit.get(
            "residual_homologs",
            -1,
        )
    ) != 0:

        raise RuntimeError(
            "Source dataset contains residual "
            "development/test homologs."
        )

    # =========================================================
    # Load raw source splits
    # =========================================================

    source_train = load_jsonl(
        train_file
    )

    source_validation = load_jsonl(
        validation_file
    )

    source_test = load_jsonl(
        test_file
    )

    source_counts = {
        "train":
            len(
                source_train
            ),

        "validation":
            len(
                source_validation
            ),

        "test":
            len(
                source_test
            ),
    }

    print(
        "\nSOURCE COUNTS"
    )

    for split in (
        "train",
        "validation",
        "test",
    ):

        print(
            f"  {split:<12s}: "
            f"{source_counts[split]:,}"
        )

        expected = (
            EXPECTED_COUNTS[
                split
            ]
        )

        if (
            source_counts[
                split
            ]
            != expected
        ):

            raise RuntimeError(
                f"{split}: expected "
                f"{expected:,}, got "
                f"{source_counts[split]:,}"
            )

    # =========================================================
    # Convert to exact Pure-SFT schema
    # =========================================================

    train = convert_split(
        source_train,
        "train",
    )

    validation = convert_split(
        source_validation,
        "validation",
    )

    test = convert_split(
        source_test,
        "test",
    )

    # =========================================================
    # Strict leakage / uniqueness audit
    # =========================================================

    audit = audit_disjoint(
        train,
        validation,
        test,
    )

    # =========================================================
    # Every class must be present in every split.
    # =========================================================

    distributions = {
        "train":
            class_counts(
                train
            ),

        "validation":
            class_counts(
                validation
            ),

        "test":
            class_counts(
                test
            ),
    }

    for split, counts in (
        distributions.items()
    ):

        missing = [
            label_id
            for label_id in range(6)
            if counts[
                str(label_id)
            ] == 0
        ]

        if missing:

            raise RuntimeError(
                f"{split}: missing classes "
                f"{missing}"
            )

    # =========================================================
    # Output handling
    # =========================================================

    if output_dir.exists():

        if not args.overwrite:

            raise RuntimeError(
                "\nOutput already exists:\n"
                f"{output_dir}\n\n"
                "Use --overwrite only if this "
                "replacement is intentional."
            )

        shutil.rmtree(
            output_dir
        )

    output_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # =========================================================
    # Explicit schema
    # =========================================================

    features = Features(
        {
            "sample_id":
                Value(
                    "string"
                ),

            "original_id":
                Value(
                    "int64"
                ),

            "seq_index":
                Value(
                    "string"
                ),

            "sequence":
                Value(
                    "string"
                ),

            # CRITICAL for HighCap-v3
            "label":
                Value(
                    "int64"
                ),

            "label_name":
                Value(
                    "string"
                ),

            "label_display":
                Value(
                    "string"
                ),

            "task_type":
                Value(
                    "string"
                ),

            "question":
                Value(
                    "string"
                ),

            "answer":
                Value(
                    "string"
                ),

            "split":
                Value(
                    "string"
                ),

            "retrieval_memory_eligible":
                Value(
                    "bool"
                ),
        }
    )

    dataset = DatasetDict(
        {
            "train":
                Dataset.from_list(
                    train,
                    features=
                        features,
                ),

            "validation":
                Dataset.from_list(
                    validation,
                    features=
                        features,
                ),

            "test":
                Dataset.from_list(
                    test,
                    features=
                        features,
                ),
        }
    )

    # =========================================================
    # Save ONCE.
    # =========================================================

    dataset.save_to_disk(
        str(
            output_dir
        )
    )

    # =========================================================
    # Reload audit
    # =========================================================

    from datasets import load_from_disk

    reloaded = load_from_disk(
        str(
            output_dir
        )
    )

    if (
        set(
            reloaded.keys()
        )
        != {
            "train",
            "validation",
            "test",
        }
    ):

        raise RuntimeError(
            "Reloaded DatasetDict does not "
            "contain exactly train/validation/test."
        )

    for split in (
        "train",
        "validation",
        "test",
    ):

        if (
            len(
                reloaded[
                    split
                ]
            )
            != EXPECTED_COUNTS[
                split
            ]
        ):

            raise RuntimeError(
                f"Reload size mismatch: "
                f"{split}"
            )

        # Ensure actual label dtype/value semantics.
        first_label = (
            reloaded[
                split
            ][0][
                "label"
            ]
        )

        if not isinstance(
            first_label,
            int,
        ):

            raise RuntimeError(
                f"{split}: label is not int "
                f"after reload: "
                f"{type(first_label)}"
            )

    # =========================================================
    # Fingerprints
    # =========================================================

    fingerprints = {
        "train":
            fingerprint_rows(
                train
            ),

        "validation":
            fingerprint_rows(
                validation
            ),

        "test":
            fingerprint_rows(
                test
            ),
    }

    # =========================================================
    # Manifest
    # =========================================================

    save_manifest(
        output_dir
        / "split_manifest.csv",
        train,
        validation,
        test,
    )

    # =========================================================
    # Metadata
    # =========================================================

    metadata = {
        "experiment":
            (
                "bcell_independent_"
                "puresft_final_3split"
            ),

        "status":
            "FROZEN_READY_FOR_PURESFT",

        "source_root":
            str(
                source_root
            ),

        "output_dir":
            str(
                output_dir
            ),

        "splits": {
            "train":
                len(
                    train
                ),

            "validation":
                len(
                    validation
                ),

            "test":
                len(
                    test
                ),
        },

        "label_mapping": {
            str(i):
                {
                    "raw_name":
                        ID_TO_LABEL[
                            i
                        ],

                    "display_name":
                        DISPLAY_NAMES[
                            i
                        ],
                }
            for i in range(6)
        },

        "usage_policy": {
            "train": {
                "model_training":
                    True,

                "checkpoint_selection":
                    False,

                "retrieval_memory":
                    True,

                "final_reporting":
                    False,
            },

            "validation": {
                "model_training":
                    False,

                "checkpoint_selection":
                    True,

                "retrieval_memory":
                    False,

                "final_reporting":
                    False,
            },

            "test": {
                "model_training":
                    False,

                "checkpoint_selection":
                    False,

                "retrieval_memory":
                    False,

                "hyperparameter_tuning":
                    False,

                "threshold_tuning":
                    False,

                "final_reporting":
                    True,
            },
        },

        "class_counts":
            distributions,

        "exact_overlap_audit":
            audit,

        "homology_audit_from_source": {
            "global_identity_threshold":
                homology.get(
                    "global_identity_threshold"
                ),

            "minimum_alignment_coverage_both_sequences":
                homology.get(
                    "minimum_alignment_coverage_both_sequences"
                ),

            "residual_homologs":
                0,

            "status":
                "PASS",
        },

        "fingerprints":
            fingerprints,

        "schema": {
            "sequence":
                "string",

            "label":
                "int64, values 0..5",

            "label_name":
                "original class name",

            "question":
                "audit/provenance only; "
                "HighCap-v3 constructs its own prompt",

            "answer":
                "native numeric verbalizer as string",
        },
    }

    save_json(
        output_dir
        / "dataset_metadata.json",
        metadata,
    )

    save_json(
        output_dir
        / "fingerprints.json",
        fingerprints,
    )

    # =========================================================
    # Console summary
    # =========================================================

    print(
        "\n"
        + "=" * 110
    )

    print(
        "FINAL PURE-SFT DATASET SUMMARY"
    )

    print(
        "=" * 110
    )

    for split, rows in (
        (
            "TRAIN",
            train,
        ),
        (
            "VALIDATION",
            validation,
        ),
        (
            "TEST",
            test,
        ),
    ):

        key = (
            split.lower()
        )

        print(
            f"\n{split:<12s}: "
            f"{len(rows):,}"
        )

        counts = (
            distributions[
                key
            ]
        )

        for label_id in range(6):

            n = counts[
                str(
                    label_id
                )
            ]

            print(
                f"  {label_id} "
                f"{DISPLAY_NAMES[label_id]:<22s} "
                f"{n:6,d}"
            )

    print(
        "\n"
        + "-" * 110
    )

    print(
        "LEAKAGE AUDIT"
    )

    print(
        "-" * 110
    )

    print(
        "Exact TRAIN / VALIDATION sequence overlap : 0"
    )

    print(
        "Exact TRAIN / TEST sequence overlap       : 0"
    )

    print(
        "Exact VALIDATION / TEST sequence overlap  : 0"
    )

    print(
        "Development / TEST >=95% homology         : 0"
    )

    print(
        "Source CD-HIT-2D audit                    : PASS"
    )

    print(
        "\n"
        + "-" * 110
    )

    print(
        "USAGE"
    )

    print(
        "-" * 110
    )

    print(
        "TRAIN      -> parameter training + RAG memory"
    )

    print(
        "VALIDATION -> checkpoint selection only"
    )

    print(
        "TEST       -> frozen independent evaluation only"
    )

    print(
        "\nFingerprints:"
    )

    for split, fp in (
        fingerprints.items()
    ):

        print(
            f"  {split:<12s}: "
            f"{fp}"
        )

    print(
        "\n"
        + "=" * 110
    )

    print(
        "B-CELL PURE-SFT 3-SPLIT DATASET: "
        "FROZEN_READY_FOR_PURESFT"
    )

    print(
        "=" * 110
    )

    print(
        f"Saved:\n  {output_dir}"
    )


if __name__ == "__main__":

    main()