#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
prepare_atue_paratope_baseline_data_v2.py

Purpose
-------
Prepare unified Paratope datasets for reproducible baselines:

    1. ESM2-650M
    2. AntiBERTy
    3. AbLang

The split protocol intentionally reproduces the RELEASED EATLM
implementation rather than an idealized k-fold partition:

    random.seed(888)
    np.random.seed(888)

    for fold in range(10):
        random.shuffle(data)             # SAME mutable list
        train = data[:int(N * 0.9)]
        valid = data[int(N * 0.9):]

Important
---------
* NO new random split logic is introduced.
* Seed 888 is initialized exactly once.
* The same Python list is shuffled repeatedly for all 10 holdouts.
* Raw JSONL row order is preserved before the first shuffle.
* Full VH/VL sequence is used as the model input.
* Binary labels are active only over the current CDR span.
* token_labels = -100 outside the current CDR.
* Germline is retained as metadata only; it is NOT required by the
  three reproducible baselines above.
* The same 198-antibody external test set is attached to every fold.

Optionally, the generated splits are checked against the user's
existing Pure-SFT seed-888 dataset.
"""

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from datasets import load_from_disk


# =============================================================================
# Constants
# =============================================================================

SEED = 888
N_HOLDOUTS = 10
TRAIN_FRAC = 0.90

CDR_TYPES = (
    "H1",
    "H2",
    "H3",
    "L1",
    "L2",
    "L3",
)

CHAIN_BY_CDR = {
    "H1": "H",
    "H2": "H",
    "H3": "H",
    "L1": "L",
    "L2": "L",
    "L3": "L",
}


# =============================================================================
# Arguments
# =============================================================================

def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--atue_jsonl",
        default=(
            "/HARD-DATA/GPJ/Datas/AIR_dataset/"
            "Paratope.germline.jsonl"
        ),
    )

    p.add_argument(
        "--external_jsonl",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/results/"
            "paratope_paraem_external_atue95/"
            "paraem_external_atue95_filtered.jsonl"
        ),
    )

    p.add_argument(
        "--existing_fold_base",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/QAs/"
            "stage2_sft_paratope_10holdout_seed888_clean"
        ),
        help=(
            "Existing Pure-SFT seed-888 folds. "
            "Used only to verify that the regenerated EATLM split "
            "matches the dataset already used in the main experiments."
        ),
    )

    p.add_argument(
        "--out_dir",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/QAs/"
            "atue_paratope_reproducible_baselines_v2"
        ),
    )

    p.add_argument(
        "--skip_existing_verification",
        action="store_true",
    )

    return p.parse_args()


# =============================================================================
# Basic utilities
# =============================================================================

def normalize_sequence(x):

    if x is None:
        return ""

    return re.sub(
        r"[^A-Za-z]",
        "",
        str(x),
    ).upper()


def normalize_labels(x):

    return [
        int(v)
        for v in x
    ]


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
                    f"JSON parse failure: "
                    f"{path}, line={line_no}: {exc}"
                )

    return rows


def save_jsonl(
    path,
    rows,
):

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


def sha256_indices(indices):

    h = hashlib.sha256()

    for x in indices:

        h.update(
            f"{int(x)}\n".encode(
                "utf-8"
            )
        )

    return h.hexdigest()


def sample_signature(
    sequence,
    labels,
):

    return (
        normalize_sequence(
            sequence
        ),
        tuple(
            int(v)
            for v
            in labels
        ),
    )


# =============================================================================
# CDR position recovery
# =============================================================================

def all_occurrences(
    sequence,
    subsequence,
):

    sequence = normalize_sequence(
        sequence
    )

    subsequence = normalize_sequence(
        subsequence
    )

    out = []

    start = 0

    while True:

        idx = sequence.find(
            subsequence,
            start,
        )

        if idx < 0:
            break

        out.append(
            idx
        )

        start = (
            idx + 1
        )

    return out


def locate_three_cdrs(
    full_sequence,
    cdr_sequences,
    context,
):
    """
    Locate CDR1/CDR2/CDR3 jointly on one VH or VL sequence.

    We require:
        CDR1 < CDR2 < CDR3
        no overlap

    If more than one valid configuration exists, choose the most
    compact monotonic placement deterministically and flag ambiguity.
    """

    full_sequence = normalize_sequence(
        full_sequence
    )

    cdr_sequences = [
        normalize_sequence(x)
        for x in cdr_sequences
    ]

    occurrences = [
        all_occurrences(
            full_sequence,
            cdr,
        )
        for cdr
        in cdr_sequences
    ]

    for i, hits in enumerate(
        occurrences
    ):

        if not hits:

            raise RuntimeError(
                f"{context}: "
                f"CDR{i + 1} not found "
                f"in parent sequence; "
                f"cdr={cdr_sequences[i]}"
            )

    candidates = []

    for starts in product(
        *occurrences
    ):

        s1, s2, s3 = starts

        e1 = (
            s1
            + len(
                cdr_sequences[0]
            )
        )

        e2 = (
            s2
            + len(
                cdr_sequences[1]
            )
        )

        e3 = (
            s3
            + len(
                cdr_sequences[2]
            )
        )

        if not (
            e1 <= s2
            and e2 <= s3
        ):
            continue

        span = (
            e3 - s1
        )

        candidates.append(
            (
                span,
                starts,
            )
        )

    if not candidates:

        raise RuntimeError(
            f"{context}: no monotonic "
            "non-overlapping CDR placement."
        )

    candidates.sort(
        key=lambda x: (
            x[0],
            x[1],
        )
    )

    _, starts = (
        candidates[0]
    )

    spans = []

    for cdr, start in zip(
        cdr_sequences,
        starts,
    ):

        end = (
            start
            + len(cdr)
        )

        if (
            full_sequence[
                start:end
            ]
            != cdr
        ):

            raise RuntimeError(
                f"{context}: internal "
                "CDR location error."
            )

        spans.append(
            (
                int(start),
                int(end),
            )
        )

    return (
        spans,
        len(candidates) > 1,
    )


# =============================================================================
# Reconstruct the 1662 ATUE records
# =============================================================================

def reconstruct_atue_records(
    path,
):

    raw = load_jsonl(
        path
    )

    if len(raw) != 1662:

        raise RuntimeError(
            "Expected exactly 1662 "
            f"ATUE Paratope rows, found {len(raw)}"
        )

    if (
        len(raw) % 6
        != 0
    ):

        raise RuntimeError(
            "ATUE record count "
            "is not divisible by 6."
        )

    output = [
        None
        for _ in raw
    ]

    ambiguous_chain_blocks = 0

    germline_key_counts = Counter()

    # -------------------------------------------------------------------------
    # Raw ATUE order:
    #
    # antibody 0: H1 H2 H3 L1 L2 L3
    # antibody 1: H1 H2 H3 L1 L2 L3
    # ...
    #
    # Validate this assumption rather than silently trusting it.
    # -------------------------------------------------------------------------

    for antibody_id in range(
        len(raw) // 6
    ):

        start = (
            antibody_id * 6
        )

        block = raw[
            start:
            start + 6
        ]

        for local_idx, row in enumerate(
            block
        ):

            required = {
                "sequence",
                "cdrs",
                "label",
            }

            missing = (
                required
                - set(row)
            )

            if missing:

                raise RuntimeError(
                    f"ATUE raw row "
                    f"{start + local_idx}: "
                    f"missing {sorted(missing)}"
                )

        h_rows = (
            block[:3]
        )

        l_rows = (
            block[3:]
        )

        vh_values = {
            normalize_sequence(
                x["sequence"]
            )
            for x
            in h_rows
        }

        vl_values = {
            normalize_sequence(
                x["sequence"]
            )
            for x
            in l_rows
        }

        if (
            len(vh_values)
            != 1
        ):

            raise RuntimeError(
                f"Antibody {antibody_id}: "
                "rows H1-H3 do not share "
                "one full VH sequence."
            )

        if (
            len(vl_values)
            != 1
        ):

            raise RuntimeError(
                f"Antibody {antibody_id}: "
                "rows L1-L3 do not share "
                "one full VL sequence."
            )

        vh = next(
            iter(vh_values)
        )

        vl = next(
            iter(vl_values)
        )

        h_cdrs = [
            normalize_sequence(
                x["cdrs"]
            )
            for x
            in h_rows
        ]

        l_cdrs = [
            normalize_sequence(
                x["cdrs"]
            )
            for x
            in l_rows
        ]

        (
            h_spans,
            h_ambiguous,
        ) = locate_three_cdrs(
            vh,
            h_cdrs,
            f"ATUE antibody {antibody_id} VH",
        )

        (
            l_spans,
            l_ambiguous,
        ) = locate_three_cdrs(
            vl,
            l_cdrs,
            f"ATUE antibody {antibody_id} VL",
        )

        ambiguous_chain_blocks += (
            int(h_ambiguous)
            + int(l_ambiguous)
        )

        # ---------------------------------------------------------------------
        # Build six independent downstream records.
        #
        # IMPORTANT:
        # Split will later be done at the RECORD level exactly like EATLM code.
        # antibody_id here is metadata/audit only.
        # ---------------------------------------------------------------------

        for local_idx, cdr_type in enumerate(
            CDR_TYPES
        ):

            raw_idx = (
                start
                + local_idx
            )

            row = (
                block[
                    local_idx
                ]
            )

            chain = (
                CHAIN_BY_CDR[
                    cdr_type
                ]
            )

            if chain == "H":

                full_sequence = vh

                (
                    cdr_start,
                    cdr_end,
                ) = h_spans[
                    local_idx
                ]

            else:

                full_sequence = vl

                (
                    cdr_start,
                    cdr_end,
                ) = l_spans[
                    local_idx - 3
                ]

            cdr_sequence = (
                normalize_sequence(
                    row["cdrs"]
                )
            )

            cdr_label = (
                normalize_labels(
                    row["label"]
                )
            )

            if (
                len(cdr_sequence)
                != len(cdr_label)
            ):

                raise RuntimeError(
                    f"ATUE row {raw_idx}: "
                    f"CDR len={len(cdr_sequence)} "
                    f"!= label len={len(cdr_label)}"
                )

            if (
                full_sequence[
                    cdr_start:
                    cdr_end
                ]
                != cdr_sequence
            ):

                raise RuntimeError(
                    f"ATUE row {raw_idx}: "
                    "recovered CDR span mismatch."
                )

            token_labels = (
                [-100]
                * len(
                    full_sequence
                )
            )

            token_labels[
                cdr_start:
                cdr_end
            ] = (
                cdr_label
            )

            # -----------------------------------------------------------------
            # Retain germline as metadata only.
            # -----------------------------------------------------------------

            germline = None
            germline_key = None

            for candidate in (
                "gemline",
                "germline",
                "germline_sequence",
            ):

                if candidate in row:

                    value = (
                        normalize_sequence(
                            row[
                                candidate
                            ]
                        )
                    )

                    if value:

                        germline = value
                        germline_key = candidate

                    break

            if germline_key:

                germline_key_counts[
                    germline_key
                ] += 1

            output[
                raw_idx
            ] = {
                "raw_index":
                    int(
                        raw_idx
                    ),

                "sample_id":
                    f"ATUE_{raw_idx:04d}",

                "source":
                    "ATUE",

                "antibody_id":
                    int(
                        antibody_id
                    ),

                "chain":
                    chain,

                "cdr_type":
                    cdr_type,

                "full_sequence":
                    full_sequence,

                "sequence":
                    full_sequence,

                "cdr_sequence":
                    cdr_sequence,

                "cdr_start":
                    int(
                        cdr_start
                    ),

                "cdr_end":
                    int(
                        cdr_end
                    ),

                "cdr_label":
                    cdr_label,

                "label":
                    cdr_label,

                "token_labels":
                    token_labels,

                "germline_sequence":
                    germline,

                "germline_used_by_reproducible_baselines":
                    False,
            }

    if any(
        x is None
        for x
        in output
    ):

        raise RuntimeError(
            "Some ATUE raw records "
            "were not reconstructed."
        )

    return {
        "records":
            output,

        "ambiguous_chain_blocks":
            ambiguous_chain_blocks,

        "germline_key_counts":
            dict(
                germline_key_counts
            ),
    }


# =============================================================================
# Exact EATLM released split
# =============================================================================

def build_eatlm_seed888_holdouts(
    records,
):
    """
    Reproduce antibody/utils/preprocess.py::cross_split exactly:

        random.seed(888)
        np.random.seed(888)

        data = original list

        for i in range(10):
            random.shuffle(data)
            train = data[:int(len(data)*0.9)]
            valid = data[int(len(data)*0.9):]

    NOTE:
        The same mutable list is repeatedly shuffled.
        Seed is NOT reset for each holdout.
    """

    random.seed(
        SEED
    )

    np.random.seed(
        SEED
    )

    data = list(
        records
    )

    n = len(
        data
    )

    split_idx = int(
        n
        * TRAIN_FRAC
    )

    folds = []

    for fold in range(
        N_HOLDOUTS
    ):

        random.shuffle(
            data
        )

        train = list(
            data[
                :split_idx
            ]
        )

        valid = list(
            data[
                split_idx:
            ]
        )

        folds.append(
            {
                "fold":
                    fold,

                "train":
                    train,

                "valid":
                    valid,
            }
        )

    return folds


# =============================================================================
# Split audits
# =============================================================================

def split_overlap_audit(
    train,
    valid,
):

    train_full_sequences = {
        x[
            "full_sequence"
        ]
        for x
        in train
    }

    train_cdr_sequences = {
        x[
            "cdr_sequence"
        ]
        for x
        in train
    }

    train_antibody_ids = {
        x[
            "antibody_id"
        ]
        for x
        in train
    }

    valid_full_seen = [
        x[
            "full_sequence"
        ]
        in train_full_sequences
        for x
        in valid
    ]

    valid_cdr_seen = [
        x[
            "cdr_sequence"
        ]
        in train_cdr_sequences
        for x
        in valid
    ]

    valid_antibody_seen = [
        x[
            "antibody_id"
        ]
        in train_antibody_ids
        for x
        in valid
    ]

    valid_antibody_ids = {
        x[
            "antibody_id"
        ]
        for x
        in valid
    }

    overlap_antibodies = (
        train_antibody_ids
        & valid_antibody_ids
    )

    return {
        "train_records":
            len(train),

        "valid_records":
            len(valid),

        "train_unique_antibodies":
            len(
                train_antibody_ids
            ),

        "valid_unique_antibodies":
            len(
                valid_antibody_ids
            ),

        "antibody_ids_present_in_both":
            len(
                overlap_antibodies
            ),

        "valid_rows_with_parent_antibody_in_train":
            int(
                sum(
                    valid_antibody_seen
                )
            ),

        "valid_fraction_with_parent_antibody_in_train":
            float(
                np.mean(
                    valid_antibody_seen
                )
            ),

        "valid_rows_with_same_full_chain_in_train":
            int(
                sum(
                    valid_full_seen
                )
            ),

        "valid_fraction_with_same_full_chain_in_train":
            float(
                np.mean(
                    valid_full_seen
                )
            ),

        "valid_rows_with_exact_cdr_sequence_in_train":
            int(
                sum(
                    valid_cdr_seen
                )
            ),

        "valid_fraction_with_exact_cdr_sequence_in_train":
            float(
                np.mean(
                    valid_cdr_seen
                )
            ),

        "train_raw_index_sha256":
            sha256_indices(
                [
                    x[
                        "raw_index"
                    ]
                    for x
                    in train
                ]
            ),

        "valid_raw_index_sha256":
            sha256_indices(
                [
                    x[
                        "raw_index"
                    ]
                    for x
                    in valid
                ]
            ),
    }


# =============================================================================
# Verify against existing Pure-SFT seed-888 dataset
# =============================================================================

def hf_signature(
    item,
):

    if (
        "sequence"
        not in item
        or "label"
        not in item
    ):

        raise RuntimeError(
            "Existing HF sample does not "
            "contain sequence/label."
        )

    return sample_signature(
        item[
            "sequence"
        ],
        item[
            "label"
        ],
    )


def generated_cdr_signature(
    item,
):

    return sample_signature(
        item[
            "cdr_sequence"
        ],
        item[
            "cdr_label"
        ],
    )


def verify_existing_dataset(
    folds,
    existing_base,
):

    existing_base = Path(
        existing_base
    )

    if not existing_base.exists():

        raise FileNotFoundError(
            existing_base
        )

    results = {}

    for fold_info in folds:

        fold = (
            fold_info[
                "fold"
            ]
        )

        path = (
            existing_base
            / f"fold_{fold}"
        )

        if not path.exists():

            raise FileNotFoundError(
                path
            )

        ds = load_from_disk(
            str(path)
        )

        # Current project uses train/test naming.
        if "train" not in ds:

            raise RuntimeError(
                f"{path}: no train split."
            )

        if "test" in ds:

            valid_name = (
                "test"
            )

        elif "validation" in ds:

            valid_name = (
                "validation"
            )

        elif "valid" in ds:

            valid_name = (
                "valid"
            )

        else:

            raise RuntimeError(
                f"{path}: cannot identify "
                "validation/test split."
            )

        existing_train = (
            ds[
                "train"
            ]
        )

        existing_valid = (
            ds[
                valid_name
            ]
        )

        generated_train = (
            fold_info[
                "train"
            ]
        )

        generated_valid = (
            fold_info[
                "valid"
            ]
        )

        if (
            len(existing_train)
            != len(generated_train)
        ):

            raise RuntimeError(
                f"Fold {fold}: train-size mismatch: "
                f"existing={len(existing_train)}, "
                f"regenerated={len(generated_train)}"
            )

        if (
            len(existing_valid)
            != len(generated_valid)
        ):

            raise RuntimeError(
                f"Fold {fold}: valid-size mismatch: "
                f"existing={len(existing_valid)}, "
                f"regenerated={len(generated_valid)}"
            )

        existing_train_counter = Counter(
            hf_signature(
                existing_train[i]
            )
            for i
            in range(
                len(
                    existing_train
                )
            )
        )

        existing_valid_counter = Counter(
            hf_signature(
                existing_valid[i]
            )
            for i
            in range(
                len(
                    existing_valid
                )
            )
        )

        generated_train_counter = Counter(
            generated_cdr_signature(
                x
            )
            for x
            in generated_train
        )

        generated_valid_counter = Counter(
            generated_cdr_signature(
                x
            )
            for x
            in generated_valid
        )

        train_match = (
            existing_train_counter
            == generated_train_counter
        )

        valid_match = (
            existing_valid_counter
            == generated_valid_counter
        )

        if not train_match:

            raise RuntimeError(
                f"Fold {fold}: regenerated "
                "TRAIN does not match existing "
                "Pure-SFT seed-888 split."
            )

        if not valid_match:

            raise RuntimeError(
                f"Fold {fold}: regenerated "
                "VALID/TEST does not match existing "
                "Pure-SFT seed-888 split."
            )

        results[
            str(fold)
        ] = {
            "existing_path":
                str(
                    path
                ),

            "existing_valid_split_name":
                valid_name,

            "train_n":
                len(
                    existing_train
                ),

            "valid_n":
                len(
                    existing_valid
                ),

            "train_multiset_match":
                True,

            "valid_multiset_match":
                True,
        }

    return results


# =============================================================================
# External set reconstruction
# =============================================================================

def reconstruct_external_records(
    path,
):

    raw = load_jsonl(
        path
    )

    groups = defaultdict(
        list
    )

    group_order = []

    seen_groups = set()

    for row_idx, row in enumerate(
        raw
    ):

        required = {
            "parent_id",
            "sabdab_instance_id",
            "cdr_type",
            "sequence",
            "label",
            "parent_chain_sequence",
        }

        missing = (
            required
            - set(row)
        )

        if missing:

            raise RuntimeError(
                f"External row {row_idx}: "
                f"missing {sorted(missing)}"
            )

        key = (
            str(
                row[
                    "parent_id"
                ]
            ),
            str(
                row[
                    "sabdab_instance_id"
                ]
            ),
        )

        if key not in seen_groups:

            seen_groups.add(
                key
            )

            group_order.append(
                key
            )

        groups[
            key
        ].append(
            row
        )

    if len(groups) != 198:

        raise RuntimeError(
            "Expected 198 external "
            f"antibodies, found {len(groups)}"
        )

    output = []

    ambiguous_chain_blocks = 0

    for ext_antibody_idx, key in enumerate(
        group_order
    ):

        rows = groups[
            key
        ]

        by_type = {
            str(
                x[
                    "cdr_type"
                ]
            ):
            x
            for x
            in rows
        }

        if (
            set(by_type)
            != set(CDR_TYPES)
        ):

            raise RuntimeError(
                f"External {key}: expected six "
                f"CDRs, found={sorted(by_type)}"
            )

        vh_values = {
            normalize_sequence(
                by_type[t][
                    "parent_chain_sequence"
                ]
            )
            for t
            in (
                "H1",
                "H2",
                "H3",
            )
        }

        vl_values = {
            normalize_sequence(
                by_type[t][
                    "parent_chain_sequence"
                ]
            )
            for t
            in (
                "L1",
                "L2",
                "L3",
            )
        }

        if len(
            vh_values
        ) != 1:

            raise RuntimeError(
                f"External {key}: inconsistent VH."
            )

        if len(
            vl_values
        ) != 1:

            raise RuntimeError(
                f"External {key}: inconsistent VL."
            )

        vh = next(
            iter(vh_values)
        )

        vl = next(
            iter(vl_values)
        )

        h_cdrs = [
            normalize_sequence(
                by_type[t][
                    "sequence"
                ]
            )
            for t
            in (
                "H1",
                "H2",
                "H3",
            )
        ]

        l_cdrs = [
            normalize_sequence(
                by_type[t][
                    "sequence"
                ]
            )
            for t
            in (
                "L1",
                "L2",
                "L3",
            )
        ]

        (
            h_spans,
            h_amb,
        ) = locate_three_cdrs(
            vh,
            h_cdrs,
            f"External {key} VH",
        )

        (
            l_spans,
            l_amb,
        ) = locate_three_cdrs(
            vl,
            l_cdrs,
            f"External {key} VL",
        )

        ambiguous_chain_blocks += (
            int(h_amb)
            + int(l_amb)
        )

        for local_idx, cdr_type in enumerate(
            CDR_TYPES
        ):

            source_row = (
                by_type[
                    cdr_type
                ]
            )

            chain = (
                CHAIN_BY_CDR[
                    cdr_type
                ]
            )

            if chain == "H":

                full_sequence = vh

                (
                    cdr_start,
                    cdr_end,
                ) = h_spans[
                    local_idx
                ]

            else:

                full_sequence = vl

                (
                    cdr_start,
                    cdr_end,
                ) = l_spans[
                    local_idx - 3
                ]

            cdr_sequence = (
                normalize_sequence(
                    source_row[
                        "sequence"
                    ]
                )
            )

            cdr_label = (
                normalize_labels(
                    source_row[
                        "label"
                    ]
                )
            )

            if (
                len(cdr_sequence)
                != len(cdr_label)
            ):

                raise RuntimeError(
                    f"External {key}/{cdr_type}: "
                    "sequence/label mismatch."
                )

            if (
                full_sequence[
                    cdr_start:
                    cdr_end
                ]
                != cdr_sequence
            ):

                raise RuntimeError(
                    f"External {key}/{cdr_type}: "
                    "span mismatch."
                )

            token_labels = (
                [-100]
                * len(
                    full_sequence
                )
            )

            token_labels[
                cdr_start:
                cdr_end
            ] = (
                cdr_label
            )

            output.append(
                {
                    "raw_index":
                        None,

                    "sample_id":
                        (
                            f"EXT_{ext_antibody_idx:03d}_"
                            f"{cdr_type}"
                        ),

                    "source":
                        (
                            "ParaEM_SAbDab2_"
                            "ATUE95_external"
                        ),

                    "antibody_id":
                        (
                            f"EXT_{ext_antibody_idx:03d}"
                        ),

                    "parent_id":
                        key[0],

                    "sabdab_instance_id":
                        key[1],

                    "chain":
                        chain,

                    "cdr_type":
                        cdr_type,

                    "full_sequence":
                        full_sequence,

                    "sequence":
                        full_sequence,

                    "cdr_sequence":
                        cdr_sequence,

                    "cdr_start":
                        int(
                            cdr_start
                        ),

                    "cdr_end":
                        int(
                            cdr_end
                        ),

                    "cdr_label":
                        cdr_label,

                    "label":
                        cdr_label,

                    "token_labels":
                        token_labels,

                    "germline_sequence":
                        None,

                    "germline_used_by_reproducible_baselines":
                        False,
                }
            )

    if len(output) != 1188:

        raise RuntimeError(
            "Expected 1188 external "
            f"CDRs, found {len(output)}"
        )

    counts = Counter(
        x[
            "cdr_type"
        ]
        for x
        in output
    )

    for t in CDR_TYPES:

        if counts[t] != 198:

            raise RuntimeError(
                f"External {t}: "
                f"{counts[t]} != 198"
            )

    return {
        "records":
            output,

        "ambiguous_chain_blocks":
            ambiguous_chain_blocks,

        "cdr_counts":
            dict(
                sorted(
                    counts.items()
                )
            ),
    }


# =============================================================================
# Save fold
# =============================================================================

def prepare_split_rows(
    rows,
    fold,
    split,
):

    output = []

    for x in rows:

        y = dict(
            x
        )

        y[
            "fold"
        ] = int(
            fold
        )

        y[
            "split"
        ] = split

        output.append(
            y
        )

    return output


# =============================================================================
# Main
# =============================================================================

def main():

    args = parse_args()

    out_dir = Path(
        args.out_dir
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "=" * 108
    )

    print(
        "ATUE PARATOPE REPRODUCIBLE "
        "BASELINE DATA — V2"
    )

    print(
        "=" * 108
    )

    print(
        f"ATUE raw       : "
        f"{args.atue_jsonl}"
    )

    print(
        f"External       : "
        f"{args.external_jsonl}"
    )

    print(
        f"Output         : "
        f"{out_dir}"
    )

    print(
        "Split protocol : "
        "EATLM released implementation"
    )

    print(
        "Seed           : 888 "
        "(initialized once)"
    )

    print(
        "Holdouts       : "
        "10 repeated 90/10"
    )

    print(
        "Random resplit : "
        "NO alternative protocol"
    )

    print(
        "=" * 108
    )

    # =========================================================================
    # 1. ATUE reconstruction
    # =========================================================================

    atue_info = (
        reconstruct_atue_records(
            args.atue_jsonl
        )
    )

    atue_records = (
        atue_info[
            "records"
        ]
    )

    print(
        f"[ATUE] reconstructed "
        f"{len(atue_records)} records."
    )

    print(
        f"[ATUE] parent antibodies="
        f"{len(set(x['antibody_id'] for x in atue_records))}"
    )

    # =========================================================================
    # 2. Exact released EATLM split
    # =========================================================================

    folds = (
        build_eatlm_seed888_holdouts(
            atue_records
        )
    )

    if len(folds) != 10:

        raise RuntimeError(
            "Expected 10 holdouts."
        )

    # =========================================================================
    # 3. Optional verification against current Pure-SFT folds
    # =========================================================================

    existing_verification = None

    if not args.skip_existing_verification:

        existing_verification = (
            verify_existing_dataset(
                folds,
                args.existing_fold_base,
            )
        )

        print(
            "[VERIFY] Existing Pure-SFT "
            "seed-888 splits: 10/10 PASS"
        )

    else:

        print(
            "[VERIFY] Existing dataset "
            "verification skipped."
        )

    # =========================================================================
    # 4. External reconstruction
    # =========================================================================

    external_info = (
        reconstruct_external_records(
            args.external_jsonl
        )
    )

    external_records = (
        external_info[
            "records"
        ]
    )

    print(
        f"[EXTERNAL] records="
        f"{len(external_records)}"
    )

    print(
        f"[EXTERNAL] antibodies="
        f"{len(set(x['antibody_id'] for x in external_records))}"
    )

    # =========================================================================
    # 5. Save one canonical external file
    # =========================================================================

    save_jsonl(
        out_dir
        / "external.jsonl",

        external_records,
    )

    # =========================================================================
    # 6. Save folds
    # =========================================================================

    fold_summaries = []

    for fold_info in folds:

        fold = (
            fold_info[
                "fold"
            ]
        )

        train = (
            fold_info[
                "train"
            ]
        )

        valid = (
            fold_info[
                "valid"
            ]
        )

        if len(train) != 1495:

            raise RuntimeError(
                f"Fold {fold}: expected "
                f"1495 train rows, "
                f"found {len(train)}"
            )

        if len(valid) != 167:

            raise RuntimeError(
                f"Fold {fold}: expected "
                f"167 valid rows, "
                f"found {len(valid)}"
            )

        audit = (
            split_overlap_audit(
                train,
                valid,
            )
        )

        fold_dir = (
            out_dir
            / f"fold_{fold}"
        )

        fold_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        train_rows = (
            prepare_split_rows(
                train,
                fold,
                "train",
            )
        )

        valid_rows = (
            prepare_split_rows(
                valid,
                fold,
                "valid",
            )
        )

        external_fold_rows = (
            prepare_split_rows(
                external_records,
                fold,
                "external",
            )
        )

        save_jsonl(
            fold_dir
            / "train.jsonl",
            train_rows,
        )

        save_jsonl(
            fold_dir
            / "valid.jsonl",
            valid_rows,
        )

        save_jsonl(
            fold_dir
            / "external.jsonl",
            external_fold_rows,
        )

        with (
            fold_dir
            / "split_audit.json"
        ).open(
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                audit,
                f,
                indent=2,
                ensure_ascii=False,
            )

        summary_row = {
            "fold":
                fold,

            **audit,

            "external_records":
                len(
                    external_records
                ),

            "external_antibodies":
                len(
                    set(
                        x[
                            "antibody_id"
                        ]
                        for x
                        in external_records
                    )
                ),
        }

        fold_summaries.append(
            summary_row
        )

        print(
            f"[SAVE] fold {fold}: "
            f"train={len(train)} | "
            f"valid={len(valid)} | "
            f"external={len(external_records)} | "
            f"valid full-chain seen in train="
            f"{audit['valid_fraction_with_same_full_chain_in_train']:.2%}"
        )

    # =========================================================================
    # 7. Fold summary CSV
    # =========================================================================

    fold_summary_csv = (
        out_dir
        / "fold_summary.csv"
    )

    with fold_summary_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                fold_summaries[
                    0
                ].keys()
            ),
        )

        writer.writeheader()

        writer.writerows(
            fold_summaries
        )

    # =========================================================================
    # 8. Global protocol summary
    # =========================================================================

    train_memberships = Counter()

    valid_memberships = Counter()

    for fold_info in folds:

        for x in fold_info[
            "train"
        ]:

            train_memberships[
                x[
                    "raw_index"
                ]
            ] += 1

        for x in fold_info[
            "valid"
        ]:

            valid_memberships[
                x[
                    "raw_index"
                ]
            ] += 1

    valid_membership_values = np.asarray(
        [
            valid_memberships[i]
            for i in range(
                1662
            )
        ],
        dtype=np.int64,
    )

    summary = {
        "experiment":
            (
                "prepare_atue_paratope_"
                "baseline_data_v2"
            ),

        "baseline_scope": [
            "ESM2-650M",
            "AntiBERTy",
            "AbLang",
        ],

        "split_protocol": {
            "source":
                (
                    "released EATLM "
                    "cross_split implementation"
                ),

            "seed":
                888,

            "seed_initialized_once":
                True,

            "python_random_seed":
                888,

            "numpy_random_seed":
                888,

            "n_repeated_holdouts":
                10,

            "train_fraction":
                0.9,

            "list_reused_across_shuffles":
                True,

            "per_fold_seed_reset":
                False,

            "split_unit":
                (
                    "individual CDR record, "
                    "matching released implementation"
                ),

            "not_strict_kfold_partition":
                True,
        },

        "atue": {
            "records":
                len(
                    atue_records
                ),

            "parent_antibodies":
                len(
                    set(
                        x[
                            "antibody_id"
                        ]
                        for x
                        in atue_records
                    )
                ),

            "cdr_counts":
                dict(
                    sorted(
                        Counter(
                            x[
                                "cdr_type"
                            ]
                            for x
                            in atue_records
                        ).items()
                    )
                ),

            "ambiguous_parent_chain_cdr_placements":
                atue_info[
                    "ambiguous_chain_blocks"
                ],

            "germline_key_counts":
                atue_info[
                    "germline_key_counts"
                ],
        },

        "external": {
            "records":
                len(
                    external_records
                ),

            "antibodies":
                len(
                    set(
                        x[
                            "antibody_id"
                        ]
                        for x
                        in external_records
                    )
                ),

            "cdr_counts":
                external_info[
                    "cdr_counts"
                ],

            "ambiguous_parent_chain_cdr_placements":
                external_info[
                    "ambiguous_chain_blocks"
                ],

            "germline_required":
                False,
        },

        "repeated_holdout_membership": {
            "valid_appearances_min":
                int(
                    np.min(
                        valid_membership_values
                    )
                ),

            "valid_appearances_max":
                int(
                    np.max(
                        valid_membership_values
                    )
                ),

            "valid_appearances_mean":
                float(
                    np.mean(
                        valid_membership_values
                    )
                ),

            "records_never_in_valid":
                int(
                    np.sum(
                        valid_membership_values
                        == 0
                    )
                ),

            "records_in_valid_more_than_once":
                int(
                    np.sum(
                        valid_membership_values
                        > 1
                    )
                ),
        },

        "existing_split_verification":
            existing_verification,

        "label_contract": {
            "model_input":
                "full VH or VL variable-domain sequence",

            "cdr_span":
                (
                    "[cdr_start, cdr_end), "
                    "0-based"
                ),

            "token_labels":
                (
                    "-100 outside current CDR; "
                    "0/1 inside current CDR"
                ),

            "evaluation_positions":
                "current CDR only",
        },

        "outputs": {
            "root":
                str(
                    out_dir
                ),

            "external":
                str(
                    out_dir
                    / "external.jsonl"
                ),

            "fold_summary":
                str(
                    fold_summary_csv
                ),

            "fold_template":
                str(
                    out_dir
                    / "fold_{0..9}"
                ),
        },
    }

    summary_path = (
        out_dir
        / "summary.json"
    )

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # =========================================================================
    # Final console summary
    # =========================================================================

    print(
        "\n"
        + "=" * 108
    )

    print(
        "BASELINE DATA PREPARATION V2: PASS"
    )

    print(
        "=" * 108
    )

    print(
        "Protocol              : "
        "EATLM released implementation"
    )

    print(
        "Seed                  : 888"
    )

    print(
        "Holdouts              : "
        "10 x repeated 90/10"
    )

    print(
        "ATUE records          : "
        "1662"
    )

    print(
        "ATUE parent antibodies: "
        "277"
    )

    print(
        "Per-fold train/valid  : "
        "1495 / 167"
    )

    print(
        "External antibodies   : "
        "198"
    )

    print(
        "External CDR records  : "
        "1188"
    )

    if existing_verification is not None:

        print(
            "Existing split match  : "
            "10/10 PASS"
        )

    print(
        "External germline     : "
        "NOT REQUIRED"
    )

    print(
        "Baselines ready for   : "
        "ESM2 / AntiBERTy / AbLang"
    )

    print(
        f"Output                : "
        f"{out_dir}"
    )

    print(
        "=" * 108
    )


if __name__ == "__main__":
    main()