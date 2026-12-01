#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert the frozen homology-controlled external paratope set into the
HuggingFace Dataset format used by the evaluation pipeline.
"""
import argparse
import copy
import json
from pathlib import Path

from datasets import Dataset, DatasetDict, load_from_disk


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--external_jsonl",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/results/"
            "paratope_paraem_external_atue95/"
            "paraem_external_atue95_filtered.jsonl"
        ),
    )

    p.add_argument(
        "--source_data_base",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/QAs/"
            "stage2_sft_paratope_10holdout_seed888_clean"
        ),
    )

    p.add_argument(
        "--out_base",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/QAs/"
            "stage2_sft_paratope_paraem_external_final"
        ),
    )

    return p.parse_args()


def load_external(path):
    rows = []

    with open(path) as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            x = json.loads(line)

            rows.append(x)

    if len(rows) != 1188:
        print(
            f"[WARN] expected 1188 external CDRs, "
            f"found {len(rows)}"
        )

    return rows


def candidate_field(columns, names):
    for name in names:
        if name in columns:
            return name

    return None


def main():
    args = parse_args()

    source_base = Path(
        args.source_data_base
    )

    out_base = Path(
        args.out_base
    )

    out_base.mkdir(
        parents=True,
        exist_ok=True,
    )

    external = load_external(
        args.external_jsonl
    )

    # --------------------------------------------------
    # Inspect existing schema from fold 0
    # --------------------------------------------------

    fold0 = load_from_disk(
        str(
            source_base
            / "fold_0"
        )
    )

    if "test" not in fold0:
        raise RuntimeError(
            "fold_0 has no test split"
        )

    test0 = fold0["test"]

    print(
        "[SOURCE COLUMNS]",
        test0.column_names,
    )

    print(
        "[SOURCE FEATURES]",
        test0.features,
    )

    if len(test0) == 0:
        raise RuntimeError(
            "source test split is empty"
        )

    template = test0[0]

    columns = set(
        test0.column_names
    )

    # --------------------------------------------------
    # Detect important fields
    # --------------------------------------------------

    seq_field = candidate_field(
        columns,
        [
            "sequence",
            "seq",
            "cdrs",
            "cdr_sequence",
        ],
    )

    label_field = candidate_field(
        columns,
        [
            "label",
            "labels",
        ],
    )

    answer_field = candidate_field(
        columns,
        [
            "answer",
            "response",
            "target",
        ],
    )

    id_field = candidate_field(
        columns,
        [
            "sample_id",
            "id",
            "idx",
        ],
    )

    if seq_field is None:
        raise RuntimeError(
            f"Could not identify sequence field "
            f"from {sorted(columns)}"
        )

    if label_field is None:
        raise RuntimeError(
            f"Could not identify label field "
            f"from {sorted(columns)}"
        )

    print(
        f"[MAPPING] sequence -> {seq_field}"
    )

    print(
        f"[MAPPING] label    -> {label_field}"
    )

    print(
        f"[MAPPING] answer   -> {answer_field}"
    )

    print(
        f"[MAPPING] id       -> {id_field}"
    )

    # --------------------------------------------------
    # Construct external rows using source test template.
    #
    # This preserves all prompt/task metadata expected by
    # the existing inference code.
    # --------------------------------------------------

    new_rows = []

    for i, ext in enumerate(
        external
    ):
        row = copy.deepcopy(
            template
        )

        sequence = str(
            ext["sequence"]
        )

        labels = [
            int(x)
            for x in ext["label"]
        ]

        if len(sequence) != len(labels):
            raise RuntimeError(
                f"External row {i}: "
                f"sequence length {len(sequence)} "
                f"!= label length {len(labels)}"
            )

        # Main model fields
        row[seq_field] = sequence
        row[label_field] = labels

        if answer_field is not None:
            old_answer = row[
                answer_field
            ]

            # Most current paratope QAs use binary string
            # e.g. "001010".
            if isinstance(
                old_answer,
                str,
            ):
                row[
                    answer_field
                ] = "".join(
                    str(x)
                    for x in labels
                )

            else:
                row[
                    answer_field
                ] = labels

        if id_field is not None:
            old_id = row[
                id_field
            ]

            if isinstance(
                old_id,
                int,
            ):
                row[
                    id_field
                ] = (
                    30_000_000
                    + i
                )

            else:
                row[
                    id_field
                ] = (
                    f"PARAEM_EXT_"
                    f"{i:06d}"
                )

        # --------------------------------------------------
        # Replace optional fields when present.
        # --------------------------------------------------

        optional_updates = {
            "cdrs":
                sequence,

            "cdr":
                sequence,

            "cdr_sequence":
                sequence,

            "cdr_type":
                ext.get(
                    "cdr_type"
                ),

            "parent_id":
                ext.get(
                    "parent_id"
                ),

            "pdb_id":
                ext.get(
                    "parent_id"
                ),

            "sabdab_instance_id":
                ext.get(
                    "sabdab_instance_id"
                ),
        }

        for field, value in (
            optional_updates.items()
        ):
            if (
                field in row
                and value is not None
            ):
                row[field] = value

        # --------------------------------------------------
        # If source dataset contains feature matrices from
        # old preprocessing, they must NOT be copied from the
        # template because that would leak an unrelated sample.
        #
        # Existing Protein-LLM inference should recompute
        # embeddings/features from sequence.
        # --------------------------------------------------

        for field in (
            "feature",
            "features",
            "embedding",
            "embeddings",
        ):
            if field in row:
                raise RuntimeError(
                    f"Source dataset contains '{field}'. "
                    "Do not silently reuse template features. "
                    "External features need to be regenerated "
                    "by the existing preprocessing pipeline."
                )

        new_rows.append(
            row
        )

    # --------------------------------------------------
    # Create Dataset with same features/schema
    # --------------------------------------------------

    try:
        external_test = (
            Dataset.from_list(
                new_rows,
                features=test0.features,
            )
        )

    except Exception as e:
        print(
            "\n[ERROR] Could not cast external "
            "rows to source dataset features."
        )

        print(
            "First source row:"
        )

        print(
            json.dumps(
                template,
                indent=2,
                ensure_ascii=False,
            )[:5000]
        )

        print(
            "\nFirst external row:"
        )

        print(
            json.dumps(
                new_rows[0],
                indent=2,
                ensure_ascii=False,
            )[:5000]
        )

        raise e

    print(
        f"[EXTERNAL TEST] "
        f"rows={len(external_test)}"
    )

    # --------------------------------------------------
    # Save 10 fold-specific DatasetDicts.
    #
    # Original train/validation remain untouched.
    # Only test is replaced by the SAME frozen external set.
    # --------------------------------------------------

    for fold in range(10):

        src_path = (
            source_base
            / f"fold_{fold}"
        )

        src = load_from_disk(
            str(src_path)
        )

        splits = {}

        for name in src.keys():
            if name == "test":
                continue

            splits[name] = src[
                name
            ]

        splits["test"] = (
            external_test
        )

        dst = (
            out_base
            / f"fold_{fold}"
        )

        DatasetDict(
            splits
        ).save_to_disk(
            str(dst)
        )

        print(
            f"[SAVE] fold_{fold}: "
            f"test={len(external_test)} "
            f"-> {dst}"
        )

    # --------------------------------------------------
    # Final validation
    # --------------------------------------------------

    cdr_counts = {}

    for ext in external:
        t = ext[
            "cdr_type"
        ]

        cdr_counts[t] = (
            cdr_counts.get(
                t,
                0,
            )
            + 1
        )

    summary = {
        "external_cdrs":
            len(external),

        "cdr_counts":
            cdr_counts,

        "sequence_field":
            seq_field,

        "label_field":
            label_field,

        "answer_field":
            answer_field,

        "id_field":
            id_field,

        "source_data_base":
            str(
                source_base
            ),

        "output_base":
            str(
                out_base
            ),
    }

    with open(
        out_base
        / "external_dataset_summary.json",
        "w",
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
        )

    print(
        "\n========================================"
    )

    print(
        "EXTERNAL HF DATASET BUILD: PASS"
    )

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print(
        "========================================"
    )


if __name__ == "__main__":
    main()