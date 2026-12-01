#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Task4 Independent Evaluation Dataset Builder v1
================================================

Purpose
-------
Construct a subject-level train/validation/independent-test split
for Task4, while preserving the original ATUE/EATLM benchmark split
for Sections 3.2--3.4.

Terminology
-----------
Subject:
    Biological individual. Internally identified by (Author, Subject)
    to avoid collisions of Subject IDs across studies.

Profile:
    One Run / repertoire profile.

Sequence:
    One antibody heavy-chain sequence.

Protocol
--------
1. Load Sars.germline.jsonl.
2. Collapse metadata at Run/profile level.
3. Collapse profiles at subject level.
4. Stratified subject-level split:
       train : validation : test = 70 : 10 : 20
   with random seed 42.
5. Assign all profiles from the same subject to the same subset.
6. Remove exact sequence overlap across:
       train -> validation
       train + validation -> test
7. Optionally run CD-HIT-2D at 95% sequence identity:
       train vs validation
       train + filtered validation vs test
8. Export final train/val/test JSONL files and frozen manifest.

Important
---------
The test set must NOT be used for:
- hyperparameter tuning
- retrieval-K selection
- fusion-weight selection
- threshold selection
- checkpoint selection

The original EATLM benchmark split remains unchanged and is used
only for benchmark-comparable experiments in Sections 3.2--3.4.
"""

import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path



# =============================================================================
# Defaults
# =============================================================================

DEFAULT_INPUT = (
    "/HARD-DRIVE/GPJ/drugDiscovery/sars/"
    "scripts/datas/Sars.germline.jsonl"
)

DEFAULT_OUTDIR = (
    "/HARD-DRIVE/GPJ/drugDiscovery/sars/"
    "datas/task4_independent_v1"
)

DEFAULT_SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.10
TEST_RATIO = 0.20

HOMOLOGY_CUTOFF = 0.95


# =============================================================================
# Utilities
# =============================================================================

def normalize_label(disease):
    """Map original Task4 labels to binary values."""

    if disease is None:
        return 0

    s = str(disease).strip().upper()

    if s in {"NONE", "HEALTHY", "CONTROL", ""}:
        return 0

    if "SARS" in s or "COVID" in s:
        return 1

    raise ValueError(f"Unknown Disease label: {disease!r}")


def label_name(y):
    return "SARS-COV-2" if int(y) == 1 else "None"


def subject_key(record):
    """
    Subject IDs may not be globally unique across studies.
    Therefore use Author + Subject as the subject-level identifier.
    """
    author = str(record.get("Author", "")).strip()
    subject = str(record.get("Subject", "")).strip()

    if not author:
        raise ValueError("Missing Author")
    if not subject:
        raise ValueError("Missing Subject")

    return f"{author} || {subject}"


def normalize_sequence(seq):
    """
    Sequence used only for overlap / homology checking.

    Original JSONL sequence is NOT modified for model input.

    Remove:
      - alignment gaps '-'
      - dots
      - whitespace

    Keep standard amino-acid letters and X.
    """

    if seq is None:
        return ""

    seq = str(seq).upper()
    seq = re.sub(r"[\s\-.]", "", seq)

    # Keep alphabetic AA symbols only.
    seq = re.sub(r"[^A-Z]", "", seq)

    return seq


def sequence_hash(seq):
    seq = normalize_sequence(seq)
    return hashlib.sha256(seq.encode("utf-8")).hexdigest()


def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def read_jsonl(path):
    records = []

    with open(path, "r") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()

            if not line:
                continue

            try:
                x = json.loads(line)
            except Exception as e:
                raise RuntimeError(
                    f"Invalid JSON at line {line_no}"
                ) from e

            required = [
                "Run",
                "Author",
                "Subject",
                "Disease",
                "sequence",
            ]

            for k in required:
                if k not in x:
                    raise ValueError(
                        f"Missing field {k!r} at line {line_no}"
                    )

            x["_subject_key"] = subject_key(x)
            x["_label"] = normalize_label(x["Disease"])
            x["_norm_seq"] = normalize_sequence(x["sequence"])

            if not x["_norm_seq"]:
                raise ValueError(
                    f"Empty normalized sequence at line {line_no}"
                )

            records.append(x)

    return records


# =============================================================================
# Dataset summary
# =============================================================================

def build_profiles(records):
    """
    Collapse sequence records into one metadata row per Run/profile.
    """

    profiles = {}

    for x in records:
        run = x["Run"]

        meta = {
            "Run": run,
            "Author": x.get("Author"),
            "Subject": x.get("Subject"),
            "subject_key": x["_subject_key"],
            "Disease": x.get("Disease"),
            "label": x["_label"],
            "BSource": x.get("BSource"),
            "BType": x.get("BType"),
            "Longitudinal": x.get("Longitudinal"),
            "Vaccine": x.get("Vaccine"),
            "Age": x.get("Age"),
            "Chain": x.get("Chain"),
            "Isotype": x.get("Isotype"),
            "Unique sequences": x.get("Unique sequences"),
            "Total sequences": x.get("Total sequences"),
            "n_jsonl_sequences": 0,
        }

        if run not in profiles:
            profiles[run] = meta

        else:
            # Metadata must be consistent within one profile.
            for k in [
                "Author",
                "Subject",
                "subject_key",
                "Disease",
                "label",
            ]:
                if profiles[run][k] != meta[k]:
                    raise RuntimeError(
                        f"Inconsistent profile metadata:\n"
                        f"Run={run}\n"
                        f"Field={k}\n"
                        f"{profiles[run][k]!r} != {meta[k]!r}"
                    )

        profiles[run]["n_jsonl_sequences"] += 1

    return profiles


def build_subjects(profiles):
    """
    Collapse Runs/profiles into unique subjects.
    """

    subjects = {}

    for run, p in profiles.items():
        sk = p["subject_key"]

        if sk not in subjects:
            subjects[sk] = {
                "subject_key": sk,
                "Author": p["Author"],
                "Subject": p["Subject"],
                "Disease": p["Disease"],
                "label": p["label"],
                "Runs": [],
            }

        else:
            if subjects[sk]["label"] != p["label"]:
                raise RuntimeError(
                    f"Conflicting disease labels within subject:\n{sk}"
                )

        subjects[sk]["Runs"].append(run)

    return subjects


def print_master_summary(records, profiles, subjects):
    print("=" * 100)
    print("TASK4 INDEPENDENT DATASET — MASTER DATA")
    print("=" * 100)

    print(f"Sequences : {len(records)}")
    print(f"Profiles  : {len(profiles)}")
    print(f"Subjects  : {len(subjects)}")

    profile_labels = Counter(
        p["label"] for p in profiles.values()
    )

    subject_labels = Counter(
        s["label"] for s in subjects.values()
    )

    print("\nProfile-level distribution")
    print(f"  Healthy     : {profile_labels[0]}")
    print(f"  SARS-COV-2  : {profile_labels[1]}")

    print("\nSubject-level distribution")
    print(f"  Healthy     : {subject_labels[0]}")
    print(f"  SARS-COV-2  : {subject_labels[1]}")

    print("\nProfiles per subject")

    n_runs = [
        len(s["Runs"])
        for s in subjects.values()
    ]

    print(f"  min    : {min(n_runs)}")
    print(f"  median : {sorted(n_runs)[len(n_runs)//2]}")
    print(f"  max    : {max(n_runs)}")


# =============================================================================
# Subject-level split
# =============================================================================
def _allocate_stratified_counts(class_sizes, target_total):
    """
    Allocate exactly target_total samples across classes while
    approximately preserving the original class proportions.

    Uses the largest-remainder method and is fully deterministic.
    """
    import math

    total = sum(class_sizes.values())

    if target_total < 0 or target_total > total:
        raise ValueError(
            f"Invalid target_total={target_total} for total={total}"
        )

    raw = {
        label: target_total * n / total
        for label, n in class_sizes.items()
    }

    allocated = {
        label: int(math.floor(raw[label]))
        for label in class_sizes
    }

    remaining = target_total - sum(allocated.values())

    # Largest fractional remainder gets the next sample.
    order = sorted(
        class_sizes.keys(),
        key=lambda label: (
            -(raw[label] - allocated[label]),
            label,
        ),
    )

    for label in order:
        if remaining <= 0:
            break

        if allocated[label] < class_sizes[label]:
            allocated[label] += 1
            remaining -= 1

    if sum(allocated.values()) != target_total:
        raise RuntimeError(
            "Failed to allocate exact stratified counts."
        )

    return allocated


def _stratified_take(keys, subjects, n_take, rng):
    """
    Select exactly n_take subjects while approximately preserving
    Disease class proportions.

    Returns:
        selected_keys
        remaining_keys
    """

    by_class = defaultdict(list)

    for key in keys:
        label = subjects[key]["label"]
        by_class[label].append(key)

    # Stable order before seeded shuffle ensures reproducibility.
    for label in by_class:
        by_class[label] = sorted(by_class[label])
        rng.shuffle(by_class[label])

    class_sizes = {
        label: len(items)
        for label, items in by_class.items()
    }

    allocation = _allocate_stratified_counts(
        class_sizes,
        n_take,
    )

    selected = []
    remaining = []

    for label in sorted(by_class):
        items = by_class[label]
        k = allocation[label]

        selected.extend(items[:k])
        remaining.extend(items[k:])

    # Shuffle output order only for cleanliness; membership is fixed.
    rng.shuffle(selected)
    rng.shuffle(remaining)

    return selected, remaining


def make_subject_split(subjects, seed):
    """
    Fixed subject-level stratified 70/10/20 split.

    All profiles belonging to the same subject remain in the
    same subset.

    For 115 subjects:
        train = 80
        val   = 12
        test  = 23

    No scikit-learn dependency.
    """

    rng = random.Random(seed)

    all_keys = sorted(subjects.keys())
    n_total = len(all_keys)

    n_test = int(round(n_total * TEST_RATIO))
    n_val = int(round(n_total * VAL_RATIO))
    n_train = n_total - n_test - n_val

    if min(n_train, n_val, n_test) <= 0:
        raise RuntimeError(
            f"Invalid split sizes: "
            f"train={n_train}, val={n_val}, test={n_test}"
        )

    # ---------------------------------------------------------
    # First hold out the independent test subjects.
    # ---------------------------------------------------------

    test_keys, trainval_keys = _stratified_take(
        all_keys,
        subjects,
        n_test,
        rng,
    )

    # ---------------------------------------------------------
    # Then hold out validation subjects from development data.
    # ---------------------------------------------------------

    val_keys, train_keys = _stratified_take(
        trainval_keys,
        subjects,
        n_val,
        rng,
    )

    assert len(train_keys) == n_train
    assert len(val_keys) == n_val
    assert len(test_keys) == n_test

    split_map = {}

    for key in train_keys:
        split_map[key] = "train"

    for key in val_keys:
        split_map[key] = "val"

    for key in test_keys:
        split_map[key] = "test"

    if len(split_map) != n_total:
        raise RuntimeError(
            "Subject split does not cover all subjects."
        )

    # ---------------------------------------------------------
    # Final subject-level leakage audit.
    # ---------------------------------------------------------

    train_set = set(train_keys)
    val_set = set(val_keys)
    test_set = set(test_keys)

    assert not (train_set & val_set)
    assert not (train_set & test_set)
    assert not (val_set & test_set)

    print("\nRequested subject split:")
    print(
        f"  train={n_train} "
        f"({n_train / n_total:.1%})"
    )
    print(
        f"  val  ={n_val} "
        f"({n_val / n_total:.1%})"
    )
    print(
        f"  test ={n_test} "
        f"({n_test / n_total:.1%})"
    )

    return split_map

def audit_subject_split(subjects, split_map):
    sets = {
        "train": set(),
        "val": set(),
        "test": set(),
    }

    for sk, split in split_map.items():
        sets[split].add(sk)

    assert not (sets["train"] & sets["val"])
    assert not (sets["train"] & sets["test"])
    assert not (sets["val"] & sets["test"])

    print("\n" + "=" * 100)
    print("SUBJECT-LEVEL SPLIT")
    print("=" * 100)

    for split in ["train", "val", "test"]:
        ks = sorted(sets[split])

        labels = Counter(
            subjects[k]["label"]
            for k in ks
        )

        print(
            f"{split.upper():5s}: "
            f"subjects={len(ks):3d} | "
            f"healthy={labels[0]:3d} | "
            f"covid={labels[1]:3d}"
        )

    print("\nSubject overlap")
    print(
        "  train ∩ val  :",
        len(sets["train"] & sets["val"])
    )
    print(
        "  train ∩ test :",
        len(sets["train"] & sets["test"])
    )
    print(
        "  val ∩ test   :",
        len(sets["val"] & sets["test"])
    )

    return sets


# =============================================================================
# Expand split to profiles / sequences
# =============================================================================

def assign_profiles(profiles, split_map):
    profile_split = {}

    for run, p in profiles.items():
        sk = p["subject_key"]

        if sk not in split_map:
            raise RuntimeError(
                f"Subject not found in split map: {sk}"
            )

        profile_split[run] = split_map[sk]

    return profile_split


def assign_records(records, profile_split):
    out = {
        "train": [],
        "val": [],
        "test": [],
    }

    for x in records:
        run = x["Run"]

        if run not in profile_split:
            raise RuntimeError(
                f"Run missing from profile split: {run}"
            )

        split = profile_split[run]
        out[split].append(x)

    return out


# =============================================================================
# Exact overlap filtering
# =============================================================================

def filter_exact_overlap(reference_records, query_records):
    """
    Keep all reference sequences.

    Remove a query record if its normalized AA sequence occurs
    anywhere in reference_records.

    This does NOT globally deduplicate within query.
    """

    reference_set = {
        x["_norm_seq"]
        for x in reference_records
    }

    kept = []
    removed = []

    for x in query_records:
        if x["_norm_seq"] in reference_set:
            removed.append(x)
        else:
            kept.append(x)

    return kept, removed


def apply_exact_overlap_filter(split_records):
    """
    Sequentially enforce:

      train vs val      : exact overlap = 0
      train+val vs test : exact overlap = 0
    """

    train = split_records["train"]

    val_before = split_records["val"]

    val_after, val_removed = filter_exact_overlap(
        train,
        val_before,
    )

    test_before = split_records["test"]

    reference_for_test = train + val_after

    test_after, test_removed = filter_exact_overlap(
        reference_for_test,
        test_before,
    )

    filtered = {
        "train": train,
        "val": val_after,
        "test": test_after,
    }

    audit = {
        "val_removed_exact": len(val_removed),
        "test_removed_exact": len(test_removed),
        "val_before": len(val_before),
        "val_after": len(val_after),
        "test_before": len(test_before),
        "test_after": len(test_after),
    }

    return filtered, audit, val_removed, test_removed


# =============================================================================
# FASTA / CD-HIT
# =============================================================================

def write_fasta(records, path, prefix):
    """
    FASTA IDs are stable within this generated dataset.

    Returns:
        fasta_id -> record index
    """

    id_to_idx = {}

    with open(path, "w") as f:
        for i, x in enumerate(records):
            fasta_id = f"{prefix}_{i:08d}"
            id_to_idx[fasta_id] = i

            f.write(f">{fasta_id}\n")
            f.write(x["_norm_seq"] + "\n")

    return id_to_idx


def read_fasta_ids(path):
    ids = []

    with open(path, "r") as f:
        for line in f:
            if line.startswith(">"):
                ids.append(
                    line[1:].strip().split()[0]
                )

    return ids


def run_cdhit_2d(
    reference_fasta,
    query_fasta,
    output_fasta,
    cutoff=0.95,
    threads=0,
):
    """
    CD-HIT-2D keeps query sequences that are NOT sufficiently similar
    to sequences in the reference database.
    """

    exe = shutil.which("cd-hit-2d")

    if exe is None:
        raise FileNotFoundError(
            "cd-hit-2d was not found in PATH."
        )

    # CD-HIT recommended word length for >= 0.9 identity.
    word_length = 5

    cmd = [
        exe,
        "-i", str(reference_fasta),
        "-i2", str(query_fasta),
        "-o", str(output_fasta),
        "-c", str(cutoff),
        "-n", str(word_length),
        "-T", str(threads),
        "-M", "0",
        "-d", "0",
    ]

    print("\nRunning:")
    print(" ".join(cmd))

    subprocess.run(
        cmd,
        check=True,
    )


def filter_records_by_cdhit_output(
    records,
    id_to_idx,
    output_fasta,
):
    kept_ids = set(
        read_fasta_ids(output_fasta)
    )

    kept = []
    removed = []

    for fasta_id, idx in id_to_idx.items():
        record = records[idx]

        if fasta_id in kept_ids:
            kept.append(record)
        else:
            removed.append(record)

    return kept, removed


def apply_homology_filter(
    records,
    workdir,
    cutoff=0.95,
):
    """
    Strong three-way separation:

      train vs val
      train + filtered-val vs test

    Therefore test is also filtered against validation.
    """

    homology_dir = ensure_dir(
        workdir / "homology"
    )

    train = records["train"]
    val = records["val"]
    test = records["test"]

    # -------------------------------------------------------------------------
    # Train vs validation
    # -------------------------------------------------------------------------

    train_fa = homology_dir / "train.fasta"
    val_fa = homology_dir / "val_before95.fasta"
    val_out = homology_dir / "val_after95.fasta"

    write_fasta(
        train,
        train_fa,
        "train",
    )

    val_map = write_fasta(
        val,
        val_fa,
        "val",
    )

    run_cdhit_2d(
        train_fa,
        val_fa,
        val_out,
        cutoff=cutoff,
    )

    val_filtered, val_removed = (
        filter_records_by_cdhit_output(
            val,
            val_map,
            val_out,
        )
    )

    # -------------------------------------------------------------------------
    # Train + filtered validation vs test
    # -------------------------------------------------------------------------

    trainval = train + val_filtered

    trainval_fa = (
        homology_dir /
        "train_plus_val.fasta"
    )

    test_fa = (
        homology_dir /
        "test_before95.fasta"
    )

    test_out = (
        homology_dir /
        "test_after95.fasta"
    )

    write_fasta(
        trainval,
        trainval_fa,
        "trainval",
    )

    test_map = write_fasta(
        test,
        test_fa,
        "test",
    )

    run_cdhit_2d(
        trainval_fa,
        test_fa,
        test_out,
        cutoff=cutoff,
    )

    test_filtered, test_removed = (
        filter_records_by_cdhit_output(
            test,
            test_map,
            test_out,
        )
    )

    filtered = {
        "train": train,
        "val": val_filtered,
        "test": test_filtered,
    }

    audit = {
        "cutoff": cutoff,
        "train_sequences": len(train),
        "val_before": len(val),
        "val_removed_ge95": len(val_removed),
        "val_after": len(val_filtered),
        "test_before": len(test),
        "test_removed_ge95": len(test_removed),
        "test_after": len(test_filtered),
    }

    return filtered, audit, val_removed, test_removed


# =============================================================================
# Final audit
# =============================================================================

def sequence_set(records):
    return {
        x["_norm_seq"]
        for x in records
    }


def exact_overlap_count(a, b):
    return len(
        sequence_set(a)
        &
        sequence_set(b)
    )


def summarize_final_dataset(
    records_by_split,
    profiles,
    profile_split,
    subjects,
    split_map,
):
    result = {}

    for split in ["train", "val", "test"]:
        recs = records_by_split[split]

        runs = sorted({
            x["Run"]
            for x in recs
        })

        subject_keys = sorted({
            x["_subject_key"]
            for x in recs
        })

        profile_labels = Counter(
            profiles[r]["label"]
            for r in runs
        )

        subject_labels = Counter(
            subjects[s]["label"]
            for s in subject_keys
        )

        per_run = Counter(
            x["Run"]
            for x in recs
        )

        result[split] = {
            "subjects": len(subject_keys),
            "subject_healthy": subject_labels[0],
            "subject_covid": subject_labels[1],
            "profiles": len(runs),
            "profile_healthy": profile_labels[0],
            "profile_covid": profile_labels[1],
            "sequences": len(recs),
            "min_sequences_per_profile":
                min(per_run.values()) if per_run else 0,
            "max_sequences_per_profile":
                max(per_run.values()) if per_run else 0,
        }

    result["exact_overlap"] = {
        "train_val": exact_overlap_count(
            records_by_split["train"],
            records_by_split["val"],
        ),
        "train_test": exact_overlap_count(
            records_by_split["train"],
            records_by_split["test"],
        ),
        "val_test": exact_overlap_count(
            records_by_split["val"],
            records_by_split["test"],
        ),
    }

    return result


def print_final_summary(summary):
    print("\n" + "=" * 100)
    print("FINAL TASK4 INDEPENDENT DATASET")
    print("=" * 100)

    for split in ["train", "val", "test"]:
        s = summary[split]

        print(f"\n{split.upper()}")
        print(
            f"  Subjects  : {s['subjects']} "
            f"(Healthy={s['subject_healthy']}, "
            f"COVID={s['subject_covid']})"
        )
        print(
            f"  Profiles  : {s['profiles']} "
            f"(Healthy={s['profile_healthy']}, "
            f"COVID={s['profile_covid']})"
        )
        print(
            f"  Sequences : {s['sequences']}"
        )
        print(
            "  Sequences/profile: "
            f"min={s['min_sequences_per_profile']}, "
            f"max={s['max_sequences_per_profile']}"
        )

    print("\nExact sequence overlap")
    print(
        "  train-val  :",
        summary["exact_overlap"]["train_val"]
    )
    print(
        "  train-test :",
        summary["exact_overlap"]["train_test"]
    )
    print(
        "  val-test   :",
        summary["exact_overlap"]["val_test"]
    )


# =============================================================================
# Output
# =============================================================================

def clean_record_for_output(x):
    """
    Remove internal helper fields before saving JSONL.
    """

    y = dict(x)

    for k in [
        "_subject_key",
        "_label",
        "_norm_seq",
    ]:
        y.pop(k, None)

    return y


def write_jsonl(records, path):
    with open(path, "w") as f:
        for x in records:
            y = clean_record_for_output(x)
            f.write(
                json.dumps(
                    y,
                    ensure_ascii=False,
                )
                + "\n"
            )


def write_subject_manifest(
    subjects,
    split_map,
    path,
):
    fields = [
        "split",
        "Author",
        "Subject",
        "subject_key",
        "Disease",
        "label",
        "n_profiles",
        "Runs",
    ]

    with open(path, "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        w.writeheader()

        rows = []

        for sk, s in subjects.items():
            rows.append(
                {
                    "split": split_map[sk],
                    "Author": s["Author"],
                    "Subject": s["Subject"],
                    "subject_key": sk,
                    "Disease": s["Disease"],
                    "label": s["label"],
                    "n_profiles": len(s["Runs"]),
                    "Runs": ";".join(
                        sorted(s["Runs"])
                    ),
                }
            )

        rows.sort(
            key=lambda x: (
                x["split"],
                x["label"],
                x["Author"],
                x["Subject"],
            )
        )

        for row in rows:
            w.writerow(row)


def write_profile_manifest(
    profiles,
    profile_split,
    final_records,
    path,
):
    final_counts = {
        split: Counter(
            x["Run"]
            for x in recs
        )
        for split, recs
        in final_records.items()
    }

    fields = [
        "split",
        "Run",
        "Author",
        "Subject",
        "subject_key",
        "Disease",
        "label",
        "BSource",
        "BType",
        "Longitudinal",
        "Vaccine",
        "Age",
        "Chain",
        "Isotype",
        "n_original_sequences",
        "n_final_sequences",
    ]

    rows = []

    for run, p in profiles.items():
        split = profile_split[run]

        rows.append(
            {
                "split": split,
                "Run": run,
                "Author": p["Author"],
                "Subject": p["Subject"],
                "subject_key": p["subject_key"],
                "Disease": p["Disease"],
                "label": p["label"],
                "BSource": p["BSource"],
                "BType": p["BType"],
                "Longitudinal": p["Longitudinal"],
                "Vaccine": p["Vaccine"],
                "Age": p["Age"],
                "Chain": p["Chain"],
                "Isotype": p["Isotype"],
                "n_original_sequences":
                    p["n_jsonl_sequences"],
                "n_final_sequences":
                    final_counts[split].get(run, 0),
            }
        )

    rows.sort(
        key=lambda x: (
            x["split"],
            x["label"],
            x["Run"],
        )
    )

    with open(path, "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=fields,
        )
        w.writeheader()

        for row in rows:
            w.writerow(row)


def write_subject_lists(
    subjects,
    split_map,
    outdir,
):
    for split in ["train", "val", "test"]:
        path = (
            outdir /
            f"{split}_subjects.txt"
        )

        with open(path, "w") as f:
            keys = sorted(
                k
                for k, s
                in split_map.items()
                if s == split
            )

            for k in keys:
                f.write(k + "\n")


def write_profile_lists(
    profiles,
    profile_split,
    outdir,
):
    for split in ["train", "val", "test"]:
        path = (
            outdir /
            f"{split}_profiles.txt"
        )

        runs = sorted(
            r
            for r, s
            in profile_split.items()
            if s == split
        )

        with open(path, "w") as f:
            for r in runs:
                f.write(r + "\n")


# =============================================================================
# Removed-sequence logs
# =============================================================================

def write_removed_records(records, path, reason):
    fields = [
        "reason",
        "Run",
        "Author",
        "Subject",
        "Disease",
        "sequence",
    ]

    with open(path, "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        w.writeheader()

        for x in records:
            w.writerow(
                {
                    "reason": reason,
                    "Run": x.get("Run"),
                    "Author": x.get("Author"),
                    "Subject": x.get("Subject"),
                    "Disease": x.get("Disease"),
                    "sequence": x.get("sequence"),
                }
            )


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT,
    )

    parser.add_argument(
        "--outdir",
        default=DEFAULT_OUTDIR,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
    )

    parser.add_argument(
        "--run-cdhit",
        action="store_true",
        help=(
            "Run CD-HIT-2D 95%% homology filtering. "
            "Requires cd-hit-2d in PATH."
        ),
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help=(
            "CD-HIT threads. "
            "0 means all available CPUs."
        ),
    )

    args = parser.parse_args()

    random.seed(args.seed)

    input_path = Path(args.input)
    outdir = ensure_dir(args.outdir)

    print("=" * 100)
    print("TASK4 INDEPENDENT EVALUATION DATASET BUILDER v1")
    print("=" * 100)

    print(f"Input : {input_path}")
    print(f"Output: {outdir}")
    print(f"Seed  : {args.seed}")
    print(
        f"Split : "
        f"{TRAIN_RATIO:.0%}/"
        f"{VAL_RATIO:.0%}/"
        f"{TEST_RATIO:.0%}"
    )

    # -------------------------------------------------------------------------
    # Load
    # -------------------------------------------------------------------------

    records = read_jsonl(input_path)

    profiles = build_profiles(records)

    subjects = build_subjects(profiles)

    print_master_summary(
        records,
        profiles,
        subjects,
    )

    # -------------------------------------------------------------------------
    # Subject-level split
    # -------------------------------------------------------------------------

    split_map = make_subject_split(
        subjects,
        args.seed,
    )

    audit_subject_split(
        subjects,
        split_map,
    )

    profile_split = assign_profiles(
        profiles,
        split_map,
    )

    split_records = assign_records(
        records,
        profile_split,
    )

    # -------------------------------------------------------------------------
    # Exact overlap filtering
    # -------------------------------------------------------------------------

    (
        split_records_exact,
        exact_audit,
        val_exact_removed,
        test_exact_removed,
    ) = apply_exact_overlap_filter(
        split_records
    )

    print("\n" + "=" * 100)
    print("EXACT-SEQUENCE FILTER")
    print("=" * 100)

    print(
        f"Validation removed : "
        f"{exact_audit['val_removed_exact']}"
    )

    print(
        f"Test removed       : "
        f"{exact_audit['test_removed_exact']}"
    )

    # Save logs.
    audit_dir = ensure_dir(
        outdir / "audit"
    )

    write_removed_records(
        val_exact_removed,
        audit_dir /
        "val_removed_exact.csv",
        "exact_overlap_with_train",
    )

    write_removed_records(
        test_exact_removed,
        audit_dir /
        "test_removed_exact.csv",
        "exact_overlap_with_train_or_val",
    )

    # -------------------------------------------------------------------------
    # Homology filtering
    # -------------------------------------------------------------------------

    homology_audit = {
        "performed": False,
        "cutoff": HOMOLOGY_CUTOFF,
    }

    final_records = split_records_exact

    if args.run_cdhit:

        print("\n" + "=" * 100)
        print("95% SEQUENCE-IDENTITY FILTER")
        print("=" * 100)

        if shutil.which("cd-hit-2d") is None:
            raise RuntimeError(
                "\n--run-cdhit was requested, "
                "but cd-hit-2d is not available in PATH.\n"
                "Install CD-HIT or rerun without --run-cdhit."
            )

        (
            final_records,
            homology_audit_core,
            val_homology_removed,
            test_homology_removed,
        ) = apply_homology_filter(
            split_records_exact,
            outdir,
            cutoff=HOMOLOGY_CUTOFF,
        )

        homology_audit = {
            "performed": True,
            **homology_audit_core,
        }

        write_removed_records(
            val_homology_removed,
            audit_dir /
            "val_removed_ge95.csv",
            ">=95%_identity_with_train",
        )

        write_removed_records(
            test_homology_removed,
            audit_dir /
            "test_removed_ge95.csv",
            ">=95%_identity_with_train_or_val",
        )

    else:

        # Still export FASTA files so the homology audit
        # can be run separately if desired.
        homology_dir = ensure_dir(
            outdir / "homology"
        )

        write_fasta(
            split_records_exact["train"],
            homology_dir / "train.fasta",
            "train",
        )

        write_fasta(
            split_records_exact["val"],
            homology_dir / "val.fasta",
            "val",
        )

        write_fasta(
            split_records_exact["test"],
            homology_dir / "test.fasta",
            "test",
        )

        print("\n95% homology filtering was NOT run.")
        print(
            "FASTA files were prepared under:"
        )
        print(
            f"  {homology_dir}"
        )

    # -------------------------------------------------------------------------
    # Final audit
    # -------------------------------------------------------------------------

    summary = summarize_final_dataset(
        final_records,
        profiles,
        profile_split,
        subjects,
        split_map,
    )

    print_final_summary(summary)

    # Exact overlaps MUST be zero now.
    exact_final = summary["exact_overlap"]

    if any(
        exact_final[k] != 0
        for k in [
            "train_val",
            "train_test",
            "val_test",
        ]
    ):
        raise RuntimeError(
            "Final exact-sequence overlap is not zero."
        )

    # -------------------------------------------------------------------------
    # Save datasets
    # -------------------------------------------------------------------------

    for split in [
        "train",
        "val",
        "test",
    ]:
        write_jsonl(
            final_records[split],
            outdir /
            f"{split}.jsonl",
        )

    write_subject_manifest(
        subjects,
        split_map,
        outdir /
        "subject_split_manifest.csv",
    )

    write_profile_manifest(
        profiles,
        profile_split,
        final_records,
        outdir /
        "profile_split_manifest.csv",
    )

    write_subject_lists(
        subjects,
        split_map,
        outdir,
    )

    write_profile_lists(
        profiles,
        profile_split,
        outdir,
    )

    # -------------------------------------------------------------------------
    # Save audits
    # -------------------------------------------------------------------------

    write_json(
        audit_dir /
        "exact_overlap_audit.json",
        exact_audit,
    )

    write_json(
        audit_dir /
        "homology_audit.json",
        homology_audit,
    )

    write_json(
        audit_dir /
        "final_dataset_summary.json",
        summary,
    )

    # -------------------------------------------------------------------------
    # Frozen manifest
    # -------------------------------------------------------------------------

    frozen = bool(
        homology_audit.get(
            "performed",
            False,
        )
    )

    manifest = {
        "experiment":
            "task4_independent_evaluation_v1",

        "source_file":
            str(input_path),

        "split_unit":
            "subject",

        "subject_identifier":
            "Author + Subject",

        "profile_identifier":
            "Run",

        "prediction_levels": [
            "sequence-level",
            "individual-level",
        ],

        "split_ratio": {
            "train": TRAIN_RATIO,
            "validation": VAL_RATIO,
            "test": TEST_RATIO,
        },

        "split_seed":
            args.seed,

        "stratification":
            "Disease",

        "exact_sequence_overlap_control":
            True,

        "homology_identity_cutoff":
            HOMOLOGY_CUTOFF,

        "homology_filter_performed":
            homology_audit.get(
                "performed",
                False,
            ),

        "development_policy": {
            "train":
                "model training and retrieval memory",
            "validation":
                "checkpoint/threshold selection only",
            "test":
                "final independent evaluation only",
        },

        "test_set_used_for_model_selection":
            False,

        "dataset_summary":
            summary,

        "status":
            (
                "FROZEN_READY"
                if frozen
                else
                "PREPARED_AWAITING_95PCT_HOMOLOGY_FILTER"
            ),
    }

    write_json(
        outdir /
        "frozen_manifest.json",
        manifest,
    )

    # -------------------------------------------------------------------------
    # Final message
    # -------------------------------------------------------------------------

    print("\n" + "=" * 100)

    if frozen:
        print(
            "STATUS: FROZEN_READY"
        )
        print(
            "Subject split + exact-overlap control "
            "+ 95% homology filtering completed."
        )
    else:
        print(
            "STATUS: PREPARED — NOT YET FROZEN"
        )
        print(
            "Subject split and exact-overlap control completed."
        )
        print(
            "Run again with --run-cdhit before final freezing."
        )

    print("=" * 100)

    print("\nFiles:")
    print(
        f"  {outdir / 'train.jsonl'}"
    )
    print(
        f"  {outdir / 'val.jsonl'}"
    )
    print(
        f"  {outdir / 'test.jsonl'}"
    )
    print(
        f"  {outdir / 'subject_split_manifest.csv'}"
    )
    print(
        f"  {outdir / 'profile_split_manifest.csv'}"
    )
    print(
        f"  {outdir / 'frozen_manifest.json'}"
    )


if __name__ == "__main__":
    main()