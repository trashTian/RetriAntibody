#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Main B-cell RetriAntibody benchmark.

Pipeline:
    reference prediction
    -> class-conditioned CDR3 retrieval
    -> top-2 relational correction
    -> rank-3 promotion
    -> high-confidence whole-sequence memory

This script reproduces the B-cell maturation result reported in
the main benchmark of RetriAntibody.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


# =============================================================================
# Frozen constants
# =============================================================================

NUM_CLASSES = 6
K = 8

P4_SEEDS = (42, 888, 2026)

P4_SPLIT_SEED = 2026
P4_VALID_FRAC = 0.30

P43_SEED = 888
P43_VALID_FRAC = 0.10

EATLM_ACC = 0.581

ROOT = "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM"

DEFAULT_DATA_BASE = (
    f"{ROOT}/QAs/stage2_sft_bcell_10holdout_seed888_clean"
)
DEFAULT_RETAINED_BASE = (
    f"{ROOT}/analysis/bcell_highcap_retained_cache_v1"
)
DEFAULT_RETRIEVAL_BASE = (
    f"{ROOT}/analysis/bcell_cdr3_aware_retrieval_crossfold_confirmation_v1"
)
DEFAULT_OLD_TOP3_BASE = (
    f"{ROOT}/analysis/bcell_cdr3_aware_top3_pclf_v1"
)

DEFAULT_P4_SCRIPT = (
    "./train_bcell_top2_relational_reference_residual_v1.py"
)
DEFAULT_P43_DEV_SCRIPT = (
    "./train_bcell_p4_rank3_promotion_oofsafe_v1.py"
)

DEFAULT_OUTPUT = (
    f"{ROOT}/analysis/bcell_p4_p43_10fold_final_benchmark_v1"
)

LEGACY_FOLD0_P43 = (
    f"{ROOT}/analysis/bcell_p4_rank3_promotion_fold0_final_v1/"
    "final_summary.json"
)

FOLD0_OOF_REFERENCE = (
    f"{ROOT}/analysis/bcell_crossfitted_episodic_icl_v1/"
    "fold_0/episodic_context_v1.npz"
)


# =============================================================================
# CLI / common utilities
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Frozen P4-0 + P4-3 uniform 10-fold final benchmark"
    )

    p.add_argument(
        "--folds",
        default="0,1,2,3,4,5,6,7,8,9",
    )
    p.add_argument(
        "--summary_folds",
        default="0,1,2,3,4,5,6,7,8,9",
    )
    p.add_argument(
        "--summarize_only",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    p.add_argument(
        "--preflight_only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Build the repeated-holdout row-level OOF index, reconstruct Fold0 "
            "TRAIN OOF probabilities, and require exact agreement with the "
            "already-frozen Fold0 episodic_context_v1.npz. No P4/P4-3 training."
        ),
    )

    p.add_argument(
        "--data_base_dir",
        default=DEFAULT_DATA_BASE,
    )
    p.add_argument(
        "--retained_cache_base_dir",
        default=DEFAULT_RETAINED_BASE,
    )
    p.add_argument(
        "--retrieval_base_dir",
        default=DEFAULT_RETRIEVAL_BASE,
    )
    p.add_argument(
        "--old_top3_base_dir",
        default=DEFAULT_OLD_TOP3_BASE,
    )
    p.add_argument(
        "--output_base_dir",
        default=DEFAULT_OUTPUT,
    )

    p.add_argument(
        "--p4_script",
        default=DEFAULT_P4_SCRIPT,
    )
    p.add_argument(
        "--p43_dev_script",
        default=DEFAULT_P43_DEV_SCRIPT,
    )

    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--query_chunk", type=int, default=256)
    p.add_argument("--train_chunk", type=int, default=16384)

    p.add_argument(
        "--reuse_train_retrieval",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument(
        "--reuse_test_c3_retrieval",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument(
        "--overwrite_fold",
        action=argparse.BooleanOptionalAction,
        default=False,
    )

    return p.parse_args()


def parse_folds(s):
    folds = [
        int(x.strip())
        for x in str(s).split(",")
        if x.strip()
    ]

    if not folds:
        raise ValueError("No folds requested")

    if len(set(folds)) != len(folds):
        raise ValueError(
            f"Duplicate folds: {folds}"
        )

    if any(f < 0 or f > 9 for f in folds):
        raise ValueError(
            f"Folds must be in 0..9: {folds}"
        )

    return folds


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_seq(x):
    return "".join(
        str(x).strip().upper().split()
    )


def save_json(obj, path):
    def cv(x):
        if isinstance(x, dict):
            return {
                str(k): cv(v)
                for k,v in x.items()
            }

        if isinstance(x, (list,tuple)):
            return [cv(v) for v in x]

        if isinstance(x, np.ndarray):
            return x.tolist()

        if isinstance(x, np.integer):
            return int(x)

        if isinstance(x, np.floating):
            return (
                None
                if not np.isfinite(x)
                else float(x)
            )

        if isinstance(x, np.bool_):
            return bool(x)

        if isinstance(x, Path):
            return str(x)

        if (
            isinstance(x, float)
            and not math.isfinite(x)
        ):
            return None

        return x

    path = Path(path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            cv(obj),
            f,
            indent=2,
            ensure_ascii=False,
        )


def load_json(path):
    with open(
        path,
        "r",
        encoding="utf-8",
    ) as f:
        return json.load(f)


def save_csv(rows, path):
    rows = list(rows)

    path = Path(path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not rows:
        path.write_text(
            "",
            encoding="utf-8",
        )
        return

    keys = []
    seen = set()

    for row in rows:
        for k in row:
            if k not in seen:
                seen.add(k)
                keys.append(k)

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        w = csv.DictWriter(
            f,
            fieldnames=keys,
        )
        w.writeheader()
        w.writerows(rows)


def resolve_script(path):
    raw = Path(path).expanduser()

    if raw.is_absolute() and raw.is_file():
        return raw.resolve()

    here = Path(__file__).resolve().parent

    candidates = (
        Path.cwd()/raw,
        here/raw,
        here/raw.name,
        here.parent/raw.name,
    )

    for p in candidates:
        p = p.resolve()

        if p.is_file():
            return p

    raise FileNotFoundError(
        f"Cannot resolve script: {path}"
    )


def load_module(path, name):
    path = resolve_script(path)

    spec = importlib.util.spec_from_file_location(
        name,
        str(path),
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            f"Cannot import {path}"
        )

    mod = importlib.util.module_from_spec(
        spec
    )
    spec.loader.exec_module(mod)

    return mod, path


def read_arrow_split(split_dir):
    import pyarrow as pa
    import pyarrow.ipc as ipc

    split_dir = Path(split_dir)

    files = sorted(
        split_dir.glob("*.arrow")
    )

    if not files:
        files = sorted(
            split_dir.glob("**/*.arrow")
        )

    if not files:
        raise FileNotFoundError(
            f"No Arrow files under {split_dir}"
        )

    tables = []

    for ap in files:
        src = pa.memory_map(
            str(ap),
            "r",
        )

        try:
            table = (
                ipc.open_stream(src)
                .read_all()
            )
        except Exception:
            try:
                src.close()
            except Exception:
                pass

            src = pa.memory_map(
                str(ap),
                "r",
            )

            table = (
                ipc.open_file(src)
                .read_all()
            )

        tables.append(table)

        try:
            src.close()
        except Exception:
            pass

    if len(tables) == 1:
        table = tables[0]
    else:
        table = pa.concat_tables(
            tables
        )

    need = {
        "sequence",
        "label",
    }

    if not need.issubset(
        table.column_names
    ):
        raise RuntimeError(
            f"{split_dir} missing "
            f"{sorted(need-set(table.column_names))}"
        )

    seqs = [
        normalize_seq(x)
        for x
        in table.column(
            "sequence"
        ).to_pylist()
    ]

    y = np.asarray(
        table.column(
            "label"
        ).to_pylist(),
        dtype=np.int64,
    )

    return seqs,y


# =============================================================================
# Frozen dependency assertions
# =============================================================================

def load_cores(args):
    p4,p4_path = load_module(
        args.p4_script,
        "p4_frozen_10fold",
    )

    p43,p43_path = load_module(
        args.p43_dev_script,
        "p43_frozen_10fold",
    )

    if int(
        getattr(
            p4,
            "FROZEN_K",
            -1,
        )
    ) != K:
        raise RuntimeError(
            "P4 K drift"
        )

    if int(
        getattr(
            p43,
            "K",
            -1,
        )
    ) != K:
        raise RuntimeError(
            "P4-3 K drift"
        )

    if int(
        getattr(
            p43,
            "SEED",
            -1,
        )
    ) != P43_SEED:
        raise RuntimeError(
            "P4-3 seed drift"
        )

    for name in (
        "build_relational_features",
        "standardize_train_valid_test",
        "train_one",
        "classification_metrics",
    ):
        if not hasattr(p4,name):
            raise RuntimeError(
                f"P4 core missing {name}"
            )

    for name in (
        "load_fold",
        "build_train_test_group_ids",
        "retrieve_c3",
        "train_top2_residual",
        "build_rank3_features",
        "train_gate",
        "choose_threshold_on_inner_valid",
        "Rank3Gate",
        "predict_scalar",
    ):
        if not hasattr(p43,name):
            raise RuntimeError(
                f"P4-3 core missing {name}"
            )

    return p4,p43,p4_path,p43_path


def p4_args(args):
    return SimpleNamespace(
        device=args.device,
        batch_size=1024,
        eval_batch_size=4096,
        num_workers=args.num_workers,
        lr=5e-4,
        weight_decay=1e-4,
        max_epochs=80,
        patience=10,
        grad_clip=1.0,
        dropout=.10,
        hidden_dim=64,
    )


def p43_args(args):
    return SimpleNamespace(
        seed=P43_SEED,

        data_base_dir=args.data_base_dir,
        retained_cache_base_dir=(
            args.retained_cache_base_dir
        ),
        retrieval_base_dir=(
            args.retrieval_base_dir
        ),
        old_top3_base_dir=(
            args.old_top3_base_dir
        ),

        output_base_dir=(
            args.output_base_dir
        ),
        p4_script=args.p4_script,

        device=args.device,
        num_workers=args.num_workers,

        query_chunk=args.query_chunk,
        train_chunk=args.train_chunk,

        reuse_c3_retrieval=True,

        top2_batch_size=1024,
        top2_eval_batch_size=4096,
        top2_lr=5e-4,
        top2_weight_decay=1e-4,
        top2_hidden_dim=64,
        top2_dropout=.10,
        top2_epochs=80,
        top2_patience=10,

        gate_batch_size=512,
        gate_eval_batch_size=4096,
        gate_lr=1e-3,
        gate_weight_decay=1e-4,
        gate_hidden_dim=64,
        gate_dropout=.10,
        gate_epochs=60,
        gate_patience=8,

        grad_clip=1.0,
    )


# =============================================================================
# Exact sequence grouping
# =============================================================================

def exact_group_ids(seqs):
    mp = {}
    gid = np.empty(
        len(seqs),
        dtype=np.int64,
    )

    for i,s in enumerate(seqs):
        if s not in mp:
            mp[s] = len(mp)

        gid[i] = int(
            mp[s]
        )

    return gid


def hash_group_split_70_30(
    gid,
    qrows,
):
    """
    Exact P3B/P4-0 deterministic split policy:
        SHA256(f"{seed}:{gid}")
        validation if U < 0.30
    """
    gid = np.asarray(
        gid,
        dtype=np.int64,
    )
    qrows = np.asarray(
        qrows,
        dtype=np.int64,
    )

    qgid = gid[qrows]
    groups = np.unique(
        qgid
    )

    val_groups = set()

    for g in groups.tolist():
        digest = hashlib.sha256(
            f"{P4_SPLIT_SEED}:{int(g)}".encode(
                "utf-8"
            )
        ).digest()

        u = (
            int.from_bytes(
                digest[:8],
                "big",
            )
            /
            float(2**64)
        )

        if u < P4_VALID_FRAC:
            val_groups.add(
                int(g)
            )

    if (
        not val_groups
        or len(val_groups) == len(groups)
    ):
        raise RuntimeError(
            "Degenerate P4 70/30 group split"
        )

    val = np.isin(
        qgid,
        np.asarray(
            sorted(val_groups),
            dtype=np.int64,
        ),
    )

    disc = ~val

    if (
        set(qgid[disc].tolist())
        &
        set(qgid[val].tolist())
    ):
        raise RuntimeError(
            "P4 exact-group split leakage"
        )

    return disc,val


def split_90_10_fullmask(
    qrows,
    gid,
):
    """
    Exact Fold0-final P4-3 policy:
        shuffle unique eligible group IDs with RNG seed888;
        first 10% groups are inner-valid.
    """
    qrows = np.asarray(
        qrows,
        dtype=np.int64,
    )

    ug = np.unique(
        gid[qrows]
    ).copy()

    rng = np.random.default_rng(
        P43_SEED
    )
    rng.shuffle(
        ug
    )

    nv = max(
        1,
        int(
            round(
                P43_VALID_FRAC
                *
                len(ug)
            )
        ),
    )

    vg = set(
        map(
            int,
            ug[:nv].tolist(),
        )
    )

    train_local = np.asarray(
        [
            int(gid[i]) not in vg
            for i in qrows
        ],
        dtype=bool,
    )

    valid_local = ~train_local

    tr = np.zeros(
        len(gid),
        dtype=bool,
    )
    va = np.zeros(
        len(gid),
        dtype=bool,
    )

    tr[
        qrows[train_local]
    ] = True

    va[
        qrows[valid_local]
    ] = True

    if (
        set(gid[tr].tolist())
        &
        set(gid[va].tolist())
    ):
        raise RuntimeError(
            "P4-3 90/10 exact-group leakage"
        )

    return tr,va


# =============================================================================
# Honest repeated-holdout OOF Pure-SFT probabilities
# =============================================================================

def softmax_logits(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(np.clip(z, -60.0, 60.0))
    return e / np.clip(e.sum(axis=1, keepdims=True), 1e-12, None)


def choose_stable_id_field(ds):
    """
    Reuse the exact row-identity policy already used by the project's frozen
    cross-fitted Fold0 OOF preparation.

    A repeated-holdout split is disjoint at ROW level, not necessarily at
    exact-sequence level. Therefore (sequence,label) is NOT a valid row key.
    """
    candidates = ("original_id", "sample_id", "seq_index")
    tr = ds["train"]
    te = ds["test"]

    for field in candidates:
        if field not in tr.column_names or field not in te.column_names:
            continue

        vals = (
            [str(x) for x in tr[field]]
            +
            [str(x) for x in te[field]]
        )

        if len(vals) == len(set(vals)):
            return field

    raise RuntimeError(
        "No unique stable row identifier found across TRAIN+TEST. "
        "Expected one of original_id/sample_id/seq_index. "
        "Do NOT fall back to exact sequence because duplicate rows exist."
    )


def load_fold_dataset_and_test_probs(args, fold, stable_id=None):
    """
    Load one repeated-holdout fold and its retained TEST predictions.

    Returns TEST probabilities (softmax of retained logits), not logits, because
    the frozen Fold0 OOF artifact averaged probabilities across held-out models.
    """
    from datasets import load_from_disk

    dpath = Path(args.data_base_dir) / f"fold_{fold}"
    cache = (
        Path(args.retained_cache_base_dir)
        / f"fold_{fold}"
        / "cache"
        / "test.merged.npz"
    )

    if not dpath.exists():
        raise FileNotFoundError(dpath)
    if not cache.is_file():
        raise FileNotFoundError(cache)

    ds = load_from_disk(str(dpath))

    if stable_id is None:
        stable_id = choose_stable_id_field(ds)

    if stable_id not in ds["train"].column_names:
        raise RuntimeError(f"fold{fold}/train lacks stable ID field {stable_id}")
    if stable_id not in ds["test"].column_names:
        raise RuntimeError(f"fold{fold}/test lacks stable ID field {stable_id}")

    tr_ids = [str(x) for x in ds["train"][stable_id]]
    te_ids = [str(x) for x in ds["test"][stable_id]]

    # Each repeated-holdout fold must be row-disjoint.
    if len(tr_ids) != len(set(tr_ids)):
        raise RuntimeError(f"fold{fold}/train stable IDs are not unique: {stable_id}")
    if len(te_ids) != len(set(te_ids)):
        raise RuntimeError(f"fold{fold}/test stable IDs are not unique: {stable_id}")
    if set(tr_ids) & set(te_ids):
        raise RuntimeError(f"fold{fold}: stable row IDs overlap TRAIN/TEST")

    y_ds = np.asarray(ds["test"]["label"], dtype=np.int64)
    seq = [normalize_seq(x) for x in ds["test"]["sequence"]]

    with np.load(cache) as z:
        need = {"label", "logits"}
        if not need.issubset(z.files):
            raise RuntimeError(
                f"{cache} missing {sorted(need-set(z.files))}"
            )
        y_cache = np.asarray(z["label"], dtype=np.int64)
        logits = np.asarray(z["logits"], dtype=np.float64)

    if not np.array_equal(y_ds, y_cache):
        raise RuntimeError(f"fold{fold}: TEST dataset/cache label mismatch")

    if logits.shape != (len(te_ids), NUM_CLASSES):
        raise RuntimeError(
            f"fold{fold}: TEST logits shape {logits.shape}, "
            f"expected {(len(te_ids), NUM_CLASSES)}"
        )

    probs = softmax_logits(logits)

    return {
        "ds": ds,
        "stable_id": stable_id,
        "test_ids": te_ids,
        "test_seq": seq,
        "test_y": y_ds,
        "test_probs": probs,
    }


def build_crossfold_row_prediction_index(args):
    """
    Build a stable-row prediction index for the 10 REPEATED HOLDOUTS.

    One stable row may legitimately occur in TEST in multiple holdouts.
    For each occurrence, the corresponding model did not train on that ROW,
    therefore every stored prediction is honest OOF for that row.

    Index:
        stable_row_id -> list of
            (heldout_fold, normalized_sequence, label, probability_vector)

    This exactly matches the cross-fitting principle used by the earlier
    prepare_bcell_crossfitted_episodic_icl_v1.py pipeline.
    """
    from datasets import load_from_disk

    fold0_path = Path(args.data_base_dir) / "fold_0"
    if not fold0_path.exists():
        raise FileNotFoundError(fold0_path)

    ds0 = load_from_disk(str(fold0_path))
    stable_id = choose_stable_id_field(ds0)

    index = {}
    fold_test_sizes = []

    for fold in range(10):
        d = load_fold_dataset_and_test_probs(
            args,
            fold,
            stable_id=stable_id,
        )

        matched_rows = len(d["test_ids"])
        fold_test_sizes.append(matched_rows)

        for sid, seq, y, p in zip(
            d["test_ids"],
            d["test_seq"],
            d["test_y"],
            d["test_probs"],
        ):
            recs = index.setdefault(sid, [])

            # Stable row identity must imply the same biological record in all
            # repeated holdouts.
            if recs:
                if any(r[1] != seq for r in recs):
                    raise RuntimeError(
                        f"Stable-ID sequence mismatch across folds: sid={sid}"
                    )
                if any(int(r[2]) != int(y) for r in recs):
                    raise RuntimeError(
                        f"Stable-ID label mismatch across folds: sid={sid}"
                    )

            if any(int(r[0]) == int(fold) for r in recs):
                raise RuntimeError(
                    f"Stable row {sid} occurs twice in fold{fold}/TEST"
                )

            recs.append(
                (
                    int(fold),
                    seq,
                    int(y),
                    np.asarray(p, dtype=np.float64),
                )
            )

    counts = np.asarray(
        [len(v) for v in index.values()],
        dtype=np.int64,
    )

    meta = {
        "stable_id_field": stable_id,
        "repeated_holdout": True,
        "unique_rows_ever_seen_in_test": int(len(index)),
        "test_occurrence_count_total": int(counts.sum()),
        "test_occurrences_per_indexed_row_mean": float(counts.mean()),
        "test_occurrences_per_indexed_row_min": int(counts.min()),
        "test_occurrences_per_indexed_row_max": int(counts.max()),
        "per_fold_test_n": [int(x) for x in fold_test_sizes],
        "aggregation": (
            "softmax each retained TEST logit vector, then mean probabilities "
            "across all OTHER holdouts where the stable row occurs in TEST"
        ),
    }

    return index, stable_id, meta


def build_source_train_oof(
    args,
    source_fold,
    train_seqs,
    row_prediction_index,
    stable_id,
    out_path,
):
    """
    Construct honest cross-fitted Pure-SFT probabilities for source-fold TRAIN.

    IMPORTANT:
      - repeated holdouts imply PARTIAL coverage;
      - a TRAIN row can be TEST in 0..9 other holdouts;
      - probabilities are averaged across all available OTHER-fold TEST
        predictions;
      - uncovered rows are never used by P4-0/P4-3 training.
    """
    from datasets import load_from_disk

    out_path = Path(out_path)

    ds = load_from_disk(
        str(Path(args.data_base_dir) / f"fold_{source_fold}")
    )
    tr = ds["train"]

    if stable_id not in tr.column_names:
        raise RuntimeError(
            f"fold{source_fold}/train lacks stable ID field {stable_id}"
        )

    train_ids = [str(x) for x in tr[stable_id]]
    ds_train_seqs = [normalize_seq(x) for x in tr["sequence"]]
    y_train_ds = np.asarray(tr["label"], dtype=np.int64)

    if len(train_ids) != len(set(train_ids)):
        raise RuntimeError(
            f"fold{source_fold}: TRAIN stable IDs are not unique"
        )

    if ds_train_seqs != list(train_seqs):
        raise RuntimeError(
            f"fold{source_fold}: TRAIN sequence order mismatch between "
            "P4-3 loader and HuggingFace dataset"
        )

    # Reuse only corrected-format caches.
    if out_path.is_file():
        try:
            with np.load(out_path) as z:
                need = {
                    "oof_mean_probs",
                    "oof_count",
                    "oof_covered",
                    "source_mask",
                }
                if need.issubset(z.files):
                    mean_probs = np.asarray(
                        z["oof_mean_probs"],
                        dtype=np.float64,
                    )
                    count = np.asarray(
                        z["oof_count"],
                        dtype=np.int64,
                    )
                    covered = np.asarray(
                        z["oof_covered"],
                        dtype=bool,
                    )
                    source_mask = np.asarray(
                        z["source_mask"],
                        dtype=np.uint8,
                    )

                    if (
                        mean_probs.shape == (len(train_ids), NUM_CLASSES)
                        and len(count) == len(train_ids)
                        and len(covered) == len(train_ids)
                        and source_mask.shape == (len(train_ids), 10)
                        and np.all(count[covered] > 0)
                        and np.all(count[~covered] == 0)
                        and np.all(source_mask[:, source_fold] == 0)
                        and np.all(np.isfinite(mean_probs[covered]))
                    ):
                        print(
                            f"[fold{source_fold}] reuse TRAIN cross-fitted "
                            f"OOF probabilities: {out_path}",
                            flush=True,
                        )
                        return mean_probs, count, covered, source_mask
        except Exception:
            pass

    n = len(train_ids)
    prob_sum = np.zeros((n, NUM_CLASSES), dtype=np.float64)
    count = np.zeros(n, dtype=np.int16)
    source_mask = np.zeros((n, 10), dtype=np.uint8)

    for i, (sid, seq, y) in enumerate(
        zip(train_ids, train_seqs, y_train_ds)
    ):
        recs = row_prediction_index.get(sid, [])

        for heldout_fold, rec_seq, rec_y, p in recs:
            # Defensive exclusion; a source-fold TRAIN row should not be in the
            # same fold's TEST anyway.
            if int(heldout_fold) == int(source_fold):
                continue

            if rec_seq != seq:
                raise RuntimeError(
                    f"fold{source_fold}: stable-ID sequence mismatch sid={sid}"
                )
            if int(rec_y) != int(y):
                raise RuntimeError(
                    f"fold{source_fold}: stable-ID label mismatch sid={sid}"
                )

            prob_sum[i] += p
            count[i] += 1
            source_mask[i, int(heldout_fold)] = 1

    covered = count > 0
    mean_probs = np.full((n, NUM_CLASSES), np.nan, dtype=np.float64)

    if not covered.any():
        raise RuntimeError(
            f"fold{source_fold}: no cross-fitted OOF coverage"
        )

    mean_probs[covered] = (
        prob_sum[covered]
        /
        count[covered, None]
    )

    # Numerical integrity.
    row_sum = mean_probs[covered].sum(axis=1)
    if float(np.max(np.abs(row_sum - 1.0))) > 1e-5:
        raise RuntimeError(
            f"fold{source_fold}: averaged OOF probabilities do not sum to 1"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        out_path,
        oof_mean_probs=mean_probs.astype(np.float32),
        oof_count=count.astype(np.int16),
        oof_covered=covered.astype(np.uint8),
        source_mask=source_mask.astype(np.uint8),
    )

    print(
        f"[fold{source_fold}] OOF covered "
        f"{covered.sum():,}/{n:,} "
        f"({covered.mean():.3%}); "
        f"mean count={count[covered].mean():.3f}, "
        f"min/max={count[covered].min()}/{count[covered].max()}",
        flush=True,
    )

    return mean_probs, count, covered, source_mask


def oof_probs_to_log_scores(mean_probs, covered):
    """
    Match the frozen Fold0 final protocol:
      TRAIN base scores = log(OOF mean probabilities).

    Uncovered rows receive uniform dummy scores but are excluded from every
    training query universe.
    """
    mean_probs = np.asarray(mean_probs, dtype=np.float64)
    covered = np.asarray(covered, dtype=bool)

    score = np.full(
        mean_probs.shape,
        math.log(1.0 / NUM_CLASSES),
        dtype=np.float64,
    )

    p = np.clip(
        mean_probs[covered],
        1e-12,
        1.0,
    )
    p = p / np.clip(
        p.sum(axis=1, keepdims=True),
        1e-12,
        None,
    )

    score[covered] = np.log(p)
    return score


def validate_fold0_oof_against_frozen_reference(mean_probs, count, covered):
    """
    Hard audit that the generalized repeated-holdout builder reproduces the
    already-frozen Fold0 OOF artifact used by the earlier P4 line.

    This is the most important integrity check in the 10-fold wrapper.
    """
    ref = Path(FOLD0_OOF_REFERENCE)
    if not ref.is_file():
        print(
            f"[fold0 OOF audit] reference not found; cannot cross-check: {ref}",
            flush=True,
        )
        return {
            "reference_found": False,
            "reference": str(ref),
        }

    with np.load(ref) as z:
        need = {"oof_mean_probs", "oof_count", "oof_covered"}
        if not need.issubset(z.files):
            raise RuntimeError(
                f"Frozen Fold0 OOF reference missing {sorted(need-set(z.files))}"
            )

        rp = np.asarray(z["oof_mean_probs"], dtype=np.float64)
        rc = np.asarray(z["oof_count"], dtype=np.int64)
        rv = np.asarray(z["oof_covered"], dtype=bool)

    if rp.shape != mean_probs.shape:
        raise RuntimeError(
            f"Fold0 OOF reference probability shape mismatch: "
            f"{rp.shape} vs {mean_probs.shape}"
        )
    if rc.shape != count.shape or rv.shape != covered.shape:
        raise RuntimeError("Fold0 OOF reference count/coverage shape mismatch")
    if not np.array_equal(rv, covered):
        n = int(np.sum(rv != covered))
        raise RuntimeError(
            f"Fold0 OOF coverage mismatch vs frozen reference on {n} rows"
        )
    if not np.array_equal(rc, count):
        n = int(np.sum(rc != count))
        raise RuntimeError(
            f"Fold0 OOF count mismatch vs frozen reference on {n} rows"
        )

    max_abs = float(
        np.max(
            np.abs(
                rp[covered]
                -
                mean_probs[covered]
            )
        )
    )

    if max_abs > 2e-6:
        raise RuntimeError(
            f"Fold0 OOF probability drift vs frozen reference: "
            f"max_abs={max_abs:.9g} > 2e-6"
        )

    print(
        "[fold0 OOF audit] PASS — generalized stable-row repeated-holdout "
        f"builder exactly reproduces frozen OOF; covered={covered.sum():,}, "
        f"max_abs_prob_diff={max_abs:.3g}",
        flush=True,
    )

    return {
        "reference_found": True,
        "reference": str(ref),
        "covered_n": int(covered.sum()),
        "count_mean_covered": float(count[covered].mean()),
        "max_abs_prob_diff": max_abs,
        "coverage_exact_match": True,
        "count_exact_match": True,
    }


# =============================================================================
# TRAIN CDR3 state and class-conditioned top3 retrieval
# =============================================================================

def load_train_cdr3_state(
    args,
    fold,
    p43,
    fd_test,
):
    rdir = (
        Path(
            args.retrieval_base_dir
        )
        /
        f"fold_{fold}"
    )

    ret_path = (
        rdir
        /
        "retrieval_CDR3_ESM.npz"
    )

    meta_path = (
        rdir
        /
        "cdr3_esm_extraction_meta.json"
    )

    for p in (
        ret_path,
        meta_path,
    ):
        if not p.is_file():
            raise FileNotFoundError(
                p
            )

    with np.load(
        ret_path
    ) as z:
        if (
            "train_valid_mask"
            not in z.files
        ):
            raise RuntimeError(
                f"{ret_path} missing "
                "train_valid_mask"
            )

        train_valid = np.asarray(
            z["train_valid_mask"],
            dtype=bool,
        )

    meta = load_json(
        meta_path
    )

    emb_path = Path(
        meta["train_embedding_path"]
    )

    if not emb_path.is_file():
        raise FileNotFoundError(
            emb_path
        )

    emb = np.load(
        emb_path,
        mmap_mode="r",
    )

    if len(train_valid) != len(
        fd_test["y_train"]
    ):
        raise RuntimeError(
            f"fold{fold}: train_valid "
            "length mismatch"
        )

    if emb.shape[0] != len(
        fd_test["y_train"]
    ):
        raise RuntimeError(
            f"fold{fold}: TRAIN embedding "
            "row mismatch"
        )

    return {
        "train_valid": train_valid,
        "train_emb": emb,
        "train_emb_path": emb_path,
        "ret_path": ret_path,
        "meta_path": meta_path,
    }


def build_train_top3_retrieval(
    args,
    p43,
    dargs,
    fold,
    train_seqs,
    y_train,
    train_valid,
    train_emb,
    qrows,
    c1,
    c2,
    c3,
    out_dir,
):
    """
    Reuse the frozen P4-3 class-conditioned CDR3 retriever by making
    source-fold TRAIN serve as both query universe and memory universe.

    Exact query sequence groups are excluded by the existing retriever.
    """
    out_dir = Path(
        out_dir
    )

    combined = (
        out_dir
        /
        "train_oof_top3_retrieval_"
        "CDR3_ESM_K8.npz"
    )

    expected = np.stack(
        [
            c1[qrows],
            c2[qrows],
            c3[qrows],
        ],
        axis=1,
    )

    if (
        args.reuse_train_retrieval
        and
        combined.is_file()
    ):
        try:
            with np.load(
                combined
            ) as z:
                qr = np.asarray(
                    z["query_rows"],
                    dtype=np.int64,
                )
                cand = np.asarray(
                    z["candidates"],
                    dtype=np.int64,
                )
                idx = np.asarray(
                    z["neighbor_idx"],
                    dtype=np.int64,
                )
                sim = np.asarray(
                    z["neighbor_sim"],
                    dtype=np.float32,
                )

            if (
                np.array_equal(
                    qr,
                    qrows,
                )
                and
                np.array_equal(
                    cand,
                    expected,
                )
                and
                idx.shape
                ==
                (
                    len(qrows),
                    3,
                    K,
                )
                and
                sim.shape
                ==
                idx.shape
                and
                np.all(
                    np.isfinite(
                        sim
                    )
                )
            ):
                print(
                    f"[fold{fold}] reuse TRAIN "
                    f"top3 retrieval: {combined}",
                    flush=True,
                )

                return idx,sim
        except Exception:
            pass

    train_gid,train_to_train_gid,_ = (
        p43.build_train_test_group_ids(
            train_seqs,
            train_seqs,
        )
    )

    idxs = []
    sims = []

    for rank,(
        name,
        candidate,
    ) in enumerate(
        (
            ("c1",c1),
            ("c2",c2),
            ("c3",c3),
        ),
        start=1,
    ):
        print(
            f"[fold{fold}] TRAIN retrieval "
            f"rank {rank}/3 ({name})",
            flush=True,
        )

        fd = {
            "fold": fold,

            "train_seqs": (
                train_seqs
            ),
            "test_seqs": (
                train_seqs
            ),

            "y_train": y_train,
            "y_test": y_train,

            "c3": np.asarray(
                candidate,
                dtype=np.int64,
            ),

            "query_rows": qrows,

            "train_valid": (
                train_valid
            ),

            "train_emb": (
                train_emb
            ),
            "test_emb": (
                train_emb
            ),
        }

        old_reuse = bool(
            dargs.reuse_c3_retrieval
        )

        dargs.reuse_c3_retrieval = (
            args.reuse_train_retrieval
        )

        try:
            idx,sim,_ = p43.retrieve_c3(
                dargs,
                fd,
                train_gid,
                train_to_train_gid,
                out_dir
                /
                f"train_oof_retrieval_"
                f"{name}_K8.npz",
            )
        finally:
            dargs.reuse_c3_retrieval = (
                old_reuse
            )

        idxs.append(
            idx
        )
        sims.append(
            sim
        )

    idx = np.stack(
        idxs,
        axis=1,
    )

    sim = np.stack(
        sims,
        axis=1,
    )

    if idx.shape != (
        len(qrows),
        3,
        K,
    ):
        raise RuntimeError(
            "TRAIN top3 retrieval shape drift"
        )

    np.savez_compressed(
        combined,

        query_rows=(
            qrows.astype(
                np.int32
            )
        ),

        candidates=(
            expected.astype(
                np.int8
            )
        ),

        neighbor_idx=(
            idx.astype(
                np.int32
            )
        ),

        neighbor_sim=(
            sim.astype(
                np.float32
            )
        ),
    )

    return idx,sim


# =============================================================================
# P4-0 final fold training / evaluation
# =============================================================================

def build_p4_data(
    p4,
    fold,
    y_train,
    oof_logits,
    gid,
    qrows_all,
    train_sim,
    fd_test,
):
    # Honest OOF candidates on source TRAIN (log mean-probability scores).
    train_c1,train_c2 = (
        p4.stable_top2(
            oof_logits
        )
    )

    train_margin_full = (
        p4.pair_margin_from_logits(
            oof_logits,
            train_c1,
            train_c2,
        )
    )

    truth_top2_full = (
        (y_train == train_c1)
        |
        (y_train == train_c2)
    )

    qrows = qrows_all[
        truth_top2_full[
            qrows_all
        ]
    ]

    if len(qrows) < 5000:
        raise RuntimeError(
            f"fold{fold}: too few P4 "
            f"truth-top2 OOF rows "
            f"{len(qrows)}"
        )

    # Map all-qrow retrieval slots to P4 truth-top2 qrows.
    pos = {
        int(r): i
        for i,r
        in enumerate(
            qrows_all.tolist()
        )
    }

    loc = np.asarray(
        [
            pos[int(r)]
            for r in qrows
        ],
        dtype=np.int64,
    )

    s1 = train_sim[
        loc,
        0,
        :,
    ].astype(
        np.float32
    )

    s2 = train_sim[
        loc,
        1,
        :,
    ].astype(
        np.float32
    )

    c1q = train_c1[
        qrows
    ]
    c2q = train_c2[
        qrows
    ]

    mq = train_margin_full[
        qrows
    ]

    x_train_raw = (
        p4.build_relational_features(
            s1,
            s2,
            c1q,
            c2q,
            mq,
        )
        .astype(
            np.float32
        )
    )

    discovery,validation = (
        hash_group_split_70_30(
            gid,
            qrows,
        )
    )

    # Held-out TEST P4 feature map.
    test_c1 = fd_test["c1"]
    test_c2 = fd_test["c2"]
    test_qrows = (
        fd_test["query_rows"]
    )

    test_margin = (
        fd_test["logits"][
            np.arange(
                len(
                    fd_test[
                        "y_test"
                    ]
                )
            ),
            test_c1,
        ]
        -
        fd_test["logits"][
            np.arange(
                len(
                    fd_test[
                        "y_test"
                    ]
                )
            ),
            test_c2,
        ]
    ).astype(
        np.float32
    )

    if np.any(
        test_margin < -1e-8
    ):
        raise RuntimeError(
            f"fold{fold}: TEST top2 "
            "margin negative"
        )

    test_margin = np.maximum(
        test_margin,
        0.0,
    )

    test_x_raw = (
        p4.build_relational_features(
            fd_test["sim12"][
                :,
                0,
                :,
            ],
            fd_test["sim12"][
                :,
                1,
                :,
            ],
            test_c1[
                test_qrows
            ],
            test_c2[
                test_qrows
            ],
            test_margin[
                test_qrows
            ],
        )
        .astype(
            np.float32
        )
    )

    (
        train_x,
        test_x,
        feat_mean,
        feat_std,
    ) = (
        p4.standardize_train_valid_test(
            x_train_raw,
            discovery,
            test_x_raw,
        )
    )

    pure_pred = (
        test_c1.copy()
    )

    test_valid = np.zeros(
        len(
            fd_test[
                "y_test"
            ]
        ),
        dtype=bool,
    )

    test_valid[
        test_qrows
    ] = True

    truth_top2_test = (
        (
            fd_test["y_test"]
            ==
            test_c1
        )
        |
        (
            fd_test["y_test"]
            ==
            test_c2
        )
    )

    data = {
        "y_test": (
            fd_test["y_test"]
        ),

        "qrows": qrows,

        "train_x": train_x,
        "train_margin": (
            mq.astype(
                np.float32
            )
        ),
        "train_target": (
            (
                y_train[qrows]
                ==
                c1q
            )
            .astype(
                np.float32
            )
        ),

        "discovery": discovery,
        "validation": validation,

        "test_x_local": test_x,
        "test_qrows": test_qrows,
        "test_margin": test_margin,

        "pure_pred": pure_pred,
        # train_one writes pclf_pred for historical artifact compatibility.
        # It is not used by the model or metrics.
        "pclf_pred": pure_pred.copy(),

        "test_valid": test_valid,
        "truth_top2": (
            truth_top2_test
        ),
        "test_c1": test_c1,
        "test_c2": test_c2,

        "feature_dim": int(
            train_x.shape[1]
        ),
        "feature_mean": feat_mean,
        "feature_std": feat_std,
    }

    return (
        data,
        {
            "p4_train_rows": (
                int(
                    len(qrows)
                )
            ),
            "p4_discovery_rows": (
                int(
                    discovery.sum()
                )
            ),
            "p4_validation_rows": (
                int(
                    validation.sum()
                )
            ),
            "oof_truth_top2_rate_on_cdr3_valid": (
                float(
                    np.mean(
                        truth_top2_full[
                            qrows_all
                        ]
                    )
                )
            ),
        },
    )


def run_p4_seeds(
    args,
    p4,
    data,
    out_dir,
):
    pargs = p4_args(
        args
    )

    out_dir = Path(
        out_dir
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        out_dir
        /
        "feature_normalization.npz",
        mean=data[
            "feature_mean"
        ],
        std=data[
            "feature_std"
        ],
    )

    results = {}
    preds = {}

    for seed in P4_SEEDS:
        metrics = p4.train_one(
            pargs,
            data,
            seed,
            out_dir
            /
            f"seed_{seed}",
        )

        arr_path = (
            out_dir
            /
            f"seed_{seed}"
            /
            "test_arrays.npz"
        )

        with np.load(
            arr_path
        ) as z:
            pred = np.asarray(
                z[
                    "relational_pred"
                ],
                dtype=np.int64,
            )

        results[
            seed
        ] = metrics

        preds[
            seed
        ] = pred

    return results,preds


# =============================================================================
# P4-3 final fold gate
# =============================================================================

def threshold_to_storage(
    th,
):
    v = float(
        th["threshold"]
    )

    if (
        math.isinf(v)
        and
        v > 0
    ):
        return {
            "mode": "none",
            "value": None,
        }

    if (
        math.isinf(v)
        and
        v < 0
    ):
        return {
            "mode": "all",
            "value": None,
        }

    return {
        "mode": "score_gt",
        "value": v,
    }


def apply_threshold(
    scores,
    stored,
):
    if (
        stored["mode"]
        ==
        "none"
    ):
        return np.zeros(
            len(scores),
            dtype=bool,
        )

    if (
        stored["mode"]
        ==
        "all"
    ):
        return np.ones(
            len(scores),
            dtype=bool,
        )

    return (
        np.asarray(
            scores
        )
        >
        float(
            stored["value"]
        )
    )


def train_and_apply_p43(
    args,
    p4,
    p43,
    fold,
    y_train,
    oof_logits,
    gid,
    qrows_all,
    train_sim,
    fd_test,
    p4_preds,
    out_dir,
):
    out_dir = Path(
        out_dir
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    dargs = p43_args(
        args
    )

    # Honest OOF top3 on source TRAIN (log mean-probability scores).
    order = np.argsort(
        -oof_logits,
        axis=1,
        kind="mergesort",
    )

    c1 = order[
        :,
        0,
    ].astype(
        np.int64
    )
    c2 = order[
        :,
        1,
    ].astype(
        np.int64
    )
    c3 = order[
        :,
        2,
    ].astype(
        np.int64
    )

    split_train,split_valid = (
        split_90_10_fullmask(
            qrows_all,
            gid,
        )
    )

    fd_train = {
        "fold": fold,

        "y_train": y_train,
        "y_test": y_train,

        "logits": (
            oof_logits
        ),

        "c1": c1,
        "c2": c2,
        "c3": c3,

        "query_rows": (
            qrows_all
        ),

        "sim12": (
            train_sim[
                :,
                :2,
                :,
            ]
        ),
    }

    # Frozen protected top2 surrogate used only for TRAIN-derived threshold.
    top2 = (
        p43.train_top2_residual(
            dargs,
            p4,
            fd_train,
            split_train,
            split_valid,
            out_dir
            /
            "top2_surrogate",
        )
    )

    gate_x = (
        p43.build_rank3_features(
            fd_train,
            train_sim[
                :,
                2,
                :,
            ],
        )
    )

    if gate_x.shape[1] != 114:
        raise RuntimeError(
            f"fold{fold}: "
            f"P4-3 feature dim "
            f"{gate_x.shape[1]}"
        )

    gate = p43.train_gate(
        dargs,
        fd_train,
        gate_x,
        split_train,
        split_valid,
        out_dir
        /
        "rank3_gate",
    )

    th = (
        p43.choose_threshold_on_inner_valid(
            fd_train,
            split_valid,
            top2["pred"],
            gate["scores_local"],
        )
    )

    stored = threshold_to_storage(
        th
    )

    # -------------------------------------------------------------
    # Frozen TEST gate.
    # -------------------------------------------------------------
    train_gid,test_to_train_gid,_ = (
        p43.build_train_test_group_ids(
            fd_test[
                "train_seqs"
            ],
            fd_test[
                "test_seqs"
            ],
        )
    )

    old_reuse = bool(
        dargs.reuse_c3_retrieval
    )

    dargs.reuse_c3_retrieval = (
        args.reuse_test_c3_retrieval
    )

    try:
        c3_idx,c3_sim,c3_path = (
            p43.retrieve_c3(
                dargs,
                fd_test,
                train_gid,
                test_to_train_gid,
                out_dir
                /
                "test_c3_retrieval_"
                "CDR3_ESM_K8.npz",
            )
        )
    finally:
        dargs.reuse_c3_retrieval = (
            old_reuse
        )

    xraw_test = (
        p43.build_rank3_features(
            fd_test,
            c3_sim,
        )
    )

    norm_path = (
        out_dir
        /
        "rank3_gate"
        /
        "normalization.npz"
    )

    ckpt_path = (
        out_dir
        /
        "rank3_gate"
        /
        "best_gate.pt"
    )

    with np.load(
        norm_path
    ) as z:
        mu = np.asarray(
            z["mean"],
            dtype=np.float32,
        )
        sd = np.asarray(
            z["std"],
            dtype=np.float32,
        )

    x_test = (
        (
            xraw_test
            -
            mu[None,:]
        )
        /
        sd[None,:]
    ).astype(
        np.float32
    )

    device = torch.device(
        args.device
    )

    model = p43.Rank3Gate(
        in_dim=x_test.shape[1],
        hidden=64,
        dropout=.10,
    ).to(
        device
    )

    state = torch.load(
        ckpt_path,
        map_location="cpu",
    )

    model.load_state_dict(
        state
    )

    scores = (
        p43.predict_scalar(
            model,
            x_test,
            4096,
            device,
        )
    )

    promote_local = (
        apply_threshold(
            scores,
            stored,
        )
    )

    promote = np.zeros(
        len(
            fd_test[
                "y_test"
            ]
        ),
        dtype=bool,
    )

    promote[
        fd_test[
            "query_rows"
        ][
            promote_local
        ]
    ] = True

    results = {}
    final_preds = {}

    y = fd_test[
        "y_test"
    ]

    for seed in P4_SEEDS:
        base = (
            p4_preds[
                seed
            ]
        )

        final = base.copy()

        final[
            promote
        ] = (
            fd_test[
                "c3"
            ][
                promote
            ]
        )

        bc = (
            base == y
        )
        fc = (
            final == y
        )

        rescue = (
            (~bc)
            &
            fc
        )

        harm = (
            bc
            &
            (~fc)
        )

        result = {
            "seed": seed,
            "p4_0_acc": float(
                np.mean(
                    bc
                )
            ),
            "p4_0_plus_p43_acc": float(
                np.mean(
                    fc
                )
            ),
            "p43_delta": float(
                np.mean(
                    fc
                )
                -
                np.mean(
                    bc
                )
            ),
            "promotion_n": int(
                promote.sum()
            ),
            "rescued_n": int(
                rescue.sum()
            ),
            "harmed_n": int(
                harm.sum()
            ),
            "net_correct_n": int(
                rescue.sum()
                -
                harm.sum()
            ),
        }

        results[
            seed
        ] = result

        final_preds[
            seed
        ] = final

        np.savez_compressed(
            out_dir.parent
            /
            f"final_arrays_seed_{seed}.npz",

            labels=(
                y.astype(
                    np.int8
                )
            ),

            pure_pred=(
                fd_test[
                    "c1"
                ].astype(
                    np.int8
                )
            ),

            p4_pred=(
                base.astype(
                    np.int8
                )
            ),

            final_pred=(
                final.astype(
                    np.int8
                )
            ),

            c1=(
                fd_test[
                    "c1"
                ].astype(
                    np.int8
                )
            ),
            c2=(
                fd_test[
                    "c2"
                ].astype(
                    np.int8
                )
            ),
            c3=(
                fd_test[
                    "c3"
                ].astype(
                    np.int8
                )
            ),

            promoted=(
                promote.astype(
                    np.uint8
                )
            ),
            rescued=(
                rescue.astype(
                    np.uint8
                )
            ),
            harmed=(
                harm.astype(
                    np.uint8
                )
            ),
        )

    np.savez_compressed(
        out_dir
        /
        "test_gate_arrays.npz",

        query_rows=(
            fd_test[
                "query_rows"
            ].astype(
                np.int32
            )
        ),

        gate_scores=(
            scores.astype(
                np.float32
            )
        ),

        promoted_local=(
            promote_local.astype(
                np.uint8
            )
        ),

        c3_neighbor_idx=(
            c3_idx.astype(
                np.int32
            )
        ),

        c3_neighbor_sim=(
            c3_sim.astype(
                np.float32
            )
        ),
    )

    selection = {
        "top2_surrogate_best_epoch": (
            top2[
                "best_epoch"
            ]
        ),
        "gate_best_epoch": (
            gate[
                "best_epoch"
            ]
        ),
        "gate_best_valid_bce": (
            gate[
                "best_inner_valid_bce"
            ]
        ),
        "threshold": stored,
        "threshold_raw": th,
        "train_rows": int(
            split_train.sum()
        ),
        "valid_rows": int(
            split_valid.sum()
        ),
        "test_promotion_n": int(
            promote.sum()
        ),
        "test_c3_retrieval": (
            str(
                c3_path
            )
        ),
    }

    save_json(
        selection,
        out_dir
        /
        "selection.json",
    )

    return (
        results,
        final_preds,
        selection,
    )


# =============================================================================
# One complete fold
# =============================================================================

def run_fold(
    args,
    p4,
    p43,
    fold,
    row_prediction_index,
    stable_id,
    oof_index_meta,
):
    out = (
        Path(
            args.output_base_dir
        )
        /
        f"fold_{fold}"
    )

    summary_path = (
        out
        /
        "summary.json"
    )

    if (
        summary_path.is_file()
        and
        not args.overwrite_fold
    ):
        print(
            f"[fold{fold}] final summary "
            f"already exists; reuse",
            flush=True,
        )

        return load_json(
            summary_path
        )

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    dargs = p43_args(
        args
    )

    # Existing source-fold TEST / CDR3 artifacts.
    fd_test = p43.load_fold(
        dargs,
        fold,
    )

    train_seqs = fd_test[
        "train_seqs"
    ]
    y_train = fd_test[
        "y_train"
    ]

    gid = exact_group_ids(
        train_seqs
    )

    # Honest cross-fitted OOF probabilities for source-fold TRAIN.
    # Repeated holdouts imply partial coverage.
    (
        oof_probs,
        oof_count,
        oof_covered,
        oof_source_mask,
    ) = build_source_train_oof(
        args,
        fold,
        train_seqs,
        row_prediction_index,
        stable_id,
        out
        /
        "train_oof_probs.npz",
    )

    # Frozen Fold0 semantics: residual/gate base scores use log(mean OOF probs).
    oof_scores = oof_probs_to_log_scores(
        oof_probs,
        oof_covered,
    )

    fold0_oof_reference_audit = None
    if int(fold) == 0:
        fold0_oof_reference_audit = validate_fold0_oof_against_frozen_reference(
            oof_probs,
            oof_count,
            oof_covered,
        )

    # TRAIN CDR3 representation / validity.
    cdr = load_train_cdr3_state(
        args,
        fold,
        p43,
        fd_test,
    )

    qrows_all = np.flatnonzero(
        oof_covered
        &
        cdr[
            "train_valid"
        ]
    )

    if len(qrows_all) < 10000:
        raise RuntimeError(
            f"fold{fold}: only "
            f"{len(qrows_all)} "
            "OOF-covered + CDR3-valid TRAIN rows"
        )

    # Honest OOF top3 candidate identities.
    order = np.argsort(
        -oof_scores,
        axis=1,
        kind="mergesort",
    )

    oof_c1 = order[
        :,
        0,
    ].astype(
        np.int64
    )
    oof_c2 = order[
        :,
        1,
    ].astype(
        np.int64
    )
    oof_c3 = order[
        :,
        2,
    ].astype(
        np.int64
    )

    # TRAIN-only class-conditioned CDR3 retrieval for c1/c2/c3.
    _,train_sim = (
        build_train_top3_retrieval(
            args=args,
            p43=p43,
            dargs=dargs,
            fold=fold,
            train_seqs=train_seqs,
            y_train=y_train,
            train_valid=(
                cdr[
                    "train_valid"
                ]
            ),
            train_emb=(
                cdr[
                    "train_emb"
                ]
            ),
            qrows=qrows_all,
            c1=oof_c1,
            c2=oof_c2,
            c3=oof_c3,
            out_dir=out,
        )
    )

    # -------------------------------------------------------------
    # P4-0 three-seed final fold models.
    # -------------------------------------------------------------
    p4_data,p4_counts = (
        build_p4_data(
            p4=p4,
            fold=fold,
            y_train=y_train,
            oof_logits=oof_scores,
            gid=gid,
            qrows_all=qrows_all,
            train_sim=train_sim,
            fd_test=fd_test,
        )
    )

    p4_results,p4_preds = (
        run_p4_seeds(
            args,
            p4,
            p4_data,
            out
            /
            "p4_0",
        )
    )

    # -------------------------------------------------------------
    # P4-3 frozen gate / threshold; applies to all P4 seeds.
    # -------------------------------------------------------------
    (
        p43_results,
        final_preds,
        p43_selection,
    ) = train_and_apply_p43(
        args=args,
        p4=p4,
        p43=p43,
        fold=fold,
        y_train=y_train,
        oof_logits=oof_scores,
        gid=gid,
        qrows_all=qrows_all,
        train_sim=train_sim,
        fd_test=fd_test,
        p4_preds=p4_preds,
        out_dir=out
        /
        "p4_3",
    )

    y = fd_test[
        "y_test"
    ]

    pure_pred = fd_test[
        "c1"
    ]

    pure_acc = float(
        np.mean(
            pure_pred
            ==
            y
        )
    )

    p4_accs = np.asarray(
        [
            p43_results[s][
                "p4_0_acc"
            ]
            for s in P4_SEEDS
        ],
        dtype=np.float64,
    )

    final_accs = np.asarray(
        [
            p43_results[s][
                "p4_0_plus_p43_acc"
            ]
            for s in P4_SEEDS
        ],
        dtype=np.float64,
    )

    p43_delta = (
        final_accs
        -
        p4_accs
    )

    top2_truth = (
        (y == fd_test["c1"])
        |
        (y == fd_test["c2"])
    )

    top3_truth = (
        top2_truth
        |
        (y == fd_test["c3"])
    )

    summary = {
        "fold": fold,

        "protocol": {
            "uniform_crossfold_oof_training": True,
            "source_test_labels_used_for_training": False,
            "source_test_labels_used_for_selection": False,
            "sequence_exact_group_exclusion": True,

            "p4_0": {
                "K": K,
                "feature_dim": (
                    int(
                        p4_data[
                            "feature_dim"
                        ]
                    )
                ),
                "split": (
                    "exact-sequence-group deterministic "
                    "70/30; seed2026"
                ),
                "seeds": list(
                    P4_SEEDS
                ),
            },

            "p4_3": {
                "K": K,
                "feature_dim": 114,
                "split": (
                    "exact-sequence-group 90/10; seed888"
                ),
                "gate_seed": P43_SEED,
            },
        },

        "counts": {
            "n_train": int(
                len(y_train)
            ),
            "n_test": int(
                len(y)
            ),

            "train_oof_coverage": float(
                oof_covered.mean()
            ),

            "train_oof_covered_n": int(
                oof_covered.sum()
            ),

            "train_oof_count_mean_covered": float(
                oof_count[oof_covered].mean()
            ),

            "train_oof_count_min_covered": int(
                oof_count[oof_covered].min()
            ),

            "train_oof_count_max_covered": int(
                oof_count[oof_covered].max()
            ),

            "train_cdr3_valid_n": int(
                len(
                    qrows_all
                )
            ),

            **p4_counts,

            "test_cdr3_valid_n": int(
                len(
                    fd_test[
                        "query_rows"
                    ]
                )
            ),

            "test_truth_top2_n": int(
                top2_truth.sum()
            ),

            "test_truth_top3_n": int(
                top3_truth.sum()
            ),
        },

        "test": {
            "pure_acc": pure_acc,

            "p4_0_seed_acc": {
                str(s): float(
                    p4_accs[i]
                )
                for i,s
                in enumerate(
                    P4_SEEDS
                )
            },

            "p4_0_mean_acc": float(
                p4_accs.mean()
            ),

            "p4_0_std_across_seeds": float(
                p4_accs.std(
                    ddof=1
                )
            ),

            "p4_0_mean_gain_vs_pure": float(
                p4_accs.mean()
                -
                pure_acc
            ),

            "final_seed_acc": {
                str(s): float(
                    final_accs[i]
                )
                for i,s
                in enumerate(
                    P4_SEEDS
                )
            },

            "final_mean_acc": float(
                final_accs.mean()
            ),

            "final_std_across_seeds": float(
                final_accs.std(
                    ddof=1
                )
            ),

            "final_mean_gain_vs_pure": float(
                final_accs.mean()
                -
                pure_acc
            ),

            "p43_mean_delta_vs_p4": float(
                p43_delta.mean()
            ),

            "truth_at_top2": float(
                top2_truth.mean()
            ),

            "truth_at_top3": float(
                top3_truth.mean()
            ),

            "p4_top2_rescue_ceiling": float(
                top2_truth.mean()
                -
                pure_acc
            ),

            "rank3_rescue_ceiling": float(
                top3_truth.mean()
                -
                top2_truth.mean()
            ),
        },

        "p4_0_seed_metrics": {
            str(seed): (
                p4_results[
                    seed
                ]
            )
            for seed in P4_SEEDS
        },

        "p4_3_seed_metrics": {
            str(seed): (
                p43_results[
                    seed
                ]
            )
            for seed in P4_SEEDS
        },

        "p4_3_selection": (
            p43_selection
        ),

        "oof_index_meta": (
            oof_index_meta
        ),

        "fold0_oof_reference_audit": (
            fold0_oof_reference_audit
        ),

        "source_paths": {
            "train_embedding": (
                cdr[
                    "train_emb_path"
                ]
            ),
            "train_cdr3_retrieval_meta": (
                cdr[
                    "meta_path"
                ]
            ),
            "test_cdr3_retrieval": (
                fd_test[
                    "paths"
                ][
                    "retrieval_c1c2"
                ]
            ),
        },
    }

    # Fold0 retrospective comparison against already-frozen legacy result.
    if (
        fold == 0
        and
        Path(
            LEGACY_FOLD0_P43
        ).is_file()
    ):
        try:
            legacy = load_json(
                LEGACY_FOLD0_P43
            )

            summary[
                "legacy_fold0_audit"
            ] = {
                "legacy_mean_p4_0_acc": (
                    legacy[
                        "primary"
                    ][
                        "mean_p4_0_acc"
                    ]
                ),
                "legacy_mean_final_acc": (
                    legacy[
                        "primary"
                    ][
                        "mean_p4_0_plus_rank3_acc"
                    ]
                ),
                "uniform_minus_legacy_final": (
                    float(
                        final_accs.mean()
                    )
                    -
                    float(
                        legacy[
                            "primary"
                        ][
                            "mean_p4_0_plus_rank3_acc"
                        ]
                    )
                ),
                "note": (
                    "Diagnostic only. 10-fold primary uses the "
                    "uniform cross-fold-OOF protocol."
                ),
            }
        except Exception as e:
            summary[
                "legacy_fold0_audit"
            ] = {
                "error": (
                    f"{type(e).__name__}: {e}"
                )
            }

    save_json(
        summary,
        summary_path,
    )

    print("\n" + "="*170)
    print(
        f"B-CELL FOLD {fold} — FROZEN "
        "P4-0 + P4-3 FINAL TEST"
    )
    print("="*170)

    print(
        f"Pure ACC                                  : "
        f"{pure_acc:.9f}"
    )

    for i,seed in enumerate(
        P4_SEEDS
    ):
        print(
            f"Seed {seed:4d} | "
            f"P4-0={p4_accs[i]:.9f} | "
            f"+P4-3={final_accs[i]:.9f} | "
            f"dP43={p43_delta[i]:+.9f}"
        )

    print("-"*170)

    print(
        f"Mean P4-0 ACC                             : "
        f"{p4_accs.mean():.9f} ± "
        f"{p4_accs.std(ddof=1):.9f}"
    )

    print(
        f"Mean P4-0 + P4-3 ACC                      : "
        f"{final_accs.mean():.9f} ± "
        f"{final_accs.std(ddof=1):.9f}"
    )

    print(
        f"Mean gain vs Pure                          : "
        f"{final_accs.mean()-pure_acc:+.9f}"
    )

    print(
        f"Truth@Top2 / Truth@Top3                    : "
        f"{top2_truth.mean():.6f} / "
        f"{top3_truth.mean():.6f}"
    )

    print("="*170)

    return summary


# =============================================================================
# Aggregate 10-fold benchmark
# =============================================================================

def aggregate(
    args,
    folds,
):
    summaries = []
    missing = []

    for fold in folds:
        p = (
            Path(
                args.output_base_dir
            )
            /
            f"fold_{fold}"
            /
            "summary.json"
        )

        if not p.is_file():
            missing.append(
                str(p)
            )
        else:
            summaries.append(
                load_json(
                    p
                )
            )

    if missing:
        raise FileNotFoundError(
            "Missing fold summaries:\n"
            +
            "\n".join(
                missing
            )
        )

    summaries = sorted(
        summaries,
        key=lambda x: int(
            x["fold"]
        ),
    )

    pure = np.asarray(
        [
            s["test"][
                "pure_acc"
            ]
            for s in summaries
        ],
        dtype=np.float64,
    )

    p4mean = np.asarray(
        [
            s["test"][
                "p4_0_mean_acc"
            ]
            for s in summaries
        ],
        dtype=np.float64,
    )

    finalmean = np.asarray(
        [
            s["test"][
                "final_mean_acc"
            ]
            for s in summaries
        ],
        dtype=np.float64,
    )

    d_p4 = p4mean-pure
    d_final = finalmean-pure
    d_p43 = finalmean-p4mean

    top2 = np.asarray(
        [
            s["test"][
                "truth_at_top2"
            ]
            for s in summaries
        ],
        dtype=np.float64,
    )

    top3 = np.asarray(
        [
            s["test"][
                "truth_at_top3"
            ]
            for s in summaries
        ],
        dtype=np.float64,
    )

    fold_rows = []

    for s in summaries:
        t = s["test"]

        row = {
            "fold": s["fold"],
            "pure_acc": (
                t["pure_acc"]
            ),

            "p4_0_mean_acc": (
                t["p4_0_mean_acc"]
            ),

            "p4_0_gain_vs_pure": (
                t["p4_0_mean_gain_vs_pure"]
            ),

            "final_mean_acc": (
                t["final_mean_acc"]
            ),

            "final_gain_vs_pure": (
                t["final_mean_gain_vs_pure"]
            ),

            "p43_delta_vs_p4": (
                t["p43_mean_delta_vs_p4"]
            ),

            "truth_at_top2": (
                t["truth_at_top2"]
            ),

            "truth_at_top3": (
                t["truth_at_top3"]
            ),

            "p4_top2_ceiling": (
                t["p4_top2_rescue_ceiling"]
            ),

            "rank3_ceiling": (
                t["rank3_rescue_ceiling"]
            ),
        }

        for seed in P4_SEEDS:
            row[
                f"p4_seed_{seed}"
            ] = (
                t[
                    "p4_0_seed_acc"
                ][
                    str(seed)
                ]
            )

            row[
                f"final_seed_{seed}"
            ] = (
                t[
                    "final_seed_acc"
                ][
                    str(seed)
                ]
            )

        fold_rows.append(
            row
        )

    save_csv(
        fold_rows,
        Path(
            args.output_base_dir
        )
        /
        "fold_summary.csv",
    )

    seed_rows = []

    seed_final_means = {}

    for seed in P4_SEEDS:
        p4s = np.asarray(
            [
                s["test"][
                    "p4_0_seed_acc"
                ][
                    str(seed)
                ]
                for s in summaries
            ],
            dtype=np.float64,
        )

        fins = np.asarray(
            [
                s["test"][
                    "final_seed_acc"
                ][
                    str(seed)
                ]
                for s in summaries
            ],
            dtype=np.float64,
        )

        seed_final_means[
            seed
        ] = float(
            fins.mean()
        )

        seed_rows.append({
            "seed": seed,

            "mean_p4_0_acc": float(
                p4s.mean()
            ),
            "std_p4_0_across_folds": float(
                p4s.std(
                    ddof=1
                )
            ),

            "mean_final_acc": float(
                fins.mean()
            ),
            "std_final_across_folds": float(
                fins.std(
                    ddof=1
                )
            ),

            "mean_p43_delta": float(
                (
                    fins-p4s
                ).mean()
            ),

            "gap_vs_eatlm": float(
                fins.mean()
                -
                EATLM_ACC
            ),
        })

    save_csv(
        seed_rows,
        Path(
            args.output_base_dir
        )
        /
        "seed_summary.csv",
    )

    mean_pure = float(
        pure.mean()
    )

    mean_p4 = float(
        p4mean.mean()
    )

    mean_final = float(
        finalmean.mean()
    )

    if mean_final > EATLM_ACC:
        verdict = (
            "SUCCESS_10FOLD_MEAN_EXCEEDS_EATLM"
        )
        next_step = (
            "Freeze B-cell P4-0+P4-3 performance result. "
            "Do not add a new method merely for benchmark gain; "
            "move to reproducibility, significance, and manuscript reporting."
        )
    else:
        verdict = (
            "CURRENT_FROZEN_METHOD_BELOW_EATLM_10FOLD"
        )
        next_step = (
            "The true benchmark gap is now quantified. "
            "Do not tune P4/P4-3 on these TEST results. "
            "Any next attempt must be a predeclared independent "
            "representation-level method."
        )

    final = {
        "experiment": (
            "B-cell frozen P4-0 + P4-3 "
            "uniform 10-fold final benchmark v1"
        ),

        "folds": folds,

        "comparison": {
            "eatlm_acc": EATLM_ACC,
            "same_10fold_benchmark_protocol": True,
            "retrospective_benchmark_note": (
                "Earlier method-development experiments used some folds. "
                "This script does not perform fold-specific tuning and never "
                "uses source-fold TEST labels for P4/P4-3 training or selection."
            ),
        },

        "primary": {
            "pure_10fold_mean": (
                mean_pure
            ),
            "pure_10fold_std": float(
                pure.std(
                    ddof=1
                )
            ),

            "p4_0_10fold_mean": (
                mean_p4
            ),
            "p4_0_10fold_std": float(
                p4mean.std(
                    ddof=1
                )
            ),

            "p4_0_mean_gain_vs_pure": float(
                d_p4.mean()
            ),

            "final_10fold_mean": (
                mean_final
            ),
            "final_10fold_std": float(
                finalmean.std(
                    ddof=1
                )
            ),

            "final_mean_gain_vs_pure": float(
                d_final.mean()
            ),

            "p43_mean_delta_vs_p4": float(
                d_p43.mean()
            ),

            "positive_p4_folds": int(
                np.sum(
                    d_p4 > 0
                )
            ),

            "positive_final_vs_pure_folds": int(
                np.sum(
                    d_final > 0
                )
            ),

            "positive_p43_folds": int(
                np.sum(
                    d_p43 > 0
                )
            ),

            "mean_truth_at_top2": float(
                top2.mean()
            ),

            "mean_truth_at_top3": float(
                top3.mean()
            ),

            "gap_vs_eatlm": float(
                mean_final
                -
                EATLM_ACC
            ),

            "verdict": verdict,
            "next_step": next_step,
        },

        "seed_10fold_final_means": {
            str(k): v
            for k,v
            in seed_final_means.items()
        },

        "fold_metrics": summaries,
    }

    save_json(
        final,
        Path(
            args.output_base_dir
        )
        /
        "final_summary.json",
    )

    print("\n" + "="*178)
    print(
        "B-CELL — FROZEN P4-0 + P4-3 "
        "UNIFORM 10-FOLD FINAL BENCHMARK"
    )
    print("="*178)

    print(
        "Fold | Pure       | P4-0 mean  | Final mean | "
        "dP4        | dP43       | dFinal"
    )

    print("-"*178)

    for i,s in enumerate(
        summaries
    ):
        print(
            f"{int(s['fold']):4d} | "
            f"{pure[i]:.9f} | "
            f"{p4mean[i]:.9f} | "
            f"{finalmean[i]:.9f} | "
            f"{d_p4[i]:+.9f} | "
            f"{d_p43[i]:+.9f} | "
            f"{d_final[i]:+.9f}"
        )

    print("-"*178)

    print(
        f"Pure-SFT 10-fold ACC                       : "
        f"{mean_pure:.9f} ± "
        f"{pure.std(ddof=1):.9f}"
    )

    print(
        f"P4-0 10-fold ACC                           : "
        f"{mean_p4:.9f} ± "
        f"{p4mean.std(ddof=1):.9f}"
    )

    print(
        f"P4-0 mean gain vs Pure                     : "
        f"{d_p4.mean():+.9f}"
    )

    print(
        f"P4-0 + P4-3 10-fold ACC                    : "
        f"{mean_final:.9f} ± "
        f"{finalmean.std(ddof=1):.9f}"
    )

    print(
        f"Final mean gain vs Pure                     : "
        f"{d_final.mean():+.9f}"
    )

    print(
        f"P4-3 mean incremental gain                  : "
        f"{d_p43.mean():+.9f}"
    )

    print(
        f"Positive folds P4 / Final / P4-3            : "
        f"{np.sum(d_p4>0)}/{len(folds)} / "
        f"{np.sum(d_final>0)}/{len(folds)} / "
        f"{np.sum(d_p43>0)}/{len(folds)}"
    )

    print(
        f"Mean truth@Top2 / truth@Top3                : "
        f"{top2.mean():.6f} / "
        f"{top3.mean():.6f}"
    )

    print("-"*178)

    for r in seed_rows:
        print(
            f"Seed {int(r['seed']):4d} "
            f"10-fold final ACC                       : "
            f"{r['mean_final_acc']:.9f} ± "
            f"{r['std_final_across_folds']:.9f} | "
            f"gap EATLM={r['gap_vs_eatlm']:+.9f}"
        )

    print("-"*178)

    print(
        f"EATLM 10-fold ACC                           : "
        f"{EATLM_ACC:.9f}"
    )

    print(
        f"Our final gap vs EATLM                      : "
        f"{mean_final-EATLM_ACC:+.9f}"
    )

    print(
        f"VERDICT                                     : "
        f"{verdict}"
    )

    print(
        f"NEXT STEP                                   : "
        f"{next_step}"
    )

    print(
        f"Output                                      : "
        f"{args.output_base_dir}"
    )

    print("="*178)

    return final


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()

    if (
        str(
            args.device
        ).startswith(
            "cuda"
        )
        and
        not torch.cuda.is_available()
    ):
        raise RuntimeError(
            "CUDA requested but unavailable"
        )

    p4,p43,p4_path,p43_path = (
        load_cores(
            args
        )
    )

    if args.summarize_only:
        aggregate(
            args,
            parse_folds(
                args.summary_folds
            ),
        )
        return

    folds = parse_folds(
        args.folds
    )

    root = Path(
        args.output_base_dir
    )

    root.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "[OOF] building stable-row repeated-holdout "
        "Pure-SFT TEST prediction index from all "
        "10 retained fold TEST caches...",
        flush=True,
    )

    (
        row_prediction_index,
        stable_id,
        oof_meta,
    ) = build_crossfold_row_prediction_index(
        args
    )

    print(
        f"[OOF] stable row ID field: {stable_id}; "
        f"rows ever held out={oof_meta['unique_rows_ever_seen_in_test']:,}; "
        f"mean TEST occurrences/indexed row="
        f"{oof_meta['test_occurrences_per_indexed_row_mean']:.3f}",
        flush=True,
    )

    if args.preflight_only:
        train_seqs0, _ = read_arrow_split(
            Path(args.data_base_dir) / "fold_0" / "train"
        )
        (
            p0,
            c0,
            v0,
            _,
        ) = build_source_train_oof(
            args=args,
            source_fold=0,
            train_seqs=train_seqs0,
            row_prediction_index=row_prediction_index,
            stable_id=stable_id,
            out_path=(
                Path(args.output_base_dir)
                / "fold_0"
                / "train_oof_probs.npz"
            ),
        )
        audit = validate_fold0_oof_against_frozen_reference(
            p0,
            c0,
            v0,
        )
        save_json(
            {
                "status": "PREFLIGHT_PASS",
                "stable_id": stable_id,
                "oof_index_meta": oof_meta,
                "fold0_reference_audit": audit,
            },
            Path(args.output_base_dir) / "preflight_summary.json",
        )
        print("\n" + "="*150)
        print("B-CELL P4/P4-3 10-FOLD PREFLIGHT — PASS")
        print("="*150)
        print(f"Stable row ID                : {stable_id}")
        print(f"Fold0 OOF covered            : {int(v0.sum()):,}/{len(v0):,} ({v0.mean():.3%})")
        print(f"Fold0 mean OOF count         : {float(c0[v0].mean()):.6f}")
        print("Frozen Fold0 OOF reproduction: PASS")
        print("P4/P4-3 training             : NOT STARTED")
        print("="*150)
        return

    protocol = {
        "experiment": (
            "Frozen P4-0 + P4-3 "
            "uniform 10-fold final benchmark v1"
        ),

        "method_development": False,

        "eatlm_reference_acc": (
            EATLM_ACC
        ),

        "oof_construction": (
            "Repeated-holdout row-level cross-fitting: use stable "
            "original_id/sample_id/seq_index; for each source-fold TRAIN row, "
            "softmax retained predictions from all OTHER holdouts where that "
            "same row occurs in TEST, then average probabilities. Coverage is "
            "partial by design; only covered TRAIN rows enter P4/P4-3."
        ),

        "p4_0": {
            "K": K,
            "seeds": list(
                P4_SEEDS
            ),
            "split": (
                "exact-sequence-group "
                "deterministic 70/30"
            ),
            "split_seed": (
                P4_SPLIT_SEED
            ),
            "hidden": 64,
            "dropout": .10,
            "lr": 5e-4,
            "weight_decay": 1e-4,
            "epochs": 80,
            "patience": 10,
        },

        "p4_3": {
            "seed": P43_SEED,
            "split": (
                "exact-sequence-group "
                "90/10"
            ),
            "hidden": 64,
            "dropout": .10,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "epochs": 60,
            "patience": 8,
            "threshold_policy": (
                "existing frozen P4-3 "
                "inner-valid net-correct rule"
            ),
        },

        "source_fold_test_policy": (
            "No source-fold TEST labels are used "
            "for model fitting, checkpoint selection, "
            "normalization, or threshold selection."
        ),

        "core_scripts": {
            "p4": str(
                p4_path
            ),
            "p43": str(
                p43_path
            ),
        },

        "oof_index_meta": (
            oof_meta
        ),
    }

    save_json(
        protocol,
        root
        /
        "protocol.json",
    )

    for fold in folds:
        run_fold(
            args=args,
            p4=p4,
            p43=p43,
            fold=fold,
            row_prediction_index=(
                row_prediction_index
            ),
            stable_id=(
                stable_id
            ),
            oof_index_meta=(
                oof_meta
            ),
        )

    summary_folds = (
        parse_folds(
            args.summary_folds
        )
    )

    if set(
        summary_folds
    ).issubset(
        set(folds)
    ):
        aggregate(
            args,
            summary_folds,
        )
    else:
        print(
            f"[partial run] completed folds={folds}. "
            f"After all {summary_folds} finish run "
            "--summarize_only.",
            flush=True,
        )


if __name__ == "__main__":
    main()
