#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Whole-sequence memory for B-cell maturation.

This script implements the high-confidence sequence-memory component used
in the final RetriAntibody B-cell pipeline.

For each query, all training sequences at the strict minimum Levenshtein
distance are collected. The relational prediction is replaced only when:

    minimum Levenshtein distance <= 6
    and the nearest-neighbor labels are unanimous.

Retrieval memory is restricted to the training partition of each fold.
"""

import argparse
import csv
import json
import math
import time
import re
import random
from functools import lru_cache
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

try:
    from datasets import load_from_disk
except Exception:
    load_from_disk = None

CLASS_NAMES = [
    "immature_b_cell",
    "transitional_b_cell",
    "mature_b_cell",
    "plasmacytes_PC",
    "memory_IgD-",
    "memory_IgD+",
]

LABEL_ALIASES = {
    "immature_b_cell": 0, "immature": 0, "immature b cell": 0,
    "transitional_b_cell": 1, "transitional": 1, "transitional b cell": 1,
    "mature_b_cell": 2, "mature": 2, "mature b cell": 2,
    "plasmacytes_pc": 3, "plasmacytes": 3, "plasmacyte": 3, "pc": 3,
    "memory_igd-": 4, "memory igd-": 4, "memory_igd_neg": 4,
    "memory_igd+": 5, "memory igd+": 5, "memory_igd_pos": 5,
}

SEQ_KEYS = (
    "sequence", "seq", "input_sequence", "full_sequence",
    "heavy_sequence", "aa_sequence", "amino_acid_sequence",
)
LABEL_KEYS = (
    "label", "label_id", "target", "target_id", "class", "class_id",
    "answer", "output",
)
ID_KEYS = ("original_id", "sample_id", "seq_index", "id", "row_id")

PRED_1D_KEYS = (
    "final_pred", "final_preds", "pred_final", "preds_final",
    "y_pred", "pred", "preds", "prediction", "predictions",
)
PRED_2D_KEYS = (
    "final_probs", "probs_final", "final_prob", "probs",
    "probabilities", "final_logits", "logits_final", "logits",
)
TRUE_KEYS = ("y_true", "true_labels", "labels", "targets", "target", "y")


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument(
        "--fold-root", type=Path,
        default=Path("/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/QAs/"
                     "stage2_sft_bcell_10holdout_seed888_clean"),
    )
    p.add_argument(
        "--pred-root", type=Path,
        default=Path("/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM"),
        help="Root recursively searched for final_arrays_seed_*.npz if --pred-template is omitted.",
    )
    p.add_argument(
        "--pred-template", type=str, default=None,
        help="Exact NPZ path template with {fold} and {seed}; recommended if auto-discovery is ambiguous.",
    )
    p.add_argument("--pred-key", type=str, default=None)
    p.add_argument("--true-key", type=str, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 888, 2026])
    p.add_argument("--folds", type=int, nargs="+", default=list(range(10)))
    p.add_argument(
        "--outdir", type=Path,
        default=Path("/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/analysis/"
                     "bcell_full_editdistance_redundancy_sweep_v1"),
    )
    p.add_argument(
        "--sequence-normalization", choices=["strict", "canonical"], default="strict",
        help="Primary analysis should use strict. canonical removes all whitespace and uppercases.",
    )
    p.add_argument(
        "--allow-unverified-alignment", action="store_true",
        help="Allow NPZ without ground-truth vector; not recommended.",
    )
    p.add_argument(
        "--allow-multiple-pred-candidates", action="store_true",
        help="If multiple NPZ files are found, use newest mtime. Avoid for the final run.",
    )
    p.add_argument(
        "--max-distance", type=int, default=10,
        help="Maximum minimum Levenshtein distance explored by the redundancy sweep. Must be >= 3.",
    )
    p.add_argument(
        "--purity-grid", type=float, nargs="+",
        default=[0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00],
        help=(
            "Exploratory row-level nearest-neighbor label-purity thresholds. "
            "These are diagnostic/test-tuned candidates, not predeclared final rules."
        ),
    )
    return p.parse_args()


def normalize_sequence(x, mode):
    if x is None:
        raise ValueError("Sequence is None")
    s = str(x)
    if mode == "strict":
        return s.strip()
    return re.sub(r"\s+", "", s).upper()


def parse_label(x):
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, bool):
        raise ValueError(f"Boolean is not a valid class label: {x}")
    if isinstance(x, (int, np.integer)):
        y = int(x)
        if 0 <= y < 6:
            return y
        if 15 <= y <= 20:  # Qwen native label token IDs
            return y - 15
        raise ValueError(f"Integer label outside expected range: {x}")
    if isinstance(x, float) and float(x).is_integer():
        return parse_label(int(x))

    s = str(x).strip()
    if re.fullmatch(r"[-+]?\d+", s):
        return parse_label(int(s))

    sl = s.lower().replace("−", "-").strip()
    for prefix in ("label:", "class:", "answer:"):
        if sl.startswith(prefix):
            sl = sl[len(prefix):].strip()
    if sl in LABEL_ALIASES:
        return LABEL_ALIASES[sl]
    for i, name in enumerate(CLASS_NAMES):
        if sl == name.lower():
            return i
    raise ValueError(f"Cannot parse label {x!r}; expected one of {CLASS_NAMES} or IDs 0..5")


def get_first(row, keys):
    for k in keys:
        if k in row and row[k] is not None:
            return k, row[k]
    return None, None


def read_jsonl(path, seq_mode):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise TypeError(f"{path}:{line_no}: row is not a JSON object")

            sk, sv = get_first(obj, SEQ_KEYS)
            lk, lv = get_first(obj, LABEL_KEYS)
            ik, iv = get_first(obj, ID_KEYS)
            if sk is None:
                raise KeyError(
                    f"{path}:{line_no}: no sequence key. Tried {SEQ_KEYS}; keys={sorted(obj.keys())}"
                )
            if lk is None:
                raise KeyError(
                    f"{path}:{line_no}: no label key. Tried {LABEL_KEYS}; keys={sorted(obj.keys())}"
                )
            rows.append({
                "sequence": normalize_sequence(sv, seq_mode),
                "label": parse_label(lv),
                "row_id": None if ik is None else str(iv),
            })
    if not rows:
        raise RuntimeError(f"No rows read from {path}")
    return rows


def resolve_fold_dir(fold_root, fold):
    fold_dirs = [fold_root / f"fold_{fold}", fold_root / f"fold{fold}", fold_root / str(fold)]
    fold_dir = next((p for p in fold_dirs if p.is_dir()), None)
    if fold_dir is None:
        raise FileNotFoundError(f"Cannot find fold directory for fold={fold} under {fold_root}")
    return fold_dir


def hf_row_to_standard(obj, source_desc, row_index, seq_mode):
    obj = dict(obj)
    sk, sv = get_first(obj, SEQ_KEYS)
    lk, lv = get_first(obj, LABEL_KEYS)
    ik, iv = get_first(obj, ID_KEYS)
    if sk is None:
        raise KeyError(
            f"{source_desc}: row {row_index}: no sequence key. "
            f"Tried {SEQ_KEYS}; keys={sorted(obj.keys())}"
        )
    if lk is None:
        raise KeyError(
            f"{source_desc}: row {row_index}: no label key. "
            f"Tried {LABEL_KEYS}; keys={sorted(obj.keys())}"
        )
    return {
        "sequence": normalize_sequence(sv, seq_mode),
        "label": parse_label(lv),
        "row_id": None if ik is None else str(iv),
    }


def load_fold_splits(fold_root, fold, seq_mode):
    """Load one repeated holdout.

    Primary format: Hugging Face DatasetDict saved with save_to_disk(), exactly as
    the B-cell pipeline uses it: load_from_disk(fold_X)["train"/"test"].
    Also supports separately saved fold_X/train and fold_X/test Dataset dirs.
    JSON/JSONL is retained only as a legacy fallback.
    """
    fold_dir = resolve_fold_dir(fold_root, fold)
    hf_errors = []

    if load_from_disk is not None:
        # Preferred: the whole fold is a DatasetDict.
        try:
            ds = load_from_disk(str(fold_dir))
            if hasattr(ds, "keys") and "train" in ds and "test" in ds:
                tr = ds["train"]
                te = ds["test"]
                train_rows = [hf_row_to_standard(tr[i], f"{fold_dir}::train", i, seq_mode)
                              for i in range(len(tr))]
                test_rows = [hf_row_to_standard(te[i], f"{fold_dir}::test", i, seq_mode)
                             for i in range(len(te))]
                return train_rows, test_rows, f"{fold_dir}::train", f"{fold_dir}::test"
            hf_errors.append("whole-fold load succeeded but object has no train/test keys")
        except Exception as e:
            hf_errors.append(f"whole-fold load: {type(e).__name__}: {e}")

        # Alternate HF layout: train/ and test/ saved separately.
        train_dir = fold_dir / "train"
        test_dir = fold_dir / "test"
        if train_dir.is_dir() and test_dir.is_dir():
            try:
                tr = load_from_disk(str(train_dir))
                te = load_from_disk(str(test_dir))
                train_rows = [hf_row_to_standard(tr[i], str(train_dir), i, seq_mode)
                              for i in range(len(tr))]
                test_rows = [hf_row_to_standard(te[i], str(test_dir), i, seq_mode)
                             for i in range(len(te))]
                return train_rows, test_rows, str(train_dir), str(test_dir)
            except Exception as e:
                hf_errors.append(f"split-dir load: {type(e).__name__}: {e}")
    else:
        hf_errors.append("cannot import datasets.load_from_disk")

    # Legacy JSON/JSONL fallback.
    def find_json(split):
        exact_names = [
            f"{split}.jsonl", f"{split}.json", f"{split}_data.jsonl",
            f"{split}_dataset.jsonl", f"{split}_qa.jsonl", f"{split}_qas.jsonl",
        ]
        direct = [fold_dir / n for n in exact_names if (fold_dir / n).is_file()]
        if len(direct) == 1:
            return direct[0]
        cands = sorted(set(list(fold_dir.rglob(f"*{split}*.jsonl")) +
                           list(fold_dir.rglob(f"*{split}*.json"))))
        cands = [p for p in cands if p.is_file()]
        if len(cands) == 1:
            return cands[0]
        return None

    train_file = find_json("train")
    test_file = find_json("test")
    if train_file is not None and test_file is not None:
        return (read_jsonl(train_file, seq_mode), read_jsonl(test_file, seq_mode),
                str(train_file), str(test_file))

    raise FileNotFoundError(
        f"Cannot load fold {fold} from {fold_dir}. Expected Hugging Face DatasetDict "
        f"or fold_X/train + fold_X/test Dataset directories. Loader details: {hf_errors}"
    )

def fold_in_path(path, fold):
    s = str(path).lower()
    pats = [rf"(^|[/_\-])fold[_\-]?{fold}([/_\-]|$)", rf"[/\\]{fold}[/\\]"]
    return any(re.search(p, s) for p in pats)


def resolve_pred_file(pred_root, pred_template, fold, seed, allow_multiple):
    if pred_template:
        p = Path(pred_template.format(fold=fold, seed=seed))
        if not p.is_file():
            raise FileNotFoundError(f"Prediction file does not exist: {p}")
        return p

    exact_name = f"final_arrays_seed_{seed}.npz"
    cands = [p for p in pred_root.rglob(exact_name) if p.is_file() and fold_in_path(p, fold)]
    if not cands:
        cands = [
            p for p in pred_root.rglob(f"*final*seed*{seed}*.npz")
            if p.is_file() and fold_in_path(p, fold)
        ]
    cands = sorted(set(cands))
    if len(cands) == 1:
        return cands[0]
    if len(cands) == 0:
        raise FileNotFoundError(
            f"No final prediction NPZ for fold={fold}, seed={seed} under {pred_root}. "
            "Use --pred-template."
        )
    if not allow_multiple:
        msg = "\n  ".join(str(p) for p in cands)
        raise RuntimeError(
            f"Multiple prediction NPZ candidates for fold={fold}, seed={seed}:\n  {msg}\n"
            "Use --pred-template so the final run cannot accidentally select stale arrays."
        )
    return max(cands, key=lambda p: p.stat().st_mtime)


def array_to_pred(a):
    a = np.asarray(a)
    if a.ndim == 1:
        return np.asarray([parse_label(x) for x in a], dtype=np.int64)
    if a.ndim == 2 and a.shape[1] == 6:
        return np.argmax(a, axis=1).astype(np.int64)
    raise ValueError(f"Unsupported prediction-array shape: {a.shape}")


def choose_npz_pred_key(z, requested):
    if requested:
        if requested not in z.files:
            raise KeyError(f"--pred-key={requested!r} not in NPZ keys={z.files}")
        return requested

    for k in PRED_1D_KEYS:
        if k in z.files and np.asarray(z[k]).ndim == 1:
            return k
    for k in PRED_2D_KEYS:
        if k in z.files:
            a = np.asarray(z[k])
            if a.ndim == 2 and a.shape[1] == 6:
                return k

    scored = []
    for k in z.files:
        a = np.asarray(z[k])
        if not (a.ndim == 1 or (a.ndim == 2 and a.shape[1] == 6)):
            continue
        kl = k.lower()
        score = 10 * ("final" in kl) + 5 * ("pred" in kl) + 3 * ("prob" in kl or "logit" in kl)
        if "label" in kl or "true" in kl or kl in {"y", "target", "targets"}:
            score -= 20
        scored.append((score, k))
    scored.sort(reverse=True)
    if not scored or scored[0][0] <= 0:
        raise KeyError(f"Cannot auto-detect prediction key in NPZ; keys={z.files}. Use --pred-key.")
    if len(scored) > 1 and scored[0][0] == scored[1][0]:
        raise KeyError(f"Ambiguous prediction keys {scored[:5]}; use --pred-key.")
    return scored[0][1]


def choose_npz_true_key(z, requested):
    if requested:
        if requested not in z.files:
            raise KeyError(f"--true-key={requested!r} not in NPZ keys={z.files}")
        return requested
    for k in TRUE_KEYS:
        if k in z.files and np.asarray(z[k]).ndim == 1:
            return k
    return None


def load_frozen_pred(npz_path, expected_true, pred_key, true_key, allow_unverified_alignment):
    with np.load(npz_path, allow_pickle=False) as z:
        pk = choose_npz_pred_key(z, pred_key)
        pred = array_to_pred(z[pk])
        tk = choose_npz_true_key(z, true_key)
        npz_true = None
        if tk is not None:
            npz_true = np.asarray([parse_label(x) for x in np.asarray(z[tk]).reshape(-1)], dtype=np.int64)

    if len(pred) != len(expected_true):
        raise ValueError(f"{npz_path}: pred length {len(pred)} != TEST length {len(expected_true)}")

    if npz_true is None:
        if not allow_unverified_alignment:
            raise RuntimeError(
                f"{npz_path}: no ground-truth vector found; TEST-order alignment cannot be verified. "
                "Pass --allow-unverified-alignment only after independently checking order."
            )
    else:
        if len(npz_true) != len(expected_true):
            raise ValueError(f"{npz_path}: y_true length mismatch")
        bad = np.flatnonzero(npz_true != expected_true)
        if len(bad):
            i = int(bad[0])
            raise RuntimeError(
                f"{npz_path}: TEST alignment mismatch at index {i}: NPZ={npz_true[i]}, JSONL={expected_true[i]}"
            )
    return pred, pk, tk


def check_row_disjoint(train_rows, test_rows):
    tr_ids = [r["row_id"] for r in train_rows if r["row_id"] is not None]
    te_ids = [r["row_id"] for r in test_rows if r["row_id"] is not None]
    if tr_ids and te_ids:
        overlap = set(tr_ids) & set(te_ids)
        if overlap:
            raise RuntimeError(f"Stable row-ID leakage within holdout: {len(overlap)} overlapping IDs")


def build_exact_memory(train_rows):
    memory = defaultdict(Counter)
    for r in train_rows:
        memory[r["sequence"]][r["label"]] += 1
    return memory


def derive_memory_labels(memory, test_sequences):
    n = len(test_sequences)
    overlap = np.zeros(n, dtype=bool)
    unanimous = np.zeros(n, dtype=bool)
    conflict = np.zeros(n, dtype=bool)
    majority_available = np.zeros(n, dtype=bool)
    unanimous_label = np.full(n, -1, dtype=np.int64)
    majority_label = np.full(n, -1, dtype=np.int64)

    for i, seq in enumerate(test_sequences):
        c = memory.get(seq)
        if not c:
            continue
        overlap[i] = True
        if len(c) == 1:
            unanimous[i] = True
            y = next(iter(c.keys()))
            unanimous_label[i] = y
            majority_available[i] = True
            majority_label[i] = y
        else:
            conflict[i] = True
            most = c.most_common()
            if most[0][1] > most[1][1]:
                majority_available[i] = True
                majority_label[i] = most[0][0]

    return {
        "overlap": overlap,
        "unanimous": unanimous,
        "conflict": conflict,
        "majority_available": majority_available,
        "unanimous_label": unanimous_label,
        "majority_label": majority_label,
    }



def _hamming_distance_is_one(a: str, b: str) -> bool:
    """Exact test for same-length substitution distance == 1."""
    if len(a) != len(b):
        return False
    mismatches = 0
    for x, y in zip(a, b):
        if x != y:
            mismatches += 1
            if mismatches > 1:
                return False
    return mismatches == 1


def derive_n1_memory_labels(memory, test_sequences, exact_overlap, verbose=True):
    """
    Find ALL same-fold TRAIN sequences at Levenshtein distance exactly 1
    for TEST queries that have NO exact TRAIN match.

    Covered edit types:
      1) one substitution  (same length)
      2) one deletion from query  -> TRAIN is one residue shorter
      3) one insertion into query -> TRAIN is one residue longer

    The implementation avoids all-pairs edit distance:
      - query-deletion exact hash lookup for shorter TRAIN neighbors;
      - half-string blocking + exact Hamming-1 verification for substitutions;
      - train-deletion exact hash lookup for longer TRAIN neighbors.

    A query is N1-unanimous only when ALL matched d=1 TRAIN ROW labels
    collapse to exactly one class. Duplicate TRAIN rows therefore contribute
    their labels; any label conflict disables the override.

    IMPORTANT:
      N1 is evaluated ONLY when there is no exact TRAIN sequence match.
      Exact-conflict cases are deliberately NOT handed to N1.
    """
    t0 = time.time()
    n = len(test_sequences)

    # Unique non-exact TEST sequences. A TEST sequence can itself repeat.
    query_to_indices = defaultdict(list)
    for i, seq in enumerate(test_sequences):
        if not bool(exact_overlap[i]):
            query_to_indices[seq].append(i)

    unique_queries = list(query_to_indices.keys())
    query_set = set(unique_queries)
    query_lengths = {len(q) for q in unique_queries}

    # Sparse: typically only a small fraction will have d=1 TRAIN neighbors.
    neighbors = defaultdict(set)  # query sequence -> set of unique TRAIN sequences

    # ------------------------------------------------------------------
    # Case A: TRAIN is one residue SHORTER than query.
    # q -> delete one residue -> exact TRAIN sequence.
    # ------------------------------------------------------------------
    for q in unique_queries:
        seen_deleted = set()
        for i in range(len(q)):
            cand = q[:i] + q[i + 1:]
            if cand in seen_deleted:
                continue
            seen_deleted.add(cand)
            if cand in memory:
                neighbors[q].add(cand)

    # ------------------------------------------------------------------
    # Case B: same length, exactly ONE substitution.
    #
    # Blocking trick:
    # If q and t differ at only one position, then at least one of the two
    # large halves (left/right) is exactly identical. We use those halves
    # only to generate candidates, then verify exact Hamming distance == 1.
    # This is exact, not approximate.
    # ------------------------------------------------------------------
    left_index = defaultdict(list)
    right_index = defaultdict(list)
    split_by_len = {}

    for q in unique_queries:
        L = len(q)
        s = L // 2
        split_by_len[L] = s
        left_index[(L, q[:s])].append(q)
        right_index[(L, q[s:])].append(q)

    for t in memory.keys():
        L = len(t)
        if L not in query_lengths:
            continue
        s = split_by_len[L]

        cands_left = left_index.get((L, t[:s]), ())
        cands_right = right_index.get((L, t[s:]), ())

        if not cands_left and not cands_right:
            continue

        # Avoid verifying the same query twice if both blocks happen to match.
        seen_q = set()
        for q in list(cands_left) + list(cands_right):
            if q in seen_q:
                continue
            seen_q.add(q)
            if q == t:
                # Should not occur because q is non-exact, but keep explicit.
                continue
            if _hamming_distance_is_one(q, t):
                neighbors[q].add(t)

    # ------------------------------------------------------------------
    # Case C: TRAIN is one residue LONGER than query.
    # t -> delete one residue -> exact query sequence.
    # ------------------------------------------------------------------
    relevant_train_lengths = {L + 1 for L in query_lengths}
    for t in memory.keys():
        if len(t) not in relevant_train_lengths:
            continue

        seen_deleted = set()
        for i in range(len(t)):
            q = t[:i] + t[i + 1:]
            if q in seen_deleted:
                continue
            seen_deleted.add(q)
            if q in query_set:
                neighbors[q].add(t)

    # ------------------------------------------------------------------
    # Aggregate ALL TRAIN-row labels across ALL unique d=1 neighbor sequences.
    # ------------------------------------------------------------------
    n1_any = np.zeros(n, dtype=bool)
    n1_unanimous = np.zeros(n, dtype=bool)
    n1_conflict = np.zeros(n, dtype=bool)
    n1_label = np.full(n, -1, dtype=np.int64)
    n1_unique_neighbor_sequences = np.zeros(n, dtype=np.int64)
    n1_neighbor_rows = np.zeros(n, dtype=np.int64)
    n1_distinct_labels = np.zeros(n, dtype=np.int64)

    for q, indices in query_to_indices.items():
        neigh = neighbors.get(q, set())
        if not neigh:
            continue

        label_counts = Counter()
        row_count = 0
        for t in neigh:
            cnt = memory[t]
            label_counts.update(cnt)
            row_count += int(sum(cnt.values()))

        is_unanimous = len(label_counts) == 1
        label = next(iter(label_counts.keys())) if is_unanimous else -1

        for i in indices:
            n1_any[i] = True
            n1_unanimous[i] = is_unanimous
            n1_conflict[i] = not is_unanimous
            n1_label[i] = label
            n1_unique_neighbor_sequences[i] = len(neigh)
            n1_neighbor_rows[i] = row_count
            n1_distinct_labels[i] = len(label_counts)

    if verbose:
        nonexact_n = int((~np.asarray(exact_overlap, dtype=bool)).sum())
        print(
            f"    N1 index built in {time.time() - t0:.1f}s | "
            f"non-exact TEST={nonexact_n:,} | "
            f"N1 any={int(n1_any.sum()):,} | "
            f"N1 unanimous={int(n1_unanimous.sum()):,} | "
            f"N1 conflict={int(n1_conflict.sum()):,}"
        )

    return {
        "n1_any": n1_any,
        "n1_unanimous": n1_unanimous,
        "n1_conflict": n1_conflict,
        "n1_label": n1_label,
        "n1_unique_neighbor_sequences": n1_unique_neighbor_sequences,
        "n1_neighbor_rows": n1_neighbor_rows,
        "n1_distinct_labels": n1_distinct_labels,
    }


# =============================================================================
# N2 support: exact Levenshtein distance + BK-tree
# =============================================================================

# Prefer a compiled backend if the environment already has one.
# Otherwise use an exact Myers bit-vector implementation (Python big ints),
# which supports arbitrary sequence length and is much faster than O(L^2)
# dynamic programming for these antibody sequences.
_LEV_BACKEND = "myers_python"
try:
    from rapidfuzz.distance import Levenshtein as _RFLevenshtein
    _LEV_BACKEND = "rapidfuzz"
except Exception:
    _RFLevenshtein = None

try:
    import Levenshtein as _PyLevenshtein
    if _RFLevenshtein is None:
        _LEV_BACKEND = "python-Levenshtein"
except Exception:
    _PyLevenshtein = None


@lru_cache(maxsize=250000)
def _compile_myers_pattern(pattern):
    """
    Compile character bitmasks for exact Myers Levenshtein distance.
    Cached because BK-tree nodes are reused across many queries.
    """
    m = len(pattern)
    peq = {}
    for i, ch in enumerate(pattern):
        peq[ch] = peq.get(ch, 0) | (1 << i)
    if m == 0:
        return m, peq, 0, 0
    mask = (1 << m) - 1
    highbit = 1 << (m - 1)
    return m, peq, mask, highbit


def _myers_levenshtein(pattern, text_):
    """Exact unit-cost Levenshtein distance using Python arbitrary-width ints."""
    if pattern == text_:
        return 0
    if not pattern:
        return len(text_)
    if not text_:
        return len(pattern)

    # Keep the first argument as the cached pattern; this is advantageous in
    # BK-tree search because tree-node strings are repeatedly compared.
    m, peq, mask, highbit = _compile_myers_pattern(pattern)

    pv = mask
    mv = 0
    score = m

    for ch in text_:
        eq = peq.get(ch, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | ~(xh | pv)
        mh = pv & xh

        if ph & highbit:
            score += 1
        elif mh & highbit:
            score -= 1

        ph = ((ph << 1) | 1) & mask
        mh = (mh << 1) & mask
        pv = (mh | ~(xv | ph)) & mask
        mv = ph & xv

    return int(score)


def lev_distance(a, b):
    """Exact Levenshtein distance; deterministic and metric."""
    if _RFLevenshtein is not None:
        return int(_RFLevenshtein.distance(a, b))
    if _PyLevenshtein is not None:
        return int(_PyLevenshtein.distance(a, b))
    return _myers_levenshtein(a, b)


class BKTree:
    """
    Exact BK-tree for a metric distance.

    Each node stores one unique TRAIN sequence. search(q, r) returns every
    stored sequence with Levenshtein distance <= r. No approximation.
    """

    def __init__(self, distance_fn):
        self.distance_fn = distance_fn
        self.words = []
        self.children = []  # list[dict[edge_distance -> child_index]]

    def __len__(self):
        return len(self.words)

    def add(self, word):
        if not self.words:
            self.words.append(word)
            self.children.append({})
            return

        idx = 0
        while True:
            d = self.distance_fn(self.words[idx], word)
            if d == 0:
                return
            child = self.children[idx].get(d)
            if child is None:
                new_idx = len(self.words)
                self.words.append(word)
                self.children.append({})
                self.children[idx][d] = new_idx
                return
            idx = child

    def search(self, query, radius):
        if not self.words:
            return []

        out = []
        stack = [0]
        while stack:
            idx = stack.pop()
            word = self.words[idx]
            d = self.distance_fn(word, query)

            if d <= radius:
                out.append((word, d))

            lo = d - radius
            hi = d + radius
            for edge, child_idx in self.children[idx].items():
                if lo <= edge <= hi:
                    stack.append(child_idx)

        return out


def build_length_bucketed_bk_trees(memory, seed=20261028, verbose=True):
    """
    Build one BK-tree per TRAIN sequence length.

    A Levenshtein-d=2 neighbor can only differ in length by at most 2, so a
    query only searches five small length buckets: L-2,...,L+2.
    This changes runtime only; it does not change the exact neighbor set.
    """
    t0 = time.time()
    by_len = defaultdict(list)
    for seq in memory.keys():
        by_len[len(seq)].append(seq)

    trees = {}
    total = 0
    for L in sorted(by_len):
        words = list(by_len[L])
        # Deterministic shuffle improves tree balance without affecting results.
        rng = random.Random(seed + 1009 * L)
        rng.shuffle(words)

        tree = BKTree(lev_distance)
        for w in words:
            tree.add(w)
        trees[L] = tree
        total += len(tree)

    if verbose:
        print(
            f"    N2 BK-trees built in {time.time() - t0:.1f}s | "
            f"backend={_LEV_BACKEND} | length buckets={len(trees)} | "
            f"unique TRAIN seqs={total:,}"
        )
    return trees


def derive_n2_memory_labels(memory, trees_by_len, test_sequences, exact_overlap, n1_any, verbose=True):
    """
    Strict minimum-distance N2 memory.

    Eligibility:
      - NO exact TRAIN sequence match, AND
      - NO Levenshtein-distance-1 TRAIN neighbor of any label.

    Thus, for an eligible query, if BK-tree search finds sequences within
    radius 2, every returned nonzero neighbor must be at distance exactly 2.
    We still explicitly filter d == 2 as a safety check.

    Override eligibility:
      ALL TRAIN ROW labels across ALL d=2 neighbor sequences must be unanimous.

    Important:
      - If a query has conflicting d=1 neighbors, it is NOT allowed to skip
        them and use d=2. This keeps N2 a true minimum-distance rule.
      - No K, similarity threshold, class threshold, confidence, or learned
        router is used.
    """
    t0 = time.time()
    n = len(test_sequences)
    exact_overlap = np.asarray(exact_overlap, dtype=bool)
    n1_any = np.asarray(n1_any, dtype=bool)

    eligible = (~exact_overlap) & (~n1_any)

    query_to_indices = defaultdict(list)
    for i, seq in enumerate(test_sequences):
        if eligible[i]:
            query_to_indices[seq].append(i)

    n2_any = np.zeros(n, dtype=bool)
    n2_unanimous = np.zeros(n, dtype=bool)
    n2_conflict = np.zeros(n, dtype=bool)
    n2_label = np.full(n, -1, dtype=np.int64)
    n2_unique_neighbor_sequences = np.zeros(n, dtype=np.int64)
    n2_neighbor_rows = np.zeros(n, dtype=np.int64)
    n2_distinct_labels = np.zeros(n, dtype=np.int64)

    unique_queries = list(query_to_indices.keys())

    for qi, q in enumerate(unique_queries):
        L = len(q)
        neigh = set()

        # Exact radius-2 search in only the five feasible length buckets.
        for Lt in range(L - 2, L + 3):
            tree = trees_by_len.get(Lt)
            if tree is None:
                continue
            for t, d in tree.search(q, radius=2):
                if d == 2:
                    neigh.add(t)

        if not neigh:
            continue

        label_counts = Counter()
        row_count = 0
        for t in neigh:
            cnt = memory[t]
            label_counts.update(cnt)
            row_count += int(sum(cnt.values()))

        is_unanimous = len(label_counts) == 1
        label = next(iter(label_counts.keys())) if is_unanimous else -1

        for i in query_to_indices[q]:
            n2_any[i] = True
            n2_unanimous[i] = is_unanimous
            n2_conflict[i] = not is_unanimous
            n2_label[i] = label
            n2_unique_neighbor_sequences[i] = len(neigh)
            n2_neighbor_rows[i] = row_count
            n2_distinct_labels[i] = len(label_counts)

    if verbose:
        eligible_n = int(eligible.sum())
        print(
            f"    N2 search done in {time.time() - t0:.1f}s | "
            f"eligible(no exact/no N1-any)={eligible_n:,} | "
            f"N2 any={int(n2_any.sum()):,} | "
            f"N2 unanimous={int(n2_unanimous.sum()):,} | "
            f"N2 conflict={int(n2_conflict.sum()):,}"
        )

    return {
        "n2_search_eligible": eligible,
        "n2_any": n2_any,
        "n2_unanimous": n2_unanimous,
        "n2_conflict": n2_conflict,
        "n2_label": n2_label,
        "n2_unique_neighbor_sequences": n2_unique_neighbor_sequences,
        "n2_neighbor_rows": n2_neighbor_rows,
        "n2_distinct_labels": n2_distinct_labels,
    }


def derive_n3_memory_labels(
    memory,
    trees_by_len,
    test_sequences,
    exact_overlap,
    n1_any,
    n2_any,
    verbose=True,
):
    """
    Strict minimum-distance N3 memory.

    Eligibility:
      - no exact TRAIN sequence match;
      - no Levenshtein-distance-1 TRAIN neighbor;
      - no Levenshtein-distance-2 TRAIN neighbor.

    Therefore, for every eligible query, the minimum TRAIN edit distance is
    at least 3. We search radius 3 and retain only exact d == 3 neighbors.

    Override rule:
      all TRAIN ROW labels across all d=3 neighbor sequences must be unanimous.

    Notes:
      - N1-conflict and N2-conflict queries are NOT eligible for N3, because
        they still have a closer neighbor and cannot skip outward.
      - no K, weighting, threshold, confidence, or learned router is used.
    """
    t0 = time.time()
    n = len(test_sequences)

    exact_overlap = np.asarray(exact_overlap, dtype=bool)
    n1_any = np.asarray(n1_any, dtype=bool)
    n2_any = np.asarray(n2_any, dtype=bool)

    eligible = (~exact_overlap) & (~n1_any) & (~n2_any)

    query_to_indices = defaultdict(list)
    for i, seq in enumerate(test_sequences):
        if eligible[i]:
            query_to_indices[seq].append(i)

    n3_any = np.zeros(n, dtype=bool)
    n3_unanimous = np.zeros(n, dtype=bool)
    n3_conflict = np.zeros(n, dtype=bool)
    n3_label = np.full(n, -1, dtype=np.int64)
    n3_unique_neighbor_sequences = np.zeros(n, dtype=np.int64)
    n3_neighbor_rows = np.zeros(n, dtype=np.int64)
    n3_distinct_labels = np.zeros(n, dtype=np.int64)

    for q, indices in query_to_indices.items():
        L = len(q)
        neigh = set()

        # d=3 implies |len(train)-len(query)| <= 3.
        for Lt in range(L - 3, L + 4):
            tree = trees_by_len.get(Lt)
            if tree is None:
                continue
            for t, d in tree.search(q, radius=3):
                if d == 3:
                    neigh.add(t)

        if not neigh:
            continue

        label_counts = Counter()
        row_count = 0
        for t in neigh:
            cnt = memory[t]
            label_counts.update(cnt)
            row_count += int(sum(cnt.values()))

        is_unanimous = len(label_counts) == 1
        label = next(iter(label_counts.keys())) if is_unanimous else -1

        for i in indices:
            n3_any[i] = True
            n3_unanimous[i] = is_unanimous
            n3_conflict[i] = not is_unanimous
            n3_label[i] = label
            n3_unique_neighbor_sequences[i] = len(neigh)
            n3_neighbor_rows[i] = row_count
            n3_distinct_labels[i] = len(label_counts)

    if verbose:
        print(
            f'    N3 search done in {time.time() - t0:.1f}s | '
            f'eligible(no exact/no N1-any/no N2-any)={int(eligible.sum()):,} | '
            f'N3 any={int(n3_any.sum()):,} | '
            f'N3 unanimous={int(n3_unanimous.sum()):,} | '
            f'N3 conflict={int(n3_conflict.sum()):,}'
        )

    return {
        'n3_search_eligible': eligible,
        'n3_any': n3_any,
        'n3_unanimous': n3_unanimous,
        'n3_conflict': n3_conflict,
        'n3_label': n3_label,
        'n3_unique_neighbor_sequences': n3_unique_neighbor_sequences,
        'n3_neighbor_rows': n3_neighbor_rows,
        'n3_distinct_labels': n3_distinct_labels,
    }

def acc(y, p, mask=None):
    if mask is None:
        mask = np.ones(len(y), dtype=bool)
    if int(mask.sum()) == 0:
        return float("nan")
    return float(np.mean(y[mask] == p[mask]))


def correction_stats(y, base, new, changed_mask):
    base_ok = base == y
    new_ok = new == y
    rescue = int(np.sum(changed_mask & (~base_ok) & new_ok))
    harm = int(np.sum(changed_mask & base_ok & (~new_ok)))
    changed = int(np.sum(changed_mask))
    neutral = changed - rescue - harm
    return rescue, harm, neutral, rescue - harm, changed



def _search_exact_distance_neighbors(trees_by_len, query, distance):
    """Return all unique TRAIN sequences at exact Levenshtein distance `distance`."""
    if distance < 0:
        return set()
    if distance == 0:
        # Exact is handled directly from the memory hash in the caller.
        return set()

    L = len(query)
    neigh = set()
    for Lt in range(max(0, L - distance), L + distance + 1):
        tree = trees_by_len.get(Lt)
        if tree is None:
            continue
        for t, d in tree.search(query, radius=distance):
            if d == distance:
                neigh.add(t)
    return neigh


def _search_min_distance_above3(trees_by_len, query, max_distance):
    """
    Exact minimum-distance search for queries already proven to have no d<=3 neighbor.

    We search radius=max_distance once, then select the minimum returned distance.
    This is exact for the requested [4, max_distance] range.
    """
    L = len(query)
    best_d = max_distance + 1
    neigh = set()

    for Lt in range(max(0, L - max_distance), L + max_distance + 1):
        tree = trees_by_len.get(Lt)
        if tree is None:
            continue

        for t, d in tree.search(query, radius=max_distance):
            if d < 4:
                # Caller says there is no <=3 neighbor; ignore defensively.
                continue
            if d < best_d:
                best_d = d
                neigh = {t}
            elif d == best_d:
                neigh.add(t)

    if best_d <= max_distance:
        return best_d, neigh
    return -1, set()


def _aggregate_neighbor_labels(memory, neigh):
    """
    Aggregate labels over TRAIN ROWS belonging to all unique nearest-neighbor sequences.

    Returns:
      row-level Counter, total row count, purity, majority label, unique-majority flag,
      unanimity, number of unique neighbor sequences.
    """
    counts = Counter()
    row_count = 0
    for t in neigh:
        c = memory[t]
        counts.update(c)
        row_count += int(sum(c.values()))

    if row_count == 0:
        return {
            "label_counts": Counter(),
            "neighbor_rows": 0,
            "neighbor_sequences": 0,
            "purity": float("nan"),
            "majority_label": -1,
            "unique_majority": False,
            "unanimous": False,
            "distinct_labels": 0,
        }

    ordered = counts.most_common()
    top_label, top_count = ordered[0]
    second_count = ordered[1][1] if len(ordered) > 1 else -1
    unique_majority = (len(ordered) == 1) or (top_count > second_count)
    purity = float(top_count / row_count)
    unanimous = len(counts) == 1

    return {
        "label_counts": counts,
        "neighbor_rows": row_count,
        "neighbor_sequences": len(neigh),
        "purity": purity,
        "majority_label": int(top_label) if unique_majority else -1,
        "unique_majority": bool(unique_majority),
        "unanimous": bool(unanimous),
        "distinct_labels": len(counts),
    }


def derive_full_min_distance_landscape(
    memory,
    trees_by_len,
    test_rows,
    mm,
    n1,
    n2,
    n3,
    max_distance,
    verbose=True,
):
    """
    For every TEST query, derive its exact minimum TRAIN edit distance up to max_distance
    and summarize the label distribution among ALL nearest TRAIN sequences.

    Efficiency:
      d=0..3 are already known from the validated Exact/N1/N2/N3 stages.
      Only queries with no d<=3 neighbor receive one radius=max_distance BK-tree search.

    The output is independent of model seed.
    """
    if max_distance < 3:
        raise ValueError("--max-distance must be >= 3")

    t0 = time.time()
    test_sequences = [r["sequence"] for r in test_rows]
    n = len(test_sequences)

    min_d = np.full(n, -1, dtype=np.int16)
    purity = np.full(n, np.nan, dtype=np.float32)
    majority_label = np.full(n, -1, dtype=np.int64)
    unique_majority = np.zeros(n, dtype=bool)
    unanimous = np.zeros(n, dtype=bool)
    neighbor_rows = np.zeros(n, dtype=np.int32)
    neighbor_sequences = np.zeros(n, dtype=np.int32)
    distinct_labels = np.zeros(n, dtype=np.int16)
    label_count_matrix = np.zeros((n, 6), dtype=np.int32)

    # Determine already-validated minimum-distance strata.
    exact_mask = np.asarray(mm["overlap"], dtype=bool)
    d1_mask = np.asarray(n1["n1_any"], dtype=bool)
    d2_mask = np.asarray(n2["n2_any"], dtype=bool)
    d3_mask = np.asarray(n3["n3_any"], dtype=bool)

    # Safety: strata must be disjoint under the strict minimum-distance protocol.
    if np.any(exact_mask & d1_mask) or np.any(exact_mask & d2_mask) or np.any(exact_mask & d3_mask):
        raise RuntimeError("Distance strata overlap unexpectedly.")
    if np.any(d1_mask & d2_mask) or np.any(d1_mask & d3_mask) or np.any(d2_mask & d3_mask):
        raise RuntimeError("Distance strata overlap unexpectedly.")

    min_d[exact_mask] = 0
    min_d[d1_mask] = 1
    min_d[d2_mask] = 2
    min_d[d3_mask] = 3

    # Reconstruct ALL nearest sequences for each query so purity/majority is exact.
    unique_cache = {}

    for i, q in enumerate(test_sequences):
        d = int(min_d[i])

        if d == 0:
            neigh = {q}
        elif 1 <= d <= 3:
            key = (q, d)
            if key not in unique_cache:
                unique_cache[key] = _search_exact_distance_neighbors(
                    trees_by_len, q, d
                )
            neigh = unique_cache[key]
            if not neigh:
                raise RuntimeError(
                    f"Known d={d} query returned no exact-distance neighbor: index={i}"
                )
        else:
            continue

        a = _aggregate_neighbor_labels(memory, neigh)
        purity[i] = a["purity"]
        majority_label[i] = a["majority_label"]
        unique_majority[i] = a["unique_majority"]
        unanimous[i] = a["unanimous"]
        neighbor_rows[i] = a["neighbor_rows"]
        neighbor_sequences[i] = a["neighbor_sequences"]
        distinct_labels[i] = a["distinct_labels"]
        for c, cnt in a["label_counts"].items():
            label_count_matrix[i, int(c)] = int(cnt)

    # Search only the unresolved population for min d in [4, max_distance].
    unresolved_idx = np.flatnonzero(min_d < 0)
    unresolved_by_seq = defaultdict(list)
    for i in unresolved_idx:
        unresolved_by_seq[test_sequences[int(i)]].append(int(i))

    found_by_distance = Counter()
    for qi, (q, indices) in enumerate(unresolved_by_seq.items(), 1):
        d, neigh = _search_min_distance_above3(
            trees_by_len, q, max_distance
        )
        if d < 0:
            continue

        a = _aggregate_neighbor_labels(memory, neigh)
        found_by_distance[d] += len(indices)

        for i in indices:
            min_d[i] = d
            purity[i] = a["purity"]
            majority_label[i] = a["majority_label"]
            unique_majority[i] = a["unique_majority"]
            unanimous[i] = a["unanimous"]
            neighbor_rows[i] = a["neighbor_rows"]
            neighbor_sequences[i] = a["neighbor_sequences"]
            distinct_labels[i] = a["distinct_labels"]
            for c, cnt in a["label_counts"].items():
                label_count_matrix[i, int(c)] = int(cnt)

        if verbose and qi % 500 == 0:
            print(
                f"      extended sweep: {qi:,}/{len(unresolved_by_seq):,} "
                f"unique unresolved queries processed"
            )

    if verbose:
        counts = Counter(int(x) for x in min_d if int(x) >= 0)
        summary = ", ".join(f"d{d}={counts[d]:,}" for d in sorted(counts))
        unresolved = int(np.sum(min_d < 0))
        print(
            f"    Full distance landscape done in {time.time() - t0:.1f}s | "
            f"{summary} | >d{max_distance}/unresolved={unresolved:,}"
        )

    return {
        "min_distance": min_d,
        "purity": purity,
        "majority_label": majority_label,
        "unique_majority": unique_majority,
        "unanimous": unanimous,
        "neighbor_rows": neighbor_rows,
        "neighbor_sequences": neighbor_sequences,
        "distinct_labels": distinct_labels,
        "label_count_matrix": label_count_matrix,
    }


def apply_memory_rule(base_pred, landscape, max_d, purity_threshold):
    """
    Exploratory nearest-memory override:
      min_distance <= max_d
      unique majority exists
      row-level nearest-label purity >= purity_threshold
    """
    pred = np.asarray(base_pred, dtype=np.int64).copy()
    d = landscape["min_distance"]
    p = landscape["purity"]
    maj = landscape["majority_label"]
    um = landscape["unique_majority"]

    eligible = (
        (d >= 0)
        & (d <= int(max_d))
        & um
        & np.isfinite(p)
        & (p + 1e-12 >= float(purity_threshold))
    )
    pred[eligible] = maj[eligible]
    changed = eligible & (pred != base_pred)
    return pred, eligible, changed


def _stats_for_rule(y, base, pred, eligible, changed):
    base_ok = (base == y)
    pred_ok = (pred == y)
    rescue = int(np.sum(changed & (~base_ok) & pred_ok))
    harm = int(np.sum(changed & base_ok & (~pred_ok)))
    return {
        "eligible": int(eligible.sum()),
        "changed": int(changed.sum()),
        "rescue": rescue,
        "harm": harm,
        "net": rescue - harm,
        "acc": float(np.mean(pred == y)),
        "delta": float(np.mean(pred == y) - np.mean(base == y)),
    }


def write_query_landscape_csv(path, fold, test_rows, y, landscape):
    fieldnames = [
        "fold", "query_index", "row_id", "sequence_length", "y_true",
        "min_distance", "neighbor_sequences", "neighbor_rows",
        "distinct_labels", "purity", "unique_majority", "majority_label",
        "unanimous",
        "count_class0", "count_class1", "count_class2",
        "count_class3", "count_class4", "count_class5",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        cm = landscape["label_count_matrix"]
        for i, row in enumerate(test_rows):
            d = int(landscape["min_distance"][i])
            p = float(landscape["purity"][i])
            w.writerow({
                "fold": fold,
                "query_index": i,
                "row_id": "" if row.get("row_id") is None else row.get("row_id"),
                "sequence_length": len(row["sequence"]),
                "y_true": int(y[i]),
                "min_distance": d,
                "neighbor_sequences": int(landscape["neighbor_sequences"][i]),
                "neighbor_rows": int(landscape["neighbor_rows"][i]),
                "distinct_labels": int(landscape["distinct_labels"][i]),
                "purity": "" if not np.isfinite(p) else p,
                "unique_majority": int(bool(landscape["unique_majority"][i])),
                "majority_label": int(landscape["majority_label"][i]),
                "unanimous": int(bool(landscape["unanimous"][i])),
                "count_class0": int(cm[i, 0]),
                "count_class1": int(cm[i, 1]),
                "count_class2": int(cm[i, 2]),
                "count_class3": int(cm[i, 3]),
                "count_class4": int(cm[i, 4]),
                "count_class5": int(cm[i, 5]),
            })


def write_csv(path, rows):
    """
    Robust CSV writer used by the final aggregation stage.

    Uses the union of keys across all row dictionaries so heterogeneous
    summary rows do not crash the writer.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows = list(rows)
    if not rows:
        path.write_text("", encoding="utf-8")
        return

    fieldnames = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    args = parse_args()
    if args.max_distance < 3:
        raise ValueError("--max-distance must be >= 3")
    args.outdir.mkdir(parents=True, exist_ok=True)
    per_query_dir = args.outdir / "per_query_landscape"
    per_query_dir.mkdir(parents=True, exist_ok=True)

    purity_grid = sorted(set(float(x) for x in args.purity_grid))
    for q in purity_grid:
        if not (0.0 <= q <= 1.0):
            raise ValueError(f"Purity threshold must be in [0,1], got {q}")

    print("=" * 132)
    print("B-CELL FULL EDIT-DISTANCE REDUNDANCY SWEEP v1")
    print("=" * 132)
    print(f"Fold root          : {args.fold_root}")
    print(f"Prediction root    : {args.pred_root}")
    print(f"Prediction tmpl    : {args.pred_template}")
    print(f"Folds              : {args.folds}")
    print(f"Seeds              : {args.seeds}")
    print(f"Max edit distance  : {args.max_distance}")
    print(f"Purity grid        : {purity_grid}")
    print("Primary diagnostic : exact minimum TRAIN Levenshtein distance + nearest-label purity")
    print("IMPORTANT          : grid-best ACC is TEST-TUNED EXPLORATORY UPPER BOUND, not a clean final test result")
    print("=" * 132)

    grid_rows = []
    distance_rows = []
    resolved_files = []

    for fold in args.folds:
        train_rows, test_rows, train_path, test_path = load_fold_splits(
            args.fold_root, fold, args.sequence_normalization
        )
        check_row_disjoint(train_rows, test_rows)

        y = np.asarray([r["label"] for r in test_rows], dtype=np.int64)
        test_sequences = [r["sequence"] for r in test_rows]

        memory = build_exact_memory(train_rows)
        mm = derive_memory_labels(memory, test_sequences)

        print(
            f"\n[Fold {fold}] TRAIN={len(train_rows):,} TEST={len(test_rows):,} | "
            f"unique TRAIN seq={len(memory):,} | exact overlap={int(mm['overlap'].sum()):,}"
        )

        # Reuse the already validated d=1/2/3 machinery to determine low-distance strata.
        n1 = derive_n1_memory_labels(
            memory, test_sequences, mm["overlap"], verbose=True
        )
        trees = build_length_bucketed_bk_trees(
            memory, seed=20261028 + fold, verbose=True
        )
        n2 = derive_n2_memory_labels(
            memory, trees, test_sequences, mm["overlap"], n1["n1_any"], verbose=True
        )
        n3 = derive_n3_memory_labels(
            memory, trees, test_sequences, mm["overlap"], n1["n1_any"], n2["n2_any"], verbose=True
        )

        landscape = derive_full_min_distance_landscape(
            memory=memory,
            trees_by_len=trees,
            test_rows=test_rows,
            mm=mm,
            n1=n1,
            n2=n2,
            n3=n3,
            max_distance=args.max_distance,
            verbose=True,
        )

        write_query_landscape_csv(
            per_query_dir / f"fold_{fold}_query_memory_landscape.csv",
            fold, test_rows, y, landscape
        )

        # Load all frozen seed predictions after neighbor search, which is seed-independent.
        seed_preds = {}
        for seed in args.seeds:
            npz_path = resolve_pred_file(
                args.pred_root,
                args.pred_template,
                fold,
                seed,
                args.allow_multiple_pred_candidates,
            )
            base_pred, pk, tk = load_frozen_pred(
                npz_path,
                y,
                args.pred_key,
                args.true_key,
                args.allow_unverified_alignment,
            )
            seed_preds[seed] = base_pred
            resolved_files.append({
                "fold": fold,
                "seed": seed,
                "prediction_file": str(npz_path),
                "prediction_key": pk,
                "true_key": "" if tk is None else tk,
            })

        # ----------------------------------------------------------
        # Per-distance landscape.
        # ----------------------------------------------------------
        dvec = landscape["min_distance"]
        pvec = landscape["purity"]
        maj = landscape["majority_label"]
        unan = landscape["unanimous"]

        for d in range(0, args.max_distance + 1):
            mask = dvec == d
            n_d = int(mask.sum())
            if n_d == 0:
                memory_majority_acc = float("nan")
                memory_unanimous_acc = float("nan")
                unanimous_n = 0
                unique_majority_n = 0
                purity_mean = float("nan")
                frozen_acc_seedmean = float("nan")
            else:
                unique_majority_mask = mask & landscape["unique_majority"]
                unanimous_mask = mask & unan
                unique_majority_n = int(unique_majority_mask.sum())
                unanimous_n = int(unanimous_mask.sum())
                purity_mean = float(np.nanmean(pvec[mask]))

                memory_majority_acc = (
                    float(np.mean(maj[unique_majority_mask] == y[unique_majority_mask]))
                    if unique_majority_n else float("nan")
                )
                memory_unanimous_acc = (
                    float(np.mean(maj[unanimous_mask] == y[unanimous_mask]))
                    if unanimous_n else float("nan")
                )
                frozen_acc_seedmean = float(np.mean([
                    np.mean(seed_preds[s][mask] == y[mask])
                    for s in args.seeds
                ]))

            distance_rows.append({
                "fold": fold,
                "distance": d,
                "n_test": n_d,
                "coverage_all": float(n_d / len(y)),
                "unique_majority_n": unique_majority_n,
                "unanimous_n": unanimous_n,
                "unanimous_fraction_within_distance": (
                    float(unanimous_n / n_d) if n_d else float("nan")
                ),
                "mean_row_purity": purity_mean,
                "memory_majority_acc": memory_majority_acc,
                "memory_unanimous_acc": memory_unanimous_acc,
                "frozen_acc_seedmean_on_same_distance": frozen_acc_seedmean,
            })

        unresolved_n = int(np.sum(dvec < 0))
        distance_rows.append({
            "fold": fold,
            "distance": f">{args.max_distance}",
            "n_test": unresolved_n,
            "coverage_all": float(unresolved_n / len(y)),
            "unique_majority_n": 0,
            "unanimous_n": 0,
            "unanimous_fraction_within_distance": float("nan"),
            "mean_row_purity": float("nan"),
            "memory_majority_acc": float("nan"),
            "memory_unanimous_acc": float("nan"),
            "frozen_acc_seedmean_on_same_distance": (
                float(np.mean([
                    np.mean(seed_preds[s][dvec < 0] == y[dvec < 0])
                    for s in args.seeds
                ]))
                if unresolved_n else float("nan")
            ),
        })

        # ----------------------------------------------------------
        # Full D x purity grid for every frozen seed.
        # ----------------------------------------------------------
        for seed, base_pred in seed_preds.items():
            base_acc = float(np.mean(base_pred == y))

            for D in range(0, args.max_distance + 1):
                for purity_thr in purity_grid:
                    pred, eligible, changed = apply_memory_rule(
                        base_pred, landscape, D, purity_thr
                    )
                    st = _stats_for_rule(y, base_pred, pred, eligible, changed)

                    grid_rows.append({
                        "fold": fold,
                        "seed": seed,
                        "max_distance": D,
                        "purity_threshold": purity_thr,
                        "baseline_acc": base_acc,
                        "memory_acc": st["acc"],
                        "delta_vs_frozen": st["delta"],
                        "eligible": st["eligible"],
                        "eligible_coverage": float(st["eligible"] / len(y)),
                        "changed": st["changed"],
                        "rescue": st["rescue"],
                        "harm": st["harm"],
                        "net_rescue": st["net"],
                    })

        # Print conservative unanimous trajectory for this fold.
        print("    Cumulative unanimous trajectory (seed-mean):")
        for D in range(0, args.max_distance + 1):
            rr = [
                r for r in grid_rows
                if r["fold"] == fold
                and r["max_distance"] == D
                and abs(r["purity_threshold"] - 1.0) < 1e-12
            ]
            if rr:
                print(
                    f"      D<={D:2d}: ACC={np.mean([r['memory_acc'] for r in rr]):.9f} | "
                    f"Δ={np.mean([r['delta_vs_frozen'] for r in rr]):+.9f}"
                )

        del trees

    # --------------------------------------------------------------
    # Save raw outputs.
    # --------------------------------------------------------------
    write_csv(args.outdir / "distance_landscape_per_fold.csv", distance_rows)
    write_csv(args.outdir / "grid_per_fold_seed.csv", grid_rows)
    write_csv(args.outdir / "resolved_prediction_files.csv", resolved_files)

    # --------------------------------------------------------------
    # Aggregate distance landscape across folds.
    # --------------------------------------------------------------
    distance_summary = []
    distance_keys = list(range(0, args.max_distance + 1)) + [f">{args.max_distance}"]
    for d in distance_keys:
        rr = [r for r in distance_rows if r["distance"] == d]
        if not rr:
            continue
        out = {"distance": d}
        for k in (
            "n_test",
            "coverage_all",
            "unanimous_fraction_within_distance",
            "mean_row_purity",
            "memory_majority_acc",
            "memory_unanimous_acc",
            "frozen_acc_seedmean_on_same_distance",
        ):
            vals = np.asarray(
                [float(r[k]) for r in rr if not math.isnan(float(r[k]))],
                dtype=float,
            )
            out[k + "_mean"] = float(vals.mean()) if len(vals) else float("nan")
            out[k + "_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else float("nan")
        distance_summary.append(out)

    write_csv(args.outdir / "distance_landscape_10fold_summary.csv", distance_summary)

    # --------------------------------------------------------------
    # Aggregate D x purity grid:
    # seed mean within fold -> 10-fold mean±SD.
    # --------------------------------------------------------------
    grid_summary = []
    for D in range(0, args.max_distance + 1):
        for purity_thr in purity_grid:
            fold_means = []
            fold_deltas = []
            fold_coverages = []
            fold_nets = []

            for fold in args.folds:
                rr = [
                    r for r in grid_rows
                    if r["fold"] == fold
                    and r["max_distance"] == D
                    and abs(r["purity_threshold"] - purity_thr) < 1e-12
                ]
                if not rr:
                    continue
                fold_means.append(float(np.mean([r["memory_acc"] for r in rr])))
                fold_deltas.append(float(np.mean([r["delta_vs_frozen"] for r in rr])))
                fold_coverages.append(float(np.mean([r["eligible_coverage"] for r in rr])))
                fold_nets.append(float(np.mean([r["net_rescue"] for r in rr])))

            def ms(vals):
                a = np.asarray(vals, dtype=float)
                return (
                    float(a.mean()) if len(a) else float("nan"),
                    float(a.std(ddof=1)) if len(a) > 1 else float("nan"),
                )

            acc_m, acc_s = ms(fold_means)
            del_m, del_s = ms(fold_deltas)
            cov_m, cov_s = ms(fold_coverages)
            net_m, net_s = ms(fold_nets)

            grid_summary.append({
                "max_distance": D,
                "purity_threshold": purity_thr,
                "acc_10fold_mean": acc_m,
                "acc_10fold_sd": acc_s,
                "delta_10fold_mean": del_m,
                "delta_10fold_sd": del_s,
                "eligible_coverage_mean": cov_m,
                "eligible_coverage_sd": cov_s,
                "net_rescue_per_fold_mean": net_m,
                "net_rescue_per_fold_sd": net_s,
            })

    write_csv(args.outdir / "grid_10fold_summary.csv", grid_summary)

    # --------------------------------------------------------------
    # Headline diagnostics.
    # --------------------------------------------------------------
    unanimous_rows = [
        r for r in grid_summary
        if abs(r["purity_threshold"] - 1.0) < 1e-12
    ]
    unanimous_rows = sorted(unanimous_rows, key=lambda r: int(r["max_distance"]))

    # Test-tuned exploratory upper bound across the whole fixed grid.
    valid_grid = [r for r in grid_summary if np.isfinite(r["acc_10fold_mean"])]
    best = max(valid_grid, key=lambda r: r["acc_10fold_mean"])

    print("\n" + "=" * 132)
    print("FULL REDUNDANCY SWEEP — 10-FOLD SUMMARY")
    print("=" * 132)
    print("CUMULATIVE UNANIMOUS MEMORY (purity=1.0; directly comparable with Exact/N1/N2/N3):")
    for r in unanimous_rows:
        D = int(r["max_distance"])
        print(
            f"  D<={D:2d} | ACC={r['acc_10fold_mean']:.9f} ± {r['acc_10fold_sd']:.9f} | "
            f"Δ={r['delta_10fold_mean']:+.9f} | coverage={r['eligible_coverage_mean']:.2%}"
        )

    # Explicit reproduction check for current published internal result.
    d3 = next((r for r in unanimous_rows if int(r["max_distance"]) == 3), None)
    if d3 is not None:
        target_internal = 0.582115021
        diff = d3["acc_10fold_mean"] - target_internal
        print("-" * 132)
        print(
            f"D<=3 reproduction check: observed={d3['acc_10fold_mean']:.9f}, "
            f"previous=0.582115021, diff={diff:+.9f}"
        )

    print("-" * 132)
    print("EXPLORATORY GRID-BEST [TEST-TUNED UPPER BOUND — NOT CLEAN FINAL TEST PERFORMANCE]")
    print(
        f"  best max_distance   : {int(best['max_distance'])}\n"
        f"  best purity         : {best['purity_threshold']:.2f}\n"
        f"  best ACC            : {best['acc_10fold_mean']:.9f} ± {best['acc_10fold_sd']:.9f}\n"
        f"  gain vs frozen      : {best['delta_10fold_mean']:+.9f}\n"
        f"  eligible coverage   : {best['eligible_coverage_mean']:.2%}"
    )
    print("-" * 132)
    print("Interpretation:")
    print("  1) distance_landscape_* tells where nearest-sequence label signal decays.")
    print("  2) purity=1.0 trajectory is the no-tuning conservative redundancy curve.")
    print("  3) grid-best is intentionally exploratory; selecting it on these TEST folds is post-hoc tuning.")
    print("  4) Use the per-query landscape later to build a TRAIN-only/OOF memory policy if desired.")
    print(f"Outputs: {args.outdir}")
    print("=" * 132)

    summary = {
        "max_distance": args.max_distance,
        "purity_grid": purity_grid,
        "best_exploratory_test_tuned_grid": best,
        "unanimous_cumulative": unanimous_rows,
        "note": (
            "The grid-best rule is selected on the evaluated TEST folds and therefore "
            "is an exploratory redundancy upper bound, not a clean final test estimate."
        ),
    }
    with (args.outdir / "overall_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
