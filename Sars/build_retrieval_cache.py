#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch

import retrieval_comparison_utils as bmk

K = 2
ROOT = "/HARD-DRIVE/GPJ/drugDiscovery/sars"
DEFAULT_DATA_BASE = f"{ROOT}/QAS/stage2_sft_sars_10fold_seed888_clean"
DEFAULT_SOURCE_ROOT = f"{ROOT}/results/task4_retrieval_strategy_benchmark_v1"
DEFAULT_OUTPUT_ROOT = f"{ROOT}/results/task4_retrieval_strategy_fullcache_v1"

MATRIX_VERSION = 1


def parse_args():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Task4 exact full retrieval caches for Section 3.3",
    )
    p.add_argument(
        "--stage",
        choices=["preflight", "build_classical", "project_folds", "summarize", "all"],
        default="preflight",
    )
    p.add_argument("--folds", default="0,1,2,3,4,5,6,7,8,9")
    p.add_argument("--data_base_dir", default=DEFAULT_DATA_BASE)
    p.add_argument("--source_root", default=DEFAULT_SOURCE_ROOT)
    p.add_argument("--output_root", default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--min_run_size", type=int, default=9)
    p.add_argument("--blosum_gap_open", type=int, default=10)
    p.add_argument("--blosum_gap_extend", type=int, default=1)
    p.add_argument("--matrix_flush_every", type=int, default=10)
    p.add_argument("--projection_batch_size", type=int, default=64)
    p.add_argument("--cosine_query_chunk", type=int, default=256)
    p.add_argument("--cosine_bank_chunk", type=int, default=8192)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def dump_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def conv(x):
        if isinstance(x, dict):
            return {str(k): conv(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [conv(v) for v in x]
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return float(x)
        if isinstance(x, Path):
            return str(x)
        return x

    with path.open("w", encoding="utf-8") as f:
        json.dump(conv(obj), f, indent=2, ensure_ascii=False, allow_nan=True)


def parse_folds(x: str) -> List[int]:
    vals = sorted(set(int(v.strip()) for v in str(x).split(",") if v.strip()))
    if not vals or any(v < 0 or v > 9 for v in vals):
        raise ValueError("--folds must contain values 0..9")
    return vals


def norm_seq(x) -> str:
    return bmk.normalize_seq(x)


def fold_args(args):
    # Existing Task4 helper expects these compatibility fields.
    args.pure_model_base_dir = f"{ROOT}/trained_models/sft/sft_sars_clean_seed888"
    args.pure_result_root = f"{ROOT}/results/sars_pure_sft_seed888"
    args.model_output_root = f"{ROOT}/trained_models/task4_retrieval_strategy_fullcache_v1_seed888"
    args.qwen_path = "/HARD-DRIVE/GPJ/drugDiscovery/LLMModels/Qwen3-0.6B"
    args.esm_path = "/HARD-DRIVE/GPJ/drugDiscovery/LLMModels/esm2_t33_650M_UR50D"
    args.mlp_ckpt = f"{ROOT}/trained_models/pretrained/stage1_projector_weights.pt"
    args.num_workers = 4
    args.reuse_embedding_cache = True
    args.existing_esm_cache = (
        f"{ROOT}/results/task4_generic_similarity_icl_k2_outer10_rq2_v1_seed888/"
        "shared_pretrained_esm2_unique_sequences.npz"
    )
    args.antiberty_batch_size = 128
    args.embed_batch_size = 64
    args.max_seq_length = 512
    return args


# =============================================================================
# Benchmark-wide master population
# =============================================================================

def load_master_population(args):
    train0, test0 = bmk.gutil.load_outer_fold(args, 0)

    ids = np.concatenate([
        np.asarray(train0["sample_id"], dtype=np.int64),
        np.asarray(test0["sample_id"], dtype=np.int64),
    ])
    seq = np.asarray(
        [norm_seq(x) for x in train0["sequence"]]
        + [norm_seq(x) for x in test0["sequence"]],
        dtype=object,
    )

    if len(np.unique(ids)) != len(ids):
        raise RuntimeError("fold0 TRAIN+TEST sample_id values are not unique")

    order = np.argsort(ids, kind="mergesort")
    ids = ids[order]
    seq = seq[order]

    id_to_seq = {int(i): str(s) for i, s in zip(ids.tolist(), seq.tolist())}

    # First-occurrence stable unique sequence order.
    unique = []
    seq_to_u = {}
    for s in seq.tolist():
        if s not in seq_to_u:
            seq_to_u[s] = len(unique)
            unique.append(s)

    unique = np.asarray(unique, dtype=object)
    lengths = np.asarray([len(s) for s in unique.tolist()], dtype=np.int16)

    return {
        "sample_id": ids,
        "sequence": seq,
        "id_to_seq": id_to_seq,
        "unique_sequences": unique,
        "unique_lengths": lengths,
        "seq_to_u": seq_to_u,
    }


def verify_all_folds_same_population(args, master, folds):
    master_ids = set(map(int, master["sample_id"].tolist()))
    id_to_seq = master["id_to_seq"]

    rows = []
    for fold in folds:
        train, test = bmk.gutil.load_outer_fold(args, fold)
        ids = np.concatenate([
            np.asarray(train["sample_id"], dtype=np.int64),
            np.asarray(test["sample_id"], dtype=np.int64),
        ])
        got = set(map(int, ids.tolist()))
        if got != master_ids:
            raise RuntimeError(
                f"fold{fold}: TRAIN+TEST sample-id population differs from fold0 union "
                f"(missing={len(master_ids-got)}, extra={len(got-master_ids)})"
            )

        for raw in (train, test):
            for sid, s in zip(raw["sample_id"], raw["sequence"]):
                sid = int(sid)
                ns = norm_seq(s)
                if id_to_seq[sid] != ns:
                    raise RuntimeError(
                        f"fold{fold}: sequence mismatch for sample_id={sid}"
                    )

        rows.append({
            "fold": fold,
            "n_train": len(train),
            "n_test": len(test),
            "n_total": len(ids),
            "n_train_runs": len(set(map(str, train["Run"]))),
            "n_test_runs": len(set(map(str, test["Run"]))),
        })

    return pd.DataFrame(rows)


def master_dir(args):
    return Path(args.output_root) / "global_unique"


def matrix_meta_path(args):
    return master_dir(args) / "matrix_metadata.json"


def save_master(args, master):
    d = master_dir(args)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "unique_sequences.npy", master["unique_sequences"])
    np.save(d / "unique_lengths.npy", master["unique_lengths"])

    meta = {
        "matrix_version": MATRIX_VERSION,
        "n_population_rows": int(len(master["sample_id"])),
        "n_unique_sequences": int(len(master["unique_sequences"])),
        "sequence_length_min": int(master["unique_lengths"].min()),
        "sequence_length_median": float(np.median(master["unique_lengths"])),
        "sequence_length_max": int(master["unique_lengths"].max()),
        "levenshtein_dtype": "uint8",
        "blosum62_dtype": "int16",
        "blosum62_raw_score": True,
        "blosum62_normalization_at_projection": "raw_score / max(query_len, candidate_len)",
        "blosum_gap_open": int(args.blosum_gap_open),
        "blosum_gap_extend": int(args.blosum_gap_extend),
        "symmetry_used": True,
    }
    dump_json(meta, matrix_meta_path(args))
    return meta


def load_saved_master(args):
    d = master_dir(args)
    seq = np.load(d / "unique_sequences.npy", allow_pickle=True)
    lengths = np.load(d / "unique_lengths.npy")
    seq_to_u = {str(s): i for i, s in enumerate(seq.tolist())}
    return seq, lengths, seq_to_u


# =============================================================================
# Exact benchmark-wide classical matrices
# =============================================================================

def lev_matrix_path(args):
    return master_dir(args) / "levenshtein_distance_uint8.dat"


def blo_matrix_path(args):
    return master_dir(args) / "blosum62_raw_int16.dat"


def progress_path(args, method):
    return master_dir(args) / f"{method}_progress.json"


def open_or_create_memmap(path, dtype, n, overwrite=False):
    path = Path(path)
    expected = int(np.dtype(dtype).itemsize) * int(n) * int(n)

    if path.exists() and overwrite:
        path.unlink()

    if path.exists():
        if path.stat().st_size != expected:
            raise RuntimeError(
                f"{path}: size={path.stat().st_size}, expected={expected}. "
                "Use --overwrite only if you intentionally want to rebuild."
            )
        return np.memmap(path, dtype=dtype, mode="r+", shape=(n, n))

    return np.memmap(path, dtype=dtype, mode="w+", shape=(n, n))


def read_progress(args, method):
    p = progress_path(args, method)
    if not p.exists():
        return -1
    with p.open("r", encoding="utf-8") as f:
        x = json.load(f)
    return int(x.get("last_completed_row", -1))


def write_progress(args, method, last_row, n, started, extra=None):
    x = {
        "method": method,
        "last_completed_row": int(last_row),
        "n_unique_sequences": int(n),
        "elapsed_seconds_current_process": float(time.perf_counter() - started),
    }
    if extra:
        x.update(extra)
    dump_json(x, progress_path(args, method))


def build_levenshtein_matrix(args, seqs):
    from rapidfuzz import process
    from rapidfuzz.distance import Levenshtein

    n = len(seqs)
    mat = open_or_create_memmap(
        lev_matrix_path(args), np.uint8, n, overwrite=args.overwrite
    )
    last = -1 if args.overwrite else read_progress(args, "levenshtein")
    start = last + 1

    print(
        f"[Levenshtein] unique={n:,}; resume row={start:,}; "
        "upper triangle only"
    )

    t0 = time.perf_counter()
    seq_list = [str(x) for x in seqs.tolist()]

    for i in range(start, n):
        # Exact raw Levenshtein distance. The upper triangle is computed once.
        try:
            vals = process.cdist(
                [seq_list[i]],
                seq_list[i:],
                scorer=Levenshtein.distance,
                dtype=np.uint8,
                workers=1,
            )[0]
            vals = np.asarray(vals, dtype=np.uint8)
        except Exception:
            vals = np.fromiter(
                (Levenshtein.distance(seq_list[i], s) for s in seq_list[i:]),
                dtype=np.uint8,
                count=n - i,
            )

        mat[i, i:] = vals
        mat[i:, i] = vals

        if (i + 1) % int(args.matrix_flush_every) == 0 or i == n - 1:
            mat.flush()
            write_progress(args, "levenshtein", i, n, t0)
            print(f"[Levenshtein] rows {i+1:,}/{n:,}", flush=True)

    mat.flush()
    write_progress(args, "levenshtein", n - 1, n, t0, {"complete": True})
    return lev_matrix_path(args)


def build_blosum_matrix(args, seqs):
    import parasail

    n = len(seqs)
    mat = open_or_create_memmap(
        blo_matrix_path(args), np.int16, n, overwrite=args.overwrite
    )
    last = -1 if args.overwrite else read_progress(args, "blosum62")
    start = last + 1

    print(
        f"[BLOSUM62] unique={n:,}; resume row={start:,}; "
        "exact Smith-Waterman upper triangle only"
    )

    seq_list = [str(x) for x in seqs.tolist()]
    t0 = time.perf_counter()

    for i in range(start, n):
        q = seq_list[i]
        vals = np.empty(n - i, dtype=np.int16)

        for off, s in enumerate(seq_list[i:]):
            r = parasail.sw_striped_16(
                q,
                s,
                int(args.blosum_gap_open),
                int(args.blosum_gap_extend),
                parasail.blosum62,
            )
            score = int(r.score)
            if score < np.iinfo(np.int16).min or score > np.iinfo(np.int16).max:
                raise RuntimeError(
                    f"BLOSUM62 score {score} exceeds int16 at i={i}, j={i+off}"
                )
            vals[off] = score

        mat[i, i:] = vals
        mat[i:, i] = vals

        if (i + 1) % int(args.matrix_flush_every) == 0 or i == n - 1:
            mat.flush()
            write_progress(
                args,
                "blosum62",
                i,
                n,
                t0,
                {
                    "gap_open": int(args.blosum_gap_open),
                    "gap_extend": int(args.blosum_gap_extend),
                },
            )
            print(f"[BLOSUM62] rows {i+1:,}/{n:,}", flush=True)

    mat.flush()
    write_progress(
        args,
        "blosum62",
        n - 1,
        n,
        t0,
        {
            "complete": True,
            "gap_open": int(args.blosum_gap_open),
            "gap_extend": int(args.blosum_gap_extend),
        },
    )
    return blo_matrix_path(args)


# =============================================================================
# Exact fold projection from unique-sequence matrices
# =============================================================================

def top3_rows_stable(scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact stable top-3 by:
      primary   score descending
      secondary row index ascending

    np.argmax returns the first maximum, and candidate columns are in row-index
    order, so three repeated argmax operations implement the exact tie-break.
    """
    x = np.asarray(scores, dtype=np.float32).copy()
    b, n = x.shape
    out_i = np.empty((b, 3), dtype=np.int64)
    out_s = np.empty((b, 3), dtype=np.float32)
    rr = np.arange(b, dtype=np.int64)

    for k in range(3):
        idx = np.argmax(x, axis=1)
        val = x[rr, idx]
        out_i[:, k] = idx
        out_s[:, k] = val
        x[rr, idx] = -np.inf

    return out_i, out_s


def project_classical_split(
    raw,
    method,
    matrix,
    unique_lengths,
    seq_to_u,
    batch_size,
):
    seqs = np.asarray([norm_seq(x) for x in raw["sequence"]], dtype=object)
    row_u = np.asarray([seq_to_u[str(s)] for s in seqs.tolist()], dtype=np.int64)
    row_len = np.asarray([len(str(s)) for s in seqs.tolist()], dtype=np.float32)

    # All current Task4 Runs are eligible in the frozen benchmark, but preserve
    # the formal eligibility function and leave non-eligible rows as -1 if any.
    qidx, _ = bmk.gutil.eligible_query_indices(raw, 9)
    eligible = np.zeros(len(raw), dtype=bool)
    eligible[qidx] = True

    groups = defaultdict(list)
    for r in qidx.tolist():
        groups[int(row_u[r])].append(int(r))

    query_u = np.asarray(sorted(groups), dtype=np.int64)
    top3_by_u: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    for bs in range(0, len(query_u), int(batch_size)):
        be = min(bs + int(batch_size), len(query_u))
        qu = query_u[bs:be]

        raw_score = np.asarray(matrix[qu][:, row_u])

        denom = np.maximum(
            unique_lengths[qu].astype(np.float32)[:, None],
            row_len[None, :],
        )

        if method == "levenshtein":
            score = 1.0 - raw_score.astype(np.float32) / np.clip(denom, 1.0, None)
        elif method == "blosum62":
            score = raw_score.astype(np.float32) / np.clip(denom, 1.0, None)
        else:
            raise ValueError(method)

        ii, ss = top3_rows_stable(score)
        for k, u in enumerate(qu.tolist()):
            top3_by_u[int(u)] = (ii[k].copy(), ss[k].copy())

        print(
            f"[{method} projection] unique queries {be:,}/{len(query_u):,}",
            flush=True,
        )

    out_i = np.full((len(raw), K), -1, dtype=np.int64)
    out_s = np.full((len(raw), K), -np.inf, dtype=np.float32)

    for u, rows in groups.items():
        ii, ss = top3_by_u[int(u)]
        for q in rows:
            keep_i = []
            keep_s = []
            for j, s in zip(ii.tolist(), ss.tolist()):
                if int(j) == int(q):
                    continue
                keep_i.append(int(j))
                keep_s.append(float(s))
                if len(keep_i) == K:
                    break
            if len(keep_i) != K:
                raise RuntimeError(
                    f"{method}: failed to obtain K={K} after self exclusion for row {q}"
                )
            out_i[q] = keep_i
            out_s[q] = keep_s

    if np.any(out_i[qidx] < 0):
        raise RuntimeError(f"{method}: invalid projected neighbor index")

    return out_i, out_s


def cosine_split(raw, lookup, emb, args):
    x = bmk.gutil.embeddings_for_raw(raw, lookup, emb)
    sim, idx = bmk.gutil.same_pool_cosine_topk(
        x,
        K=K,
        device=args.device,
        query_chunk=int(args.cosine_query_chunk),
        bank_chunk=int(args.cosine_bank_chunk),
    )
    return np.asarray(idx, dtype=np.int64), np.asarray(sim, dtype=np.float32)


def same_run_split(raw, args, fold, split_name):
    # Use the exact frozen Same-Run selector.
    split_offset = {"train": 0, "test": 100000}[split_name]
    ds = bmk.RepertoireEpisodeDataset(
        raw_ds=raw,
        K=K,
        min_run_size=args.min_run_size,
        mode="same",
        train_mode=False,
        seed=bmk.SEED + 1000 * int(fold) + split_offset,
        context_repeat=0,
    )

    sample_to_row = {int(sid): i for i, sid in enumerate(raw["sample_id"])}
    out_i = np.full((len(raw), K), -1, dtype=np.int64)
    out_s = np.ones((len(raw), K), dtype=np.float32)

    for item_idx, qrow in enumerate(np.asarray(ds.query_indices, dtype=np.int64).tolist()):
        item = ds[item_idx]
        peers = [sample_to_row[int(x)] for x in item["peer_sample_ids"]]
        if int(qrow) in peers:
            raise RuntimeError("Same-Run selector leaked query row")
        out_i[int(qrow)] = np.asarray(peers, dtype=np.int64)

    if np.any(out_i[np.asarray(ds.query_indices, dtype=np.int64)] < 0):
        raise RuntimeError("Same-Run projection contains invalid indices")

    return out_i, out_s


def save_cache(path, raw, idx, sim, method, fold, split_name, args):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    qidx, _ = bmk.gutil.eligible_query_indices(raw, args.min_run_size)
    sample = np.asarray(raw["sample_id"], dtype=np.int64)

    np.savez_compressed(
        path,
        neighbor_idx=np.asarray(idx, dtype=np.int32),
        neighbor_sim=np.asarray(sim, dtype=np.float32),
        sample_id=sample,
        eligible_query_idx=qidx.astype(np.int32),
        eligible_query_sample_id=sample[qidx],
        method=np.asarray([method]),
        fold=np.asarray([int(fold)], dtype=np.int16),
        split=np.asarray([split_name]),
        K=np.asarray([K], dtype=np.int16),
    )


def full_retrieval_diag(raw, idx, args):
    qidx, _ = bmk.gutil.eligible_query_indices(raw, args.min_run_size)
    return bmk.retrieval_diag(raw, qidx, idx[qidx])


def pairwise_overlap_rows(raw, caches, args, fold, split_name):
    qidx, _ = bmk.gutil.eligible_query_indices(raw, args.min_run_size)
    names = list(caches)
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            z = bmk.pairwise_top2_overlap(
                caches[names[i]][0][qidx],
                caches[names[j]][0][qidx],
            )
            rows.append({
                "fold": int(fold),
                "split": split_name,
                "method_a": names[i],
                "method_b": names[j],
                "mean_top2_jaccard": z["mean_jaccard"],
                "sd_top2_jaccard_sample": z["sd_sample"],
            })
    return rows


# =============================================================================
# Stages
# =============================================================================

def run_preflight(args):
    args = fold_args(args)
    folds = parse_folds(args.folds)

    dep = bmk.dependency_audit(args)
    failed = {
        k: v for k, v in dep.items()
        if k in {"rapidfuzz", "parasail", "antiberty", "esm2"} and not v["ok"]
    }

    master = load_master_population(args)
    fold_df = verify_all_folds_same_population(args, master, folds)

    n = len(master["unique_sequences"])
    lev_bytes = n * n * np.dtype(np.uint8).itemsize
    blo_bytes = n * n * np.dtype(np.int16).itemsize

    print("\n" + "=" * 120)
    print("TASK4 EXACT FULL RETRIEVAL CACHE — PREFLIGHT")
    print("=" * 120)
    print(f"population rows                 : {len(master['sample_id']):,}")
    print(f"unique full sequences           : {n:,}")
    print(
        "unique sequence lengths         : "
        f"{int(master['unique_lengths'].min())}/"
        f"{float(np.median(master['unique_lengths'])):.1f}/"
        f"{int(master['unique_lengths'].max())}"
    )
    print(f"Levenshtein matrix size         : {lev_bytes / (1024**3):.3f} GiB")
    print(f"BLOSUM62 raw matrix size        : {blo_bytes / (1024**3):.3f} GiB")
    print("matrix computation              : exact upper triangle; symmetric fill")
    print("fold projection                 : exact current-split row-level Top-2")
    print("self exclusion                  : query row only")
    print("duplicate sequence rows         : retained")
    print("consumer training               : NOT performed by this script")
    print("reporting                       : 10-fold mean ± sample SD (ddof=1)")
    print("-" * 120)
    print(fold_df.to_string(index=False))
    print("-" * 120)
    for k, v in dep.items():
        print(f"{k:18s}: {'PASS' if v.get('ok') else 'FAIL'} | {v}")
    print("=" * 120)

    Path(args.output_root).mkdir(parents=True, exist_ok=True)
    fold_df.to_csv(Path(args.output_root) / "population_audit_by_fold.csv", index=False)
    save_master(args, master)

    dump_json(
        {
            "experiment": "task4_retrieval_strategy_fullcache_v1",
            "population_rows": len(master["sample_id"]),
            "unique_sequences": n,
            "matrix_version": MATRIX_VERSION,
            "protocol": {
                "K": K,
                "pool": "current unlabeled split",
                "fixed_baseline_input": "full antibody sequence",
                "retriantibody_relation": "Same-Run membership",
                "self_row_excluded": True,
                "exact_duplicate_rows_retained": True,
                "context_labels_used": False,
                "min_run_size": int(args.min_run_size),
                "final_reporting": "10-fold mean +/- sample SD (ddof=1)",
            },
            "dependencies": dep,
        },
        Path(args.output_root) / "protocol_manifest.json",
    )

    if failed:
        raise RuntimeError(
            "Preflight dependency failures: " + json.dumps(failed, indent=2)
        )


def run_build_classical(args):
    args = fold_args(args)
    run_preflight(args)
    seqs, lengths, _ = load_saved_master(args)

    print("\nBuilding exact benchmark-wide classical matrices.")
    build_levenshtein_matrix(args, seqs)
    build_blosum_matrix(args, seqs)

    print("\n" + "=" * 120)
    print("CLASSICAL MATRICES COMPLETE")
    print("=" * 120)
    print(f"Levenshtein: {lev_matrix_path(args)}")
    print(f"BLOSUM62   : {blo_matrix_path(args)}")
    print("=" * 120)


def run_project_folds(args):
    args = fold_args(args)
    run_preflight(args)
    folds = parse_folds(args.folds)

    seqs, unique_lengths, seq_to_u = load_saved_master(args)
    n = len(seqs)

    for p in [lev_matrix_path(args), blo_matrix_path(args)]:
        if not Path(p).is_file():
            raise FileNotFoundError(
                f"Missing classical matrix {p}; run --stage build_classical first"
            )

    lev = np.memmap(lev_matrix_path(args), dtype=np.uint8, mode="r", shape=(n, n))
    blo = np.memmap(blo_matrix_path(args), dtype=np.int16, mode="r", shape=(n, n))

    # Reuse the already-audited benchmark-wide embedding caches.
    esm_cache = bmk.prepare_esm_cache(args)
    anti_cache = bmk.prepare_antiberty_cache(args)
    esm_lookup, esm_emb = bmk.load_embedding_cache(esm_cache)
    anti_lookup, anti_emb = bmk.load_embedding_cache(anti_cache)

    diagnostics = []
    overlap = []

    for fold in folds:
        train, test = bmk.gutil.load_outer_fold(args, fold)
        fold_root = Path(args.output_root) / f"fold_{fold}"
        fold_root.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 120)
        print(f"PROJECT FOLD {fold}")
        print("=" * 120)

        for split_name, raw in [("train", train), ("test", test)]:
            print(f"\n[{split_name.upper()}] n={len(raw):,}")

            lev_i, lev_s = project_classical_split(
                raw, "levenshtein", lev, unique_lengths, seq_to_u,
                args.projection_batch_size,
            )
            blo_i, blo_s = project_classical_split(
                raw, "blosum62", blo, unique_lengths, seq_to_u,
                args.projection_batch_size,
            )
            esm_i, esm_s = cosine_split(raw, esm_lookup, esm_emb, args)
            ant_i, ant_s = cosine_split(raw, anti_lookup, anti_emb, args)
            sam_i, sam_s = same_run_split(raw, args, fold, split_name)

            caches = {
                "levenshtein": (lev_i, lev_s),
                "blosum62": (blo_i, blo_s),
                "esm2": (esm_i, esm_s),
                "antiberty": (ant_i, ant_s),
                "same_run": (sam_i, sam_s),
            }

            for method, (idx, sim) in caches.items():
                save_cache(
                    fold_root / f"{split_name}_{method}_top2.npz",
                    raw, idx, sim, method, fold, split_name, args,
                )
                d = full_retrieval_diag(raw, idx, args)
                diagnostics.append({
                    "fold": int(fold),
                    "split": split_name,
                    "method": method,
                    **d,
                })

            overlap.extend(
                pairwise_overlap_rows(raw, caches, args, fold, split_name)
            )

            pd.DataFrame(
                [x for x in diagnostics if x["fold"] == fold and x["split"] == split_name]
            ).to_csv(
                fold_root / f"{split_name}_retrieval_diagnostics.csv",
                index=False,
            )
            pd.DataFrame(
                [x for x in overlap if x["fold"] == fold and x["split"] == split_name]
            ).to_csv(
                fold_root / f"{split_name}_pairwise_top2_overlap.csv",
                index=False,
            )

            print(
                pd.DataFrame(
                    [x for x in diagnostics if x["fold"] == fold and x["split"] == split_name]
                ).to_string(index=False)
            )

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    diag_df = pd.DataFrame(diagnostics)
    ov_df = pd.DataFrame(overlap)
    diag_df.to_csv(Path(args.output_root) / "all_fold_retrieval_diagnostics.csv", index=False)
    ov_df.to_csv(Path(args.output_root) / "all_fold_pairwise_top2_overlap.csv", index=False)

    summarize_diagnostics(args, diag_df, ov_df)

    print("\n" + "=" * 120)
    print("TASK4 FULL RETRIEVAL CACHES COMPLETE")
    print("=" * 120)
    print(f"Output: {args.output_root}")
    print("STATUS: ALL 10-FOLD RETRIEVAL CACHES READY — NO CONTEXT-CONSUMER TRAINING")
    print("=" * 120)


def summarize_diagnostics(args, diag_df=None, ov_df=None):
    root = Path(args.output_root)
    if diag_df is None:
        diag_df = pd.read_csv(root / "all_fold_retrieval_diagnostics.csv")
    if ov_df is None:
        ov_df = pd.read_csv(root / "all_fold_pairwise_top2_overlap.csv")

    rows = []
    for (split, method), g in diag_df.groupby(["split", "method"], sort=True):
        row = {"split": split, "method": method}
        for col in [
            "peer_exact_sequence_fraction",
            "query_any_exact_sequence_peer_fraction",
            "peer_same_run_fraction",
        ]:
            vals = g[col].to_numpy(np.float64)
            row[f"{col}_mean"] = float(vals.mean())
            row[f"{col}_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        rows.append(row)

    summary = pd.DataFrame(rows)
    summary.to_csv(root / "retrieval_diagnostics_10fold_mean_sd.csv", index=False)

    ov_rows = []
    for (split, a, b), g in ov_df.groupby(
        ["split", "method_a", "method_b"], sort=True
    ):
        vals = g["mean_top2_jaccard"].to_numpy(np.float64)
        ov_rows.append({
            "split": split,
            "method_a": a,
            "method_b": b,
            "mean_top2_jaccard_mean": float(vals.mean()),
            "mean_top2_jaccard_sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
        })
    ov_summary = pd.DataFrame(ov_rows)
    ov_summary.to_csv(root / "pairwise_top2_overlap_10fold_mean_sd.csv", index=False)

    print("\n" + "=" * 120)
    print("RETRIEVAL DIAGNOSTICS — 10-FOLD MEAN ± SAMPLE SD")
    print("=" * 120)
    for _, r in summary.iterrows():
        print(
            f"{r['split']:5s} {r['method']:12s} | "
            f"exact-peer={r['peer_exact_sequence_fraction_mean']:.4f} ± "
            f"{r['peer_exact_sequence_fraction_sd']:.4f} | "
            f"any-exact={r['query_any_exact_sequence_peer_fraction_mean']:.4f} ± "
            f"{r['query_any_exact_sequence_peer_fraction_sd']:.4f} | "
            f"same-Run={r['peer_same_run_fraction_mean']:.4f} ± "
            f"{r['peer_same_run_fraction_sd']:.4f}"
        )
    print("=" * 120)


def main():
    args = parse_args()
    args = fold_args(args)

    if K != 2:
        raise RuntimeError("Frozen Task4 protocol requires K=2")

    if args.stage == "preflight":
        run_preflight(args)
    elif args.stage == "build_classical":
        run_build_classical(args)
    elif args.stage == "project_folds":
        run_project_folds(args)
    elif args.stage == "summarize":
        summarize_diagnostics(args)
    elif args.stage == "all":
        run_build_classical(args)
        run_project_folds(args)
    else:
        raise ValueError(args.stage)


if __name__ == "__main__":
    main()
