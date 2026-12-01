#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import gc
import importlib.metadata as importlib_metadata
import json
import math
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, BertTokenizer

# Reuse exact Task4 data IO / eligible-query / ESM2 utilities.
import generic_retrieval_utils as gutil
from icl_core import (
    SEED,
    RepertoireEpisodeDataset,
)

K = 2
ROOT = "/HARD-DRIVE/GPJ/drugDiscovery/sars"
DEFAULT_DATA_BASE = f"{ROOT}/QAS/stage2_sft_sars_10fold_seed888_clean"
DEFAULT_OUTPUT_ROOT = f"{ROOT}/results/task4_retrieval_strategy_benchmark_v1"
DEFAULT_ESM = f"{ROOT}/../LLMModels/esm2_t33_650M_UR50D"
# Resolve to actual existing historical location if the relative path above is absent.
FALLBACK_ESM = "/HARD-DRIVE/GPJ/drugDiscovery/LLMModels/esm2_t33_650M_UR50D"
DEFAULT_OLD_ESM_CACHE = (
    f"{ROOT}/results/task4_generic_similarity_icl_k2_outer10_rq2_v1_seed888/"
    "shared_pretrained_esm2_unique_sequences.npz"
)

AA20X = set("ACDEFGHIKLMNPQRSTVWYX")


def parse_args():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Task4 Section 3.3 retrieval benchmark preflight/smoke",
    )
    p.add_argument("--stage", choices=["preflight", "prepare_embeddings", "smoke"], default="preflight")
    p.add_argument("--outer_fold", type=int, default=0)
    p.add_argument("--folds", default="0,1,2,3,4,5,6,7,8,9")
    p.add_argument("--data_base_dir", default=DEFAULT_DATA_BASE)
    p.add_argument("--output_root", default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--esm_path", default=FALLBACK_ESM)
    p.add_argument("--existing_esm_cache", default=DEFAULT_OLD_ESM_CACHE)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--min_run_size", type=int, default=9)
    p.add_argument("--query_limit", type=int, default=16)
    p.add_argument("--embed_batch_size", type=int, default=64)
    p.add_argument("--antiberty_batch_size", type=int, default=128)
    p.add_argument("--max_seq_length", type=int, default=512)
    p.add_argument("--blosum_gap_open", type=int, default=10)
    p.add_argument("--blosum_gap_extend", type=int, default=1)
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
        return x

    with open(path, "w", encoding="utf-8") as f:
        json.dump(conv(obj), f, indent=2, ensure_ascii=False, allow_nan=True)


def normalize_seq(x) -> str:
    return gutil.normalize_seq(x)


def parse_folds(x: str) -> List[int]:
    vals = sorted(set(int(v.strip()) for v in str(x).split(",") if v.strip()))
    if not vals or any(v < 0 or v > 9 for v in vals):
        raise ValueError("--folds must contain values 0..9")
    return vals


def package_version(name: str):
    try:
        return importlib_metadata.version(name)
    except Exception:
        return None


def seq_stats(seqs: Sequence[str]) -> Dict:
    seqs = [normalize_seq(x) for x in seqs]
    lengths = np.asarray([len(x) for x in seqs], dtype=np.int64)
    counts = Counter(seqs)
    n = len(seqs)
    n_unique = len(counts)
    dup_rows = sum(c for c in counts.values() if c > 1)
    return {
        "n": n,
        "n_unique": n_unique,
        "unique_fraction": n_unique / max(n, 1),
        "rows_in_duplicate_groups": int(dup_rows),
        "rows_in_duplicate_groups_fraction": dup_rows / max(n, 1),
        "length_min": int(lengths.min()),
        "length_median": float(np.median(lengths)),
        "length_mean": float(lengths.mean()),
        "length_max": int(lengths.max()),
        "n_distinct_lengths": int(len(np.unique(lengths))),
        "most_common_lengths": [(int(k), int(v)) for k, v in Counter(lengths.tolist()).most_common(12)],
    }


def run_stats(raw) -> Dict:
    runs = [str(x) for x in raw["Run"]]
    c = Counter(runs)
    arr = np.asarray(list(c.values()), dtype=np.int64)
    return {
        "n_runs": len(c),
        "min": int(arr.min()),
        "median": float(np.median(arr)),
        "mean": float(arr.mean()),
        "max": int(arr.max()),
        "n_runs_ge9": int(np.sum(arr >= 9)),
    }


def check_sequence_alphabet(seqs):
    bad = Counter()
    for s in seqs:
        for ch in normalize_seq(s):
            if ch not in AA20X:
                bad[ch] += 1
    return dict(bad)


def locate_antiberty_assets():
    try:
        import antiberty
    except Exception as exc:
        raise RuntimeError("AntiBERTy package is not installed in this environment") from exc
    package_dir = Path(os.path.realpath(antiberty.__file__)).parent
    trained = package_dir / "trained_models"
    model_dir = trained / "AntiBERTy_md_smooth"
    vocab = trained / "vocab.txt"
    if not model_dir.is_dir() or not vocab.is_file():
        raise FileNotFoundError(f"Missing bundled AntiBERTy assets: {model_dir} / {vocab}")
    return package_dir, model_dir, vocab


def dependency_audit(args):
    out = {}
    try:
        import rapidfuzz
        from rapidfuzz.distance import Levenshtein  # noqa
        out["rapidfuzz"] = {"ok": True, "version": rapidfuzz.__version__}
    except Exception as exc:
        out["rapidfuzz"] = {"ok": False, "error": str(exc)}

    try:
        import parasail
        _ = parasail.blosum62
        out["parasail"] = {"ok": True, "version": package_version("parasail")}
    except Exception as exc:
        out["parasail"] = {"ok": False, "error": str(exc)}

    try:
        pkg, model, vocab = locate_antiberty_assets()
        out["antiberty"] = {
            "ok": True,
            "version": package_version("antiberty"),
            "package_dir": str(pkg),
            "model_dir": str(model),
            "vocab": str(vocab),
        }
    except Exception as exc:
        out["antiberty"] = {"ok": False, "error": str(exc)}

    ep = Path(args.esm_path)
    out["esm2"] = {"ok": ep.exists(), "path": str(ep)}
    out["old_esm_cache"] = {
        "ok": Path(args.existing_esm_cache).is_file(),
        "path": str(Path(args.existing_esm_cache)),
    }
    return out


def fold0_geometry(args):
    tr, te = gutil.load_outer_fold(args, 0)
    req = {"sample_id", "sequence", "Run", "label"}
    for name, ds in [("train", tr), ("test", te)]:
        miss = req - set(ds.column_names)
        if miss:
            raise RuntimeError(f"fold0 {name} missing fields: {sorted(miss)}")

    all_seq = [normalize_seq(x) for x in tr["sequence"]] + [normalize_seq(x) for x in te["sequence"]]
    qtr, _ = gutil.eligible_query_indices(tr, args.min_run_size)
    qte, _ = gutil.eligible_query_indices(te, args.min_run_size)

    return tr, te, {
        "fold0_train": seq_stats(tr["sequence"]),
        "fold0_test": seq_stats(te["sequence"]),
        "full_benchmark_population_from_fold0_union": seq_stats(all_seq),
        "fold0_train_runs": run_stats(tr),
        "fold0_test_runs": run_stats(te),
        "eligible_queries": {"train": len(qtr), "test": len(qte)},
        "unsupported_residues": check_sequence_alphabet(all_seq),
        "pairwise_workload": {
            "train_eligible_query_x_pool": int(len(qtr) * len(tr)),
            "test_eligible_query_x_pool": int(len(qte) * len(te)),
        },
    }


def print_preflight(args, geometry, dep):
    print("=" * 120)
    print("TASK4 RETRIEVAL STRATEGY BENCHMARK — PREFLIGHT")
    print("=" * 120)
    for key in ["fold0_train", "fold0_test", "full_benchmark_population_from_fold0_union"]:
        x = geometry[key]
        print(
            f"{key:43s}: n={x['n']:,} | unique={x['n_unique']:,} ({x['unique_fraction']:.2%}) | "
            f"len={x['length_min']}/{x['length_median']:.1f}/{x['length_max']} | distinct_lengths={x['n_distinct_lengths']}"
        )
    print(
        f"eligible queries (Run>={args.min_run_size})             : "
        f"train={geometry['eligible_queries']['train']:,}, test={geometry['eligible_queries']['test']:,}"
    )
    print(f"fold0 train Runs                            : {geometry['fold0_train_runs']}")
    print(f"fold0 test Runs                             : {geometry['fold0_test_runs']}")
    print(f"unsupported residues                        : {geometry['unsupported_residues']}")
    print(f"exact pair workload                         : {geometry['pairwise_workload']}")
    print("-" * 120)
    for k, v in dep.items():
        print(f"{k:20s}: {'PASS' if v.get('ok') else 'FAIL'} | {v}")
    print("-" * 120)
    print("Protocol:")
    print("  K=2; current-split unlabeled pool; self-row excluded; exact duplicate rows retained")
    print("  fixed baselines use full antibody sequence; RetriAntibody uses Same-Run membership")
    print("  context labels are never supplied; downstream reporting is 10-fold mean ± sample SD")
    print("  NO new context-consumer training in this script")
    print("=" * 120)


def run_preflight(args):
    _, _, geometry = fold0_geometry(args)
    dep = dependency_audit(args)
    out = Path(args.output_root)
    out.mkdir(parents=True, exist_ok=True)
    dump_json({"geometry": geometry, "dependencies": dep}, out / "preflight_audit.json")
    print_preflight(args, geometry, dep)
    failed = {k: v for k, v in dep.items() if k in {"rapidfuzz", "parasail", "antiberty", "esm2"} and not v.get("ok")}
    if failed:
        raise RuntimeError("Preflight dependency failures: " + json.dumps(failed, indent=2))


# ---------------- ESM2 shared cache ----------------

def canonical_esm_cache(args) -> Path:
    return Path(args.output_root) / "shared_pretrained_esm2_unique_sequences.npz"


def prepare_esm_cache(args):
    dst = canonical_esm_cache(args)
    dst.parent.mkdir(parents=True, exist_ok=True)
    old = Path(args.existing_esm_cache)
    if old.is_file() and not args.overwrite:
        # Verify shape/keys before symlink/copy-free reuse through explicit loader.
        with np.load(old, allow_pickle=False) as z:
            if not {"sequence", "embedding"}.issubset(z.files):
                raise RuntimeError(f"Existing ESM2 cache has unexpected keys: {z.files}")
        print(f"[ESM2] validated existing shared cache: {old}")
        return old

    # Let the already-audited utility build the cache in this output root.
    args.reuse_embedding_cache = not args.overwrite
    args.num_workers = 4
    args.embed_batch_size = int(args.embed_batch_size)
    args.max_seq_length = int(args.max_seq_length)
    gutil.prepare_shared_embeddings(args)
    return dst


def load_embedding_cache(path: Path):
    z = np.load(path, allow_pickle=False)
    seq = z["sequence"].astype(str)
    emb = np.asarray(z["embedding"], dtype=np.float32)
    lookup = {s: i for i, s in enumerate(seq.tolist())}
    return lookup, emb


# ---------------- AntiBERTy shared cache ----------------
@torch.inference_mode()
def embed_antiberty_unique(seqs: Sequence[str], args) -> np.ndarray:
    _, model_dir, vocab = locate_antiberty_assets()
    device = torch.device(args.device)
    tok = BertTokenizer(vocab_file=str(vocab), do_lower_case=False)
    model = AutoModel.from_pretrained(str(model_dir), local_files_only=True)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad = False

    out = []
    bs = int(args.antiberty_batch_size)
    for start in range(0, len(seqs), bs):
        batch = [normalize_seq(x) for x in seqs[start:start + bs]]
        formatted = [" ".join(list(s)) for s in batch]
        enc = tok(
            formatted,
            padding=True,
            truncation=False,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        with torch.autocast(
            device_type="cuda" if device.type == "cuda" else "cpu",
            dtype=torch.bfloat16,
            enabled=(device.type == "cuda" and torch.cuda.is_bf16_supported()),
        ):
            h = model(input_ids=ids, attention_mask=mask).last_hidden_state
        for i, s in enumerate(batch):
            valid = int(mask[i].sum().item())
            if valid != len(s) + 2:
                raise RuntimeError(f"AntiBERTy token/residue mismatch: len={len(s)}, tokens={valid}")
            v = h[i, 1:1 + len(s)].float().mean(dim=0)
            v = v / torch.clamp(torch.linalg.vector_norm(v), min=1e-12)
            out.append(v.cpu().numpy().astype(np.float16, copy=False))
        print(f"[AntiBERTy] {min(start+bs, len(seqs)):,}/{len(seqs):,}", flush=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.stack(out, axis=0)


def prepare_antiberty_cache(args):
    path = Path(args.output_root) / "shared_antiberty_unique_sequences.npz"
    if path.exists() and not args.overwrite:
        with np.load(path, allow_pickle=False) as z:
            if {"sequence", "embedding"}.issubset(z.files):
                print(f"[AntiBERTy] reuse: {path}")
                return path

    # fold0 train+test is the full 22k benchmark population.
    tr, te = gutil.load_outer_fold(args, 0)
    seqs = sorted(set(normalize_seq(x) for x in tr["sequence"]) | set(normalize_seq(x) for x in te["sequence"]))
    emb = embed_antiberty_unique(seqs, args)
    max_len = max(map(len, seqs))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        sequence=np.asarray(seqs, dtype=f"<U{max_len}"),
        embedding=emb,
    )
    print(f"[AntiBERTy] saved: {path}")
    return path


def run_prepare_embeddings(args):
    run_preflight(args)
    esm = prepare_esm_cache(args)
    anti = prepare_antiberty_cache(args)
    dump_json(
        {"esm2_cache": str(esm), "antiberty_cache": str(anti)},
        Path(args.output_root) / "embedding_cache_manifest.json",
    )
    print("=" * 120)
    print("TASK4 RETRIEVAL STRATEGY — EMBEDDING PREPARE COMPLETE")
    print(f"ESM2      : {esm}")
    print(f"AntiBERTy : {anti}")
    print("=" * 120)


# ---------------- Smoke retrieval helpers ----------------
def deterministic_query_subset(raw, min_run_size: int, limit: int):
    qidx, _ = gutil.eligible_query_indices(raw, min_run_size)
    sample_ids = np.asarray(raw["sample_id"], dtype=np.int64)
    order = sorted(qidx.tolist(), key=lambda i: (int(sample_ids[int(i)]), int(i)))
    if limit > 0:
        order = order[:limit]
    return np.asarray(order, dtype=np.int64)


def deterministic_top2(scores: np.ndarray, exclude_idx: int):
    x = np.asarray(scores, dtype=np.float64).copy()
    x[int(exclude_idx)] = -np.inf
    # Stable: primary score descending, secondary row index ascending.
    idx = np.lexsort((np.arange(len(x), dtype=np.int64), -x))
    idx = idx[:K]
    if len(idx) != K or not np.all(np.isfinite(x[idx])):
        raise RuntimeError("Top-2 retrieval failed")
    return idx.astype(np.int64), x[idx].astype(np.float32)


def levenshtein_top2_smoke(raw, qidx):
    from rapidfuzz.distance import Levenshtein
    seqs = [normalize_seq(x) for x in raw["sequence"]]
    out_idx, out_sc = [], []
    t0 = time.perf_counter()
    for ii, q in enumerate(qidx.tolist(), 1):
        qs = seqs[q]
        scores = np.fromiter(
            (float(Levenshtein.normalized_similarity(qs, s)) for s in seqs),
            dtype=np.float64,
            count=len(seqs),
        )
        idx, sc = deterministic_top2(scores, q)
        out_idx.append(idx); out_sc.append(sc)
        print(f"[Levenshtein smoke] {ii}/{len(qidx)}", flush=True)
    sec = time.perf_counter() - t0
    return np.asarray(out_idx), np.asarray(out_sc), sec


def blosum62_top2_smoke(raw, qidx, args):
    import parasail
    seqs = [normalize_seq(x) for x in raw["sequence"]]
    out_idx, out_sc = [], []
    t0 = time.perf_counter()
    for ii, q in enumerate(qidx.tolist(), 1):
        qs = seqs[q]
        scores = np.empty(len(seqs), dtype=np.float64)
        for j, s in enumerate(seqs):
            if j == q:
                scores[j] = -np.inf
                continue
            # Exact Smith-Waterman local alignment with BLOSUM62.
            r = parasail.sw_striped_16(
                qs, s,
                int(args.blosum_gap_open),
                int(args.blosum_gap_extend),
                parasail.blosum62,
            )
            scores[j] = float(r.score) / float(max(len(qs), len(s), 1))
        idx, sc = deterministic_top2(scores, q)
        out_idx.append(idx); out_sc.append(sc)
        print(f"[BLOSUM62 smoke] {ii}/{len(qidx)}", flush=True)
    sec = time.perf_counter() - t0
    return np.asarray(out_idx), np.asarray(out_sc), sec


def cosine_top2_smoke(raw, qidx, lookup, emb, device):
    seqs = [normalize_seq(x) for x in raw["sequence"]]
    ids = np.asarray([lookup[s] for s in seqs], dtype=np.int64)
    x = np.asarray(emb[ids], dtype=np.float32)
    x /= np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)
    dev = torch.device(device)
    bank = torch.from_numpy(x).to(dev)
    out_i, out_s = [], []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for q in qidx.tolist():
            score = (bank[q:q+1] @ bank.T).squeeze(0).float()
            score[q] = -float("inf")
            vals, idx = torch.topk(score, k=K, largest=True, sorted=True)
            out_i.append(idx.cpu().numpy()); out_s.append(vals.cpu().numpy())
    sec = time.perf_counter() - t0
    del bank
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.asarray(out_i), np.asarray(out_s), sec


def same_run_top2_for_queries(raw, qidx, args, fold, split_name):
    # Use the exact frozen Same-Run episode selector, then map returned sample IDs
    # back to row indices.  This is diagnostic only; later consumer training uses
    # the original dataset object directly.
    split_offset = {"train": 0, "test": 100000}[split_name]
    ds = RepertoireEpisodeDataset(
        raw_ds=raw,
        K=K,
        min_run_size=args.min_run_size,
        mode="same",
        train_mode=False,
        seed=SEED + 1000 * int(fold) + split_offset,
        context_repeat=0,
    )
    sample_to_row = {int(sid): i for i, sid in enumerate(raw["sample_id"])}
    qrow_to_item = {int(q): i for i, q in enumerate(np.asarray(ds.query_indices, dtype=np.int64).tolist())}
    out = []
    for q in qidx.tolist():
        item = ds[qrow_to_item[int(q)]]
        peers = [sample_to_row[int(x)] for x in item["peer_sample_ids"]]
        out.append(peers)
    return np.asarray(out, dtype=np.int64)


def retrieval_diag(raw, qidx, neigh_idx):
    seqs = np.asarray([normalize_seq(x) for x in raw["sequence"]], dtype=object)
    runs = np.asarray([str(x) for x in raw["Run"]], dtype=object)
    peer_exact = []
    peer_same_run = []
    any_exact = []
    for r, q in enumerate(qidx.tolist()):
        exact = []
        for j in neigh_idx[r].tolist():
            e = bool(seqs[q] == seqs[int(j)])
            sr = bool(runs[q] == runs[int(j)])
            exact.append(e); peer_exact.append(e); peer_same_run.append(sr)
        any_exact.append(any(exact))
    return {
        "n_queries": int(len(qidx)),
        "peer_exact_sequence_fraction": float(np.mean(peer_exact)),
        "query_any_exact_sequence_peer_fraction": float(np.mean(any_exact)),
        "peer_same_run_fraction": float(np.mean(peer_same_run)),
    }


def pairwise_top2_overlap(a, b):
    vals = []
    for x, y in zip(a, b):
        A, B = set(map(int, x)), set(map(int, y))
        vals.append(len(A & B) / len(A | B))
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean_jaccard": float(arr.mean()), "sd_sample": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0}


def run_smoke(args):
    run_preflight(args)
    esm_cache = prepare_esm_cache(args)
    anti_cache = prepare_antiberty_cache(args)
    esm_lookup, esm_emb = load_embedding_cache(esm_cache)
    anti_lookup, anti_emb = load_embedding_cache(anti_cache)

    fold = int(args.outer_fold)
    train, test = gutil.load_outer_fold(args, fold)
    root = Path(args.output_root) / f"smoke_fold_{fold}_q{args.query_limit}"
    root.mkdir(parents=True, exist_ok=True)

    all_rows = []
    method_neighbors = {}
    timing = {}

    for split_name, raw in [("train", train), ("test", test)]:
        qidx = deterministic_query_subset(raw, args.min_run_size, args.query_limit)
        print("\n" + "=" * 120)
        print(f"SMOKE {split_name.upper()} | pool={len(raw):,} | queries={len(qidx):,}")
        print("=" * 120)

        lev_i, lev_s, lev_sec = levenshtein_top2_smoke(raw, qidx)
        blo_i, blo_s, blo_sec = blosum62_top2_smoke(raw, qidx, args)
        esm_i, esm_s, esm_sec = cosine_top2_smoke(raw, qidx, esm_lookup, esm_emb, args.device)
        ant_i, ant_s, ant_sec = cosine_top2_smoke(raw, qidx, anti_lookup, anti_emb, args.device)
        sam_i = same_run_top2_for_queries(raw, qidx, args, fold, split_name)

        methods = {
            "levenshtein": lev_i,
            "blosum62": blo_i,
            "esm2": esm_i,
            "antiberty": ant_i,
            "same_run": sam_i,
        }
        method_neighbors[split_name] = methods
        timing[split_name] = {
            "levenshtein_seconds": lev_sec,
            "blosum62_seconds": blo_sec,
            "esm2_cosine_seconds": esm_sec,
            "antiberty_cosine_seconds": ant_sec,
            "levenshtein_seconds_per_query": lev_sec / max(len(qidx), 1),
            "blosum62_seconds_per_query": blo_sec / max(len(qidx), 1),
            "extrapolated_levenshtein_hours_all_eligible_queries": (
                lev_sec / max(len(qidx), 1) * len(gutil.eligible_query_indices(raw, args.min_run_size)[0]) / 3600.0
            ),
            "extrapolated_blosum62_hours_all_eligible_queries": (
                blo_sec / max(len(qidx), 1) * len(gutil.eligible_query_indices(raw, args.min_run_size)[0]) / 3600.0
            ),
        }

        sample_ids = np.asarray(raw["sample_id"], dtype=np.int64)
        for method, idx in methods.items():
            d = retrieval_diag(raw, qidx, idx)
            d.update({"split": split_name, "method": method})
            all_rows.append(d)
            np.savez_compressed(
                root / f"{split_name}_{method}_top2.npz",
                query_row_idx=qidx,
                query_sample_id=sample_ids[qidx],
                neighbor_idx=idx.astype(np.int32),
                neighbor_sample_id=sample_ids[idx],
            )

        overlap_rows = []
        names = list(methods)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                z = pairwise_top2_overlap(methods[names[i]], methods[names[j]])
                overlap_rows.append({"split": split_name, "method_a": names[i], "method_b": names[j], **z})
        pd.DataFrame(overlap_rows).to_csv(root / f"{split_name}_pairwise_top2_overlap.csv", index=False)

    pd.DataFrame(all_rows).to_csv(root / "retrieval_diagnostics.csv", index=False)
    dump_json(timing, root / "timing.json")

    protocol = {
        "experiment": "task4_retrieval_strategy_benchmark_v1",
        "stage": "smoke",
        "outer_fold": fold,
        "query_limit": int(args.query_limit),
        "K": K,
        "pool": "current unlabeled split",
        "self_row_excluded": True,
        "exact_duplicate_rows_retained": True,
        "context_labels_used": False,
        "eligible_query_rule": f"Run size >= {args.min_run_size}",
        "methods": {
            "levenshtein": "full-sequence normalized Levenshtein similarity",
            "blosum62": (
                f"exact Smith-Waterman BLOSUM62; gap_open={args.blosum_gap_open}; "
                f"gap_extend={args.blosum_gap_extend}; score/max_len"
            ),
            "esm2": "frozen pretrained ESM2 whole-sequence mean-pool cosine",
            "antiberty": "frozen AntiBERTy whole-sequence mean-pool cosine",
            "same_run": "frozen deterministic K=2 peers from same Run/profile",
        },
        "future_primary_reporting": "10-fold mean +/- sample SD (ddof=1)",
        "consumer_training_performed": False,
    }
    dump_json(protocol, root / "protocol_manifest.json")

    print("\n" + "=" * 120)
    print("TASK4 RETRIEVAL STRATEGY — SMOKE COMPLETE")
    print("=" * 120)
    print(pd.DataFrame(all_rows).to_string(index=False))
    print("\nTiming / full-query extrapolation:")
    print(json.dumps(timing, indent=2))
    print(f"\nOutput: {root}")
    print("STATUS: RETRIEVAL SMOKE ONLY — NO CONTEXT-CONSUMER TRAINING")
    print("=" * 120)


def main():
    args = parse_args()
    # Compatibility fields expected by existing Task4 utility.
    args.pure_model_base_dir = f"{ROOT}/trained_models/sft/sft_sars_clean_seed888"
    args.pure_result_root = f"{ROOT}/results/sars_pure_sft_seed888"
    args.model_output_root = f"{ROOT}/trained_models/task4_retrieval_strategy_benchmark_v1_seed888"
    args.qwen_path = f"{ROOT}/../LLMModels/Qwen3-0.6B"
    if not Path(args.qwen_path).exists():
        args.qwen_path = "/HARD-DRIVE/GPJ/drugDiscovery/LLMModels/Qwen3-0.6B"
    args.mlp_ckpt = f"{ROOT}/trained_models/pretrained/stage1_projector_weights.pt"
    args.num_workers = 4
    args.reuse_embedding_cache = True

    if int(args.outer_fold) < 0 or int(args.outer_fold) > 9:
        raise ValueError("--outer_fold must be 0..9")
    if K != 2:
        raise RuntimeError("Frozen Task4 protocol requires K=2")

    if args.stage == "preflight":
        run_preflight(args)
    elif args.stage == "prepare_embeddings":
        run_prepare_embeddings(args)
    elif args.stage == "smoke":
        run_smoke(args)
    else:
        raise ValueError(args.stage)


if __name__ == "__main__":
    main()
