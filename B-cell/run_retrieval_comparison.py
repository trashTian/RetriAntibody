#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comparison of retrieval strategies for B-cell maturation.

This script reproduces the B-cell retrieval comparison reported in
Section 3.3 and Figure 2 of RetriAntibody.

The downstream prediction pipeline is kept fixed while the retrieval
strategy is replaced by:

    - Levenshtein similarity
    - BLOSUM62 local alignment
    - ESM2 cosine similarity
    - AntiBERTy cosine similarity
    - RetriAntibody CDR3 retrieval

All methods use the same candidate classes, training-only retrieval memory,
support budget, and downstream prediction rule. The comparison therefore
measures the response of the frozen prediction pipeline to retrieval
replacement rather than independently optimized performance for each
retrieval method.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import importlib.util
import json
import math
import multiprocessing as mp
import os
import pickle
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd


# =============================================================================
# Frozen constants
# =============================================================================

NUM_CLASSES = 6
K = 8
M = 12
ALPHA = 3.0
MIN_CDR3_RESIDUES = 2

METHODS_NEW = ("levenshtein", "blosum62", "esm2", "antiberty")
METHODS_ALL = ("pure_sft",) + METHODS_NEW + ("retriantibody",)

DISPLAY = {
    "pure_sft": "No retrieval",
    "levenshtein": "Levenshtein",
    "blosum62": "BLOSUM62",
    "esm2": "ESM2 cosine",
    "antiberty": "AntiBERTy cosine",
    "retriantibody": "RetriAntibody",
}

ROOT = Path("/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM")
HERE = Path(__file__).resolve().parent

DEFAULT_PREFLIGHT_SCRIPT = HERE / "preflight_bcell_retrieval_strategy_final.py"
DEFAULT_CORE_SCRIPT = HERE / "audit_bcell_cdr3_aware_retrieval_feasibility_v1_2_robust.py"

DEFAULT_DATA = ROOT / "QAs" / "stage2_sft_bcell_10holdout_seed888_clean"
DEFAULT_RETAINED = ROOT / "analysis" / "bcell_highcap_retained_cache_v1"
DEFAULT_NUMBERING = (
    ROOT / "analysis" / "bcell_retrieval_strategy_final_preflight"
    / "crossfold_numbering_cache_anarci.pkl.gz"
)
DEFAULT_CANONICAL = (
    ROOT / "analysis" / "bcell_cdr3_aware_retrieval_crossfold_confirmation_v1"
)
DEFAULT_ESM_CACHE = (
    ROOT / "analysis" / "bcell_rq2_generic_wholeseq_esm2_v1"
    / "shared_pretrained_esm2_unique_sequences.npz"
)
DEFAULT_OUTPUT = ROOT / "analysis" / "bcell_retrieval_strategy_final_v1"

DEFAULT_ESM = Path("/HARD-DATA/GPJ/LLMModels/models/facebook/esm2_t33_650M_UR50D")


# =============================================================================
# CLI / utilities
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument(
        "--stage",
        choices=[
            "check",
            "prepare_antiberty",
            "fold",
            "folds",
            "summarize",
            "all",
        ],
        default="check",
    )
    p.add_argument("--fold_idx", type=int, default=0)
    p.add_argument("--folds", default="0,1,2,3,4,5,6,7,8,9")

    p.add_argument("--preflight_script", type=Path, default=DEFAULT_PREFLIGHT_SCRIPT)
    p.add_argument("--core_script", type=Path, default=DEFAULT_CORE_SCRIPT)
    p.add_argument("--data_base_dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--retained_cache_base_dir", type=Path, default=DEFAULT_RETAINED)
    p.add_argument("--numbering_cache", type=Path, default=DEFAULT_NUMBERING)
    p.add_argument("--canonical_base_dir", type=Path, default=DEFAULT_CANONICAL)
    p.add_argument("--esm_cache", type=Path, default=DEFAULT_ESM_CACHE)
    p.add_argument("--output_base_dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--esm_path", type=Path, default=DEFAULT_ESM)

    p.add_argument("--device", default="cuda:0")
    p.add_argument("--antiberty_batch_size", type=int, default=256)
    p.add_argument("--antiberty_num_workers", type=int, default=4)

    p.add_argument("--cosine_query_chunk", type=int, default=512)
    p.add_argument("--cosine_bank_chunk", type=int, default=8192)

    p.add_argument("--lev_query_chunk", type=int, default=128)
    p.add_argument("--lev_workers", type=int, default=16)

    p.add_argument("--blosum_workers", type=int, default=16)
    p.add_argument("--blosum_chunksize", type=int, default=2)
    p.add_argument("--field_workers", type=int, default=8)
    p.add_argument("--field_chunksize", type=int, default=8)

    p.add_argument("--reuse_retrieval", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--reuse_field", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--reuse_antiberty_cache", action=argparse.BooleanOptionalAction, default=True)

    p.add_argument(
        "--methods",
        default="levenshtein,blosum62,esm2,antiberty",
        help="Subset of new baselines to compute. RetriAntibody is always reused for summary.",
    )
    return p.parse_args()


def parse_folds(text):
    out = [int(x.strip()) for x in str(text).split(",") if x.strip()]
    if not out or any(x < 0 or x > 9 for x in out):
        raise ValueError(f"Invalid folds: {out}")
    if len(out) != len(set(out)):
        raise ValueError(f"Duplicate folds: {out}")
    return out


def parse_methods(text):
    out = [x.strip().lower() for x in str(text).split(",") if x.strip()]
    bad = [x for x in out if x not in METHODS_NEW]
    if bad:
        raise ValueError(f"Unknown methods: {bad}")
    if len(out) != len(set(out)):
        raise ValueError(f"Duplicate methods: {out}")
    return out


def normalize_seq(x):
    return "".join(str(x).strip().upper().split())


def dump_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def cv(x):
        if isinstance(x, dict):
            return {str(k): cv(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [cv(v) for v in x]
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.integer):
            return int(x)
        if isinstance(x, np.floating):
            return None if not np.isfinite(x) else float(x)
        if isinstance(x, float) and not math.isfinite(x):
            return None
        if isinstance(x, Path):
            return str(x)
        return x

    path.write_text(
        json.dumps(cv(obj), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def mean_sd(x):
    x = np.asarray(x, dtype=np.float64)
    return float(x.mean()), float(x.std(ddof=1))


def load_module(path: Path, name: str):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_helpers(args):
    base = load_module(args.preflight_script, "_bcell_retrieval_preflight_final")
    core = load_module(args.core_script, "_bcell_cdr3_core_final")

    required_base = (
        "load_fold_data",
        "build_train_groups_and_banks",
    )
    missing = [x for x in required_base if not hasattr(base, x)]
    if missing:
        raise RuntimeError(
            f"Preflight helper missing APIs: {missing}. "
            "Use the final preflight_bcell_retrieval_strategy_final.py."
        )

    required_core = (
        "load_numbering",
        "cdr3_positions",
        "build_aligner",
        "map_neighbor_to_query",
        "cdr3_pclf_evidence",
        "read_arrow_split",
    )
    missing = [x for x in required_core if not hasattr(core, x)]
    if missing:
        raise RuntimeError(f"Core helper missing APIs: {missing}")

    return base, core


def helper_args(args):
    class Obj:
        pass
    x = Obj()
    x.data_base_dir = str(args.data_base_dir)
    x.retained_cache_base_dir = str(args.retained_cache_base_dir)
    return x


def load_numbering(core, args):
    if not args.numbering_cache.is_file():
        raise FileNotFoundError(
            f"Missing final numbering cache:\n{args.numbering_cache}\n"
            "Run preflight_bcell_retrieval_strategy_final.py first."
        )
    return core.load_numbering(args.numbering_cache)


# =============================================================================
# Shared sequence embedding caches
# =============================================================================

def collect_unique_sequences(core, args, folds=range(10)):
    seqs = set()
    for fold in folds:
        fold_dir = args.data_base_dir / f"fold_{fold}"
        tr, _ = core.read_arrow_split(fold_dir / "train")
        te, _ = core.read_arrow_split(fold_dir / "test")
        seqs.update(normalize_seq(x) for x in tr)
        seqs.update(normalize_seq(x) for x in te)
    out = sorted(seqs)
    if not out:
        raise RuntimeError("No B-cell sequences found.")
    return out


def load_embedding_lookup(path: Path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    with np.load(path, allow_pickle=False) as z:
        if not {"sequence", "embedding"}.issubset(z.files):
            raise RuntimeError(
                f"{path} must contain sequence/embedding; available={z.files}"
            )
        seq = z["sequence"].astype(str)
        emb = np.asarray(z["embedding"], dtype=np.float32)

    if emb.ndim != 2 or len(seq) != len(emb):
        raise RuntimeError(f"Malformed embedding cache: {path}")

    lookup = {normalize_seq(s): int(i) for i, s in enumerate(seq.tolist())}
    if len(lookup) != len(seq):
        raise RuntimeError(f"Duplicate normalized sequences in cache: {path}")

    # Normalize defensively; this leaves already-normalized caches unchanged.
    n = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.clip(n, 1e-12, None)
    return lookup, emb.astype(np.float32, copy=False)


def embeddings_for_sequences(seqs, lookup, emb, label):
    idx = np.empty(len(seqs), dtype=np.int64)
    missing = []
    for i, s in enumerate(seqs):
        j = lookup.get(normalize_seq(s))
        if j is None:
            missing.append(s)
            idx[i] = -1
        else:
            idx[i] = int(j)

    if missing:
        raise RuntimeError(
            f"{label}: {len(missing)} sequences missing from shared cache. "
            f"Example: {missing[0]}"
        )

    return np.asarray(emb[idx], dtype=np.float32)


def antiberty_cache_path(args):
    return args.output_base_dir / "shared_antiberty_unique_sequences.npz"


@staticmethod
def _noop():
    pass


def prepare_antiberty_cache(core, args):
    path = antiberty_cache_path(args)
    path.parent.mkdir(parents=True, exist_ok=True)

    expected = collect_unique_sequences(core, args)

    if path.is_file() and args.reuse_antiberty_cache:
        with np.load(path, allow_pickle=False) as z:
            if {"sequence", "embedding"}.issubset(z.files):
                saved = [normalize_seq(x) for x in z["sequence"].astype(str).tolist()]
                if saved == expected:
                    print(f"[AntiBERTy] reuse complete cache: {path}")
                    return path

    import torch
    from transformers import AutoModel, BertTokenizer
    import antiberty

    package_dir = Path(os.path.realpath(antiberty.__file__)).parent
    model_dir = package_dir / "trained_models" / "AntiBERTy_md_smooth"
    vocab = package_dir / "trained_models" / "vocab.txt"

    if not model_dir.is_dir() or not vocab.is_file():
        raise FileNotFoundError(
            f"AntiBERTy assets missing: {model_dir}, {vocab}"
        )

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    tok = BertTokenizer(vocab_file=str(vocab), do_lower_case=False)
    model = AutoModel.from_pretrained(str(model_dir), local_files_only=True)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad = False

    out = []
    bs = int(args.antiberty_batch_size)

    print(f"[AntiBERTy] unique sequences={len(expected):,}")

    with torch.inference_mode():
        for st in range(0, len(expected), bs):
            batch = expected[st:st + bs]
            formatted = [" ".join(list(s)) for s in batch]

            enc = tok(
                formatted,
                padding=True,
                truncation=False,
                add_special_tokens=True,
                return_attention_mask=True,
                return_tensors="pt",
            )
            ids = enc["input_ids"].to(device, non_blocking=True)
            mask = enc["attention_mask"].to(device, non_blocking=True)

            with torch.autocast(
                device_type="cuda" if device.type == "cuda" else "cpu",
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda"),
            ):
                h = model(
                    input_ids=ids,
                    attention_mask=mask,
                ).last_hidden_state

            vecs = []
            for bi, seq in enumerate(batch):
                valid = int(mask[bi].sum().item())
                if valid != len(seq) + 2:
                    raise RuntimeError(
                        f"AntiBERTy token mismatch: len(seq)={len(seq)}, valid={valid}"
                    )
                v = h[bi, 1:1 + len(seq)].float().mean(dim=0)
                v = torch.nn.functional.normalize(v, p=2, dim=0)
                vecs.append(v.cpu().numpy().astype(np.float16))

            out.extend(vecs)

            if (st // bs + 1) % 20 == 0 or st + bs >= len(expected):
                print(
                    f"[AntiBERTy] {min(st+bs, len(expected)):,}/{len(expected):,}",
                    flush=True,
                )

    emb = np.stack(out)
    max_len = max(len(s) for s in expected)
    seq_arr = np.asarray(expected, dtype=f"<U{max_len}")

    np.savez_compressed(
        path,
        sequence=seq_arr,
        embedding=emb,
    )

    dump_json(
        {
            "representation": "AntiBERTy final hidden layer, residue-only mean pooling, L2 normalized",
            "n_unique_sequences": len(expected),
            "embedding_dim": int(emb.shape[1]),
            "cache": str(path),
        },
        path.parent / "antiberty_embedding_cache_manifest.json",
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return path


# =============================================================================
# Common deterministic top-K
# =============================================================================

def deterministic_topk(scores, rows, k=K):
    scores = np.asarray(scores, dtype=np.float64)
    rows = np.asarray(rows, dtype=np.int64)

    finite = np.isfinite(scores)
    scores = scores[finite]
    rows = rows[finite]

    if len(scores) < k:
        raise RuntimeError(f"Only {len(scores)} finite candidates; need {k}")

    if len(scores) == k:
        order = np.lexsort((rows, -scores))
        return rows[order], scores[order]

    kth = np.partition(scores, -k)[-k]
    candidate = np.flatnonzero(scores >= kth)

    order = np.lexsort(
        (rows[candidate], -scores[candidate])
    )
    chosen = candidate[order[:k]]

    return rows[chosen], scores[chosen]


# =============================================================================
# Fold common geometry
# =============================================================================

def fold_geometry(base, core, args, fold, numbering):
    fd = base.load_fold_data(
        core=core,
        args=helper_args(args),
        fold=fold,
        numbering=numbering,
    )

    train_gid, test_gid, banks = base.build_train_groups_and_banks(fd)
    query_rows = np.flatnonzero(fd["test_valid"]).astype(np.int64)

    if len(query_rows) == 0:
        raise RuntimeError(f"fold{fold}: no valid TEST queries")

    return fd, train_gid, test_gid, banks, query_rows


def assert_retrieval_integrity(
    method,
    fd,
    query_rows,
    train_gid,
    test_gid,
    retrieval,
):
    neigh = np.asarray(retrieval["neighbor_idx"], dtype=np.int64)
    sims = np.asarray(retrieval["neighbor_sim"], dtype=np.float32)

    if neigh.shape != (len(query_rows), 2, K):
        raise RuntimeError(f"{method}: neighbor shape {neigh.shape}")
    if sims.shape != neigh.shape:
        raise RuntimeError(f"{method}: similarity shape mismatch")

    c1 = fd["c1"][query_rows]
    c2 = fd["c2"][query_rows]

    for qi, qrow in enumerate(query_rows.tolist()):
        for r, c in enumerate((int(c1[qi]), int(c2[qi]))):
            idx = neigh[qi, r]

            if np.any(idx < 0):
                raise RuntimeError(f"{method}: negative neighbor index")

            if not np.all(fd["y_train"][idx] == c):
                raise RuntimeError(
                    f"{method}: retrieved neighbor outside candidate class {c}"
                )

            if not np.all(fd["train_valid"][idx]):
                raise RuntimeError(f"{method}: CDR3-invalid memory leaked")

            qg = int(test_gid[int(qrow)])
            if qg >= 0 and np.any(train_gid[idx] == qg):
                raise RuntimeError(f"{method}: exact query sequence group leaked")

            seqs = [normalize_seq(fd["train_seqs"][int(j)]) for j in idx]
            if len(set(seqs)) != K:
                raise RuntimeError(f"{method}: duplicate exact neighbor sequence")

    return True


def save_retrieval(path, fd, query_rows, retrieval):
    np.savez_compressed(
        path,
        query_rows=query_rows.astype(np.int32),
        c1=fd["c1"][query_rows].astype(np.int8),
        c2=fd["c2"][query_rows].astype(np.int8),
        neighbor_idx=np.asarray(retrieval["neighbor_idx"], dtype=np.int32),
        neighbor_sim=np.asarray(retrieval["neighbor_sim"], dtype=np.float32),
        train_valid_mask=fd["train_valid"].astype(np.uint8),
    )


def load_retrieval_if_valid(path, fd, query_rows):
    path = Path(path)
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            needed = {
                "query_rows",
                "c1",
                "c2",
                "neighbor_idx",
                "neighbor_sim",
                "train_valid_mask",
            }
            if not needed.issubset(z.files):
                return None

            if not np.array_equal(
                np.asarray(z["query_rows"], dtype=np.int64),
                query_rows,
            ):
                return None

            if not np.array_equal(
                np.asarray(z["c1"], dtype=np.int64),
                fd["c1"][query_rows],
            ):
                return None

            if not np.array_equal(
                np.asarray(z["c2"], dtype=np.int64),
                fd["c2"][query_rows],
            ):
                return None

            if not np.array_equal(
                np.asarray(z["train_valid_mask"], dtype=bool),
                fd["train_valid"],
            ):
                return None

            return {
                "neighbor_idx": np.asarray(z["neighbor_idx"], dtype=np.int64),
                "neighbor_sim": np.asarray(z["neighbor_sim"], dtype=np.float32),
            }
    except Exception:
        return None


# =============================================================================
# Levenshtein full-sequence retrieval
# =============================================================================

def retrieve_levenshtein(
    args,
    fd,
    query_rows,
    train_gid,
    test_gid,
    banks,
    out_path,
):
    if args.reuse_retrieval:
        got = load_retrieval_if_valid(out_path, fd, query_rows)
        if got is not None:
            print(f"[fold{fd['fold']} Levenshtein] reuse retrieval")
            return got

    from rapidfuzz import process
    from rapidfuzz.distance import Levenshtein

    Q = len(query_rows)
    neigh = np.full((Q, 2, K), -1, dtype=np.int64)
    sims = np.full((Q, 2, K), -np.inf, dtype=np.float32)

    c1 = fd["c1"][query_rows]
    c2 = fd["c2"][query_rows]

    for c in range(NUM_CLASSES):
        slots = []
        for r, cc in enumerate((c1, c2)):
            pos = np.flatnonzero(cc == c)
            slots.extend((int(p), int(r)) for p in pos.tolist())

        if not slots:
            continue

        qpos = np.asarray([x[0] for x in slots], dtype=np.int64)
        ranks = np.asarray([x[1] for x in slots], dtype=np.int64)
        qrows = query_rows[qpos]

        bank_rows = banks[c]
        bank_seq = [normalize_seq(fd["train_seqs"][int(i)]) for i in bank_rows]
        bank_gid = train_gid[bank_rows]

        print(
            f"[fold{fd['fold']} Levenshtein] class={c} "
            f"slots={len(qrows):,} bank={len(bank_rows):,}",
            flush=True,
        )

        chunk = int(args.lev_query_chunk)

        for st in range(0, len(qrows), chunk):
            en = min(st + chunk, len(qrows))
            qr = qrows[st:en]

            qseq = [normalize_seq(fd["test_seqs"][int(i)]) for i in qr]

            score = process.cdist(
                qseq,
                bank_seq,
                scorer=Levenshtein.normalized_similarity,
                dtype=np.float32,
                workers=int(args.lev_workers),
            )

            qgid = test_gid[qr]

            for bi in range(len(qr)):
                if int(qgid[bi]) >= 0:
                    score[bi, bank_gid == int(qgid[bi])] = -np.inf

                rows, sc = deterministic_topk(
                    score[bi],
                    bank_rows,
                    K,
                )

                p = int(qpos[st + bi])
                r = int(ranks[st + bi])
                neigh[p, r] = rows
                sims[p, r] = sc.astype(np.float32)

            print(
                f"  class {c}: {en:,}/{len(qrows):,}",
                flush=True,
            )

    out = {
        "neighbor_idx": neigh,
        "neighbor_sim": sims,
    }
    assert_retrieval_integrity(
        "levenshtein", fd, query_rows, train_gid, test_gid, out
    )
    save_retrieval(out_path, fd, query_rows, out)
    return out


# =============================================================================
# BLOSUM62 exact retrieval — forked query workers + reusable profiles
# =============================================================================

_BLOSUM_FD = None
_BLOSUM_TRAIN_GID = None
_BLOSUM_TEST_GID = None
_BLOSUM_BANKS = None


def _blosum_worker(task):
    local_qi, qrow = task

    import parasail

    fd = _BLOSUM_FD
    train_gid = _BLOSUM_TRAIN_GID
    test_gid = _BLOSUM_TEST_GID
    banks = _BLOSUM_BANKS

    qrow = int(qrow)
    qseq = normalize_seq(fd["test_seqs"][qrow])
    qgid = int(test_gid[qrow])

    profile = parasail.profile_create_16(
        qseq,
        parasail.blosum62,
    )

    idx_out = np.full((2, K), -1, dtype=np.int64)
    sim_out = np.full((2, K), -np.inf, dtype=np.float32)

    classes = (
        int(fd["c1"][qrow]),
        int(fd["c2"][qrow]),
    )

    for r, c in enumerate(classes):
        rows = banks[c]
        gids = train_gid[rows]

        score = np.full(len(rows), -np.inf, dtype=np.float64)

        for j, train_row in enumerate(rows.tolist()):
            if qgid >= 0 and int(gids[j]) == qgid:
                continue

            tseq = normalize_seq(fd["train_seqs"][int(train_row)])

            result = parasail.sw_striped_profile_16(
                profile,
                tseq,
                10,
                1,
            )

            score[j] = float(result.score) / max(len(qseq), len(tseq))

        top_rows, top_score = deterministic_topk(
            score,
            rows,
            K,
        )
        idx_out[r] = top_rows
        sim_out[r] = top_score.astype(np.float32)

    return int(local_qi), idx_out, sim_out


def retrieve_blosum62(
    args,
    fd,
    query_rows,
    train_gid,
    test_gid,
    banks,
    out_path,
):
    if args.reuse_retrieval:
        got = load_retrieval_if_valid(out_path, fd, query_rows)
        if got is not None:
            print(f"[fold{fd['fold']} BLOSUM62] reuse retrieval")
            return got

    if "fork" not in mp.get_all_start_methods():
        raise RuntimeError(
            "Exact BLOSUM62 multiprocessing requires Linux fork start method."
        )

    global _BLOSUM_FD, _BLOSUM_TRAIN_GID, _BLOSUM_TEST_GID, _BLOSUM_BANKS
    _BLOSUM_FD = fd
    _BLOSUM_TRAIN_GID = train_gid
    _BLOSUM_TEST_GID = test_gid
    _BLOSUM_BANKS = banks

    Q = len(query_rows)
    neigh = np.full((Q, 2, K), -1, dtype=np.int64)
    sims = np.full((Q, 2, K), -np.inf, dtype=np.float32)

    tasks = [(i, int(qrow)) for i, qrow in enumerate(query_rows.tolist())]

    ctx = mp.get_context("fork")

    print(
        f"[fold{fd['fold']} BLOSUM62] exact queries={Q:,} "
        f"workers={args.blosum_workers} chunksize={args.blosum_chunksize}",
        flush=True,
    )

    t0 = time.time()

    with ctx.Pool(processes=int(args.blosum_workers)) as pool:
        for done, (qi, idx, sc) in enumerate(
            pool.imap_unordered(
                _blosum_worker,
                tasks,
                chunksize=int(args.blosum_chunksize),
            ),
            1,
        ):
            neigh[qi] = idx
            sims[qi] = sc

            if done % 100 == 0 or done == Q:
                elapsed = time.time() - t0
                rate = done / max(elapsed, 1e-9)
                print(
                    f"  {done:,}/{Q:,} queries | {rate:.2f} query/s",
                    flush=True,
                )

    _BLOSUM_FD = None
    _BLOSUM_TRAIN_GID = None
    _BLOSUM_TEST_GID = None
    _BLOSUM_BANKS = None

    out = {
        "neighbor_idx": neigh,
        "neighbor_sim": sims,
    }
    assert_retrieval_integrity(
        "blosum62", fd, query_rows, train_gid, test_gid, out
    )
    save_retrieval(out_path, fd, query_rows, out)
    return out


# =============================================================================
# Embedding cosine retrieval
# =============================================================================

def retrieve_cosine(
    args,
    method,
    train_emb,
    test_emb,
    fd,
    query_rows,
    train_gid,
    test_gid,
    banks,
    out_path,
):
    if args.reuse_retrieval:
        got = load_retrieval_if_valid(out_path, fd, query_rows)
        if got is not None:
            print(f"[fold{fd['fold']} {method}] reuse retrieval")
            return got

    import torch

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    train_emb = np.asarray(train_emb, dtype=np.float32)
    test_emb = np.asarray(test_emb, dtype=np.float32)

    train_emb /= np.clip(
        np.linalg.norm(train_emb, axis=1, keepdims=True),
        1e-12,
        None,
    )
    test_emb /= np.clip(
        np.linalg.norm(test_emb, axis=1, keepdims=True),
        1e-12,
        None,
    )

    Q = len(query_rows)
    neigh = np.full((Q, 2, K), -1, dtype=np.int64)
    sims = np.full((Q, 2, K), -np.inf, dtype=np.float32)

    c1 = fd["c1"][query_rows]
    c2 = fd["c2"][query_rows]

    for c in range(NUM_CLASSES):
        slots = []

        for r, cc in enumerate((c1, c2)):
            pos = np.flatnonzero(cc == c)
            slots.extend((int(p), int(r)) for p in pos.tolist())

        if not slots:
            continue

        qpos = np.asarray([x[0] for x in slots], dtype=np.int64)
        ranks = np.asarray([x[1] for x in slots], dtype=np.int64)
        qrows = query_rows[qpos]

        bank_rows = banks[c]
        bank_gid = train_gid[bank_rows]

        print(
            f"[fold{fd['fold']} {method}] class={c} "
            f"slots={len(qrows):,} bank={len(bank_rows):,}",
            flush=True,
        )

        bank_tensor = torch.from_numpy(
            np.asarray(train_emb[bank_rows], dtype=np.float32)
        ).to(device=device, dtype=torch.float16)

        qchunk = int(args.cosine_query_chunk)

        for st in range(0, len(qrows), qchunk):
            en = min(st + qchunk, len(qrows))
            qr = qrows[st:en]

            q = torch.from_numpy(
                np.asarray(test_emb[qr], dtype=np.float32)
            ).to(device=device, dtype=torch.float16)

            score = torch.matmul(q, bank_tensor.T).float().cpu().numpy()

            qgid = test_gid[qr]

            for bi in range(len(qr)):
                if int(qgid[bi]) >= 0:
                    score[bi, bank_gid == int(qgid[bi])] = -np.inf

                rows, sc = deterministic_topk(
                    score[bi],
                    bank_rows,
                    K,
                )

                p = int(qpos[st + bi])
                r = int(ranks[st + bi])
                neigh[p, r] = rows
                sims[p, r] = sc.astype(np.float32)

        del bank_tensor
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out = {
        "neighbor_idx": neigh,
        "neighbor_sim": sims,
    }
    assert_retrieval_integrity(
        method, fd, query_rows, train_gid, test_gid, out
    )
    save_retrieval(out_path, fd, query_rows, out)
    return out


# =============================================================================
# Matched CDR3-PCLF field
# =============================================================================

_FIELD_CORE = None
_FIELD_FD = None
_FIELD_QUERY_ROWS = None
_FIELD_NEIGH = None
_FIELD_ALIGNER = None


def _field_worker(qi):
    global _FIELD_ALIGNER

    core = _FIELD_CORE
    fd = _FIELD_FD
    query_rows = _FIELD_QUERY_ROWS
    neigh = _FIELD_NEIGH

    if _FIELD_ALIGNER is None:
        _FIELD_ALIGNER = core.build_aligner()

    qi = int(qi)
    qrow = int(query_rows[qi])
    qseq = fd["test_seqs"][qrow]

    pos = core.cdr3_positions(
        qseq,
        fd["numbering"],
    )

    if len(pos) < MIN_CDR3_RESIDUES:
        raise RuntimeError(
            f"fold{fd['fold']} query row {qrow}: CDR3-valid mask drifted."
        )

    idx1 = neigh[qi, 0]
    idx2 = neigh[qi, 1]

    mapped1 = np.stack(
        [
            core.map_neighbor_to_query(
                qseq,
                fd["train_seqs"][int(j)],
                _FIELD_ALIGNER,
            )
            for j in idx1
        ],
        axis=0,
    )

    mapped2 = np.stack(
        [
            core.map_neighbor_to_query(
                qseq,
                fd["train_seqs"][int(j)],
                _FIELD_ALIGNER,
            )
            for j in idx2
        ],
        axis=0,
    )

    evidence, used = core.cdr3_pclf_evidence(
        qseq,
        mapped1,
        mapped2,
        pos,
    )

    return qi, float(evidence), int(used)


def load_field_if_valid(path, query_rows):
    path = Path(path)
    if not path.is_file():
        return None

    try:
        with np.load(path, allow_pickle=False) as z:
            if not {"query_rows", "evidence", "used"}.issubset(z.files):
                return None
            qr = np.asarray(z["query_rows"], dtype=np.int64)
            if not np.array_equal(qr, query_rows):
                return None
            return {
                "evidence": np.asarray(z["evidence"], dtype=np.float64),
                "used": np.asarray(z["used"], dtype=np.int64),
            }
    except Exception:
        return None


def compute_field(
    core,
    args,
    method,
    fd,
    query_rows,
    retrieval,
    out_path,
):
    if args.reuse_field:
        got = load_field_if_valid(out_path, query_rows)
        if got is not None:
            print(f"[fold{fd['fold']} {method}] reuse field")
            return got

    if "fork" not in mp.get_all_start_methods():
        raise RuntimeError("Field multiprocessing requires Linux fork.")

    global _FIELD_CORE, _FIELD_FD, _FIELD_QUERY_ROWS, _FIELD_NEIGH, _FIELD_ALIGNER

    _FIELD_CORE = core
    _FIELD_FD = fd
    _FIELD_QUERY_ROWS = query_rows
    _FIELD_NEIGH = np.asarray(retrieval["neighbor_idx"], dtype=np.int64)
    _FIELD_ALIGNER = None

    Q = len(query_rows)
    evidence = np.zeros(Q, dtype=np.float64)
    used = np.zeros(Q, dtype=np.int16)

    ctx = mp.get_context("fork")

    print(
        f"[fold{fd['fold']} {method} field] queries={Q:,} "
        f"workers={args.field_workers}",
        flush=True,
    )

    t0 = time.time()

    if int(args.field_workers) <= 1:
        iterator = map(_field_worker, range(Q))
        for done, (qi, ev, u) in enumerate(iterator, 1):
            evidence[qi] = ev
            used[qi] = u
            if done % 500 == 0 or done == Q:
                print(f"  {done:,}/{Q:,}", flush=True)
    else:
        with ctx.Pool(processes=int(args.field_workers)) as pool:
            for done, (qi, ev, u) in enumerate(
                pool.imap_unordered(
                    _field_worker,
                    range(Q),
                    chunksize=int(args.field_chunksize),
                ),
                1,
            ):
                evidence[qi] = ev
                used[qi] = u

                if done % 500 == 0 or done == Q:
                    elapsed = time.time() - t0
                    print(
                        f"  {done:,}/{Q:,} | "
                        f"{done/max(elapsed,1e-9):.2f} query/s",
                        flush=True,
                    )

    _FIELD_CORE = None
    _FIELD_FD = None
    _FIELD_QUERY_ROWS = None
    _FIELD_NEIGH = None
    _FIELD_ALIGNER = None

    np.savez_compressed(
        out_path,
        query_rows=query_rows.astype(np.int32),
        evidence=evidence.astype(np.float32),
        used=used.astype(np.int16),
    )

    return {
        "evidence": evidence,
        "used": used,
    }


# =============================================================================
# Evaluation + canonical RetriAntibody reuse
# =============================================================================

def apply_field_to_logits(fd, query_rows, evidence):
    z = np.asarray(fd["test_logits"], dtype=np.float64).copy()

    c1 = fd["c1"][query_rows]
    c2 = fd["c2"][query_rows]

    delta = ALPHA * np.asarray(evidence, dtype=np.float64) / 2.0

    z[query_rows, c1] += delta
    z[query_rows, c2] -= delta

    pred = np.argmax(z, axis=1).astype(np.int64)
    return z, pred


def evaluate_field(method, fd, query_rows, field):
    y = fd["y_test"]

    evidence = np.asarray(field["evidence"], dtype=np.float64)
    used = np.asarray(field["used"], dtype=np.int64)

    _, pred = apply_field_to_logits(
        fd,
        query_rows,
        evidence,
    )

    acc = float(np.mean(pred == y))
    pure_acc = float(np.mean(fd["pure_pred"] == y))

    c1q = fd["c1"][query_rows]
    c2q = fd["c2"][query_rows]
    yq = y[query_rows]

    truth = (yq == c1q) | (yq == c2q)
    local = np.flatnonzero(truth)

    e = evidence[local]
    field_pred = np.where(
        e >= 0,
        c1q[local],
        c2q[local],
    )

    pairacc = float(np.mean(field_pred == yq[local]))
    informative = np.abs(e) > 1e-12

    return {
        "method": method,
        "accuracy": acc,
        "pure_accuracy": pure_acc,
        "gain_vs_pure": acc - pure_acc,
        "pairacc": pairacc,
        "informative_fraction": float(np.mean(informative)),
        "mean_abs_evidence": float(np.mean(np.abs(e))),
        "mean_selected_positions": float(np.mean(used[local])),
        "n_valid_queries": int(len(query_rows)),
        "n_pair_eval": int(len(local)),
    }


def load_and_audit_canonical_retri(
    args,
    fd,
    query_rows,
    train_gid,
    test_gid,
):
    fold = int(fd["fold"])
    root = args.canonical_base_dir / f"fold_{fold}"

    retrieval_path = root / "retrieval_CDR3_ESM.npz"
    field_path = root / "field_CDR3_ESM.npz"
    summary_path = root / "fold_summary.json"

    for p in (retrieval_path, field_path, summary_path):
        if not p.is_file():
            raise FileNotFoundError(
                f"Missing canonical RetriAntibody artifact: {p}"
            )

    retrieval = load_retrieval_if_valid(
        retrieval_path,
        fd,
        query_rows,
    )
    if retrieval is None:
        raise RuntimeError(
            f"fold{fold}: canonical CDR3_ESM retrieval cache is incompatible."
        )

    assert_retrieval_integrity(
        "retriantibody",
        fd,
        query_rows,
        train_gid,
        test_gid,
        retrieval,
    )

    field = load_field_if_valid(
        field_path,
        query_rows,
    )
    if field is None:
        raise RuntimeError(
            f"fold{fold}: canonical CDR3_ESM field cache is incompatible."
        )

    result = evaluate_field(
        "retriantibody",
        fd,
        query_rows,
        field,
    )

    obj = json.loads(summary_path.read_text(encoding="utf-8"))
    stored = obj.get("summary", obj)

    stored_acc = stored.get("CDR3_ESM_accuracy")
    stored_pure = stored.get("pure_sft_accuracy")

    if stored_acc is not None:
        if abs(float(stored_acc) - result["accuracy"]) > 1e-12:
            raise RuntimeError(
                f"fold{fold}: canonical RetriAntibody accuracy mismatch: "
                f"stored={stored_acc}, reproduced={result['accuracy']}"
            )

    if stored_pure is not None:
        if abs(float(stored_pure) - result["pure_accuracy"]) > 1e-12:
            raise RuntimeError(
                f"fold{fold}: canonical Pure-SFT accuracy mismatch."
            )

    return result


# =============================================================================
# Run one fold
# =============================================================================

def run_fold(base, core, args, fold, numbering, esm_lookup, esm_emb, anti_lookup, anti_emb):
    out = args.output_base_dir / f"fold_{fold}"
    out.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 140)
    print(f"B-CELL §3.3 FINAL RETRIEVAL BENCHMARK — FOLD {fold}")
    print("=" * 140)

    fd, train_gid, test_gid, banks, query_rows = fold_geometry(
        base, core, args, fold, numbering
    )

    print(
        f"TRAIN/TEST               : {len(fd['train_seqs']):,}/{len(fd['test_seqs']):,}"
    )
    print(
        f"CDR3-valid TEST queries  : {len(query_rows):,}"
    )
    print(
        f"Truth in frozen top-2    : {int(fd['pair_eval_mask'].sum()):,}"
    )
    print(
        f"Pure-SFT accuracy        : {float(np.mean(fd['pure_pred']==fd['y_test'])):.6f}"
    )

    methods = parse_methods(args.methods)
    results = {}

    # Canonical RetriAntibody is always audited/reused.
    results["retriantibody"] = load_and_audit_canonical_retri(
        args,
        fd,
        query_rows,
        train_gid,
        test_gid,
    )

    # Pure reference.
    pure_acc = float(np.mean(fd["pure_pred"] == fd["y_test"]))
    results["pure_sft"] = {
        "method": "pure_sft",
        "accuracy": pure_acc,
        "pure_accuracy": pure_acc,
        "gain_vs_pure": 0.0,
        "pairacc": float("nan"),
        "informative_fraction": 0.0,
        "mean_abs_evidence": 0.0,
        "mean_selected_positions": 0.0,
        "n_valid_queries": int(len(query_rows)),
        "n_pair_eval": int(fd["pair_eval_mask"].sum()),
    }

    train_esm = test_esm = None
    train_anti = test_anti = None

    if "esm2" in methods:
        train_esm = embeddings_for_sequences(
            fd["train_seqs"], esm_lookup, esm_emb, f"fold{fold} ESM2 TRAIN"
        )
        test_esm = embeddings_for_sequences(
            fd["test_seqs"], esm_lookup, esm_emb, f"fold{fold} ESM2 TEST"
        )

    if "antiberty" in methods:
        train_anti = embeddings_for_sequences(
            fd["train_seqs"], anti_lookup, anti_emb, f"fold{fold} AntiBERTy TRAIN"
        )
        test_anti = embeddings_for_sequences(
            fd["test_seqs"], anti_lookup, anti_emb, f"fold{fold} AntiBERTy TEST"
        )

    for method in methods:
        retrieval_path = out / f"retrieval_{method}.npz"
        field_path = out / f"field_{method}.npz"

        if method == "levenshtein":
            retrieval = retrieve_levenshtein(
                args, fd, query_rows, train_gid, test_gid, banks, retrieval_path
            )

        elif method == "blosum62":
            retrieval = retrieve_blosum62(
                args, fd, query_rows, train_gid, test_gid, banks, retrieval_path
            )

        elif method == "esm2":
            retrieval = retrieve_cosine(
                args,
                method,
                train_esm,
                test_esm,
                fd,
                query_rows,
                train_gid,
                test_gid,
                banks,
                retrieval_path,
            )

        elif method == "antiberty":
            retrieval = retrieve_cosine(
                args,
                method,
                train_anti,
                test_anti,
                fd,
                query_rows,
                train_gid,
                test_gid,
                banks,
                retrieval_path,
            )

        else:
            raise ValueError(method)

        field = compute_field(
            core,
            args,
            method,
            fd,
            query_rows,
            retrieval,
            field_path,
        )

        results[method] = evaluate_field(
            method,
            fd,
            query_rows,
            field,
        )

        r = results[method]
        print(
            f"{DISPLAY[method]:18s} | "
            f"ACC={r['accuracy']:.6f} "
            f"gain={r['gain_vs_pure']:+.6f} | "
            f"pairACC={r['pairacc']:.6f} | "
            f"coverage={r['informative_fraction']:.4f}"
        )

    print(
        f"{DISPLAY['retriantibody']:18s} | "
        f"ACC={results['retriantibody']['accuracy']:.6f} "
        f"gain={results['retriantibody']['gain_vs_pure']:+.6f} | "
        f"pairACC={results['retriantibody']['pairacc']:.6f} | "
        f"coverage={results['retriantibody']['informative_fraction']:.4f} "
        f"[REUSED CANONICAL]"
    )

    payload = {
        "experiment": "bcell_retrieval_strategy_final_v1",
        "fold": fold,
        "protocol": {
            "candidate_pair": "frozen Pure-SFT top1/top2",
            "retrieval_memory": "same-fold TRAIN only",
            "class_conditioned_banks": True,
            "same_cdr3_valid_memory_eligibility": True,
            "exact_query_sequence_group_excluded": True,
            "K_per_candidate_class": K,
            "field": "frozen CDR3-PCLF",
            "M": M,
            "alpha": ALPHA,
            "test_tuning": False,
            "fixed_baseline_unit": "full antibody sequence",
            "retriantibody_unit": "IMGT CDR3 representation",
            "blosum62": "Smith-Waterman; BLOSUM62; gap open=10, extend=1; score/max(lengths)",
            "levenshtein": "RapidFuzz normalized Levenshtein similarity",
            "esm2": "pretrained ESM2-650M full-sequence residue mean cosine",
            "antiberty": "pretrained AntiBERTy full-sequence residue mean cosine",
        },
        "results": results,
    }

    dump_json(payload, out / "fold_result.json")
    return payload


# =============================================================================
# Check + summary
# =============================================================================

def check(base, core, args, numbering):
    folds = parse_folds(args.folds)

    print("=" * 132)
    print("B-CELL §3.3 FINAL RUNNER — CHECK")
    print("=" * 132)
    print(f"Numbering cache : {args.numbering_cache}")
    print(f"ESM2 cache      : {args.esm_cache}")
    print(f"Canonical base  : {args.canonical_base_dir}")
    print(f"Output base     : {args.output_base_dir}")
    print(f"Methods new     : {parse_methods(args.methods)}")
    print("-" * 132)

    if not args.esm_cache.is_file():
        raise FileNotFoundError(args.esm_cache)

    esm_lookup, esm_emb = load_embedding_lookup(args.esm_cache)

    all_unique = collect_unique_sequences(core, args, folds=range(10))
    missing_esm = [s for s in all_unique if normalize_seq(s) not in esm_lookup]

    if missing_esm:
        raise RuntimeError(
            f"ESM2 cache misses {len(missing_esm)} unique sequences."
        )

    print(f"ESM2 cache coverage: {len(all_unique)-len(missing_esm):,}/{len(all_unique):,}")

    anti_path = antiberty_cache_path(args)
    print(f"AntiBERTy cache : {'READY' if anti_path.is_file() else 'NOT BUILT YET'}")

    for fold in folds:
        fd, train_gid, test_gid, banks, query_rows = fold_geometry(
            base, core, args, fold, numbering
        )

        root = args.canonical_base_dir / f"fold_{fold}"
        for name in (
            "retrieval_CDR3_ESM.npz",
            "field_CDR3_ESM.npz",
            "fold_summary.json",
        ):
            p = root / name
            if not p.is_file():
                raise FileNotFoundError(p)

        # Full canonical reproducibility check now, before long baseline runs.
        r = load_and_audit_canonical_retri(
            args, fd, query_rows, train_gid, test_gid
        )

        print(
            f"fold {fold}: PASS | query={len(query_rows):,} | "
            f"RetriAntibody ACC={r['accuracy']:.6f}"
        )

    print("=" * 132)
    print("CHECK PASS")
    print("Canonical RetriAntibody reuse is valid in every requested fold.")
    print("=" * 132)


def summarize(args):
    folds = parse_folds(args.folds)

    rows = []
    missing = []

    for fold in folds:
        p = args.output_base_dir / f"fold_{fold}" / "fold_result.json"

        if not p.is_file():
            missing.append(str(p))
            continue

        obj = json.loads(p.read_text(encoding="utf-8"))
        result = obj["results"]

        for method in METHODS_ALL:
            if method not in result:
                # Allow partial method runs, but final summary requires all.
                missing.append(f"{p}: missing method {method}")
                continue

            r = result[method]
            rows.append({
                "fold": fold,
                "method": method,
                "display": DISPLAY[method],
                "accuracy": float(r["accuracy"]),
                "gain_vs_pure": float(r["gain_vs_pure"]),
                "pairacc": (
                    float(r["pairacc"])
                    if r["pairacc"] is not None
                    else float("nan")
                ),
                "informative_fraction": float(r["informative_fraction"]),
            })

    if missing:
        raise FileNotFoundError(
            "Final summary is incomplete:\n" + "\n".join(missing)
        )

    df = pd.DataFrame(rows).sort_values(["method", "fold"])
    args.output_base_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        args.output_base_dir / "per_fold_metrics.csv",
        index=False,
    )

    summary_rows = []

    for method in METHODS_ALL:
        sub = df[df["method"] == method]

        acc_m, acc_s = mean_sd(sub["accuracy"])
        gain_m, gain_s = mean_sd(sub["gain_vs_pure"])

        pair_vals = sub["pairacc"].to_numpy(dtype=np.float64)
        if np.all(np.isnan(pair_vals)):
            pair_m = pair_s = float("nan")
        else:
            v = pair_vals[np.isfinite(pair_vals)]
            pair_m = float(v.mean())
            pair_s = float(v.std(ddof=1))

        cov_m, cov_s = mean_sd(sub["informative_fraction"])

        summary_rows.append({
            "method": method,
            "display": DISPLAY[method],
            "accuracy_mean": acc_m,
            "accuracy_sd": acc_s,
            "gain_vs_pure_mean": gain_m,
            "gain_vs_pure_sd": gain_s,
            "pairacc_mean": pair_m,
            "pairacc_sd": pair_s,
            "informative_fraction_mean": cov_m,
            "informative_fraction_sd": cov_s,
            "n_folds": len(sub),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(
        args.output_base_dir / "summary_10fold_mean_sd.csv",
        index=False,
    )

    # Paired fold-wise ACC deltas: RetriAntibody minus each comparator.
    ret = (
        df[df["method"] == "retriantibody"]
        .set_index("fold")["accuracy"]
    )

    delta_rows = []

    for baseline in (
        "pure_sft",
        "levenshtein",
        "blosum62",
        "esm2",
        "antiberty",
    ):
        b = (
            df[df["method"] == baseline]
            .set_index("fold")["accuracy"]
        )

        common = sorted(set(ret.index) & set(b.index))
        delta = np.asarray(
            [float(ret.loc[f] - b.loc[f]) for f in common],
            dtype=np.float64,
        )

        dm, ds = mean_sd(delta)

        delta_rows.append({
            "contrast": f"RetriAntibody - {DISPLAY[baseline]}",
            "mean_delta_accuracy": dm,
            "sd_delta_accuracy": ds,
            "positive_folds": int(np.sum(delta > 0)),
            "equal_folds": int(np.sum(delta == 0)),
            "n_folds": len(delta),
        })

    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(
        args.output_base_dir / "paired_accuracy_deltas_10fold.csv",
        index=False,
    )

    dump_json(
        {
            "experiment": "bcell_retrieval_strategy_final_v1",
            "statistics": "10-fold mean +/- sample SD (ddof=1)",
            "primary_endpoint": "B-cell 6-class accuracy",
            "summary": summary_rows,
            "paired_accuracy_deltas": delta_rows,
        },
        args.output_base_dir / "final_summary.json",
    )

    print("\n" + "=" * 132)
    print("B-CELL §3.3 RETRIEVAL STRATEGY — 10-FOLD FINAL")
    print("=" * 132)

    for method in METHODS_ALL:
        r = summary_df[summary_df["method"] == method].iloc[0]
        print(
            f"{DISPLAY[method]:22s}: "
            f"{r['accuracy_mean']:.6f} ± {r['accuracy_sd']:.6f}"
        )

    print("-" * 132)
    print("Paired accuracy deltas:")

    for r in delta_rows:
        print(
            f"{r['contrast']:38s}: "
            f"{r['mean_delta_accuracy']:+.6f} ± "
            f"{r['sd_delta_accuracy']:.6f} | "
            f"positive={r['positive_folds']}/{r['n_folds']}"
        )

    print("=" * 132)


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()

    if args.fold_idx < 0 or args.fold_idx > 9:
        raise ValueError("--fold_idx must be 0..9")

    args.output_base_dir.mkdir(parents=True, exist_ok=True)

    base, core = load_helpers(args)
    numbering = load_numbering(core, args)

    if args.stage == "check":
        check(base, core, args, numbering)
        return

    if args.stage == "prepare_antiberty":
        prepare_antiberty_cache(core, args)
        return

    if args.stage in ("fold", "folds", "all"):
        # Shared ESM2 cache.
        esm_lookup, esm_emb = load_embedding_lookup(args.esm_cache)

        # AntiBERTy cache: build automatically if absent and needed.
        methods = parse_methods(args.methods)

        anti_lookup = anti_emb = None
        if "antiberty" in methods:
            anti_path = prepare_antiberty_cache(core, args)
            anti_lookup, anti_emb = load_embedding_lookup(anti_path)

        if args.stage == "fold":
            folds = [args.fold_idx]
        else:
            folds = parse_folds(args.folds)

        for fold in folds:
            run_fold(
                base=base,
                core=core,
                args=args,
                fold=fold,
                numbering=numbering,
                esm_lookup=esm_lookup,
                esm_emb=esm_emb,
                anti_lookup=anti_lookup,
                anti_emb=anti_emb,
            )

        if args.stage == "all":
            summarize(args)
        return

    if args.stage == "summarize":
        summarize(args)
        return

    raise ValueError(args.stage)


if __name__ == "__main__":
    main()
