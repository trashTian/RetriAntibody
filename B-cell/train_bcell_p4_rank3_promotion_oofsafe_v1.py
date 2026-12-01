#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
B-CELL P4-3 — Rank-3 Promotion Residual, 3-Fold OOF-Safe Development v1
======================================================================

Goal
----
Current frozen Fold0 P4-0 TEST ACC is ~0.573969; EATLM target is 0.581.
The 10-fold headroom audit showed:

    mean truth-at-rank3 full-ACC ceiling = 0.085823
    min/max across folds                 = 0.077299 / 0.094325
    folds above required +0.007031 gap   = 10/10

P4-3 therefore tests one narrow performance hypothesis:

    Preserve a P4-0-like top2 relational decision, and learn only whether
    Pure-SFT rank-3 candidate c3 should replace that top2 decision.

This is NOT a free 3-way reranker. c3 is the only newly promotable class.

OOF-safe development protocol
-----------------------------
For source folds 1,2,3:

1. The source-fold HighCap-v3 SFT was trained WITHOUT source-fold TEST.
2. Retrieval memory is source-fold TRAIN only.
3. Source-fold TEST is split by exact full-sequence group into:
       70% meta-train
       10% inner-valid
       20% outer-endpoint
   No exact-sequence group crosses these subsets.
4. A P4-0-like top2 relational residual is trained only on meta-train rows
   whose truth is in c1/c2; checkpoint selected by inner-valid NLL.
5. A rank3-promotion MLP is trained only on meta-train:
       target = 1[y == c3]
   checkpoint selected by inner-valid BCE/ranking loss.
6. A promotion threshold is selected ONLY on inner-valid to maximize six-class
   ACC relative to the protected top2 base. "No promotion" is always allowed.
7. Outer 20% is touched only after both models and the threshold are frozen.

No Fold0 TEST is accessed.

Frozen retrieval geometry
-------------------------
- CDR3_ESM
- K=8 class-conditioned references
- exact full-sequence copies excluded
- c1/c2 retrieval is reused from:
    bcell_cdr3_aware_retrieval_crossfold_confirmation_v1/fold_X/retrieval_CDR3_ESM.npz
- c3 retrieval is reused from the old Top3-PCLF cache if present; otherwise it
  is rebuilt from the same frozen CDR3 embeddings / TRAIN-only memory protocol.

Top2 base
---------
Uses EXACT P4-0 59-D relational feature map and residual MLP architecture,
but is fitted within each source-fold OOF-safe meta-train split.

Rank3 gate features
-------------------
Only inference-available information:
- K=8 CDR3_ESM similarity profiles for c1/c2/c3
- rank-wise similarity contrasts
- distribution statistics and dominance relations
- Pure-SFT top3 logits/margins
- c1/c2/c3 identities

Truth labels and oracle bits are NEVER model inputs.

Primary 3-fold decision
-----------------------
Endpoint is six-class ACC on the outer 20% subset.

STRONG_GO:
    mean [ACC(P4-0-like + rank3) - ACC(P4-0-like)] >= +0.007
    AND 3/3 folds positive

GO:
    mean gain >= +0.004
    AND 3/3 folds positive

NO_GO:
    otherwise

If GO, freeze this protocol before any Fold0 final evaluation.
Do NOT tune K, retrieval representation, gate hidden size, threshold policy,
or P4-0 architecture after seeing outer results.

Typical run
-----------
One fold:
    CUDA_VISIBLE_DEVICES=0 \
    python train_bcell_p4_rank3_promotion_oofsafe_v1.py --folds 1

All 3 sequential:
    CUDA_VISIBLE_DEVICES=0 \
    python train_bcell_p4_rank3_promotion_oofsafe_v1.py --folds 1,2,3

Two-GPU launcher is provided separately.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# =============================================================================
# Frozen constants
# =============================================================================

NUM_CLASSES = 6
K = 8
SEED = 888

TRAIN_FRAC = 0.70
INNER_VALID_FRAC = 0.10
OUTER_FRAC = 0.20

STRONG_GAIN = 0.007
GO_GAIN = 0.004

P4_0_FOLD0_TEST_ACC = 0.573968975
EATLM_TARGET = 0.581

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
DEFAULT_OUTPUT = (
    f"{ROOT}/analysis/bcell_p4_rank3_promotion_oofsafe_v1"
)
DEFAULT_P4_SCRIPT = "./train_bcell_top2_relational_reference_residual_v1.py"


# =============================================================================
# CLI / utilities
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="P4-3 OOF-safe rank3 promotion residual"
    )
    p.add_argument("--folds", default="1,2,3")
    p.add_argument("--summary_folds", default="1,2,3")
    p.add_argument(
        "--summarize_only",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    p.add_argument("--seed", type=int, default=SEED)

    p.add_argument("--data_base_dir", default=DEFAULT_DATA_BASE)
    p.add_argument("--retained_cache_base_dir", default=DEFAULT_RETAINED_BASE)
    p.add_argument("--retrieval_base_dir", default=DEFAULT_RETRIEVAL_BASE)
    p.add_argument("--old_top3_base_dir", default=DEFAULT_OLD_TOP3_BASE)
    p.add_argument("--output_base_dir", default=DEFAULT_OUTPUT)
    p.add_argument("--p4_script", default=DEFAULT_P4_SCRIPT)

    p.add_argument("--device", default="cuda:0")
    p.add_argument("--query_chunk", type=int, default=256)
    p.add_argument("--train_chunk", type=int, default=16384)
    p.add_argument(
        "--reuse_c3_retrieval",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    # P4-0-like top2 residual: frozen defaults.
    p.add_argument("--top2_batch_size", type=int, default=1024)
    p.add_argument("--top2_eval_batch_size", type=int, default=4096)
    p.add_argument("--top2_lr", type=float, default=5e-4)
    p.add_argument("--top2_weight_decay", type=float, default=1e-4)
    p.add_argument("--top2_hidden_dim", type=int, default=64)
    p.add_argument("--top2_dropout", type=float, default=0.10)
    p.add_argument("--top2_epochs", type=int, default=80)
    p.add_argument("--top2_patience", type=int, default=10)

    # Rank3 gate: one frozen development configuration.
    p.add_argument("--gate_batch_size", type=int, default=512)
    p.add_argument("--gate_eval_batch_size", type=int, default=4096)
    p.add_argument("--gate_lr", type=float, default=1e-3)
    p.add_argument("--gate_weight_decay", type=float, default=1e-4)
    p.add_argument("--gate_hidden_dim", type=int, default=64)
    p.add_argument("--gate_dropout", type=float, default=0.10)
    p.add_argument("--gate_epochs", type=int, default=60)
    p.add_argument("--gate_patience", type=int, default=8)

    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--num_workers", type=int, default=4)
    return p.parse_args()


def parse_folds(s):
    vals = [int(x.strip()) for x in str(s).split(",") if x.strip()]
    if not vals:
        raise ValueError("No folds requested")
    if any(x < 0 or x > 9 for x in vals):
        raise ValueError(f"folds must be in 0..9, got {vals}")
    if len(set(vals)) != len(vals):
        raise ValueError(f"duplicate folds: {vals}")
    return vals


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def dump_json(obj, path):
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
        if isinstance(x, np.bool_):
            return bool(x)
        if isinstance(x, Path):
            return str(x)
        if isinstance(x, float) and not math.isfinite(x):
            return None
        return x

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cv(obj), f, indent=2, ensure_ascii=False)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_csv(rows, path):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys, seen = [], set()
    for row in rows:
        for k in row:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def resolve_script(path):
    raw = Path(path).expanduser()
    if raw.is_absolute() and raw.is_file():
        return raw.resolve()
    here = Path(__file__).resolve().parent
    for p in (
        Path.cwd() / raw,
        here / raw,
        here / raw.name,
        here.parent / raw.name,
    ):
        p = p.resolve()
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"Cannot resolve P4-0 script: {path}. "
        "Place train_bcell_top2_relational_reference_residual_v1.py "
        "in the same directory or pass --p4_script."
    )


def load_p4(path):
    path = resolve_script(path)
    spec = importlib.util.spec_from_file_location("p4_core_p43", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if int(getattr(mod, "FROZEN_K", -1)) != K:
        raise RuntimeError("P4-0 FROZEN_K drifted; expected K=8")
    for name in (
        "build_relational_features",
        "RelationalResidual",
        "RelationalDataset",
    ):
        if not hasattr(mod, name):
            raise RuntimeError(f"P4-0 script missing {name}")
    return mod, path


def stable_top3(logits):
    z = np.asarray(logits, dtype=np.float64)
    return np.argsort(-z, axis=1, kind="mergesort")[:, :3].astype(np.int64)


def normalize_seq(x):
    return "".join(str(x).strip().upper().split())


def read_arrow_split(split_dir):
    """
    Direct Arrow reader; avoids importing datasets/pandas.
    """
    import pyarrow as pa
    import pyarrow.ipc as ipc

    split_dir = Path(split_dir)
    files = sorted(split_dir.glob("*.arrow"))
    if not files:
        files = sorted(split_dir.glob("**/*.arrow"))
    if not files:
        raise FileNotFoundError(f"No Arrow files under {split_dir}")

    tables = []
    for ap in files:
        src = pa.memory_map(str(ap), "r")
        try:
            tab = ipc.open_stream(src).read_all()
        except Exception:
            try:
                src.close()
            except Exception:
                pass
            src = pa.memory_map(str(ap), "r")
            tab = ipc.open_file(src).read_all()
        tables.append(tab)
        try:
            src.close()
        except Exception:
            pass

    table = tables[0] if len(tables) == 1 else pa.concat_tables(tables)
    need = {"sequence", "label"}
    if not need.issubset(table.column_names):
        raise RuntimeError(
            f"{split_dir} missing {sorted(need - set(table.column_names))}; "
            f"available={table.column_names}"
        )

    seqs = [normalize_seq(x) for x in table.column("sequence").to_pylist()]
    labels = np.asarray(table.column("label").to_pylist(), dtype=np.int64)
    return seqs, labels


# =============================================================================
# Source fold loading
# =============================================================================

def load_fold(args, fold):
    fold_dir = Path(args.data_base_dir) / f"fold_{fold}"
    train_seqs, y_train_arrow = read_arrow_split(fold_dir / "train")
    test_seqs, y_test_arrow = read_arrow_split(fold_dir / "test")

    retained = Path(args.retained_cache_base_dir) / f"fold_{fold}" / "cache"
    train_cache = retained / "train.merged.npz"
    test_cache = retained / "test.merged.npz"
    for p in (train_cache, test_cache):
        if not p.is_file():
            raise FileNotFoundError(p)

    with np.load(train_cache) as z:
        if "label" not in z.files:
            raise RuntimeError(f"{train_cache} missing label")
        y_train = np.asarray(z["label"], dtype=np.int64)

    with np.load(test_cache) as z:
        need = {"label", "logits"}
        if not need.issubset(z.files):
            raise RuntimeError(
                f"{test_cache} missing {sorted(need-set(z.files))}"
            )
        y_test = np.asarray(z["label"], dtype=np.int64)
        logits = np.asarray(z["logits"], dtype=np.float64)

    if not np.array_equal(y_train, y_train_arrow):
        raise RuntimeError(f"fold{fold}: TRAIN label order mismatch")
    if not np.array_equal(y_test, y_test_arrow):
        raise RuntimeError(f"fold{fold}: TEST label order mismatch")
    if logits.shape != (len(y_test), NUM_CLASSES):
        raise RuntimeError(
            f"fold{fold}: logits shape {logits.shape} != "
            f"{(len(y_test), NUM_CLASSES)}"
        )
    if np.any(~np.isfinite(logits)):
        raise RuntimeError(f"fold{fold}: non-finite logits")

    order = stable_top3(logits)
    c1, c2, c3 = order[:, 0], order[:, 1], order[:, 2]

    rdir = Path(args.retrieval_base_dir) / f"fold_{fold}"
    ret_path = rdir / "retrieval_CDR3_ESM.npz"
    meta_path = rdir / "cdr3_esm_extraction_meta.json"
    for p in (ret_path, meta_path):
        if not p.is_file():
            raise FileNotFoundError(p)

    with np.load(ret_path) as z:
        need = {
            "query_rows", "c1", "c2",
            "neighbor_idx", "neighbor_sim",
            "train_valid_mask",
        }
        if not need.issubset(z.files):
            raise RuntimeError(
                f"{ret_path} missing {sorted(need-set(z.files))}"
            )
        query_rows = np.asarray(z["query_rows"], dtype=np.int64)
        rc1 = np.asarray(z["c1"], dtype=np.int64)
        rc2 = np.asarray(z["c2"], dtype=np.int64)
        idx12 = np.asarray(z["neighbor_idx"], dtype=np.int64)
        sim12 = np.asarray(z["neighbor_sim"], dtype=np.float32)
        train_valid = np.asarray(z["train_valid_mask"], dtype=bool)

    if not np.array_equal(rc1, c1[query_rows]):
        raise RuntimeError(f"fold{fold}: retrieval c1 mismatch")
    if not np.array_equal(rc2, c2[query_rows]):
        raise RuntimeError(f"fold{fold}: retrieval c2 mismatch")
    if idx12.shape != (len(query_rows), 2, K):
        raise RuntimeError(f"fold{fold}: idx12 shape {idx12.shape}")
    if sim12.shape != idx12.shape:
        raise RuntimeError(f"fold{fold}: sim12 shape mismatch")
    if len(train_valid) != len(y_train):
        raise RuntimeError(f"fold{fold}: train_valid length mismatch")
    if np.any(~np.isfinite(sim12)):
        raise RuntimeError(f"fold{fold}: non-finite c1/c2 similarities")

    meta = load_json(meta_path)
    train_emb_path = Path(meta["train_embedding_path"])
    test_emb_path = Path(meta["test_embedding_path"])
    for p in (train_emb_path, test_emb_path):
        if not p.is_file():
            raise FileNotFoundError(p)

    train_emb = np.load(train_emb_path, mmap_mode="r")
    test_emb = np.load(test_emb_path, mmap_mode="r")
    if train_emb.shape[0] != len(y_train):
        raise RuntimeError(f"fold{fold}: train embedding row mismatch")
    if test_emb.shape[0] != len(y_test):
        raise RuntimeError(f"fold{fold}: test embedding row mismatch")

    return {
        "fold": fold,
        "train_seqs": train_seqs,
        "test_seqs": test_seqs,
        "y_train": y_train,
        "y_test": y_test,
        "logits": logits,
        "c1": c1,
        "c2": c2,
        "c3": c3,
        "query_rows": query_rows,
        "idx12": idx12,
        "sim12": sim12,
        "train_valid": train_valid,
        "train_emb": train_emb,
        "test_emb": test_emb,
        "paths": {
            "train_cache": train_cache,
            "test_cache": test_cache,
            "retrieval_c1c2": ret_path,
            "embedding_meta": meta_path,
            "train_embedding": train_emb_path,
            "test_embedding": test_emb_path,
        },
    }


# =============================================================================
# Exact sequence groups / OOF-safe split
# =============================================================================

def build_train_test_group_ids(train_seqs, test_seqs):
    """
    TRAIN gid is needed only for exact-copy exclusion in c3 retrieval.
    TEST gid for development splitting is independent and uses exact TEST
    sequence identity.
    """
    train_map = {}
    train_gid = np.empty(len(train_seqs), dtype=np.int64)
    for i, s in enumerate(train_seqs):
        if s not in train_map:
            train_map[s] = len(train_map)
        train_gid[i] = train_map[s]

    test_to_train_gid = np.full(len(test_seqs), -1, dtype=np.int64)
    for i, s in enumerate(test_seqs):
        if s in train_map:
            test_to_train_gid[i] = train_map[s]

    test_group_map = {}
    test_split_gid = np.empty(len(test_seqs), dtype=np.int64)
    for i, s in enumerate(test_seqs):
        if s not in test_group_map:
            test_group_map[s] = len(test_group_map)
        test_split_gid[i] = test_group_map[s]

    return train_gid, test_to_train_gid, test_split_gid


def split_test_exact_groups(test_gid, seed):
    uniq = np.unique(test_gid).copy()
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)

    n = len(uniq)
    n_train = int(round(TRAIN_FRAC * n))
    n_inner = int(round(INNER_VALID_FRAC * n))
    if n_train < 1 or n_inner < 1 or n - n_train - n_inner < 1:
        raise RuntimeError("Too few exact-sequence groups for 70/10/20 split")

    g_train = set(map(int, uniq[:n_train].tolist()))
    g_inner = set(map(int, uniq[n_train:n_train+n_inner].tolist()))
    g_outer = set(map(int, uniq[n_train+n_inner:].tolist()))

    train = np.asarray([int(g) in g_train for g in test_gid], dtype=bool)
    inner = np.asarray([int(g) in g_inner for g in test_gid], dtype=bool)
    outer = np.asarray([int(g) in g_outer for g in test_gid], dtype=bool)

    if np.any(train & inner) or np.any(train & outer) or np.any(inner & outer):
        raise RuntimeError("meta split overlap")
    if not np.all(train | inner | outer):
        raise RuntimeError("meta split does not cover TEST")
    if set(test_gid[train].tolist()) & set(test_gid[inner].tolist()):
        raise RuntimeError("exact-group leakage train/inner")
    if set(test_gid[train].tolist()) & set(test_gid[outer].tolist()):
        raise RuntimeError("exact-group leakage train/outer")
    if set(test_gid[inner].tolist()) & set(test_gid[outer].tolist()):
        raise RuntimeError("exact-group leakage inner/outer")

    return train, inner, outer


# =============================================================================
# c3 retrieval
# =============================================================================

def l2_normalize_rows(x):
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(n, 1e-12, None)


def build_class_unique_banks(fd, train_gid):
    banks = {}
    for c in range(NUM_CLASSES):
        seen = set()
        rows = []
        for i in np.flatnonzero(
            (fd["y_train"] == c) & fd["train_valid"]
        ):
            g = int(train_gid[int(i)])
            if g in seen:
                continue
            seen.add(g)
            rows.append(int(i))
        banks[c] = np.asarray(rows, dtype=np.int64)
        if len(banks[c]) <= K:
            raise RuntimeError(
                f"fold{fd['fold']} class {c}: only {len(banks[c])} "
                f"unique CDR3-valid TRAIN rows"
            )
    return banks


def try_load_old_c3(args, fd):
    if not args.reuse_c3_retrieval:
        return None

    p = (
        Path(args.old_top3_base_dir)
        / f"fold_{fd['fold']}"
        / "retrieval_c3_CDR3_ESM.npz"
    )
    if not p.is_file():
        return None

    try:
        with np.load(p) as z:
            need = {
                "query_rows", "c3",
                "neighbor_idx_c3", "neighbor_sim_c3",
                "train_valid_mask",
            }
            if not need.issubset(z.files):
                return None
            qr = np.asarray(z["query_rows"], dtype=np.int64)
            c3 = np.asarray(z["c3"], dtype=np.int64)
            idx = np.asarray(z["neighbor_idx_c3"], dtype=np.int64)
            sim = np.asarray(z["neighbor_sim_c3"], dtype=np.float32)
            tv = np.asarray(z["train_valid_mask"], dtype=bool)

        if not np.array_equal(qr, fd["query_rows"]):
            return None
        if not np.array_equal(c3, fd["c3"][fd["query_rows"]]):
            return None
        if not np.array_equal(tv, fd["train_valid"]):
            return None
        if idx.shape != (len(qr), K) or sim.shape != idx.shape:
            return None
        if np.any(~np.isfinite(sim)):
            return None

        print(
            f"[fold{fd['fold']}] reuse old Top3-PCLF c3 retrieval: {p}",
            flush=True,
        )
        return idx, sim, p
    except Exception:
        return None


@torch.inference_mode()
def retrieve_c3(args, fd, train_gid, test_to_train_gid, out_path):
    reused = try_load_old_c3(args, fd)
    if reused is not None:
        return reused

    out_path = Path(out_path)
    if args.reuse_c3_retrieval and out_path.is_file():
        try:
            with np.load(out_path) as z:
                qr = np.asarray(z["query_rows"], dtype=np.int64)
                c3 = np.asarray(z["c3"], dtype=np.int64)
                idx = np.asarray(z["neighbor_idx_c3"], dtype=np.int64)
                sim = np.asarray(z["neighbor_sim_c3"], dtype=np.float32)
            if (
                np.array_equal(qr, fd["query_rows"])
                and np.array_equal(c3, fd["c3"][fd["query_rows"]])
                and idx.shape == (len(qr), K)
                and sim.shape == idx.shape
                and np.all(np.isfinite(sim))
            ):
                print(
                    f"[fold{fd['fold']}] reuse P4-3 c3 retrieval: {out_path}",
                    flush=True,
                )
                return idx, sim, out_path
        except Exception:
            pass

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    banks = build_class_unique_banks(fd, train_gid)
    train_norm = l2_normalize_rows(fd["train_emb"])
    test_norm = l2_normalize_rows(fd["test_emb"])

    qr_all = fd["query_rows"]
    c3q = fd["c3"][qr_all]
    out_idx = np.full((len(qr_all), K), -1, dtype=np.int64)
    out_sim = np.full((len(qr_all), K), -np.inf, dtype=np.float32)

    for cls in range(NUM_CLASSES):
        pos = np.flatnonzero(c3q == cls)
        if len(pos) == 0:
            continue
        bank = banks[cls]
        bank_gid = train_gid[bank]

        for qs in range(0, len(pos), args.query_chunk):
            qe = min(qs + args.query_chunk, len(pos))
            loc = pos[qs:qe]
            qrows = qr_all[loc]

            q = torch.from_numpy(
                np.asarray(test_norm[qrows], dtype=np.float32)
            ).to(device=device, dtype=torch.float16)
            qg = torch.from_numpy(
                test_to_train_gid[qrows]
            ).to(device=device, dtype=torch.long)

            best_v = torch.full(
                (len(loc), K), -float("inf"),
                device=device, dtype=torch.float32,
            )
            best_i = torch.full(
                (len(loc), K), -1,
                device=device, dtype=torch.long,
            )

            for ts in range(0, len(bank), args.train_chunk):
                te = min(ts + args.train_chunk, len(bank))
                br = bank[ts:te]

                t = torch.from_numpy(
                    np.asarray(train_norm[br], dtype=np.float32)
                ).to(device=device, dtype=torch.float16)
                score = torch.matmul(q, t.T).float()

                bg = torch.from_numpy(
                    bank_gid[ts:te]
                ).to(device=device, dtype=torch.long)
                exact = (qg[:, None] >= 0) & (qg[:, None] == bg[None, :])
                score.masked_fill_(exact, -float("inf"))

                kk = min(K, score.shape[1])
                sv, si = torch.topk(
                    score, kk, dim=1, largest=True, sorted=True
                )
                gi = torch.from_numpy(br).to(
                    device=device, dtype=torch.long
                )[si]

                cand_v = torch.cat([best_v, sv], dim=1)
                cand_i = torch.cat([best_i, gi], dim=1)
                best_v, choose = torch.topk(
                    cand_v, K, dim=1, largest=True, sorted=True
                )
                best_i = torch.gather(cand_i, 1, choose)

            bv = best_v.cpu().numpy()
            bi = best_i.cpu().numpy()
            if np.any(bi < 0) or np.any(~np.isfinite(bv)):
                raise RuntimeError(
                    f"fold{fd['fold']} class {cls}: insufficient c3 refs"
                )
            out_idx[loc] = bi
            out_sim[loc] = bv

        print(
            f"[fold{fd['fold']}] c3 retrieval class {cls}: "
            f"{len(pos):,} query slots",
            flush=True,
        )

    # Integrity.
    for li, qrow in enumerate(qr_all):
        cls = int(c3q[li])
        idx = out_idx[li]
        if not np.all(fd["y_train"][idx] == cls):
            raise RuntimeError("c3 class-conditioned retrieval label failure")
        if not np.all(fd["train_valid"][idx]):
            raise RuntimeError("invalid CDR3 TRAIN memory leaked")
        if test_to_train_gid[int(qrow)] >= 0:
            if np.any(train_gid[idx] == test_to_train_gid[int(qrow)]):
                raise RuntimeError("exact query sequence leaked into c3 retrieval")
        seqs = [fd["train_seqs"][int(j)] for j in idx]
        if len(set(seqs)) != K:
            raise RuntimeError("duplicate exact c3 neighbor sequence")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        query_rows=qr_all.astype(np.int32),
        c3=c3q.astype(np.int8),
        neighbor_idx_c3=out_idx.astype(np.int32),
        neighbor_sim_c3=out_sim.astype(np.float32),
        train_valid_mask=fd["train_valid"].astype(np.uint8),
    )
    return out_idx, out_sim, out_path


# =============================================================================
# Features
# =============================================================================

def stats7(s):
    return np.stack(
        [
            s.mean(axis=1),
            s.std(axis=1),
            s.max(axis=1),
            s.min(axis=1),
            np.quantile(s, 0.25, axis=1),
            np.quantile(s, 0.50, axis=1),
            np.quantile(s, 0.75, axis=1),
        ],
        axis=1,
    ).astype(np.float32)


def dominance(a, b):
    return (
        (a[:, :, None] > b[:, None, :])
        .mean(axis=(1, 2))
        .astype(np.float32)
        - 0.5
    )[:, None]


def build_rank3_features(fd, sim3):
    """
    Local features aligned to fd['query_rows'].
    No truth-dependent feature enters.
    """
    qr = fd["query_rows"]
    s1 = fd["sim12"][:, 0, :].astype(np.float32)
    s2 = fd["sim12"][:, 1, :].astype(np.float32)
    s3 = np.asarray(sim3, dtype=np.float32)

    if s1.shape != (len(qr), K) or s2.shape != s1.shape or s3.shape != s1.shape:
        raise RuntimeError("top3 similarity feature shape mismatch")

    st1, st2, st3 = stats7(s1), stats7(s2), stats7(s3)

    c1 = fd["c1"][qr]
    c2 = fd["c2"][qr]
    c3 = fd["c3"][qr]
    z = fd["logits"][qr]

    ii = np.arange(len(qr))
    z1 = z[ii, c1].astype(np.float32)
    z2 = z[ii, c2].astype(np.float32)
    z3 = z[ii, c3].astype(np.float32)

    margins = np.stack(
        [z3-z1, z3-z2, z1-z2],
        axis=1,
    ).astype(np.float32)

    onehot = np.eye(NUM_CLASSES, dtype=np.float32)
    ids = np.concatenate(
        [onehot[c1], onehot[c2], onehot[c3]],
        axis=1,
    )

    x = np.concatenate(
        [
            s1, s2, s3,               # 24
            s3-s1, s3-s2, s1-s2,      # 24
            st1, st2, st3,             # 21
            st3-st1, st3-st2, st1-st2, # 21
            dominance(s3, s1),
            dominance(s3, s2),
            dominance(s1, s2),         # 3
            margins,                   # 3
            ids,                       # 18
        ],
        axis=1,
    ).astype(np.float32)

    if x.shape[1] != 114:
        raise RuntimeError(f"rank3 feature dim drift: {x.shape[1]} != 114")
    if np.any(~np.isfinite(x)):
        raise RuntimeError("non-finite rank3 features")
    return x


def standardize(x, mask):
    mask = np.asarray(mask, dtype=bool)
    if mask.sum() < 10:
        raise RuntimeError("too few rows for normalization")
    mu = x[mask].mean(axis=0)
    sd = x[mask].std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return (
        ((x-mu[None, :])/sd[None, :]).astype(np.float32),
        mu.astype(np.float32),
        sd.astype(np.float32),
    )


# =============================================================================
# Top2 residual
# =============================================================================

@torch.inference_mode()
def eval_top2(model, loader, device):
    model.eval()
    total, n, corr = 0.0, 0, 0
    for x, m, t in loader:
        x = x.to(device, non_blocking=True)
        m = m.to(device, non_blocking=True)
        t = t.to(device, non_blocking=True)
        zz = m + model(x)
        total += float(
            F.binary_cross_entropy_with_logits(
                zz, t, reduction="sum"
            ).item()
        )
        n += len(t)
        corr += int(((zz >= 0) == (t >= .5)).sum().item())
    return total/max(1, n), corr/max(1, n)


@torch.inference_mode()
def predict_scalar(model, x, bs, device):
    model.eval()
    out = []
    for st in range(0, len(x), bs):
        xx = torch.from_numpy(
            np.ascontiguousarray(x[st:st+bs], dtype=np.float32)
        ).to(device, non_blocking=True)
        out.append(model(xx).float().cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def train_top2_residual(args, p4, fd, split_train, split_inner, out_dir):
    set_seed(args.seed)
    device = torch.device(args.device)
    qr = fd["query_rows"]

    c1q = fd["c1"][qr]
    c2q = fd["c2"][qr]
    yq = fd["y_test"][qr]
    truth_top2 = (yq == c1q) | (yq == c2q)

    base_margin = (
        fd["logits"][qr, c1q] - fd["logits"][qr, c2q]
    ).astype(np.float32)

    xraw = p4.build_relational_features(
        fd["sim12"][:, 0, :],
        fd["sim12"][:, 1, :],
        c1q,
        c2q,
        base_margin,
    ).astype(np.float32)

    train_local = split_train[qr] & truth_top2
    inner_local = split_inner[qr] & truth_top2
    if train_local.sum() < 500 or inner_local.sum() < 50:
        raise RuntimeError(
            f"fold{fd['fold']}: insufficient top2 meta rows "
            f"{train_local.sum()}/{inner_local.sum()}"
        )

    x, mu, sd = standardize(xraw, train_local)
    target = (yq == c1q).astype(np.float32)

    ds_tr = p4.RelationalDataset(
        x, base_margin, target, np.flatnonzero(train_local)
    )
    ds_va = p4.RelationalDataset(
        x, base_margin, target, np.flatnonzero(inner_local)
    )

    gen = torch.Generator().manual_seed(args.seed)
    lt = DataLoader(
        ds_tr,
        batch_size=args.top2_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        generator=gen,
    )
    lv = DataLoader(
        ds_va,
        batch_size=args.top2_eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = p4.RelationalResidual(
        x.shape[1],
        hidden_dim=args.top2_hidden_dim,
        dropout=args.top2_dropout,
    ).to(device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.top2_lr,
        weight_decay=args.top2_weight_decay,
    )

    best = float("inf")
    best_ep = -1
    state = None
    bad = 0
    hist = []

    for ep in range(1, args.top2_epochs+1):
        model.train()
        total, n = 0.0, 0
        for xx, mm, tt in lt:
            xx = xx.to(device, non_blocking=True)
            mm = mm.to(device, non_blocking=True)
            tt = tt.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            zz = mm + model(xx)
            loss = F.binary_cross_entropy_with_logits(zz, tt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            total += float(loss.item()) * len(tt)
            n += len(tt)

        vl, va = eval_top2(model, lv, device)
        hist.append({
            "epoch": ep,
            "train_nll": total/max(1,n),
            "inner_valid_nll": vl,
            "inner_valid_pairacc": va,
        })
        print(
            f"[fold{fd['fold']} top2] ep={ep:02d} "
            f"train={hist[-1]['train_nll']:.6f} "
            f"valid={vl:.6f} pair={va:.6f}",
            flush=True,
        )

        if vl < best - 1e-7:
            best = vl
            best_ep = ep
            state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= args.top2_patience:
            break

    if state is None:
        raise RuntimeError("no top2 residual checkpoint")
    model.load_state_dict(state)

    residual_local = predict_scalar(
        model, x, args.top2_eval_batch_size, device
    )
    final_margin_local = base_margin.astype(np.float64) + residual_local

    # Full TEST prediction. Only CDR3-valid rows get c1/c2 residual correction.
    pred = fd["c1"].copy()
    pred_q = np.where(
        final_margin_local >= 0, c1q, c2q
    ).astype(np.int64)
    pred[qr] = pred_q

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(state, out_dir/"best_model.pt")
    save_csv(hist, out_dir/"history.csv")
    np.savez_compressed(
        out_dir/"normalization.npz", mean=mu, std=sd
    )

    return {
        "pred": pred,
        "residual_local": residual_local,
        "final_margin_local": final_margin_local.astype(np.float32),
        "base_margin_local": base_margin,
        "best_epoch": best_ep,
        "best_inner_valid_nll": best,
        "train_top2_n": int(train_local.sum()),
        "inner_top2_n": int(inner_local.sum()),
    }


# =============================================================================
# Rank3 gate
# =============================================================================

class GateDataset(Dataset):
    def __init__(self, x, y, rows):
        rows = np.asarray(rows, dtype=np.int64)
        self.x = torch.from_numpy(
            np.ascontiguousarray(x[rows], dtype=np.float32)
        )
        self.y = torch.from_numpy(
            np.ascontiguousarray(y[rows], dtype=np.float32)
        )

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


class Rank3Gate(nn.Module):
    def __init__(self, in_dim, hidden=64, dropout=.10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.out = nn.Linear(hidden, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        return self.out(self.net(x)).squeeze(-1)


@torch.inference_mode()
def eval_gate(model, loader, device, pos_weight):
    model.eval()
    total, n = 0.0, 0
    scores, ys = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        s = model(x)
        loss = F.binary_cross_entropy_with_logits(
            s, y, pos_weight=pos_weight, reduction="sum"
        )
        total += float(loss.item())
        n += len(y)
        scores.append(s.float().cpu().numpy())
        ys.append(y.float().cpu().numpy())
    s = np.concatenate(scores)
    y = np.concatenate(ys)
    pred = s >= 0
    bal = 0.5 * (
        np.mean(pred[y > .5]) if np.any(y > .5) else 0.0
        + np.mean(~pred[y <= .5]) if np.any(y <= .5) else 0.0
    )
    return total/max(1,n), float(bal)


def train_gate(args, fd, xraw, split_train, split_inner, out_dir):
    set_seed(args.seed)
    device = torch.device(args.device)
    qr = fd["query_rows"]

    train_local = split_train[qr]
    inner_local = split_inner[qr]
    y_gate = (fd["y_test"][qr] == fd["c3"][qr]).astype(np.float32)

    if train_local.sum() < 500 or inner_local.sum() < 50:
        raise RuntimeError("insufficient gate rows")
    pos_n = int(y_gate[train_local].sum())
    neg_n = int(train_local.sum() - pos_n)
    if pos_n < 20 or neg_n < 20:
        raise RuntimeError(
            f"fold{fd['fold']}: insufficient gate classes pos={pos_n} neg={neg_n}"
        )

    x, mu, sd = standardize(xraw, train_local)

    tr_rows = np.flatnonzero(train_local)
    va_rows = np.flatnonzero(inner_local)
    ds_tr = GateDataset(x, y_gate, tr_rows)
    ds_va = GateDataset(x, y_gate, va_rows)

    gen = torch.Generator().manual_seed(args.seed)
    lt = DataLoader(
        ds_tr,
        batch_size=args.gate_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type=="cuda"),
        generator=gen,
    )
    lv = DataLoader(
        ds_va,
        batch_size=args.gate_eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type=="cuda"),
    )

    model = Rank3Gate(
        in_dim=x.shape[1],
        hidden=args.gate_hidden_dim,
        dropout=args.gate_dropout,
    ).to(device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.gate_lr,
        weight_decay=args.gate_weight_decay,
    )

    pos_weight_value = neg_n / max(1, pos_n)
    pos_weight = torch.tensor(
        pos_weight_value, device=device, dtype=torch.float32
    )

    best = float("inf")
    best_ep = -1
    state = None
    bad = 0
    hist = []

    for ep in range(1, args.gate_epochs+1):
        model.train()
        total, n = 0.0, 0
        for xx, yy in lt:
            xx = xx.to(device, non_blocking=True)
            yy = yy.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            ss = model(xx)
            loss = F.binary_cross_entropy_with_logits(
                ss, yy, pos_weight=pos_weight
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            total += float(loss.item()) * len(yy)
            n += len(yy)

        vl, bal = eval_gate(model, lv, device, pos_weight)
        hist.append({
            "epoch": ep,
            "train_weighted_bce": total/max(1,n),
            "inner_valid_weighted_bce": vl,
            "inner_valid_balanced_acc_at0": bal,
        })
        print(
            f"[fold{fd['fold']} rank3] ep={ep:02d} "
            f"train={hist[-1]['train_weighted_bce']:.6f} "
            f"valid={vl:.6f} bal@0={bal:.6f}",
            flush=True,
        )

        if vl < best - 1e-7:
            best = vl
            best_ep = ep
            state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= args.gate_patience:
            break

    if state is None:
        raise RuntimeError("no gate checkpoint")
    model.load_state_dict(state)

    scores = predict_scalar(
        model, x, args.gate_eval_batch_size, device
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(state, out_dir/"best_gate.pt")
    save_csv(hist, out_dir/"history.csv")
    np.savez_compressed(
        out_dir/"normalization.npz", mean=mu, std=sd
    )

    return {
        "scores_local": scores,
        "best_epoch": best_ep,
        "best_inner_valid_bce": best,
        "pos_weight": pos_weight_value,
        "train_pos_n": pos_n,
        "train_neg_n": neg_n,
    }


# =============================================================================
# Threshold selection / metrics
# =============================================================================

def choose_threshold_on_inner_valid(
    fd, split_inner, base_pred, gate_scores_local
):
    """
    Search only prefixes of descending gate score on inner-valid CDR3-valid
    rows. Objective is NET six-class correct count relative to protected base.
    k=0 (no promotions) is always allowed.

    Tie-break: fewer promotions.
    """
    qr = fd["query_rows"]
    local = np.flatnonzero(split_inner[qr])
    if len(local) == 0:
        raise RuntimeError("no inner-valid CDR3-valid rows")

    global_rows = qr[local]
    scores = gate_scores_local[local]
    order = np.argsort(-scores, kind="mergesort")

    gr = global_rows[order]
    sc = scores[order]
    y = fd["y_test"][gr]
    c3 = fd["c3"][gr]
    base = base_pred[gr]

    base_correct = (base == y).astype(np.int64)
    promote_correct = (c3 == y).astype(np.int64)
    delta = promote_correct - base_correct
    cum = np.cumsum(delta)

    best_net = 0
    best_k = 0
    for k, net in enumerate(cum.tolist(), start=1):
        if int(net) > best_net:
            best_net = int(net)
            best_k = k

    if best_k == 0:
        threshold = float("inf")
    elif best_k == len(sc):
        threshold = -float("inf")
    else:
        threshold = float((sc[best_k-1] + sc[best_k]) / 2.0)

    return {
        "threshold": threshold,
        "selected_promotions": int(best_k),
        "net_correct_gain": int(best_net),
        "inner_valid_n": int(split_inner.sum()),
        "inner_valid_cdr3_valid_n": int(len(local)),
        "inner_base_correct": int(np.sum(base_pred[split_inner] == fd["y_test"][split_inner])),
        "inner_gain_acc": best_net / int(split_inner.sum()),
    }


def accuracy(y, pred, mask):
    return float(np.mean(pred[mask] == y[mask]))


def rescue_harm(y, base, new, mask):
    b = base[mask] == y[mask]
    n = new[mask] == y[mask]
    return {
        "rescued_n": int(np.sum((~b) & n)),
        "harmed_n": int(np.sum(b & (~n))),
        "net_correct_n": int(np.sum((~b) & n) - np.sum(b & (~n))),
        "changed_n": int(np.sum(base[mask] != new[mask])),
    }


# =============================================================================
# One fold
# =============================================================================

def run_fold(args, p4, fold):
    fd = load_fold(args, fold)
    train_gid, test_to_train_gid, test_split_gid = build_train_test_group_ids(
        fd["train_seqs"], fd["test_seqs"]
    )
    split_train, split_inner, split_outer = split_test_exact_groups(
        test_split_gid, args.seed
    )

    out = Path(args.output_base_dir) / f"fold_{fold}"
    out.mkdir(parents=True, exist_ok=True)

    print("\n" + "="*154)
    print(f"P4-3 OOF-SAFE RANK3 PROMOTION — SOURCE FOLD {fold}")
    print("="*154)
    print(
        f"TEST split rows train/inner/outer : "
        f"{split_train.sum():,} / {split_inner.sum():,} / {split_outer.sum():,}"
    )
    print(
        f"CDR3-valid query rows             : {len(fd['query_rows']):,}"
    )
    print("Retrieval memory                  : source-fold TRAIN only")
    print("Outer endpoint                    : untouched exact-group 20%")
    print("="*154)

    c3_idx, c3_sim, c3_path = retrieve_c3(
        args, fd, train_gid, test_to_train_gid,
        out/"retrieval_c3_CDR3_ESM.npz"
    )

    top2 = train_top2_residual(
        args, p4, fd, split_train, split_inner,
        out/"top2_residual"
    )
    base_pred = top2["pred"]

    gate_x = build_rank3_features(fd, c3_sim)
    gate = train_gate(
        args, fd, gate_x, split_train, split_inner,
        out/"rank3_gate"
    )

    threshold_info = choose_threshold_on_inner_valid(
        fd, split_inner, base_pred, gate["scores_local"]
    )
    threshold = threshold_info["threshold"]

    final_pred = base_pred.copy()
    qr = fd["query_rows"]
    promote_local = (
        gate["scores_local"] > threshold
        if np.isfinite(threshold)
        else (
            np.ones(len(qr), dtype=bool)
            if threshold < 0
            else np.zeros(len(qr), dtype=bool)
        )
    )
    # Promotion is applied only to CDR3-valid query rows.
    final_pred[qr[promote_local]] = fd["c3"][qr[promote_local]]

    y = fd["y_test"]
    pure_pred = fd["c1"]
    outer = split_outer

    pure_acc = accuracy(y, pure_pred, outer)
    base_acc = accuracy(y, base_pred, outer)
    final_acc = accuracy(y, final_pred, outer)
    gain_top2 = base_acc - pure_acc
    gain_rank3 = final_acc - base_acc

    rh = rescue_harm(y, base_pred, final_pred, outer)
    outer_promote = outer & (final_pred != base_pred)
    promotion_n = int(outer_promote.sum())
    promotion_precision = (
        float(np.mean(y[outer_promote] == final_pred[outer_promote]))
        if promotion_n else float("nan")
    )

    truth_rank3_outer = outer & (y == fd["c3"])
    rank3_outer_n = int(truth_rank3_outer.sum())
    rescued_rank3_n = int(
        np.sum(
            outer
            & (base_pred != y)
            & (final_pred == y)
            & (y == fd["c3"])
        )
    )
    rank3_recall = (
        rescued_rank3_n / rank3_outer_n
        if rank3_outer_n else float("nan")
    )

    summary = {
        "source_fold": fold,
        "seed": args.seed,
        "protocol": {
            "source_sft_never_saw_source_test": True,
            "retrieval_memory": "source-fold TRAIN only",
            "meta_split": "source TEST exact-sequence-group 70/10/20",
            "outer_unseen_to_top2_residual": True,
            "outer_unseen_to_rank3_gate": True,
            "outer_unseen_to_threshold_selection": True,
            "K_per_candidate": K,
            "gate_feature_dim": int(gate_x.shape[1]),
            "rank3_only_promotion": True,
        },
        "counts": {
            "n_test_total": int(len(y)),
            "meta_train_n": int(split_train.sum()),
            "inner_valid_n": int(split_inner.sum()),
            "outer_n": int(split_outer.sum()),
            "cdr3_valid_total": int(len(qr)),
            "outer_rank3_truth_n": rank3_outer_n,
        },
        "model_selection": {
            "top2_best_epoch": top2["best_epoch"],
            "top2_best_inner_valid_nll": top2["best_inner_valid_nll"],
            "rank3_best_epoch": gate["best_epoch"],
            "rank3_best_inner_valid_bce": gate["best_inner_valid_bce"],
            "rank3_pos_weight": gate["pos_weight"],
            "threshold": threshold,
            "threshold_inner_net_correct": threshold_info["net_correct_gain"],
            "threshold_inner_gain_acc": threshold_info["inner_gain_acc"],
            "threshold_inner_promotions": threshold_info["selected_promotions"],
        },
        "outer": {
            "pure_sft_acc": pure_acc,
            "p4_0_like_top2_acc": base_acc,
            "p4_0_like_plus_rank3_acc": final_acc,
            "top2_gain_vs_pure": gain_top2,
            "rank3_gain_vs_top2": gain_rank3,
            "total_gain_vs_pure": final_acc - pure_acc,
            "promotion_n": promotion_n,
            "promotion_precision": promotion_precision,
            "rescued_n": rh["rescued_n"],
            "harmed_n": rh["harmed_n"],
            "net_correct_n": rh["net_correct_n"],
            "changed_n": rh["changed_n"],
            "rank3_rescued_n": rescued_rank3_n,
            "rank3_rescue_recall": rank3_recall,
        },
        "paths": {
            **fd["paths"],
            "c3_retrieval": c3_path,
        },
    }

    dump_json(summary, out/"summary.json")
    np.savez_compressed(
        out/"outer_arrays.npz",
        labels=y.astype(np.int8),
        c1=fd["c1"].astype(np.int8),
        c2=fd["c2"].astype(np.int8),
        c3=fd["c3"].astype(np.int8),
        split_train=split_train.astype(np.uint8),
        split_inner_valid=split_inner.astype(np.uint8),
        split_outer=split_outer.astype(np.uint8),
        query_rows=qr.astype(np.int32),
        pure_pred=pure_pred.astype(np.int8),
        top2_pred=base_pred.astype(np.int8),
        final_pred=final_pred.astype(np.int8),
        gate_scores_local=gate["scores_local"].astype(np.float32),
        gate_promote_local=promote_local.astype(np.uint8),
        top2_residual_local=top2["residual_local"].astype(np.float32),
        c3_neighbor_idx=c3_idx.astype(np.int32),
        c3_neighbor_sim=c3_sim.astype(np.float32),
    )

    print("-"*154)
    print(f"Outer Pure-SFT ACC                       : {pure_acc:.9f}")
    print(f"Outer P4-0-like Top2 ACC                 : {base_acc:.9f} | dPure={gain_top2:+.9f}")
    print(f"Outer Top2 + Rank3 Promotion ACC         : {final_acc:.9f}")
    print(f"Rank3 gain vs protected Top2             : {gain_rank3:+.9f}")
    print(
        f"Promotion / rescue / harm / net          : "
        f"{promotion_n} / {rh['rescued_n']} / {rh['harmed_n']} / "
        f"{rh['net_correct_n']:+d}"
    )
    print(
        f"Promotion precision / rank3 recall       : "
        f"{promotion_precision:.6f} / {rank3_recall:.6f}"
        if math.isfinite(promotion_precision) and math.isfinite(rank3_recall)
        else "Promotion precision / rank3 recall       : nan"
    )
    print(
        f"Inner-selected threshold                  : {threshold} | "
        f"inner net={threshold_info['net_correct_gain']:+d}"
    )
    print("="*154)
    return summary


# =============================================================================
# Aggregation
# =============================================================================

def aggregate(args, folds):
    rows = []
    missing = []
    for f in folds:
        p = Path(args.output_base_dir)/f"fold_{f}"/"summary.json"
        if not p.is_file():
            missing.append(str(p))
        else:
            rows.append(load_json(p))
    if missing:
        raise FileNotFoundError(
            "Missing fold summaries:\n" + "\n".join(missing)
        )

    gains = np.asarray(
        [r["outer"]["rank3_gain_vs_top2"] for r in rows],
        dtype=np.float64,
    )
    base = np.asarray(
        [r["outer"]["p4_0_like_top2_acc"] for r in rows],
        dtype=np.float64,
    )
    final = np.asarray(
        [r["outer"]["p4_0_like_plus_rank3_acc"] for r in rows],
        dtype=np.float64,
    )
    pure = np.asarray(
        [r["outer"]["pure_sft_acc"] for r in rows],
        dtype=np.float64,
    )
    positive = int(np.sum(gains > 0))
    mean_gain = float(gains.mean())

    if mean_gain >= STRONG_GAIN and positive == len(rows):
        verdict = "STRONG_GO_RANK3_PROMOTION_FREEZE_AND_PREPARE_FINAL"
        next_step = (
            "Freeze the P4-3 gate protocol. Do not tune. Next build the final "
            "Fold0 train/validation-safe version on the existing honest OOF "
            "training universe, then touch Fold0 TEST once."
        )
    elif mean_gain >= GO_GAIN and positive == len(rows):
        verdict = "GO_RANK3_PROMOTION_FREEZE_AND_PREPARE_FINAL"
        next_step = (
            "Cross-fold gain is consistent and potentially useful. Freeze the "
            "protocol and build the final Fold0 OOF-trained version without "
            "hyperparameter search."
        )
    else:
        verdict = "NO_GO_RANK3_PROMOTION_CLOSE_ROUTE"
        next_step = (
            "Do not tune the rank3 gate. Close this route and seek another "
            "performance source."
        )

    table = []
    for r in rows:
        table.append({
            "fold": r["source_fold"],
            "outer_n": r["counts"]["outer_n"],
            "pure_acc": r["outer"]["pure_sft_acc"],
            "top2_acc": r["outer"]["p4_0_like_top2_acc"],
            "rank3_acc": r["outer"]["p4_0_like_plus_rank3_acc"],
            "top2_gain_vs_pure": r["outer"]["top2_gain_vs_pure"],
            "rank3_gain_vs_top2": r["outer"]["rank3_gain_vs_top2"],
            "promotion_n": r["outer"]["promotion_n"],
            "rescued_n": r["outer"]["rescued_n"],
            "harmed_n": r["outer"]["harmed_n"],
            "net_correct_n": r["outer"]["net_correct_n"],
            "promotion_precision": r["outer"]["promotion_precision"],
            "rank3_recall": r["outer"]["rank3_rescue_recall"],
        })

    root = Path(args.output_base_dir)
    root.mkdir(parents=True, exist_ok=True)
    save_csv(table, root/"threefold_summary.csv")

    final_summary = {
        "experiment": "B-cell P4-3 rank3 promotion residual OOF-safe v1",
        "folds": folds,
        "seed": args.seed,
        "performance_target": {
            "fold0_p4_0_reference_acc": P4_0_FOLD0_TEST_ACC,
            "eatlm_target": EATLM_TARGET,
            "required_gain": EATLM_TARGET - P4_0_FOLD0_TEST_ACC,
        },
        "primary": {
            "mean_outer_pure_acc": float(pure.mean()),
            "mean_outer_top2_acc": float(base.mean()),
            "mean_outer_rank3_acc": float(final.mean()),
            "mean_rank3_gain_vs_top2": mean_gain,
            "std_rank3_gain_vs_top2": (
                float(gains.std(ddof=1)) if len(gains) > 1 else 0.0
            ),
            "positive_folds": positive,
            "verdict": verdict,
            "next_step": next_step,
        },
        "fold_metrics": rows,
    }
    dump_json(final_summary, root/"final_summary.json")

    print("\n" + "="*154)
    print("B-CELL P4-3 — RANK-3 PROMOTION RESIDUAL 3-FOLD OOF-SAFE FINAL SUMMARY")
    print("="*154)
    print(
        f"Target context                               : "
        f"P4-0 {P4_0_FOLD0_TEST_ACC:.9f} -> EATLM {EATLM_TARGET:.3f} "
        f"(need {EATLM_TARGET-P4_0_FOLD0_TEST_ACC:+.9f})"
    )
    print("-"*154)
    for r in rows:
        o = r["outer"]
        print(
            f"Fold {r['source_fold']} | "
            f"Pure={o['pure_sft_acc']:.9f} | "
            f"Top2={o['p4_0_like_top2_acc']:.9f} | "
            f"+Rank3={o['p4_0_like_plus_rank3_acc']:.9f} | "
            f"dRank3={o['rank3_gain_vs_top2']:+.9f} | "
            f"rescue/harm/net={o['rescued_n']}/{o['harmed_n']}/{o['net_correct_n']:+d}"
        )
    print("-"*154)
    pstd = pure.std(ddof=1) if len(pure)>1 else 0.0
    bstd = base.std(ddof=1) if len(base)>1 else 0.0
    fstd = final.std(ddof=1) if len(final)>1 else 0.0
    gstd = gains.std(ddof=1) if len(gains)>1 else 0.0
    print(f"Mean Pure ACC                                : {pure.mean():.9f} ± {pstd:.9f}")
    print(f"Mean protected Top2 ACC                      : {base.mean():.9f} ± {bstd:.9f}")
    print(f"Mean Top2 + Rank3 ACC                        : {final.mean():.9f} ± {fstd:.9f}")
    print(f"Mean Rank3 gain vs Top2                      : {mean_gain:+.9f} ± {gstd:.9f}")
    print(f"Positive folds                               : {positive}/{len(rows)}")
    print(f"STRONG gate                                  : mean >= +{STRONG_GAIN:.3f} and 3/3 positive")
    print(f"GO gate                                      : mean >= +{GO_GAIN:.3f} and 3/3 positive")
    print(f"VERDICT                                      : {verdict}")
    print(f"NEXT STEP                                    : {next_step}")
    print(f"Output                                       : {root}")
    print("="*154)

    return final_summary


def main():
    args = parse_args()
    set_seed(args.seed)

    if args.seed != SEED:
        raise ValueError(
            f"Development protocol freezes seed={SEED}; got {args.seed}"
        )
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    p4, p4_path = load_p4(args.p4_script)

    if args.summarize_only:
        folds = parse_folds(args.summary_folds)
        aggregate(args, folds)
        return

    folds = parse_folds(args.folds)

    protocol = {
        "experiment": "P4-3 Rank3 Promotion Residual 3-fold OOF-safe v1",
        "seed": args.seed,
        "folds_requested": folds,
        "meta_split": {
            "train": TRAIN_FRAC,
            "inner_valid": INNER_VALID_FRAC,
            "outer": OUTER_FRAC,
            "grouping": "exact full sequence",
        },
        "retrieval": {
            "representation": "CDR3_ESM",
            "K": K,
            "memory": "source-fold TRAIN only",
            "exact_copy_exclusion": True,
        },
        "top2_base": "P4-0 59D relational residual architecture",
        "rank3_gate": {
            "feature_dim": 114,
            "target": "1[y == Pure-SFT c3]",
            "only_action": "replace protected top2 prediction by c3",
            "threshold_selection": (
                "inner-valid net six-class correct count; no-promotion allowed"
            ),
        },
        "gates": {
            "strong_mean_gain": STRONG_GAIN,
            "go_mean_gain": GO_GAIN,
            "require_positive_folds": "3/3",
        },
        "p4_script": str(p4_path),
        "fold0_test_accessed": False,
    }
    root = Path(args.output_base_dir)
    root.mkdir(parents=True, exist_ok=True)
    dump_json(protocol, root/"protocol.json")

    for f in folds:
        run_fold(args, p4, f)

    # Aggregate only when the requested invocation includes all summary folds.
    summary_folds = parse_folds(args.summary_folds)
    if set(summary_folds).issubset(set(folds)):
        aggregate(args, summary_folds)
    else:
        print(
            f"[partial run] completed folds {folds}. "
            f"Run --summarize_only after folds {summary_folds} are complete.",
            flush=True,
        )


if __name__ == "__main__":
    main()
