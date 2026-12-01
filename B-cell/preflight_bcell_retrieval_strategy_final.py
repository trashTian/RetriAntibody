#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
preflight_bcell_retrieval_strategy_final.py
===========================================

STANDALONE preflight for RetriAntibody Section 3.3 B-cell retrieval benchmark.

This version intentionally DOES NOT depend on any historical
run_bcell_cdr3_aware_retrieval_crossfold_confirmation*.py file.

The small frozen canonical protocol needed here is embedded directly:
    NUM_CLASSES = 6
    K = 8 supports / candidate class
    M = 12
    alpha = 3
    valid CDR3 = >=2 mapped physical residues

The only local implementation dependency is the already-audited low-level core:
    audit_bcell_cdr3_aware_retrieval_feasibility_v1_2_robust.py

Final matched Section 3.3 protocol
----------------------------------
Common for ALL retrieval strategies:
  * Current 10 ATUE/EATLM B-cell folds.
  * Frozen Pure-SFT TEST logits define candidate pair (c1, c2).
  * TRAIN-only memory.
  * Same CDR3-valid memory eligibility.
  * Exact full-sequence duplicate group containing the query is excluded.
  * K = 8 unique exact-sequence supports per candidate class.
  * Same frozen CDR3-restricted PCLF field.
  * M = 12.
  * Fusion alpha = 3.
  * No TEST-dependent tuning / model training.

Retrieval strategies planned
----------------------------
Fixed full-sequence baselines:
  1) Levenshtein
  2) Smith-Waterman + BLOSUM62
  3) pretrained ESM2-650M full-sequence cosine
  4) pretrained AntiBERTy full-sequence cosine

RetriAntibody:
  5) task-adapted ESM2 CDR3-restricted cosine

This script does NOT perform the final retrieval benchmark. It audits:
  * all frozen fold artifacts;
  * class-bank sizes;
  * exact retrieval workload;
  * dependencies;
  * reusable pretrained ESM2 cache;
  * existing canonical RetriAntibody result artifacts;
  * small exact Levenshtein/BLOSUM62 throughput probes.
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import os
import pickle
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


# =============================================================================
# Frozen B-cell protocol: copied from the previously validated confirmation
# implementation, so this preflight no longer depends on that historical file.
# =============================================================================

NUM_CLASSES = 6
FROZEN_K = 8
FROZEN_M = 12
FROZEN_ALPHA = 3.0
MIN_CDR3_RESIDUES = 2


ROOT = Path("/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM")

DEFAULT_CORE = (
    Path(__file__).resolve().parent
    / "audit_bcell_cdr3_aware_retrieval_feasibility_v1_2_robust.py"
)
DEFAULT_DATA = (
    ROOT / "QAs" / "stage2_sft_bcell_10holdout_seed888_clean"
)
DEFAULT_RETAINED = (
    ROOT / "analysis" / "bcell_highcap_retained_cache_v1"
)
DEFAULT_NUMBERING = (
    ROOT / "analysis" / "bcell_cdr3_canonical_pclf_crossfold_v1"
    / "crossfold_numbering_cache_anarci.pkl.gz"
)
DEFAULT_NUMBERING_FALLBACK = (
    ROOT / "analysis" / "bcell_imgt_region_mapping_v1" / "fold_0"
    / "imgt_numbering_cache_anarci.pkl.gz"
)
DEFAULT_CANONICAL_OUT = (
    ROOT / "analysis" / "bcell_cdr3_aware_retrieval_crossfold_confirmation_v1"
)
DEFAULT_GENERIC_ESM2 = (
    ROOT / "analysis" / "bcell_rq2_generic_wholeseq_esm2_v1"
    / "shared_pretrained_esm2_unique_sequences.npz"
)
DEFAULT_ESM = Path(
    "/HARD-DATA/GPJ/LLMModels/models/facebook/esm2_t33_650M_UR50D"
)
DEFAULT_OUT = (
    ROOT / "analysis" / "bcell_retrieval_strategy_final_preflight"
)


def parse_args():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    p.add_argument("--core_script", type=Path, default=DEFAULT_CORE)
    p.add_argument("--data_base_dir", type=Path, default=DEFAULT_DATA)
    p.add_argument(
        "--retained_cache_base_dir",
        type=Path,
        default=DEFAULT_RETAINED,
    )
    p.add_argument(
        "--imgt_numbering_cache",
        type=Path,
        default=DEFAULT_NUMBERING,
    )
    p.add_argument(
        "--imgt_numbering_fallback",
        type=Path,
        default=DEFAULT_NUMBERING_FALLBACK,
    )
    p.add_argument(
        "--canonical_output_dir",
        type=Path,
        default=DEFAULT_CANONICAL_OUT,
    )
    p.add_argument(
        "--generic_esm2_cache",
        type=Path,
        default=DEFAULT_GENERIC_ESM2,
    )
    p.add_argument("--esm_path", type=Path, default=DEFAULT_ESM)
    p.add_argument("--output_dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--folds", default="0,1,2,3,4,5,6,7,8,9")
    p.add_argument(
        "--microbench_pairs",
        type=int,
        default=5000,
    )

    p.add_argument(
        "--numbering_cpus",
        type=int,
        default=16,
        help="CPUs used only if IMGT numbering cache must be built/completed.",
    )
    p.add_argument(
        "--numbering_chunk",
        type=int,
        default=512,
        help="ANARCI batch size used only for missing numbering entries.",
    )
    p.add_argument(
        "--numbering_backend",
        default="anarci",
        choices=["anarci"],
    )

    return p.parse_args()


def load_module(path: Path, name: str):
    path = Path(path).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(
        name,
        str(path),
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Could not create import spec for {path}"
        )

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def validate_core_api(core):
    required = (
        "load_numbering",
        "read_arrow_split",
        "cdr3_positions",
    )
    missing = [
        x for x in required
        if not hasattr(core, x)
    ]
    if missing:
        raise RuntimeError(
            "The low-level B-cell core is incompatible. "
            f"Missing: {missing}"
        )


def parse_folds(x):
    vals = [
        int(v.strip())
        for v in str(x).split(",")
        if v.strip()
    ]

    if not vals:
        raise ValueError("No folds requested.")

    if any(v < 0 or v > 9 for v in vals):
        raise ValueError(
            f"Folds must be in 0..9: {vals}"
        )

    if len(vals) != len(set(vals)):
        raise ValueError(
            f"Duplicate folds: {vals}"
        )

    return vals


def imgt_region(base):
    n = int(base)
    if 1 <= n <= 26:
        return "FR1"
    if 27 <= n <= 38:
        return "CDR1"
    if 39 <= n <= 55:
        return "FR2"
    if 56 <= n <= 65:
        return "CDR2"
    if 66 <= n <= 104:
        return "FR3"
    if 105 <= n <= 117:
        return "CDR3"
    if n >= 118:
        return "FR4"
    return "UNMAPPED"


def _load_numbering_payload(path: Path):
    path = Path(path)
    with gzip.open(path, "rb") as f:
        payload = pickle.load(f)

    if not isinstance(payload, dict):
        raise RuntimeError(
            f"Malformed numbering payload: {path}"
        )

    mapping = payload.get("mapping")
    if not isinstance(mapping, dict):
        raise RuntimeError(
            f"Malformed numbering mapping: {path}"
        )

    failures = payload.get("failures", [])
    return mapping, failures


def _number_missing_with_anarci(
    seqs,
    ncpu,
    chunk,
):
    """
    Number heavy-chain BCR sequences under IMGT.

    This is copied from the already-used canonical B-cell CDR3 audit logic.
    No labels or predictions are involved.
    """
    try:
        from anarci import anarci
    except Exception as e:
        raise RuntimeError(
            "No usable IMGT numbering cache was found and ANARCI import failed. "
            "Install/activate the same ANARCI backend used by the existing "
            "B-cell CDR3 analyses, then rerun this same script."
        ) from e

    out = {}
    failures = []

    seqs = list(seqs)

    for st in range(
        0,
        len(seqs),
        int(chunk),
    ):
        block = seqs[
            st : st + int(chunk)
        ]

        named = [
            (f"s{st+i}", s)
            for i, s in enumerate(block)
        ]

        try:
            try:
                numbering, details, _ = anarci(
                    named,
                    scheme="imgt",
                    output=False,
                    ncpu=int(ncpu),
                )
            except TypeError:
                numbering, details, _ = anarci(
                    named,
                    scheme="imgt",
                    output=False,
                )
        except Exception as e:
            for s in block:
                failures.append(
                    (
                        s,
                        f"chunk_error:{type(e).__name__}:{e}",
                    )
                )
            continue

        for bi, seq in enumerate(block):
            domains = numbering[bi]
            dets = (
                details[bi]
                if details is not None
                else None
            )

            if domains is None:
                failures.append(
                    (seq, "no_domain")
                )
                continue

            chosen = None

            for di, dom in enumerate(domains):
                d = (
                    dets[di]
                    if dets
                    and di < len(dets)
                    else {}
                )

                if (
                    str(
                        d.get(
                            "chain_type",
                            "",
                        )
                    ).upper()
                    == "H"
                ):
                    chosen = dom
                    break

            if chosen is None:
                failures.append(
                    (
                        seq,
                        "no_heavy_domain",
                    )
                )
                continue

            (
                domain_numbering,
                start_idx,
                end_idx,
            ) = chosen

            q = int(start_idx)
            mp = {}
            mismatch = 0
            nr = 0

            for pos_tuple, aa in domain_numbering:
                aa = str(aa)

                if aa == "-":
                    continue

                if q >= len(seq):
                    mismatch += 1
                    break

                base, insertion = pos_tuple
                base = int(base)
                ins = str(
                    insertion or ""
                ).strip()

                label = f"H{base}{ins}"

                if (
                    aa != seq[q]
                    and aa != "X"
                    and seq[q] != "X"
                ):
                    mismatch += 1

                mp[q] = {
                    "imgt": label,
                    "base": base,
                    "region": imgt_region(base),
                    "aa": seq[q],
                }

                q += 1
                nr += 1

            if (
                nr == 0
                or mismatch
                / max(nr, 1)
                > 0.02
            ):
                failures.append(
                    (
                        seq,
                        f"mapping_mismatch:{mismatch}/{nr}",
                    )
                )
                continue

            out[seq] = {
                "residue_map": mp,
                "start": int(start_idx),
                "end": int(end_idx),
                "backend": "anarci",
            }

        print(
            f"[ANARCI] "
            f"{min(st+len(block), len(seqs)):,}/"
            f"{len(seqs):,}",
            flush=True,
        )

    return out, failures


def _collect_unique_fold_sequences(
    core,
    args,
    folds,
):
    unique = set()

    for fold in folds:
        fold_dir = (
            Path(args.data_base_dir)
            / f"fold_{fold}"
        )

        train_seqs, _ = core.read_arrow_split(
            fold_dir / "train"
        )
        test_seqs, _ = core.read_arrow_split(
            fold_dir / "test"
        )

        unique.update(train_seqs)
        unique.update(test_seqs)

    return sorted(unique)


def _numbering_cache_candidates(args):
    """
    Search known historical paths first, then any compatible cache under
    analysis/.  This handles directory renames/cleanup without hard-coding
    one prior experiment name.
    """
    candidates = [
        Path(args.imgt_numbering_cache),
        Path(args.imgt_numbering_fallback),
        Path(args.output_dir)
        / "crossfold_numbering_cache_anarci.pkl.gz",
    ]

    analysis_root = (
        ROOT
        / "analysis"
    )

    if analysis_root.is_dir():
        for pattern in (
            "**/crossfold_numbering_cache_anarci.pkl.gz",
            "**/imgt_numbering_cache_anarci.pkl.gz",
        ):
            candidates.extend(
                sorted(
                    analysis_root.glob(
                        pattern
                    )
                )
            )

    ordered = []
    seen = set()

    for p in candidates:
        p = Path(p).expanduser().resolve()

        if p in seen:
            continue

        seen.add(p)
        ordered.append(p)

    return ordered


def ensure_numbering(
    core,
    args,
    folds,
):
    """
    Discover, validate, complete, or build the IMGT numbering cache.

    Returns
    -------
    mapping, cache_path, audit
    """
    all_unique = _collect_unique_fold_sequences(
        core,
        args,
        folds,
    )

    print(
        f"[numbering] unique sequences across requested folds: "
        f"{len(all_unique):,}",
        flush=True,
    )

    selected_path = None
    mapping = {}
    historical_failures = []
    candidate_audit = []

    # Prefer the existing cache with the greatest coverage.
    best = None

    for p in _numbering_cache_candidates(args):
        if not p.is_file():
            candidate_audit.append({
                "path": str(p),
                "status": "missing",
            })
            continue

        try:
            mp, fail = _load_numbering_payload(
                p
            )
        except Exception as e:
            candidate_audit.append({
                "path": str(p),
                "status": "malformed",
                "error": repr(e),
            })
            continue

        covered = sum(
            s in mp
            for s in all_unique
        )

        candidate_audit.append({
            "path": str(p),
            "status": "usable",
            "mapping_size": int(len(mp)),
            "requested_coverage": int(covered),
            "requested_total": int(len(all_unique)),
        })

        score = (
            int(covered),
            int(len(mp)),
        )

        if (
            best is None
            or score > best[0]
        ):
            best = (
                score,
                p,
                mp,
                fail,
            )

    if best is not None:
        _, selected_path, mapping, historical_failures = best
        print(
            f"[numbering] selected existing cache: {selected_path}",
            flush=True,
        )
    else:
        print(
            "[numbering] no existing compatible cache found.",
            flush=True,
        )

    missing = [
        s for s in all_unique
        if s not in mapping
    ]

    print(
        f"[numbering] mapped="
        f"{len(all_unique)-len(missing):,}/"
        f"{len(all_unique):,}; "
        f"missing={len(missing):,}",
        flush=True,
    )

    out_path = (
        Path(args.output_dir)
        / "crossfold_numbering_cache_anarci.pkl.gz"
    )
    out_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if missing:
        print(
            f"[numbering] building/completing {len(missing):,} "
            f"missing sequences with ANARCI/IMGT "
            f"using ncpu={args.numbering_cpus}.",
            flush=True,
        )

        new_map, new_failures = (
            _number_missing_with_anarci(
                missing,
                ncpu=args.numbering_cpus,
                chunk=args.numbering_chunk,
            )
        )

        mapping.update(
            new_map
        )
        historical_failures = list(
            historical_failures
        ) + list(
            new_failures
        )

    still_missing = [
        s for s in all_unique
        if s not in mapping
    ]

    if still_missing:
        fail_csv = (
            Path(args.output_dir)
            / "numbering_failures.csv"
        )

        pd.DataFrame(
            {
                "sequence":
                    still_missing,
                "reason":
                    "not_numbered",
            }
        ).to_csv(
            fail_csv,
            index=False,
        )

        raise RuntimeError(
            f"IMGT numbering remains unavailable for "
            f"{len(still_missing):,} unique sequences after "
            f"automatic cache discovery/completion. "
            f"See {fail_csv}"
        )

    # Always save one self-contained local cache for this benchmark.
    with gzip.open(
        out_path,
        "wb",
    ) as f:
        pickle.dump(
            {
                "mapping": mapping,
                "failures": historical_failures,
                "backend": "anarci",
                "requested_folds": list(folds),
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    # Hard compatibility audit against the low-level core.
    # Every requested sequence must be present; CDR3 may legitimately be
    # shorter/absent for some sequences, which becomes train_valid/test_valid.
    reloaded = core.load_numbering(
        out_path
    )

    if any(
        s not in reloaded
        for s in all_unique
    ):
        raise RuntimeError(
            "Local numbering cache failed round-trip coverage audit."
        )

    audit = {
        "unique_sequences":
            int(len(all_unique)),
        "source_selected":
            (
                str(selected_path)
                if selected_path is not None
                else None
            ),
        "local_cache":
            str(out_path),
        "mapping_size":
            int(len(reloaded)),
        "historical_failure_records":
            int(
                len(
                    historical_failures
                )
            ),
        "candidate_audit":
            candidate_audit,
        "auto_completed":
            bool(
                len(missing)
                > 0
            ),
        "n_auto_completed_requested":
            int(
                len(missing)
            ),
    }

    return (
        reloaded,
        out_path,
        audit,
    )


# =============================================================================
# Embedded canonical fold loader
# =============================================================================

def load_fold_data(core, args, fold, numbering):
    fold_dir = (
        Path(args.data_base_dir)
        / f"fold_{fold}"
    )

    train_seqs, y_train = core.read_arrow_split(
        fold_dir / "train"
    )
    test_seqs, y_test = core.read_arrow_split(
        fold_dir / "test"
    )

    cache_root = (
        Path(args.retained_cache_base_dir)
        / f"fold_{fold}"
        / "cache"
    )

    train_cache_path = (
        cache_root
        / "train.merged.npz"
    )
    test_cache_path = (
        cache_root
        / "test.merged.npz"
    )

    if not train_cache_path.is_file():
        raise FileNotFoundError(
            train_cache_path
        )
    if not test_cache_path.is_file():
        raise FileNotFoundError(
            test_cache_path
        )

    with np.load(train_cache_path) as z:
        needed = {
            "label",
            "embedding",
        }
        miss = needed - set(z.files)
        if miss:
            raise RuntimeError(
                f"fold{fold}: TRAIN cache missing "
                f"{sorted(miss)}; available={z.files}"
            )

        y_train_cache = np.asarray(
            z["label"],
            dtype=np.int64,
        )
        train_global = np.asarray(
            z["embedding"],
            dtype=np.float32,
        )

    with np.load(test_cache_path) as z:
        needed = {
            "label",
            "embedding",
            "logits",
        }
        miss = needed - set(z.files)
        if miss:
            raise RuntimeError(
                f"fold{fold}: TEST cache missing "
                f"{sorted(miss)}; available={z.files}"
            )

        y_test_cache = np.asarray(
            z["label"],
            dtype=np.int64,
        )
        test_global = np.asarray(
            z["embedding"],
            dtype=np.float32,
        )
        test_logits = np.asarray(
            z["logits"],
            dtype=np.float64,
        )

    if not np.array_equal(
        y_train_cache,
        y_train,
    ):
        raise RuntimeError(
            f"fold{fold}: TRAIN cache label order mismatch."
        )

    if not np.array_equal(
        y_test_cache,
        y_test,
    ):
        raise RuntimeError(
            f"fold{fold}: TEST cache label order mismatch."
        )

    if train_global.shape[0] != len(train_seqs):
        raise RuntimeError(
            f"fold{fold}: TRAIN embedding row mismatch."
        )

    if test_global.shape[0] != len(test_seqs):
        raise RuntimeError(
            f"fold{fold}: TEST embedding row mismatch."
        )

    if test_logits.shape != (
        len(test_seqs),
        NUM_CLASSES,
    ):
        raise RuntimeError(
            f"fold{fold}: TEST logits shape="
            f"{test_logits.shape}, expected "
            f"{(len(test_seqs), NUM_CLASSES)}"
        )

    missing_numbering = [
        s for s in set(
            train_seqs
            + test_seqs
        )
        if s not in numbering
    ]

    if missing_numbering:
        raise RuntimeError(
            f"fold{fold}: numbering cache misses "
            f"{len(missing_numbering)} unique sequences."
        )

    train_valid = np.asarray(
        [
            len(
                core.cdr3_positions(
                    s,
                    numbering,
                )
            )
            >= MIN_CDR3_RESIDUES
            for s in train_seqs
        ],
        dtype=bool,
    )

    test_valid = np.asarray(
        [
            len(
                core.cdr3_positions(
                    s,
                    numbering,
                )
            )
            >= MIN_CDR3_RESIDUES
            for s in test_seqs
        ],
        dtype=bool,
    )

    if (
        int(train_valid.sum())
        <= NUM_CLASSES * FROZEN_K
    ):
        raise RuntimeError(
            f"fold{fold}: too few "
            "CDR3-valid TRAIN rows."
        )

    # Frozen Pure-SFT candidate pair.
    order = np.argsort(
        -test_logits,
        axis=1,
        kind="mergesort",
    )

    c1 = order[:, 0].astype(
        np.int64
    )
    c2 = order[:, 1].astype(
        np.int64
    )
    pure_pred = c1.copy()

    truth_in_top2 = (
        (y_test == c1)
        | (y_test == c2)
    )

    pair_eval_mask = (
        test_valid
        & truth_in_top2
    )

    return {
        "fold": int(fold),
        "train_seqs": train_seqs,
        "test_seqs": test_seqs,
        "y_train": y_train,
        "y_test": y_test,
        "train_global": train_global,
        "test_global": test_global,
        "test_logits": test_logits,
        "c1": c1,
        "c2": c2,
        "pure_pred": pure_pred,
        "train_valid": train_valid,
        "test_valid": test_valid,
        "pair_eval_mask": pair_eval_mask,
        "numbering": numbering,
        "train_cache_path": train_cache_path,
        "test_cache_path": test_cache_path,
    }


# =============================================================================
# Embedded exact-sequence grouping + class banks
# =============================================================================

def build_train_groups_and_banks(fd):
    seq_to_gid = {}
    train_gid = np.empty(
        len(fd["train_seqs"]),
        dtype=np.int64,
    )

    for i, s in enumerate(
        fd["train_seqs"]
    ):
        gid = seq_to_gid.get(s)

        if gid is None:
            gid = len(seq_to_gid)
            seq_to_gid[s] = gid

        train_gid[i] = int(gid)

    test_gid = np.full(
        len(fd["test_seqs"]),
        -1,
        dtype=np.int64,
    )

    for i, s in enumerate(
        fd["test_seqs"]
    ):
        gid = seq_to_gid.get(s)
        if gid is not None:
            test_gid[i] = int(gid)

    banks = {}

    for c in range(
        NUM_CLASSES
    ):
        seen = set()
        rows = []

        cand = np.flatnonzero(
            (fd["y_train"] == c)
            & fd["train_valid"]
        )

        for i in cand:
            gid = int(
                train_gid[
                    int(i)
                ]
            )

            if gid in seen:
                continue

            seen.add(gid)
            rows.append(
                int(i)
            )

        banks[c] = np.asarray(
            rows,
            dtype=np.int64,
        )

        if len(banks[c]) <= FROZEN_K:
            raise RuntimeError(
                f"fold{fd['fold']} class {c}: "
                f"only {len(banks[c])} unique "
                "CDR3-valid memory rows."
            )

    return (
        train_gid,
        test_gid,
        banks,
    )


# =============================================================================
# Audit helpers
# =============================================================================

def dependency_audit(args):
    out = {}

    for name in (
        "rapidfuzz",
        "parasail",
        "antiberty",
    ):
        try:
            mod = __import__(name)

            out[name] = {
                "ok": True,
                "version": getattr(
                    mod,
                    "__version__",
                    "unknown",
                ),
            }

        except Exception as e:
            out[name] = {
                "ok": False,
                "error": repr(e),
            }

    out["esm2"] = {
        "ok": Path(
            args.esm_path
        ).is_dir(),
        "path": str(
            args.esm_path
        ),
    }

    out["core_script"] = {
        "ok": Path(
            args.core_script
        ).is_file(),
        "path": str(
            args.core_script
        ),
    }

    out["pretrained_esm2_cache"] = {
        # Cache reuse is advantageous, but absence is not
        # an environment failure.
        "ok": Path(
            args.generic_esm2_cache
        ).is_file(),
        "path": str(
            args.generic_esm2_cache
        ),
    }

    try:
        import anarci
        out["anarci"] = {
            "ok": True,
            "version": getattr(
                anarci,
                "__version__",
                "unknown",
            ),
            "required_only_if_numbering_cache_incomplete": True,
        }
    except Exception as e:
        out["anarci"] = {
            "ok": False,
            "error": repr(e),
            "required_only_if_numbering_cache_incomplete": True,
        }

    try:
        import antiberty

        pkg = Path(
            os.path.realpath(
                antiberty.__file__
            )
        ).parent

        model_dir = (
            pkg
            / "trained_models"
            / "AntiBERTy_md_smooth"
        )

        vocab = (
            pkg
            / "trained_models"
            / "vocab.txt"
        )

        out["antiberty_assets"] = {
            "ok": (
                model_dir.is_dir()
                and vocab.is_file()
            ),
            "package_dir": str(pkg),
            "model_dir": str(model_dir),
            "vocab": str(vocab),
        }

    except Exception as e:
        out["antiberty_assets"] = {
            "ok": False,
            "error": repr(e),
        }

    return out


def exact_workload_for_fold(fd):
    (
        train_gid,
        test_gid,
        banks,
    ) = build_train_groups_and_banks(fd)

    query_rows = np.flatnonzero(
        fd["test_valid"]
    )

    comparisons = 0
    slot_counts = []
    class_slots = Counter()

    for qrow in query_rows.tolist():
        qg = int(
            test_gid[
                int(qrow)
            ]
        )

        for c in (
            int(
                fd["c1"][
                    int(qrow)
                ]
            ),
            int(
                fd["c2"][
                    int(qrow)
                ]
            ),
        ):
            bank = banks[c]
            n = len(bank)

            if qg >= 0:
                bank_gid = (
                    train_gid[
                        bank
                    ]
                )

                n -= int(
                    np.any(
                        bank_gid == qg
                    )
                )

            comparisons += int(n)
            slot_counts.append(
                int(n)
            )
            class_slots[c] += 1

    return {
        "n_query_rows":
            int(len(query_rows)),
        "n_candidate_slots":
            int(2 * len(query_rows)),
        "pairwise_comparisons":
            int(comparisons),
        "slot_candidate_mean":
            float(
                np.mean(
                    slot_counts
                )
            ),
        "slot_candidate_min":
            int(
                np.min(
                    slot_counts
                )
            ),
        "slot_candidate_max":
            int(
                np.max(
                    slot_counts
                )
            ),
        "bank_sizes": {
            int(c):
                int(
                    len(
                        banks[c]
                    )
                )
            for c in range(
                NUM_CLASSES
            )
        },
        "class_slots": {
            int(c):
                int(
                    class_slots[c]
                )
            for c in range(
                NUM_CLASSES
            )
        },
    }


def canonical_fold_result_status(
    args,
    fold,
):
    root = Path(
        args.canonical_output_dir
    )

    candidates = [
        root
        / f"fold_{fold}"
        / "fold_summary.json",

        root
        / f"fold_{fold}"
        / "summary.json",

        root
        / f"fold_{fold}"
        / "metrics.json",
    ]

    for p in candidates:
        if p.is_file():
            return {
                "exists": True,
                "path": str(p),
            }

    return {
        "exists": False,
        "path": str(
            candidates[0]
        ),
    }


def make_microbench_pairs(
    fd,
    n_pairs,
):
    (
        train_gid,
        test_gid,
        banks,
    ) = build_train_groups_and_banks(fd)

    query_rows = np.flatnonzero(
        fd["test_valid"]
    )

    pairs = []

    for qrow in query_rows.tolist():
        qseq = fd["test_seqs"][
            int(qrow)
        ]

        qg = int(
            test_gid[
                int(qrow)
            ]
        )

        for c in (
            int(
                fd["c1"][
                    int(qrow)
                ]
            ),
            int(
                fd["c2"][
                    int(qrow)
                ]
            ),
        ):
            for j in banks[c].tolist():

                if (
                    qg >= 0
                    and int(
                        train_gid[
                            int(j)
                        ]
                    )
                    == qg
                ):
                    continue

                pairs.append(
                    (
                        qseq,
                        fd["train_seqs"][
                            int(j)
                        ],
                    )
                )

                if len(pairs) >= n_pairs:
                    return pairs

    return pairs


def microbench_classical(pairs):
    out = {}

    if not pairs:
        return {
            "levenshtein": {
                "ok": False,
                "error": "no pairs",
            },
            "blosum62": {
                "ok": False,
                "error": "no pairs",
            },
        }

    try:
        from rapidfuzz.distance import (
            Levenshtein,
        )

        t0 = time.perf_counter()
        checksum = 0

        for a, b in pairs:
            checksum += (
                Levenshtein.distance(
                    a,
                    b,
                )
            )

        dt = (
            time.perf_counter()
            - t0
        )

        out["levenshtein"] = {
            "ok": True,
            "n_pairs": len(pairs),
            "seconds": dt,
            "pairs_per_second_single_process_loop":
                len(pairs)
                / max(dt, 1e-12),
            "checksum": int(checksum),
        }

    except Exception as e:
        out["levenshtein"] = {
            "ok": False,
            "error": repr(e),
        }

    try:
        import parasail

        t0 = time.perf_counter()
        checksum = 0

        for a, b in pairs:
            checksum += int(
                parasail.sw_striped_16(
                    a,
                    b,
                    10,
                    1,
                    parasail.blosum62,
                ).score
            )

        dt = (
            time.perf_counter()
            - t0
        )

        out["blosum62"] = {
            "ok": True,
            "n_pairs": len(pairs),
            "seconds": dt,
            "pairs_per_second_single_process_loop":
                len(pairs)
                / max(dt, 1e-12),
            "checksum": int(checksum),
        }

    except Exception as e:
        out["blosum62"] = {
            "ok": False,
            "error": repr(e),
        }

    return out


def main():
    args = parse_args()
    folds = parse_folds(
        args.folds
    )

    Path(
        args.output_dir
    ).mkdir(
        parents=True,
        exist_ok=True,
    )

    deps = dependency_audit(
        args
    )

    # Pretrained ESM2 cache is optional.
    fatal_keys = (
        "rapidfuzz",
        "parasail",
        "antiberty",
        "antiberty_assets",
        "esm2",
        "core_script",
    )

    bad = {
        k: deps[k]
        for k in fatal_keys
        if not deps[k].get(
            "ok",
            False,
        )
    }

    if bad:
        print(
            json.dumps(
                deps,
                indent=2,
            )
        )
        raise RuntimeError(
            "Preflight dependency/artifact failures:\n"
            + json.dumps(
                bad,
                indent=2,
            )
        )

    core = load_module(
        args.core_script,
        "_bcell_cdr3_core_v12",
    )
    validate_core_api(
        core
    )

    numbering, numbering_path, numbering_audit = ensure_numbering(
        core,
        args,
        folds,
    )

    print("=" * 132)
    print("B-CELL §3.3 RETRIEVAL STRATEGY — STANDALONE PREFLIGHT")
    print("=" * 132)
    print("Canonical source : EMBEDDED FROZEN PROTOCOL")
    print(f"Core source      : {Path(args.core_script).resolve()}")
    print(f"IMGT numbering   : {numbering_path}")
    print("Candidate pair   : frozen Pure-SFT top1/top2")
    print("Common consumer  : K=8/class + CDR3-PCLF + M=12 + alpha=3")
    print("Fixed baselines  : full-sequence Lev/BLOSUM62/ESM2/AntiBERTy")
    print("RetriAntibody    : task-adapted ESM2 CDR3-restricted cosine")
    print("Memory           : same-fold TRAIN only")
    print("Exact duplicates : exact full-sequence query group excluded")
    print("TEST tuning      : NONE")
    print("-" * 132)

    rows = []
    all_lengths = []
    total_comparisons = 0
    canonical_results = []

    fold0_fd = None

    for fold in folds:

        fd = load_fold_data(
            core,
            args,
            fold,
            numbering,
        )

        if fold0_fd is None:
            fold0_fd = fd

        w = exact_workload_for_fold(
            fd
        )

        total_comparisons += (
            w[
                "pairwise_comparisons"
            ]
        )

        lengths = [
            len(s)
            for s in (
                fd["train_seqs"]
                + fd["test_seqs"]
            )
        ]

        all_lengths.extend(
            lengths
        )

        status = (
            canonical_fold_result_status(
                args,
                fold,
            )
        )
        canonical_results.append(
            {
                "fold": fold,
                **status,
            }
        )

        row = {
            "fold": fold,
            "n_train":
                len(
                    fd["train_seqs"]
                ),
            "n_test":
                len(
                    fd["test_seqs"]
                ),
            "train_cdr3_valid":
                int(
                    fd[
                        "train_valid"
                    ].sum()
                ),
            "test_cdr3_valid":
                int(
                    fd[
                        "test_valid"
                    ].sum()
                ),
            "truth_in_top2_and_valid":
                int(
                    fd[
                        "pair_eval_mask"
                    ].sum()
                ),
            "n_query_rows":
                w[
                    "n_query_rows"
                ],
            "n_candidate_slots":
                w[
                    "n_candidate_slots"
                ],
            "pairwise_comparisons_per_fullseq_method":
                w[
                    "pairwise_comparisons"
                ],
            "slot_candidate_mean":
                w[
                    "slot_candidate_mean"
                ],
            "slot_candidate_min":
                w[
                    "slot_candidate_min"
                ],
            "slot_candidate_max":
                w[
                    "slot_candidate_max"
                ],
            "bank_sizes_json":
                json.dumps(
                    w[
                        "bank_sizes"
                    ]
                ),
            "canonical_result_exists":
                bool(
                    status[
                        "exists"
                    ]
                ),
        }

        rows.append(
            row
        )

        print(
            f"fold {fold}: "
            f"train/test="
            f"{len(fd['train_seqs']):,}/"
            f"{len(fd['test_seqs']):,} | "
            f"CDR3-valid test="
            f"{int(fd['test_valid'].sum()):,} | "
            f"pair-eval="
            f"{int(fd['pair_eval_mask'].sum()):,} | "
            f"candidate/slot="
            f"{w['slot_candidate_mean']:.1f} "
            f"[{w['slot_candidate_min']},"
            f"{w['slot_candidate_max']}] | "
            f"exact comparisons/method="
            f"{w['pairwise_comparisons']:,} | "
            f"canonical-result="
            f"{'YES' if status['exists'] else 'NO'}"
        )

    df = pd.DataFrame(
        rows
    )

    df.to_csv(
        Path(args.output_dir)
        / "fold_workload_audit.csv",
        index=False,
    )

    pd.DataFrame(
        canonical_results
    ).to_csv(
        Path(args.output_dir)
        / "canonical_result_status.csv",
        index=False,
    )

    lens = np.asarray(
        all_lengths,
        dtype=np.int64,
    )

    print("-" * 132)
    print(
        "Sequence lengths: "
        f"min/median/mean/max="
        f"{lens.min()}/"
        f"{np.median(lens):.1f}/"
        f"{lens.mean():.1f}/"
        f"{lens.max()}"
    )

    print(
        "Exact pairwise workload / "
        "classical full-sequence method: "
        f"{total_comparisons:,}"
    )

    print(
        "Existing pretrained ESM2 cache: "
        f"{'YES' if Path(args.generic_esm2_cache).is_file() else 'NO'}"
    )

    print("-" * 132)

    pairs = make_microbench_pairs(
        fold0_fd,
        int(
            args.microbench_pairs
        ),
    )

    bench = microbench_classical(
        pairs
    )

    for name in (
        "levenshtein",
        "blosum62",
    ):
        b = bench[name]

        if b.get(
            "ok",
            False,
        ):
            pps = float(
                b[
                    "pairs_per_second_single_process_loop"
                ]
            )

            hours = (
                total_comparisons
                / max(
                    pps,
                    1e-12,
                )
                / 3600.0
            )

            b[
                "estimated_naive_hours_all_requested_folds"
            ] = float(
                hours
            )

            print(
                f"{name:12s} probe: "
                f"{pps:,.1f} pairs/s | "
                f"naive 1-process="
                f"{hours:.2f} h"
            )

    manifest = {
        "experiment":
            "bcell_retrieval_strategy_final_preflight",
        "standalone":
            True,
        "historical_confirmation_script_required":
            False,
        "folds":
            folds,
        "protocol": {
            "num_classes":
                NUM_CLASSES,
            "candidate_pair":
                "frozen Pure-SFT top1/top2",
            "retrieval_memory":
                "same-fold TRAIN only",
            "memory_eligibility":
                "CDR3-valid sequences",
            "exact_sequence_group_excluded":
                True,
            "k_per_candidate_class":
                FROZEN_K,
            "total_support_budget_per_query":
                2 * FROZEN_K,
            "field_M":
                FROZEN_M,
            "alpha":
                FROZEN_ALPHA,
            "test_dependent_tuning":
                False,
            "fixed_baselines": {
                "levenshtein":
                    "full antibody sequence",
                "blosum62":
                    "full antibody sequence; exact Smith-Waterman",
                "esm2":
                    "pretrained ESM2-650M full-sequence cosine",
                "antiberty":
                    "pretrained AntiBERTy full-sequence cosine",
            },
            "retriantibody":
                "task-adapted ESM2 CDR3-restricted cosine",
        },
        "core_source":
            str(
                Path(
                    args.core_script
                ).resolve()
            ),
        "numbering":
            str(
                numbering_path
            ),
        "numbering_audit":
            numbering_audit,
        "total_exact_pairwise_comparisons_per_classical_method":
            int(
                total_comparisons
            ),
        "sequence_length": {
            "min":
                int(
                    lens.min()
                ),
            "median":
                float(
                    np.median(
                        lens
                    )
                ),
            "mean":
                float(
                    lens.mean()
                ),
            "max":
                int(
                    lens.max()
                ),
        },
        "dependencies":
            deps,
        "microbenchmark":
            bench,
    }

    (
        Path(args.output_dir)
        / "preflight_manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("-" * 132)
    print("DEPENDENCIES")

    for k, v in deps.items():
        required = (
            k
            not in {
                "pretrained_esm2_cache",
                "anarci",
            }
        )

        state = (
            "PASS"
            if v.get(
                "ok",
                False,
            )
            else (
                "CONDITIONAL-MISSING"
                if k == "anarci"
                else (
                    "OPTIONAL-MISSING"
                    if not required
                    else "FAIL"
                )
            )
        )

        print(
            f"{k:24s}: "
            f"{state} | {v}"
        )

    print("=" * 132)
    print("PREFLIGHT PASS")
    print(
        "Next: build exact full-sequence retrieval caches "
        "for Lev/BLOSUM62/ESM2/AntiBERTy and reuse/recompute "
        "RetriAntibody CDR3 retrieval under the same frozen consumer."
    )
    print("=" * 132)


if __name__ == "__main__":
    main()
