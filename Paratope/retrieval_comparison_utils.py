#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Utilities for the paratope retrieval-strategy comparison.

Provides raw-data provenance resolution and sequence-similarity utilities
used to construct the four generic retrieval controls:

    Levenshtein
    BLOSUM62
    pretrained ESM2 cosine
    AntiBERTy cosine

The final retrieval-replacement experiment is implemented in
run_retrieval_comparison.py.
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata as importlib_metadata
import json
import os
import re
from collections import defaultdict, Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import Dataset, DatasetDict, load_from_disk
from transformers import AutoModel, AutoTokenizer, BertTokenizer


ROOT = Path("/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM")
RAW_DEFAULT = Path("/HARD-DATA/GPJ/Datas/AIR_dataset/Paratope.germline.jsonl")
SFT_ROOT_DEFAULT = ROOT / "QAs" / "stage2_sft_paratope_10holdout_seed888_clean"
OUTPUT_ROOT_DEFAULT = ROOT / "QAs" / "stage2_icl_paratope_retrieval_strategy_final"
ANALYSIS_ROOT_DEFAULT = ROOT / "analysis" / "paratope_retrieval_strategy_prepare_final"
SFT_MODEL_ROOT_DEFAULT = ROOT / "trained_models" / "SFT" / "sft_paratope_clean_seed888"

QWEN_DEFAULT = Path("/HARD-DATA/GPJ/LLMModels/models/Qwen/Qwen3-0.6B")
ESM_DEFAULT = Path("/HARD-DATA/GPJ/LLMModels/models/facebook/esm2_t33_650M_UR50D")
MLP_DEFAULT = Path(
    "/HARD-DATA/GPJ/AIDD_4_immune/ImuneLLM_V1/"
    "trained_models/Pretrain/pretrained717/stage1_projector_weights.pt"
)

METHODS = ("levenshtein", "blosum62", "esm2", "antiberty", "retriantibody")
K = 3
PRESELECT_N = 64
HOOK_TOKEN = "<|reserved_special_token_70|>"


def parse_args():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Prepare Paratope Section 3.3 five-retriever ICL datasets.",
    )
    p.add_argument("--stage", choices=["preflight", "prepare", "all"], default="preflight")
    p.add_argument("--fold_idx", type=int, default=-1, help="-1 = all folds")
    p.add_argument("--raw_jsonl", type=Path, default=RAW_DEFAULT)
    p.add_argument("--sft_root", type=Path, default=SFT_ROOT_DEFAULT)
    p.add_argument("--output_root", type=Path, default=OUTPUT_ROOT_DEFAULT)
    p.add_argument("--analysis_root", type=Path, default=ANALYSIS_ROOT_DEFAULT)
    p.add_argument("--model_base_dir", type=Path, default=SFT_MODEL_ROOT_DEFAULT)
    p.add_argument("--scripts_dir", type=Path, default=Path(__file__).resolve().parent)

    p.add_argument("--qwen_path", type=Path, default=QWEN_DEFAULT)
    p.add_argument("--esm_path", type=Path, default=ESM_DEFAULT)
    p.add_argument("--mlp_ckpt", type=Path, default=MLP_DEFAULT)

    p.add_argument("--device", default="cuda:0")
    p.add_argument("--esm_batch_size", type=int, default=32)
    p.add_argument("--antiberty_batch_size", type=int, default=128)
    p.add_argument("--canonical_embed_batch_size", type=int, default=256)
    p.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--lora_r", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--retrieval_space", choices=["esm", "projector"], default="esm")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def norm_seq(x: Any) -> str:
    return "".join(str(x).strip().upper().split())


def to_labels(x: Any) -> List[int]:
    if isinstance(x, str):
        s = x.strip()
        if s and all(c in "01" for c in s):
            return [int(c) for c in s]
        try:
            x = json.loads(s)
        except Exception:
            pass
    return [int(v) for v in x]


def label_string(x: Sequence[int]) -> str:
    return "".join(str(int(v)) for v in x)


def dump_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)

    def cv(v):
        if isinstance(v, Path):
            return str(v)
        if isinstance(v, dict):
            return {str(k): cv(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [cv(x) for x in v]
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.integer):
            return int(v)
        if isinstance(v, np.floating):
            return float(v)
        return v

    path.write_text(
        json.dumps(cv(obj), indent=2, ensure_ascii=False, allow_nan=True),
        encoding="utf-8",
    )


# =============================================================================
# Raw source and label-free processed-row -> parent mapping
# =============================================================================

def _cluster_cdr_starts_into_three_ordinals(starts):
    """
    Map one or more annotation variants on the SAME full sequence to
    biological CDR ordinal 1/2/3 using sequence position only.

    Normally there are exactly three starts.  Rarely, an identical full
    sequence occurs more than once in the raw source with slightly different
    CDR boundary annotations (e.g. starts [21,23,46,48,89,95]).  In that case
    we split the ordered start positions at the two largest inter-start gaps:

        [21,23] | [46,48] | [89,95]
           CDR1      CDR2      CDR3

    This uses no residue target labels and preserves both annotation variants.
    """
    starts = sorted({int(x) for x in starts})
    if len(starts) < 3:
        raise RuntimeError(
            f"Need at least 3 distinct CDR starts to define CDR1/2/3; got {starts}"
        )

    if len(starts) == 3:
        return {start: rank + 1 for rank, start in enumerate(starts)}, {
            "n_distinct_starts": 3,
            "separator_gaps": [],
            "clusters": [[starts[0]], [starts[1]], [starts[2]]],
            "has_annotation_variants": False,
        }

    gaps = [
        (starts[i + 1] - starts[i], i)
        for i in range(len(starts) - 1)
    ]
    # Deterministic: larger gap first, earlier boundary first on ties.
    split_after = sorted(
        gaps,
        key=lambda x: (-x[0], x[1]),
    )[:2]
    boundaries = sorted(i for _, i in split_after)

    b0, b1 = boundaries
    clusters = [
        starts[: b0 + 1],
        starts[b0 + 1 : b1 + 1],
        starts[b1 + 1 :],
    ]
    if any(len(c) == 0 for c in clusters):
        raise RuntimeError(
            f"Failed to form three non-empty CDR-start clusters from {starts}"
        )

    mapping = {}
    for ordinal, cluster in enumerate(clusters, start=1):
        for start in cluster:
            mapping[start] = ordinal

    return mapping, {
        "n_distinct_starts": len(starts),
        "separator_gaps": [int(g) for g, _ in sorted(split_after, reverse=True)],
        "clusters": clusters,
        "has_annotation_variants": True,
    }


def load_raw(path: Path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            full = norm_seq(r["sequence"])
            cdr = norm_seq(r["cdrs"])
            lab = to_labels(r["label"])

            starts = []
            pos = full.find(cdr)
            while pos >= 0:
                starts.append(pos)
                pos = full.find(cdr, pos + 1)

            if len(starts) != 1:
                raise RuntimeError(
                    f"raw row {i}: CDR must occur exactly once in parent full sequence; "
                    f"occurrences={starts}, cdr={cdr}"
                )
            if len(cdr) != len(lab):
                raise RuntimeError(f"raw row {i}: CDR/label length mismatch")

            rows.append({
                "raw_index": i,
                "full_sequence": full,
                "cdr_sequence": cdr,
                "label": tuple(lab),
                "cdr_start": int(starts[0]),
            })

    # Derive CDR1/2/3 from position only.  Identical full sequences may occur
    # with alternative CDR boundary annotations, so >3 distinct starts are
    # explicitly supported rather than treated as a data error.
    starts_by_full = defaultdict(set)
    for r in rows:
        starts_by_full[r["full_sequence"]].add(r["cdr_start"])

    ordinal_map = {}
    annotation_audit = {}
    for fs, starts in starts_by_full.items():
        mapping, audit = _cluster_cdr_starts_into_three_ordinals(starts)
        ordinal_map[fs] = mapping
        annotation_audit[fs] = audit

    for r in rows:
        r["cdr_ordinal"] = int(
            ordinal_map[r["full_sequence"]][r["cdr_start"]]
        )

    # Attach compact global audit to every returned list through a function
    # attribute; callers that do not need it remain unchanged.
    load_raw.last_annotation_audit = annotation_audit
    return rows


def build_raw_indices(raw):
    by_cdr = defaultdict(set)
    by_full = defaultdict(list)
    for r in raw:
        by_cdr[r["cdr_sequence"]].add(r["full_sequence"])
        by_full[r["full_sequence"]].append(r["raw_index"])
    return by_cdr, by_full


def processed_cdr(item):
    # IMPORTANT: parent identity resolution must not inspect target labels.
    for key in ("cdr_sequence", "cdrs"):
        if key in item and item[key] is not None:
            s = norm_seq(item[key])
            if s:
                return s
    if "sequence" not in item:
        raise RuntimeError(
            f"Processed row has no CDR sequence field: {sorted(item.keys())}"
        )
    s = norm_seq(item["sequence"])
    if not s:
        raise RuntimeError("Processed CDR sequence is empty")
    return s


def explicit_full_sequence(item):
    for key in (
        "full_sequence", "full_seq", "parent_sequence",
        "antibody_sequence", "chain_sequence",
    ):
        if key in item and item[key] is not None:
            s = norm_seq(item[key])
            if s:
                return s
    return None


def _try_int_like(value):
    """
    Parse an integer provenance value conservatively.
    Accepts:
      123
      "123"
      123.0
    Rejects arbitrary strings here; suffix parsing is separate.
    """
    if value is None:
        return None

    if isinstance(value, (int, np.integer)):
        return int(value)

    if isinstance(value, (float, np.floating)):
        if np.isfinite(value) and float(value).is_integer():
            return int(value)
        return None

    s = str(value).strip()
    if re.fullmatch(r"[+-]?\d+", s):
        try:
            return int(s)
        except Exception:
            return None
    return None


def _numeric_suffix(value):
    """
    Parse stable IDs such as:
        paratope_000731 -> 731
        sample-42       -> 42

    The candidate is NEVER trusted blindly; resolve_without_label() validates
    that raw[candidate].cdr_sequence exactly equals the processed CDR.
    """
    if value is None:
        return None
    s = str(value).strip()
    m = re.search(r"(\d+)$", s)
    if m is None:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None


def load_manifest_rows(fold_dir: Path, split_name: str, ds):
    """
    Return one manifest dictionary per dataset row.

    Preferred alignment:
      sample_id exact join.

    Fallback:
      within-split row order, but only when row counts are identical.

    This uses provenance metadata only; labels are never consulted.
    """
    manifest_path = Path(fold_dir) / "split_manifest.csv"
    empty = [{} for _ in range(len(ds))]

    if not manifest_path.is_file():
        return empty, {
            "available": False,
            "path": str(manifest_path),
            "alignment": "none",
            "columns": [],
        }

    mf = pd.read_csv(manifest_path)

    if "split" in mf.columns:
        part = mf[mf["split"].astype(str) == str(split_name)].copy()
    else:
        # Some historical manifests may be split-specific already.
        part = mf.copy()

    part = part.reset_index(drop=True)

    # Exact sample_id join is strongest.
    if (
        "sample_id" in part.columns
        and "sample_id" in ds.column_names
    ):
        ids_ds = [str(x) for x in ds["sample_id"]]
        ids_mf = part["sample_id"].astype(str).tolist()

        if len(ids_mf) == len(set(ids_mf)):
            mp = {
                sid: row
                for sid, row in zip(
                    ids_mf,
                    part.to_dict(orient="records"),
                )
            }
            if all(sid in mp for sid in ids_ds):
                rows = [mp[sid] for sid in ids_ds]
                return rows, {
                    "available": True,
                    "path": str(manifest_path),
                    "alignment": "sample_id",
                    "columns": list(part.columns),
                }

    # Historical generator writes manifest in exactly TRAIN then TEST dataset
    # order. Row-order fallback is therefore legitimate when counts match.
    if len(part) == len(ds):
        return part.to_dict(orient="records"), {
            "available": True,
            "path": str(manifest_path),
            "alignment": "within_split_row_order",
            "columns": list(part.columns),
        }

    return empty, {
        "available": True,
        "path": str(manifest_path),
        "alignment": "unresolved",
        "columns": list(part.columns),
        "manifest_split_rows": int(len(part)),
        "dataset_rows": int(len(ds)),
    }


def provenance_candidates(item, manifest_row, n_raw):
    """
    Produce ordered (raw_index_candidate, source) pairs.

    Every candidate is later checked against the processed CDR sequence.
    Therefore an ID convention can never silently assign the wrong raw row.
    """
    out = []
    seen = set()

    def add(value, source, suffix=False):
        rid = _numeric_suffix(value) if suffix else _try_int_like(value)
        if rid is None:
            return
        rid = int(rid)
        if not (0 <= rid < n_raw):
            return
        key = (rid, source)
        if key in seen:
            return
        seen.add(key)
        out.append((rid, source))

    # Strongest: explicit row-index-like provenance from processed dataset.
    for key in (
        "raw_index",
        "source_index",
        "original_index",
        "orig_index",
        "original_id",
        "seq_index",
    ):
        if key in item:
            add(item.get(key), f"dataset:{key}")

    # Next: same fields recovered from split_manifest.csv.
    if manifest_row:
        for key in (
            "raw_index",
            "source_index",
            "original_index",
            "orig_index",
            "original_id",
            "seq_index",
        ):
            if key in manifest_row:
                add(manifest_row.get(key), f"manifest:{key}")

    # Finally parse numeric suffixes of stable IDs. Still validated by CDR.
    for key in ("sample_id", "query_id", "id"):
        if key in item:
            add(item.get(key), f"dataset:{key}:suffix", suffix=True)

    if manifest_row:
        for key in ("sample_id", "query_id", "id"):
            if key in manifest_row:
                add(
                    manifest_row.get(key),
                    f"manifest:{key}:suffix",
                    suffix=True,
                )

    return out


def resolve_without_label(item, raw, by_cdr, manifest_row=None):
    """
    Resolve parent WITHOUT inspecting the query target label.

    Resolution hierarchy:
      1) explicit full sequence in processed row;
      2) validated provenance indices from dataset/manifest/stable-ID suffix;
      3) unique CDR-sequence -> parent mapping.

    Returns:
        full_sequence, cdr_ordinal, source_raw_index, resolution_method
    """
    cdr = processed_cdr(item)

    # --------------------------------------------------------------
    # 1. Explicit full sequence
    # --------------------------------------------------------------
    fs = explicit_full_sequence(item)
    if fs is not None:
        if cdr not in fs:
            raise RuntimeError(
                "Explicit full_sequence does not contain processed CDR"
            )
        matches = [
            r for r in raw
            if r["full_sequence"] == fs
            and r["cdr_sequence"] == cdr
        ]
        ords = {int(r["cdr_ordinal"]) for r in matches}
        if len(ords) != 1 or not matches:
            raise RuntimeError(
                "Cannot determine a unique CDR ordinal from explicit full sequence"
            )
        rid = min(int(r["raw_index"]) for r in matches)
        return (
            fs,
            int(next(iter(ords))),
            rid,
            "explicit_full_sequence",
        )

    # --------------------------------------------------------------
    # 2. Stable provenance candidates, each biologically validated
    # --------------------------------------------------------------
    cand = provenance_candidates(
        item=item,
        manifest_row=manifest_row or {},
        n_raw=len(raw),
    )

    valid = []
    for rid, source in cand:
        rr = raw[int(rid)]
        if rr["cdr_sequence"] == cdr:
            valid.append((int(rid), source))

    if valid:
        # If several metadata fields resolve the row, they must be mutually
        # compatible at the biological parent+ordinal level.
        signatures = {
            (
                raw[rid]["full_sequence"],
                int(raw[rid]["cdr_ordinal"]),
            )
            for rid, _ in valid
        }
        if len(signatures) != 1:
            raise RuntimeError(
                "Conflicting label-free provenance fields resolve this processed "
                "row to different biological parents/CDR ordinals.\n"
                f"CDR={cdr!r}\n"
                f"valid_candidates={valid}\n"
                f"signatures={list(signatures)}\n"
                f"dataset_keys={sorted(item.keys())}\n"
                f"manifest_row={manifest_row}"
            )

        rid, source = valid[0]
        rr = raw[rid]
        return (
            rr["full_sequence"],
            int(rr["cdr_ordinal"]),
            int(rr["raw_index"]),
            f"validated_provenance:{source}",
        )

    # --------------------------------------------------------------
    # 3. Sequence-only unique mapping
    # --------------------------------------------------------------
    fulls = sorted(by_cdr.get(cdr, set()))
    if len(fulls) == 1:
        fs = fulls[0]
        matches = [
            r for r in raw
            if r["full_sequence"] == fs
            and r["cdr_sequence"] == cdr
        ]
        ords = {int(r["cdr_ordinal"]) for r in matches}
        if len(ords) != 1 or not matches:
            raise RuntimeError("Unique parent but ambiguous CDR ordinal")
        rid = min(int(r["raw_index"]) for r in matches)
        return (
            fs,
            int(next(iter(ords))),
            rid,
            "unique_cdr_sequence",
        )

    # --------------------------------------------------------------
    # Hard fail with actionable schema diagnostics.
    # --------------------------------------------------------------
    exposed = {}
    for key in (
        "sample_id", "query_id", "id",
        "original_id", "seq_index",
        "raw_index", "source_index",
        "original_index", "orig_index",
        "full_sequence",
    ):
        if key in item:
            exposed[key] = item.get(key)

    raise RuntimeError(
        "LABEL-FREE provenance resolution failed.\n"
        f"CDR={cdr!r}\n"
        f"candidate_parent_count={len(fulls)}\n"
        f"candidate_provenance_indices={cand}\n"
        f"processed_provenance_fields={exposed}\n"
        f"manifest_row={manifest_row}\n"
        "No query target label was inspected. "
        "If this ever fails, the printed fields are sufficient to add an "
        "explicit provenance convention rather than guessing."
    )


def resolve_split(ds, raw, by_cdr, fold, split_name, fold_dir):
    out = []
    methods = Counter()

    manifest_rows, manifest_audit = load_manifest_rows(
        Path(fold_dir),
        split_name,
        ds,
    )

    if len(manifest_rows) != len(ds):
        raise RuntimeError(
            f"fold {fold} {split_name}: manifest row count mismatch "
            f"{len(manifest_rows)} != {len(ds)}"
        )

    for i in range(len(ds)):
        item = ds[i]
        manifest_row = manifest_rows[i]

        fs, ordinal, source_raw_index, how = resolve_without_label(
            item,
            raw,
            by_cdr,
            manifest_row=manifest_row,
        )

        cdr = processed_cdr(item)
        methods[how] += 1

        out.append({
            "row": i,
            "sample_id": item.get(
                "sample_id",
                item.get("original_id", f"{split_name}_{i}")
            ),
            "source_raw_index": int(source_raw_index),
            "full_sequence": fs,
            "cdr_sequence": cdr,
            "cdr_ordinal": int(ordinal),
            "label": to_labels(item["label"]),
        })

    return out, methods, manifest_audit


# =============================================================================
# Global full-sequence similarity matrices
# =============================================================================

def locate_antiberty_assets():
    import antiberty
    package_dir = Path(os.path.realpath(antiberty.__file__)).parent
    trained = package_dir / "trained_models"
    model_dir = trained / "AntiBERTy_md_smooth"
    vocab = trained / "vocab.txt"
    if not model_dir.is_dir() or not vocab.is_file():
        raise FileNotFoundError(f"AntiBERTy assets missing: {model_dir}, {vocab}")
    return package_dir, model_dir, vocab


@torch.inference_mode()
def embed_esm2_fullseq(seqs, model_path: Path, device, batch_size):
    tok = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModel.from_pretrained(str(model_path))
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad = False

    out = []
    for start in range(0, len(seqs), batch_size):
        batch = seqs[start:start + batch_size]
        enc = tok(batch, padding=True, truncation=False, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        h = model(**enc, return_dict=True).last_hidden_state
        for b, s in enumerate(batch):
            valid = int(enc["attention_mask"][b].sum().item())
            if valid != len(s) + 2:
                raise RuntimeError(
                    f"ESM2 token/residue mismatch: len={len(s)}, valid={valid}"
                )
            v = h[b, 1:1 + len(s)].float().mean(dim=0)
            v = F.normalize(v, p=2, dim=0)
            out.append(v.cpu().numpy().astype(np.float32, copy=False))
        print(f"[ESM2 fullseq] {min(start+batch_size,len(seqs))}/{len(seqs)}")

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.stack(out)


@torch.inference_mode()
def embed_antiberty_fullseq(seqs, device, batch_size, use_bf16):
    _, model_dir, vocab = locate_antiberty_assets()
    tok = BertTokenizer(vocab_file=str(vocab), do_lower_case=False)
    model = AutoModel.from_pretrained(str(model_dir), local_files_only=True)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad = False

    out = []
    for start in range(0, len(seqs), batch_size):
        batch = seqs[start:start + batch_size]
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
            enabled=(use_bf16 and device.type == "cuda"),
        ):
            h = model(input_ids=ids, attention_mask=mask).last_hidden_state

        for b, s in enumerate(batch):
            valid = int(mask[b].sum().item())
            if valid != len(s) + 2:
                raise RuntimeError(
                    f"AntiBERTy token/residue mismatch: len={len(s)}, valid={valid}"
                )
            v = h[b, 1:1 + len(s)].float().mean(dim=0)
            v = F.normalize(v, p=2, dim=0)
            out.append(v.cpu().numpy().astype(np.float32, copy=False))
        print(f"[AntiBERTy fullseq] {min(start+batch_size,len(seqs))}/{len(seqs)}")

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.stack(out)


def build_global_similarity(args, raw):
    args.analysis_root.mkdir(parents=True, exist_ok=True)
    cache = args.analysis_root / "global_fullseq_similarity.npz"
    seq_path = args.analysis_root / "global_full_sequences.json"

    fulls = sorted({r["full_sequence"] for r in raw})
    if cache.exists() and seq_path.exists() and not args.overwrite:
        saved = json.loads(seq_path.read_text())
        if saved != fulls:
            raise RuntimeError("Global full-sequence cache sequence order mismatch")
        z = np.load(cache)
        return fulls, {m: z[m].astype(np.float32) for m in ("levenshtein", "blosum62", "esm2", "antiberty")}

    n = len(fulls)
    print(f"\nBuilding global full-sequence similarities over {n} unique sequences...")

    # Levenshtein
    from rapidfuzz.distance import Levenshtein
    lev = np.eye(n, dtype=np.float32)
    for i in range(n):
        for j in range(i, n):
            d = Levenshtein.distance(fulls[i], fulls[j])
            s = 1.0 - d / max(len(fulls[i]), len(fulls[j]))
            lev[i, j] = lev[j, i] = float(s)
        if (i + 1) % 50 == 0 or i + 1 == n:
            print(f"[Levenshtein matrix] {i+1}/{n}")

    # BLOSUM62 exact Smith-Waterman
    import parasail
    blo = np.eye(n, dtype=np.float32)
    for i in range(n):
        for j in range(i, n):
            score = parasail.sw_striped_16(
                fulls[i], fulls[j], 10, 1, parasail.blosum62
            ).score
            s = float(score) / max(len(fulls[i]), len(fulls[j]))
            blo[i, j] = blo[j, i] = s
        if (i + 1) % 25 == 0 or i + 1 == n:
            print(f"[BLOSUM62 matrix] {i+1}/{n}")

    device = torch.device(args.device)
    esm_emb = embed_esm2_fullseq(
        fulls, args.esm_path, device, args.esm_batch_size
    )
    esm = esm_emb @ esm_emb.T

    use_bf16 = (
        args.precision == "bf16"
        and device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    )
    anti_emb = embed_antiberty_fullseq(
        fulls, device, args.antiberty_batch_size, use_bf16
    )
    anti = anti_emb @ anti_emb.T

    np.savez_compressed(
        cache,
        levenshtein=lev.astype(np.float32),
        blosum62=blo.astype(np.float32),
        esm2=esm.astype(np.float32),
        antiberty=anti.astype(np.float32),
    )
    seq_path.write_text(json.dumps(fulls), encoding="utf-8")
    return fulls, {
        "levenshtein": lev,
        "blosum62": blo,
        "esm2": esm.astype(np.float32),
        "antiberty": anti.astype(np.float32),
    }


# =============================================================================
# Common ICL record schema
# =============================================================================

def build_question(demo_labels):
    lines = ["Task: Paratope Labeling", ""]
    for i, lab in enumerate(demo_labels, 1):
        lines.extend([
            f"Example {i}",
            f"CDR Sequence: {HOOK_TOKEN}",
            "Labels: " + label_string(lab),
            "",
        ])
    lines.extend(["Target", f"CDR Sequence: {HOOK_TOKEN}", "Labels:", ""])
    return "\n".join(lines)


def make_record(
    qmeta,
    qitem,
    demo_rows,
    demo_scores,
    train_ds,
    method,
    split_name,
):
    # demo_rows and scores are best -> worst. Prompt is worst -> best.
    demo_rows = list(reversed([int(x) for x in demo_rows]))
    demo_scores = list(reversed([float(x) for x in demo_scores]))

    demo_sequences = [norm_seq(train_ds[i]["sequence"]) for i in demo_rows]
    demo_labels = [to_labels(train_ds[i]["label"]) for i in demo_rows]
    demo_ids = [
        train_ds[i].get("sample_id", train_ds[i].get("original_id", i))
        for i in demo_rows
    ]

    qseq = norm_seq(qitem["sequence"])
    qlab = to_labels(qitem["label"])

    return {
        "sample_id": qitem.get("sample_id", qitem.get("original_id", qmeta["row"])),
        "sequence": qseq,
        "label": qlab,
        "query_id": qitem.get("sample_id", qitem.get("original_id", qmeta["row"])),
        "query_sequence": qseq,
        "demo_ids": demo_ids,
        "demo_sequences": demo_sequences,
        "demo_labels": demo_labels,
        "demo_scores": demo_scores,
        "demo_retrieval_ranks": [3, 2, 1],
        "hook_sequences": demo_sequences + [qseq],
        "question": build_question(demo_labels),
        "answer": label_string(qlab),
        "num_demos": K,
        "split_role": str(split_name),
        "retriever": method,
        "query_parent_full_sequence": qmeta["full_sequence"],
        "query_cdr_ordinal": int(qmeta["cdr_ordinal"]),
        "demo_parent_full_sequences": [],
    }


# =============================================================================
# Fixed full-sequence baseline retrieval
# =============================================================================

def build_train_parent_representatives(train_meta):
    """
    (cdr_ordinal, full_sequence) -> ONE deterministic TRAIN CDR row.

    An identical full sequence can occur in the raw source with alternative
    CDR boundary annotations.  Those annotation variants are not an error.
    Because fixed baselines rank PARENT full sequences, a parent must appear
    only once in Top-K.  We therefore choose one TRAIN-only demonstration
    deterministically, independent of the query and independent of labels:

        smallest source_raw_index, then smallest fold TRAIN row.

    The number of available annotation variants is retained for auditing.
    """
    buckets = defaultdict(list)
    for x in train_meta:
        buckets[(x["cdr_ordinal"], x["full_sequence"])].append(x)

    reps = {}
    variant_counts = {}
    for key, rows in buckets.items():
        reps[key] = min(
            rows,
            key=lambda x: (
                int(x.get("source_raw_index", 10**12)),
                int(x["row"]),
            ),
        )
        variant_counts[key] = len({
            (x["cdr_sequence"], int(x.get("source_raw_index", -1)))
            for x in rows
        })

    build_train_parent_representatives.last_variant_counts = variant_counts
    return reps


def retrieve_fixed(
    qmeta,
    train_meta,
    reps,
    full_to_idx,
    score_matrix,
):
    qfs = qmeta["full_sequence"]
    qord = qmeta["cdr_ordinal"]
    qcdr = qmeta["cdr_sequence"]
    qi = full_to_idx[qfs]

    candidates = []
    for (ord_, fs), x in reps.items():
        if int(ord_) != int(qord):
            continue
        if fs == qfs:  # common same-parent exclusion
            continue
        if x["cdr_sequence"] == qcdr:  # exact query CDR exclusion
            continue
        candidates.append(x)

    if len(candidates) < K:
        raise RuntimeError(
            f"Only {len(candidates)} admissible fixed-retrieval candidates"
        )

    # Deterministic: score descending, then TRAIN row index ascending.
    ranked = sorted(
        candidates,
        key=lambda x: (
            -float(score_matrix[qi, full_to_idx[x["full_sequence"]]]),
            int(x["row"]),
        ),
    )
    top = ranked[:K]
    rows = [x["row"] for x in top]
    scores = [
        float(score_matrix[qi, full_to_idx[x["full_sequence"]]])
        for x in top
    ]
    parents = [x["full_sequence"] for x in top]
    return rows, scores, parents, len(candidates)


# =============================================================================
# RetriAntibody: canonical CDR-aware retrieval + same-parent exclusion
# =============================================================================

def load_canonical_module(args):
    import importlib.util
    p = args.scripts_dir / "generate_paratope_icl_data.py"
    if not p.is_file():
        raise FileNotFoundError(
            f"Canonical Paratope generator not found: {p}"
        )
    spec = importlib.util.spec_from_file_location("_para_canonical", str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@torch.inference_mode()
def retrieve_retriantibody(
    canon,
    q_embedding,
    q_pooled,
    qmeta,
    train_embeddings,
    train_pooled_gpu,
    train_meta,
    device,
):
    n = len(train_meta)
    qpool = q_pooled.to(device=device, dtype=torch.float16)
    pooled_scores = train_pooled_gpu @ qpool
    valid = torch.ones(n, dtype=torch.bool, device=device)

    for i, x in enumerate(train_meta):
        if x["full_sequence"] == qmeta["full_sequence"]:
            valid[i] = False
            continue
        if x["cdr_sequence"] == qmeta["cdr_sequence"]:
            valid[i] = False

    n_valid = int(valid.sum().item())
    if n_valid < K:
        raise RuntimeError(f"RetriAntibody has only {n_valid} valid candidates")

    pooled_scores = pooled_scores.masked_fill(~valid, -1e4)
    shortlist_n = min(PRESELECT_N, n_valid)
    _, shortlist = torch.topk(
        pooled_scores, k=shortlist_n, largest=True, sorted=True
    )
    shortlist_np = shortlist.cpu().numpy().astype(int)

    exact = canon.residue_mean_max_scores(
        query_embedding=q_embedding,
        candidate_indices=shortlist_np,
        train_embeddings=train_embeddings,
        device=device,
    )

    # Stable deterministic tie break: exact desc, train row asc.
    order = sorted(
        range(len(shortlist_np)),
        key=lambda j: (-float(exact[j]), int(shortlist_np[j])),
    )
    chosen_local = order[:K]
    rows = [int(shortlist_np[j]) for j in chosen_local]
    scores = [float(exact[j]) for j in chosen_local]
    parents = [train_meta[r]["full_sequence"] for r in rows]
    return rows, scores, parents, n_valid


# =============================================================================
# Fold generation and audits
# =============================================================================

def validate_output_records(records, train_meta):
    required = {
        "sample_id",
        "sequence",
        "label",
        "query_id",
        "query_sequence",
        "demo_ids",
        "demo_sequences",
        "demo_labels",
        "demo_scores",
        "demo_retrieval_ranks",
        "hook_sequences",
        "question",
        "answer",
        "num_demos",
        "split_role",
    }

    for k, rec in enumerate(records):
        missing = required - set(rec)
        if missing:
            raise RuntimeError(
                f"record {k}: missing canonical ICL fields {sorted(missing)}"
            )

        if len(rec["demo_sequences"]) != K:
            raise RuntimeError(f"record {k}: wrong demo count")
        if len(rec["demo_labels"]) != K:
            raise RuntimeError(f"record {k}: wrong demo-label count")
        if len(rec["demo_scores"]) != K:
            raise RuntimeError(f"record {k}: wrong demo-score count")
        if len(rec["hook_sequences"]) != K + 1:
            raise RuntimeError(f"record {k}: wrong hook-sequence count")
        if rec["question"].count(HOOK_TOKEN) != K + 1:
            raise RuntimeError(f"record {k}: wrong hook count")
        if rec["hook_sequences"][-1] != rec["query_sequence"]:
            raise RuntimeError(f"record {k}: target is not final hook")

        # Canonical prompt order: least similar -> most similar.
        sc = [float(x) for x in rec["demo_scores"]]
        if not all(sc[i] <= sc[i + 1] for i in range(len(sc) - 1)):
            raise RuntimeError(
                f"record {k}: demo scores not in canonical ascending prompt order: {sc}"
            )

        for s, y in zip(rec["demo_sequences"], rec["demo_labels"]):
            if len(s) != len(y):
                raise RuntimeError(f"record {k}: demo sequence/label mismatch")

        qfs = rec["query_parent_full_sequence"]
        if any(fs == qfs for fs in rec["demo_parent_full_sequences"]):
            raise RuntimeError(f"record {k}: same-parent demo leaked")
        if any(s == rec["query_sequence"] for s in rec["demo_sequences"]):
            raise RuntimeError(f"record {k}: exact query CDR leaked")
        if rec["answer"] != label_string(rec["label"]):
            raise RuntimeError(f"record {k}: answer mismatch")


def preflight(args):
    args.analysis_root.mkdir(parents=True, exist_ok=True)
    raw = load_raw(args.raw_jsonl)
    by_cdr, by_full = build_raw_indices(raw)

    deps = {}
    for name, fn in [
        ("rapidfuzz", lambda: __import__("rapidfuzz")),
        ("parasail", lambda: __import__("parasail")),
        ("antiberty", lambda: __import__("antiberty")),
    ]:
        try:
            mod = fn()
            deps[name] = {"ok": True, "version": getattr(mod, "__version__", "unknown")}
        except Exception as e:
            deps[name] = {"ok": False, "error": repr(e)}

    deps["esm2"] = {"ok": Path(args.esm_path).is_dir(), "path": str(args.esm_path)}
    deps["canonical_generator"] = {
        "ok": (args.scripts_dir / "generate_paratope_icl_data.py").is_file(),
        "path": str(args.scripts_dir / "generate_paratope_icl_data.py"),
    }

    folds = range(10) if args.fold_idx == -1 else [args.fold_idx]
    mapping_rows = []
    fold_rows = []

    print("=" * 118)
    print("PARATOPE §3.3 RETRIEVAL STRATEGY — PREFLIGHT")
    print("=" * 118)
    print(f"Raw rows             : {len(raw):,}")
    annotation_audit = getattr(load_raw, "last_annotation_audit", {})
    variant_fullseqs = {
        fs: a for fs, a in annotation_audit.items()
        if a.get("has_annotation_variants", False)
    }

    print(f"Unique full sequences: {len(by_full):,}")
    print(f"Full seqs with >3 CDR starts / annotation variants: {len(variant_fullseqs):,}")
    if variant_fullseqs:
        for fs, a in list(variant_fullseqs.items())[:5]:
            print(
                "  annotation variant: "
                f"starts_clusters={a['clusters']} | "
                f"separator_gaps={a['separator_gaps']} | "
                f"seq={fs[:24]}...{fs[-12:]}"
            )
    print("Common exclusion     : same parent full sequence + exact query CDR")
    print("Parent resolution    : LABEL-FREE ONLY")
    print("-" * 118)

    for fold in folds:
        fold_dir = args.sft_root / f"fold_{fold}"
        ds = load_from_disk(str(fold_dir))

        train_meta, tr_how, tr_manifest = resolve_split(
            ds["train"], raw, by_cdr, fold, "train", fold_dir
        )
        test_meta, te_how, te_manifest = resolve_split(
            ds["test"], raw, by_cdr, fold, "test", fold_dir
        )

        reps = build_train_parent_representatives(train_meta)

        # Candidate-count audit for every query / ordinal after exclusions.
        min_fixed = 10**9
        for q in train_meta + test_meta:
            n = sum(
                1
                for (ord_, fs), x in reps.items()
                if ord_ == q["cdr_ordinal"]
                and fs != q["full_sequence"]
                and x["cdr_sequence"] != q["cdr_sequence"]
            )
            min_fixed = min(min_fixed, n)

        fold_rows.append({
            "fold": fold,
            "n_train": len(train_meta),
            "n_test": len(test_meta),
            "train_unique_parents": len({x["full_sequence"] for x in train_meta}),
            "test_unique_parents": len({x["full_sequence"] for x in test_meta}),
            "shared_parent_full_sequences": len(
                {x["full_sequence"] for x in train_meta}
                & {x["full_sequence"] for x in test_meta}
            ),
            "min_admissible_fixed_parent_candidates": int(min_fixed),
            "train_resolution": dict(tr_how),
            "test_resolution": dict(te_how),
            "train_manifest_alignment": tr_manifest.get("alignment"),
            "test_manifest_alignment": te_manifest.get("alignment"),
        })

        for split_name, mm in (("train", train_meta), ("test", test_meta)):
            for x in mm:
                mapping_rows.append({
                    "fold": fold,
                    "split": split_name,
                    "row": x["row"],
                    "sample_id": x["sample_id"],
                    "source_raw_index": x["source_raw_index"],
                    "full_sequence": x["full_sequence"],
                    "cdr_sequence": x["cdr_sequence"],
                    "cdr_ordinal": x["cdr_ordinal"],
                })

        print(
            f"fold {fold}: PASS | train/test={len(train_meta)}/{len(test_meta)} | "
            f"shared parents={fold_rows[-1]['shared_parent_full_sequences']} "
            f"(allowed by current split, excluded at retrieval) | "
            f"min fixed candidates={min_fixed} | "
            f"map train={dict(tr_how)} test={dict(te_how)} | "
            f"manifest train/test="
            f"{tr_manifest.get('alignment')}/{te_manifest.get('alignment')}"
        )

    df = pd.DataFrame(fold_rows)
    df.to_csv(args.analysis_root / "preflight_fold_audit.csv", index=False)
    pd.DataFrame(mapping_rows).to_csv(
        args.analysis_root / "mapping_audit.csv.gz",
        index=False,
        compression="gzip",
    )

    dump_json(
        {
            "experiment": "paratope_retrieval_strategy_prepare_final",
            "methods": METHODS,
            "K": K,
            "preselect_n_retriantibody": PRESELECT_N,
            "current_fold_protocol_kept": True,
            "common_exclusions": [
                "all TRAIN rows with parent full_sequence equal to query parent",
                "all exact query CDR sequence copies",
            ],
            "query_label_used_for_parent_resolution": False,
            "parent_resolution_order": [
                "explicit full_sequence field",
                "validated dataset provenance IDs",
                "validated split_manifest provenance IDs",
                "validated numeric suffix of stable sample/query ID",
                "unique CDR-sequence to parent mapping"
            ],
            "n_full_sequences_with_annotation_variants": len(variant_fullseqs),
            "annotation_variant_policy": (
                "CDR ordinal is inferred from ordered positional clusters; "
                "for a retrieved full-sequence parent with multiple TRAIN annotation "
                "variants, choose the smallest source_raw_index deterministically"
            ),
            "fixed_baseline_unit": "full variable-chain sequence",
            "fixed_baseline_demo_mapping": "same CDR ordinal (1/2/3) from retrieved parent, TRAIN-only",
            "retriantibody_unit": "whole CDR",
            "dependencies": deps,
        },
        args.analysis_root / "protocol_manifest.json",
    )

    bad = {k: v for k, v in deps.items() if not v.get("ok", False)}
    if bad:
        raise RuntimeError("Preflight dependency failure:\n" + json.dumps(bad, indent=2))

    if int(df["min_admissible_fixed_parent_candidates"].min()) < K:
        raise RuntimeError("At least one query has fewer than K fixed-baseline candidates")

    print("-" * 118)
    print("PREFLIGHT PASS")
    print("Safe to prepare all five retrieval-conditioned ICL datasets.")
    print("=" * 118)


def generate_fold(args, fold, raw, by_cdr, fulls, matrices, canon):
    device = torch.device(args.device)
    fold_dir = args.sft_root / f"fold_{fold}"
    ds = load_from_disk(str(fold_dir))
    train_ds, test_ds = ds["train"], ds["test"]

    train_meta, _, _ = resolve_split(
        train_ds, raw, by_cdr, fold, "train", fold_dir
    )
    test_meta, _, _ = resolve_split(
        test_ds, raw, by_cdr, fold, "test", fold_dir
    )
    reps = build_train_parent_representatives(train_meta)
    full_to_idx = {s: i for i, s in enumerate(fulls)}

    method_records = {
        m: {"train": [], "test": []} for m in METHODS
    }
    diag_rows = []

    # ------------------------------------------------------------------
    # Four fixed full-sequence retrievers
    # ------------------------------------------------------------------
    for method in ("levenshtein", "blosum62", "esm2", "antiberty"):
        matrix = matrices[method]
        for split_name, qds, qmeta_all in (
            ("train", train_ds, train_meta),
            ("test", test_ds, test_meta),
        ):
            for qi, qmeta in enumerate(qmeta_all):
                rows, scores, parents, n_cand = retrieve_fixed(
                    qmeta, train_meta, reps, full_to_idx, matrix
                )
                rec = make_record(
                    qmeta,
                    qds[qi],
                    rows,
                    scores,
                    train_ds,
                    method,
                    split_name,
                )
                rec["demo_parent_full_sequences"] = parents
                method_records[method][split_name].append(rec)
                diag_rows.append({
                    "fold": fold,
                    "split": split_name,
                    "method": method,
                    "query_row": qi,
                    "candidate_count": n_cand,
                    "top1_score": scores[0],
                    "same_parent_demo_fraction": float(
                        np.mean([p == qmeta["full_sequence"] for p in parents])
                    ),
                    "exact_cdr_demo_fraction": float(
                        np.mean([
                            norm_seq(train_ds[r]["sequence"]) == qmeta["cdr_sequence"]
                            for r in rows
                        ])
                    ),
                })

    # ------------------------------------------------------------------
    # RetriAntibody canonical task-adapted CDR retrieval
    # ------------------------------------------------------------------
    print(f"\n[FOLD {fold}] Loading canonical Pure-SFT retrieval encoder...")
    qtok = AutoTokenizer.from_pretrained(str(args.qwen_path), trust_remote_code=True)
    if qtok.pad_token is None:
        qtok.pad_token = qtok.eos_token
    etok = AutoTokenizer.from_pretrained(str(args.esm_path))
    neg = qtok.encode("0", add_special_tokens=False)
    pos = qtok.encode("1", add_special_tokens=False)
    if len(neg) != 1 or len(pos) != 1:
        raise RuntimeError("'0' and '1' must be single Qwen tokens")

    args.fold_idx = int(fold)
    model = canon.load_model(args, qtok, int(neg[0]), int(pos[0]))
    model.eval()

    tr_emb, tr_pool = canon.extract_cdr_embeddings(
        model, train_ds, etok, device,
        args.canonical_embed_batch_size, args.retrieval_space,
    )
    te_emb, te_pool = canon.extract_cdr_embeddings(
        model, test_ds, etok, device,
        args.canonical_embed_batch_size, args.retrieval_space,
    )

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    tr_pool_gpu = tr_pool.to(device=device, dtype=torch.float16)

    for split_name, qds, qmeta_all, qemb, qpool in (
        ("train", train_ds, train_meta, tr_emb, tr_pool),
        ("test", test_ds, test_meta, te_emb, te_pool),
    ):
        for qi, qmeta in enumerate(qmeta_all):
            rows, scores, parents, n_cand = retrieve_retriantibody(
                canon=canon,
                q_embedding=qemb[qi],
                q_pooled=qpool[qi],
                qmeta=qmeta,
                train_embeddings=tr_emb,
                train_pooled_gpu=tr_pool_gpu,
                train_meta=train_meta,
                device=device,
            )
            rec = make_record(
                qmeta,
                qds[qi],
                rows,
                scores,
                train_ds,
                "retriantibody",
                split_name,
            )
            rec["demo_parent_full_sequences"] = parents
            method_records["retriantibody"][split_name].append(rec)
            diag_rows.append({
                "fold": fold,
                "split": split_name,
                "method": "retriantibody",
                "query_row": qi,
                "candidate_count": n_cand,
                "top1_score": scores[0],
                "same_parent_demo_fraction": float(
                    np.mean([p == qmeta["full_sequence"] for p in parents])
                ),
                "exact_cdr_demo_fraction": float(
                    np.mean([
                        norm_seq(train_ds[r]["sequence"]) == qmeta["cdr_sequence"]
                        for r in rows
                    ])
                ),
            })

    del tr_pool_gpu, tr_emb, tr_pool, te_emb, te_pool
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Validate + save
    # ------------------------------------------------------------------
    for method in METHODS:
        validate_output_records(method_records[method]["train"], train_meta)
        validate_output_records(method_records[method]["test"], train_meta)

        out_fold = args.output_root / method / f"fold_{fold}"
        if out_fold.exists():
            if not args.overwrite:
                raise FileExistsError(
                    f"Output already exists: {out_fold}; use --overwrite intentionally."
                )
            import shutil
            shutil.rmtree(out_fold)
        out_fold.parent.mkdir(parents=True, exist_ok=True)

        DatasetDict({
            "train": Dataset.from_list(method_records[method]["train"]),
            "test": Dataset.from_list(method_records[method]["test"]),
        }).save_to_disk(str(out_fold))

        sub = [x for x in diag_rows if x["method"] == method]
        meta = {
            "experiment": "paratope_section3_3_retrieval_strategy_final",
            "fold": fold,
            "method": method,
            "K": K,
            "same_parent_exclusion": True,
            "exact_query_cdr_exclusion": True,
            "retrieval_memory": "fold-specific TRAIN only",
            "query_labels_used_for_retrieval": False,
            "train_size": len(train_ds),
            "test_size": len(test_ds),
            "train_mean_top1_score": float(
                np.mean([x["top1_score"] for x in sub if x["split"] == "train"])
            ),
            "test_mean_top1_score": float(
                np.mean([x["top1_score"] for x in sub if x["split"] == "test"])
            ),
        }
        dump_json(meta, out_fold / "retrieval_metadata.json")

    return pd.DataFrame(diag_rows)


def prepare(args):
    preflight(args)
    raw = load_raw(args.raw_jsonl)
    by_cdr, _ = build_raw_indices(raw)
    fulls, matrices = build_global_similarity(args, raw)
    canon = load_canonical_module(args)

    folds = range(10) if args.fold_idx == -1 else [args.fold_idx]
    all_diag = []
    for fold in folds:
        print("\n" + "=" * 118)
        print(f"PARATOPE RETRIEVAL DATA PREPARATION — FOLD {fold}")
        print("=" * 118)
        all_diag.append(
            generate_fold(args, fold, raw, by_cdr, fulls, matrices, canon)
        )

    diag = pd.concat(all_diag, ignore_index=True)
    diag.to_csv(args.analysis_root / "retrieval_diagnostics.csv", index=False)

    summary = (
        diag.groupby(["split", "method"])
        .agg(
            n_queries=("query_row", "count"),
            candidate_count_mean=("candidate_count", "mean"),
            candidate_count_min=("candidate_count", "min"),
            top1_score_mean=("top1_score", "mean"),
            same_parent_demo_fraction=("same_parent_demo_fraction", "mean"),
            exact_cdr_demo_fraction=("exact_cdr_demo_fraction", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(args.analysis_root / "retrieval_diagnostics_summary.csv", index=False)

    print("\n" + "=" * 118)
    print("PARATOPE §3.3 RETRIEVAL DATA PREPARATION COMPLETE")
    print("=" * 118)
    print(summary.to_string(index=False))
    print(f"\nOutput root : {args.output_root}")
    print(f"Audit root  : {args.analysis_root}")
    print("STATUS      : five matched ICL datasets ready for downstream training")
    print("=" * 118)


def main():
    args = parse_args()
    if args.fold_idx < -1 or args.fold_idx > 9:
        raise ValueError("--fold_idx must be -1 or 0..9")

    # Compatibility fields required by canonical load_model().
    args.data_base_dir = str(args.sft_root)
    args.model_base_dir = str(args.model_base_dir)
    args.qwen_path = str(args.qwen_path)
    args.esm_path = str(args.esm_path)
    args.mlp_ckpt = str(args.mlp_ckpt)

    if args.stage == "preflight":
        preflight(args)
    elif args.stage == "prepare":
        prepare(args)
    elif args.stage == "all":
        prepare(args)
    else:
        raise ValueError(args.stage)


if __name__ == "__main__":
    main()
