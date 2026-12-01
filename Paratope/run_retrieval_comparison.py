#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Retrieval-strategy comparison for paratope prediction.

Starting from the frozen final paratope pipeline, only the CDR-level
demonstration selector is replaced by:

    - Levenshtein similarity
    - BLOSUM62 local-alignment similarity
    - pretrained ESM2 cosine similarity
    - AntiBERTy cosine similarity

The RetriAntibody condition reuses the original Section 3.2 demonstrations.

The ICL predictor, residue-level prediction fusion, and all remaining
components are kept fixed. No model retraining or test-set tuning is
performed.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, load_from_disk
from transformers import AutoTokenizer


ROOT = Path("/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM")
HERE = Path(__file__).resolve().parent

METHODS = ("levenshtein", "blosum62", "esm2", "antiberty")
ALL_METHODS = METHODS + ("retriantibody",)

DISPLAY = {
    "levenshtein": "Levenshtein",
    "blosum62": "BLOSUM62",
    "esm2": "ESM2 cosine",
    "antiberty": "AntiBERTy cosine",
    "retriantibody": "RetriAntibody",
}

K_DEMO = 3
K_RES = 32
TEMPERATURE = 0.07
ALPHA = 0.5

# Historical manuscript / slide material recorded the Paratope final result
# approximately as 0.9039 ± 0.0087. That value was not persisted as an exact
# machine-readable aggregate by the original inference script.
#
# The corrected §3.3 RetriAntibody branch directly reruns the ORIGINAL §3.2
# frozen pipeline, so its recomputed 10-fold values are the canonical exact
# anchor. Identity is enforced at the paper reporting precision (3 decimals),
# while exact recomputed values are preserved in CSV/JSON outputs.
EXPECTED_ANCHOR_MEAN_3DP = 0.904
EXPECTED_ANCHOR_SD_3DP = 0.009

# Historical rounded reference retained only as a diagnostic, not a hard gate.
LEGACY_REFERENCE_MEAN_4DP = 0.9039
LEGACY_REFERENCE_SD_4DP = 0.0087
LEGACY_REFERENCE_TOL = 5e-4

DEFAULT_RAW = Path("/HARD-DATA/GPJ/Datas/AIR_dataset/Paratope.germline.jsonl")
DEFAULT_SFT_DATA = ROOT / "QAs/stage2_sft_paratope_10holdout_seed888_clean"
DEFAULT_ICL_DATA = ROOT / "QAs/stage2_icl_paratope_10holdout_seed888_k3"
DEFAULT_SFT_MODEL = ROOT / "trained_models/SFT/sft_paratope_clean_seed888"
DEFAULT_ICL_MODEL = ROOT / "trained_models/ICL/icl_paratope_clean_seed888"

DEFAULT_PREP_ROOT = ROOT / "analysis/paratope_retrieval_strategy_prepare_final"
DEFAULT_OUTPUT = ROOT / "analysis/paratope_s33_retrieval_only_replacement_final"

DEFAULT_FINAL_SCRIPT = HERE / "run_main.py"
DEFAULT_PREP_SCRIPT = HERE / "retrieval_comparison_utils.py"

DEFAULT_QWEN = Path("/HARD-DATA/GPJ/LLMModels/models/Qwen/Qwen3-0.6B")
DEFAULT_ESM = Path("/HARD-DATA/GPJ/LLMModels/models/facebook/esm2_t33_650M_UR50D")
DEFAULT_MLP = Path(
    "/HARD-DATA/GPJ/AIDD_4_immune/ImuneLLM_V1/"
    "trained_models/Pretrain/pretrained717/stage1_projector_weights.pt"
)


# =============================================================================
# CLI / helpers
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument(
        "--stage",
        choices=["preflight", "fold", "launch", "summarize", "all"],
        default="preflight",
    )
    p.add_argument("--fold_idx", type=int, default=0)
    p.add_argument("--folds", default="0,1,2,3,4,5,6,7,8,9")
    p.add_argument("--devices", default="0,1")

    p.add_argument("--raw_jsonl", type=Path, default=DEFAULT_RAW)
    p.add_argument("--sft_data_root", type=Path, default=DEFAULT_SFT_DATA)
    p.add_argument("--final_icl_data_root", type=Path, default=DEFAULT_ICL_DATA)
    p.add_argument("--sft_model_root", type=Path, default=DEFAULT_SFT_MODEL)
    p.add_argument("--final_icl_model_root", type=Path, default=DEFAULT_ICL_MODEL)
    p.add_argument("--prepare_root", type=Path, default=DEFAULT_PREP_ROOT)
    p.add_argument("--output_root", type=Path, default=DEFAULT_OUTPUT)

    p.add_argument("--final_script", type=Path, default=DEFAULT_FINAL_SCRIPT)
    p.add_argument("--prepare_script", type=Path, default=DEFAULT_PREP_SCRIPT)

    p.add_argument("--qwen_path", type=Path, default=DEFAULT_QWEN)
    p.add_argument("--esm_path", type=Path, default=DEFAULT_ESM)
    p.add_argument("--mlp_ckpt", type=Path, default=DEFAULT_MLP)

    p.add_argument("--device", default="cuda:0")
    p.add_argument("--icl_batch_size", type=int, default=32)
    p.add_argument("--sft_batch_size", type=int, default=128)
    p.add_argument("--embed_batch_size", type=int, default=128)
    p.add_argument("--query_batch_size", type=int, default=512)

    p.add_argument("--lora_r", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)

    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def parse_ints(s):
    return [int(x.strip()) for x in str(s).split(",") if x.strip()]


def load_module(path: Path, name: str):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # Ensure sibling imports in historical scripts resolve.
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        if sys.path and sys.path[0] == str(path.parent):
            sys.path.pop(0)
    return mod


def mean_sd(x):
    a = np.asarray(x, dtype=np.float64)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


def dump_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_global_similarity(prepare_root: Path):
    seq_path = prepare_root / "global_full_sequences.json"
    sim_path = prepare_root / "global_fullseq_similarity.npz"

    if not seq_path.is_file():
        raise FileNotFoundError(seq_path)
    if not sim_path.is_file():
        raise FileNotFoundError(sim_path)

    fulls = json.loads(seq_path.read_text(encoding="utf-8"))
    fulls = [str(x).strip().upper() for x in fulls]
    full_to_idx = {s: i for i, s in enumerate(fulls)}
    if len(full_to_idx) != len(fulls):
        raise RuntimeError("Duplicate sequence in global_full_sequences.json")

    with np.load(sim_path, allow_pickle=False) as z:
        need = set(METHODS)
        miss = need - set(z.files)
        if miss:
            raise RuntimeError(f"{sim_path} missing arrays: {sorted(miss)}")
        matrices = {
            m: np.asarray(z[m], dtype=np.float32)
            for m in METHODS
        }

    n = len(fulls)
    for m, a in matrices.items():
        if a.shape != (n, n):
            raise RuntimeError(f"{m}: expected {(n,n)}, got {a.shape}")

    return fulls, full_to_idx, matrices


def final_namespace(args, fold):
    """
    Namespace expected by the original frozen §3.2 model loaders.
    """
    return argparse.Namespace(
        fold_idx=int(fold),
        device=str(args.device),

        icl_batch_size=int(args.icl_batch_size),
        sft_batch_size=int(args.sft_batch_size),
        embed_batch_size=int(args.embed_batch_size),
        query_batch_size=int(args.query_batch_size),

        k=K_RES,
        temperature=TEMPERATURE,
        alpha=ALPHA,
        retrieval_space="esm",

        qwen_path=str(args.qwen_path),
        esm_path=str(args.esm_path),
        mlp_ckpt=str(args.mlp_ckpt),

        sft_data_base_dir=str(args.sft_data_root),
        icl_data_base_dir=str(args.final_icl_data_root),

        model_base_dir=str(args.sft_model_root),
        icl_model_base_dir=str(args.final_icl_model_root),

        lora_r=int(args.lora_r),
        lora_dropout=float(args.lora_dropout),
    )


# =============================================================================
# Corrected generic Top-3 retrieval
# =============================================================================

def retrieve_fixed_corrected(
    qmeta,
    reps,
    full_to_idx,
    score_matrix,
):
    """
    Full-sequence generic retrieval with §3.2-compatible admissibility.

    Keep:
        same CDR ordinal
        current TRAIN representatives only
        exact query CDR excluded

    Do NOT add old §3.3 same-parent exclusion.
    """
    qfs = qmeta["full_sequence"]
    qord = int(qmeta["cdr_ordinal"])
    qcdr = qmeta["cdr_sequence"]

    if qfs not in full_to_idx:
        raise RuntimeError(f"Query parent missing from global cache: {qfs}")
    qi = full_to_idx[qfs]

    candidates = []
    for (ord_, fs), x in reps.items():
        if int(ord_) != qord:
            continue
        # Intentionally NO: if fs == qfs: continue
        if x["cdr_sequence"] == qcdr:
            continue
        if fs not in full_to_idx:
            raise RuntimeError(f"TRAIN parent missing from global cache: {fs}")
        candidates.append(x)

    if len(candidates) < K_DEMO:
        raise RuntimeError(
            f"Only {len(candidates)} admissible candidates for query {qmeta['row']}"
        )

    ranked = sorted(
        candidates,
        key=lambda x: (
            -float(score_matrix[qi, full_to_idx[x["full_sequence"]]]),
            int(x["row"]),
        ),
    )

    top = ranked[:K_DEMO]
    rows = [int(x["row"]) for x in top]
    scores = [
        float(score_matrix[qi, full_to_idx[x["full_sequence"]]])
        for x in top
    ]
    parents = [x["full_sequence"] for x in top]
    return rows, scores, parents, len(candidates)


def build_generic_test_datasets(
    prep,
    fold,
    sft_data,
    raw,
    by_cdr,
    full_to_idx,
    matrices,
    sft_fold_dir,
):
    train_ds = sft_data["train"]
    test_ds = sft_data["test"]

    train_meta, train_how, train_manifest = prep.resolve_split(
        train_ds,
        raw,
        by_cdr,
        fold,
        "train",
        sft_fold_dir,
    )
    test_meta, test_how, test_manifest = prep.resolve_split(
        test_ds,
        raw,
        by_cdr,
        fold,
        "test",
        sft_fold_dir,
    )

    reps = prep.build_train_parent_representatives(train_meta)

    out = {}
    diag = []

    for method in METHODS:
        records = []
        for qi, qmeta in enumerate(test_meta):
            rows, scores, parents, n_cand = retrieve_fixed_corrected(
                qmeta=qmeta,
                reps=reps,
                full_to_idx=full_to_idx,
                score_matrix=matrices[method],
            )

            rec = prep.make_record(
                qmeta=qmeta,
                qitem=test_ds[qi],
                demo_rows=rows,
                demo_scores=scores,
                train_ds=train_ds,
                method=method,
                split_name="test",
            )
            rec["demo_parent_full_sequences"] = parents
            records.append(rec)

            demo_cdrs = [
                prep.norm_seq(train_ds[r]["sequence"])
                for r in rows
            ]
            exact_frac = float(np.mean([
                s == qmeta["cdr_sequence"] for s in demo_cdrs
            ]))
            same_parent_frac = float(np.mean([
                p == qmeta["full_sequence"] for p in parents
            ]))

            if exact_frac != 0.0:
                raise RuntimeError(
                    f"{method} fold {fold} query {qi}: exact CDR leaked"
                )

            diag.append({
                "fold": fold,
                "method": method,
                "query_row": qi,
                "candidate_count": int(n_cand),
                "top1_score": float(scores[0]),
                "same_parent_demo_fraction": same_parent_frac,
                "exact_cdr_demo_fraction": exact_frac,
            })

        out[method] = Dataset.from_list(records)

    return out, pd.DataFrame(diag), {
        "train_resolution": dict(train_how),
        "test_resolution": dict(test_how),
        "train_manifest": train_manifest,
        "test_manifest": test_manifest,
    }


# =============================================================================
# Fold inference
# =============================================================================

def run_fold(args, fold):
    if not (0 <= fold <= 9):
        raise ValueError("fold_idx must be 0..9")

    out = args.output_root / f"fold_{fold}"
    metrics_path = out / "metrics.json"

    if metrics_path.is_file() and not args.overwrite:
        print(f"[fold {fold}] reuse completed {metrics_path}")
        return

    out.mkdir(parents=True, exist_ok=True)

    final = load_module(
        args.final_script,
        f"_para_final_fold{fold}",
    )
    prep = load_module(
        args.prepare_script,
        f"_para_prep_fold{fold}",
    )

    raw = prep.load_raw(args.raw_jsonl)
    by_cdr, _ = prep.build_raw_indices(raw)
    _, full_to_idx, matrices = load_global_similarity(args.prepare_root)

    sft_fold_dir = args.sft_data_root / f"fold_{fold}"
    icl_fold_dir = args.final_icl_data_root / f"fold_{fold}"

    sft_data = load_from_disk(str(sft_fold_dir))
    final_icl_data = load_from_disk(str(icl_fold_dir))

    train_set = sft_data["train"]
    sft_test = sft_data["test"]
    original_icl_test = final_icl_data["test"]

    final.verify_test_alignment(sft_test, original_icl_test)

    generic_tests, diag_df, resolution_audit = build_generic_test_datasets(
        prep=prep,
        fold=fold,
        sft_data=sft_data,
        raw=raw,
        by_cdr=by_cdr,
        full_to_idx=full_to_idx,
        matrices=matrices,
        sft_fold_dir=sft_fold_dir,
    )

    # Generic test populations must align exactly with final SFT population.
    for method, ds in generic_tests.items():
        final.verify_test_alignment(sft_test, ds)

    fargs = final_namespace(args, fold)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.cuda.set_device(device)

    # -----------------------------------------------------------------
    # Tokenizers
    # -----------------------------------------------------------------
    qwen_tokenizer = AutoTokenizer.from_pretrained(
        str(args.qwen_path),
        trust_remote_code=True,
    )
    if qwen_tokenizer.pad_token is None:
        qwen_tokenizer.pad_token = qwen_tokenizer.eos_token

    esm_tokenizer = AutoTokenizer.from_pretrained(str(args.esm_path))

    neg_ids = qwen_tokenizer.encode("0", add_special_tokens=False)
    pos_ids = qwen_tokenizer.encode("1", add_special_tokens=False)
    if len(neg_ids) != 1 or len(pos_ids) != 1:
        raise RuntimeError("'0' and '1' must each be exactly one token")
    neg_token_id = int(neg_ids[0])
    pos_token_id = int(pos_ids[0])

    # -----------------------------------------------------------------
    # One frozen ICL model, five context selectors
    # -----------------------------------------------------------------
    print("\n" + "=" * 122)
    print(f"PARATOPE §3.3 FINAL RETRIEVAL-ONLY REPLACEMENT | fold={fold}")
    print("=" * 122)
    print("[1/3] Loading ONE frozen §3.2 ICL model...")

    icl_model = final.load_icl_model(
        fargs,
        qwen_tokenizer,
        neg_token_id,
        pos_token_id,
        device,
    )

    icl_scores = {}
    labels_ref = None

    inference_sets = [("retriantibody", original_icl_test)] + [
        (m, generic_tests[m]) for m in METHODS
    ]

    for method, ds in inference_sets:
        print(f"\n[ICL] {DISPLAY[method]}...")
        diff, labels = final.get_icl_predictions(
            model=icl_model,
            raw_icl_test=ds,
            qwen_tokenizer=qwen_tokenizer,
            esm_tokenizer=esm_tokenizer,
            neg_token_id=neg_token_id,
            pos_token_id=pos_token_id,
            device=device,
            batch_size=args.icl_batch_size,
        )
        if labels_ref is None:
            labels_ref = labels
        elif not np.array_equal(labels_ref, labels):
            raise RuntimeError(
                f"{method} fold {fold}: residue-label population/order mismatch"
            )
        icl_scores[method] = diff.astype(np.float64)

    del icl_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------
    # One frozen residue-RAG computation shared by all five selectors
    # -----------------------------------------------------------------
    print("\n[2/3] Loading frozen Pure-SFT model for shared residue-RAG evidence...")

    sft_model = final.load_sft_model(
        fargs,
        qwen_tokenizer,
        neg_token_id,
        pos_token_id,
    )

    # Pure-SFT sanity / label alignment.
    sft_diff, sft_labels = final.get_sft_predictions(
        sft_model,
        sft_test,
        qwen_tokenizer,
        esm_tokenizer,
        neg_token_id,
        pos_token_id,
        device,
        args.sft_batch_size,
    )
    if not np.array_equal(labels_ref, sft_labels):
        raise RuntimeError(
            f"fold {fold}: frozen ICL and Pure-SFT residue order mismatch"
        )

    cache_path = out / "shared_residue_rag_evidence.npz"

    if cache_path.is_file() and not args.overwrite:
        with np.load(cache_path, allow_pickle=False) as z:
            retrieval_evidence = np.asarray(
                z["retrieval_evidence"], dtype=np.float64
            )
            top1_similarity = np.asarray(
                z["top1_similarity"], dtype=np.float64
            )
            train_prior = float(z["train_prior"])
            y_true = np.asarray(z["y_true"], dtype=np.int64)
        if not np.array_equal(y_true, labels_ref):
            raise RuntimeError(
                f"fold {fold}: cached residue-RAG label alignment drift"
            )
    else:
        print("[RAG] Encoding TRAIN residue datastore...")
        train_emb, train_labels = final.extract_residue_embeddings(
            model=sft_model,
            dataset=train_set,
            esm_tokenizer=esm_tokenizer,
            device=device,
            batch_size=args.embed_batch_size,
            retrieval_space="esm",
        )

        print("[RAG] Encoding TEST residue queries...")
        test_emb, test_retrieval_labels = final.extract_residue_embeddings(
            model=sft_model,
            dataset=sft_test,
            esm_tokenizer=esm_tokenizer,
            device=device,
            batch_size=args.embed_batch_size,
            retrieval_space="esm",
        )

        if not np.array_equal(
            labels_ref,
            test_retrieval_labels.numpy(),
        ):
            raise RuntimeError(
                f"fold {fold}: residue retrieval population/order mismatch"
            )

        retrieval_prob, top1_similarity = final.retrieve_probability(
            train_embeddings=train_emb,
            train_labels=train_labels,
            query_embeddings=test_emb,
            device=device,
            k=K_RES,
            temperature=TEMPERATURE,
            query_batch_size=args.query_batch_size,
        )

        train_prior = float(train_labels.float().mean().item())
        prior_logit = float(final.probability_to_logit(train_prior))
        retrieval_logit = final.probability_to_logit(retrieval_prob)
        retrieval_evidence = (
            retrieval_logit - prior_logit
        ).astype(np.float64)

        y_true = labels_ref.astype(np.int64)

        np.savez_compressed(
            cache_path,
            retrieval_evidence=retrieval_evidence.astype(np.float32),
            top1_similarity=np.asarray(top1_similarity, dtype=np.float32),
            train_prior=np.asarray(train_prior, dtype=np.float64),
            y_true=y_true.astype(np.int64),
        )

        del train_emb, train_labels, test_emb, test_retrieval_labels
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del sft_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------
    # Shared final fusion
    # -----------------------------------------------------------------
    print("\n[3/3] Shared frozen fusion...")

    rows = []
    pred_payload = {
        "label": y_true.astype(np.int64),
        "pure_sft_logit": np.asarray(sft_diff, dtype=np.float64),
        "residue_rag_evidence": retrieval_evidence.astype(np.float64),
    }

    for method in ALL_METHODS:
        icl_diff = icl_scores[method]
        if len(icl_diff) != len(retrieval_evidence):
            raise RuntimeError(
                f"{method} fold {fold}: ICL/residue evidence length mismatch"
            )

        icl_prob = final.sigmoid(icl_diff)
        fused_diff = icl_diff + ALPHA * retrieval_evidence
        fused_prob = final.sigmoid(fused_diff)

        icl_m = final.calculate_metrics(y_true, icl_prob)
        final_m = final.calculate_metrics(y_true, fused_prob)

        rows.append({
            "fold": fold,
            "method": method,
            "icl_auc": float(icl_m["AUC"]),
            "final_auc": float(final_m["AUC"]),
            "final_pr_auc": float(final_m["PR_AUC"]),
            "final_mcc": float(final_m["MCC"]),
            "final_f1": float(final_m["F1"]),
        })

        pred_payload[f"{method}_icl_logit"] = icl_diff.astype(np.float64)
        pred_payload[f"{method}_final_prob"] = np.asarray(
            fused_prob, dtype=np.float64
        )

        print(
            f"{DISPLAY[method]:20s} | "
            f"ICL AUC={icl_m['AUC']:.6f} | "
            f"FINAL AUC={final_m['AUC']:.6f}"
        )

    pd.DataFrame(rows).to_csv(out / "per_method_metrics.csv", index=False)
    pd.DataFrame(pred_payload).to_csv(
        out / "residue_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    diag_df.to_csv(out / "generic_retrieval_diagnostics.csv", index=False)

    payload = {
        "fold": fold,
        "protocol": {
            "replaced_component": "CDR-level Top-3 context selector only",
            "frozen_icl_checkpoint": str(
                args.final_icl_model_root
                / f"fold_{fold}"
                / f"icl_sft_k3_fold{fold}"
                / "pytorch_model.bin"
            ),
            "frozen_residue_rag": {
                "k": K_RES,
                "temperature": TEMPERATURE,
                "alpha": ALPHA,
                "retrieval_space": "esm",
            },
            "generic_retrieval": {
                "input": "full variable-chain sequence",
                "retrieval_bank": "current fold TRAIN only",
                "same_cdr_ordinal": True,
                "exact_query_cdr_exclusion": True,
                "same_parent_exclusion": False,
                "k_demo": K_DEMO,
            },
            "training": False,
            "test_tuning": False,
        },
        "metrics": rows,
        "resolution_audit": resolution_audit,
    }
    dump_json(payload, metrics_path)

    print(f"\n[fold {fold}] COMPLETE -> {metrics_path}")


# =============================================================================
# Preflight / launcher / summary
# =============================================================================

def run_preflight(args):
    final = load_module(args.final_script, "_para_final_preflight")
    prep = load_module(args.prepare_script, "_para_prep_preflight")

    # Required global similarity cache.
    fulls, full_to_idx, matrices = load_global_similarity(args.prepare_root)

    missing = []
    for fold in range(10):
        sft_fold = args.sft_data_root / f"fold_{fold}"
        icl_fold = args.final_icl_data_root / f"fold_{fold}"
        sft_ckpt = (
            args.sft_model_root
            / f"fold_{fold}"
            / f"pure_sft_clean_fold{fold}"
            / "pytorch_model.bin"
        )
        icl_ckpt = (
            args.final_icl_model_root
            / f"fold_{fold}"
            / f"icl_sft_k3_fold{fold}"
            / "pytorch_model.bin"
        )
        for p in (sft_fold, icl_fold, sft_ckpt, icl_ckpt):
            if not p.exists():
                missing.append(str(p))

    if missing:
        raise FileNotFoundError(
            "Missing frozen §3.2 artifacts:\n" + "\n".join(missing)
        )

    # Raw provenance resolution and one-fold corrected selector smoke test.
    raw = prep.load_raw(args.raw_jsonl)
    by_cdr, _ = prep.build_raw_indices(raw)

    fold = 0
    sft_fold_dir = args.sft_data_root / f"fold_{fold}"
    sft_data = load_from_disk(str(sft_fold_dir))

    generic, diag, resolution = build_generic_test_datasets(
        prep=prep,
        fold=fold,
        sft_data=sft_data,
        raw=raw,
        by_cdr=by_cdr,
        full_to_idx=full_to_idx,
        matrices=matrices,
        sft_fold_dir=sft_fold_dir,
    )

    original = load_from_disk(
        str(args.final_icl_data_root / "fold_0")
    )["test"]
    final.verify_test_alignment(sft_data["test"], original)
    for m, ds in generic.items():
        final.verify_test_alignment(sft_data["test"], ds)

    print("\n" + "=" * 132)
    print("PARATOPE §3.3 FINAL RETRIEVAL-ONLY REPLACEMENT — PREFLIGHT")
    print("=" * 132)
    print(f"Global full sequences       : {len(fulls)}")
    print(f"Global matrices             : {', '.join(METHODS)}")
    print("Frozen §3.2 SFT models      : PASS 10/10")
    print("Frozen §3.2 ICL models      : PASS 10/10")
    print("Original §3.2 ICL data      : PASS 10/10")
    print("Corrected selector smoke    : PASS (fold 0)")
    print("Training                    : NONE")
    print("TEST tuning                 : NONE")
    print("-" * 132)
    for m in METHODS:
        z = diag[diag["method"] == m]
        print(
            f"{DISPLAY[m]:20s} | "
            f"mean candidates={z['candidate_count'].mean():.1f} | "
            f"same-parent demo frac={z['same_parent_demo_fraction'].mean():.4f} | "
            f"exact-CDR demo frac={z['exact_cdr_demo_fraction'].mean():.4f}"
        )
    print("=" * 132)
    print("PREFLIGHT PASS")

    args.output_root.mkdir(parents=True, exist_ok=True)
    dump_json(
        {
            "status": "PASS",
            "scientific_question": (
                "In the §3.2 final Paratope pipeline, replace only the "
                "CDR-level context selector."
            ),
            "frozen": [
                "§3.2 final ICL checkpoint",
                "§3.2 Pure-SFT checkpoint",
                "residue RAG K=32",
                "residue RAG temperature=0.07",
                "fusion alpha=0.5",
            ],
            "generic_admissibility": {
                "TRAIN_only": True,
                "same_CDR_ordinal": True,
                "exact_CDR_exclusion": True,
                "same_parent_exclusion": False,
            },
            "training": False,
            "test_tuning": False,
        },
        args.output_root / "preflight.json",
    )


def run_launch(args):
    pf = args.output_root / "preflight.json"
    if not pf.is_file():
        raise RuntimeError("Run --stage preflight first.")

    folds = parse_ints(args.folds)
    devices = parse_ints(args.devices)
    if not devices:
        raise ValueError("No devices supplied")

    # One sequential fold queue per GPU -> never overlap two folds on one GPU.
    assignments = {d: [] for d in devices}
    for i, fold in enumerate(folds):
        assignments[devices[i % len(devices)]].append(fold)

    def worker(device_id, worker_folds):
        results = []
        for fold in worker_folds:
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--stage", "fold",
                "--fold_idx", str(fold),
                "--device", "cuda:0",
                "--raw_jsonl", str(args.raw_jsonl),
                "--sft_data_root", str(args.sft_data_root),
                "--final_icl_data_root", str(args.final_icl_data_root),
                "--sft_model_root", str(args.sft_model_root),
                "--final_icl_model_root", str(args.final_icl_model_root),
                "--prepare_root", str(args.prepare_root),
                "--output_root", str(args.output_root),
                "--final_script", str(args.final_script),
                "--prepare_script", str(args.prepare_script),
                "--qwen_path", str(args.qwen_path),
                "--esm_path", str(args.esm_path),
                "--mlp_ckpt", str(args.mlp_ckpt),
                "--icl_batch_size", str(args.icl_batch_size),
                "--sft_batch_size", str(args.sft_batch_size),
                "--embed_batch_size", str(args.embed_batch_size),
                "--query_batch_size", str(args.query_batch_size),
            ]
            if args.overwrite:
                cmd.append("--overwrite")

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(device_id)
            log = args.output_root / "logs" / f"fold_{fold}.log"
            log.parent.mkdir(parents=True, exist_ok=True)

            print(f"[launch] GPU {device_id} -> fold {fold} | log={log}")
            with log.open("w", encoding="utf-8") as f:
                rc = subprocess.call(
                    cmd,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    env=env,
                )
            results.append((fold, rc, str(log)))
            if rc != 0:
                raise RuntimeError(
                    f"fold {fold} failed on GPU {device_id}; see {log}"
                )
        return results

    all_results = []
    with ThreadPoolExecutor(max_workers=len(devices)) as ex:
        futs = {
            ex.submit(worker, d, fs): d
            for d, fs in assignments.items()
            if fs
        }
        for fut in as_completed(futs):
            all_results.extend(fut.result())

    print("\nLAUNCH COMPLETE")
    for fold, rc, log in sorted(all_results):
        print(f"fold {fold}: rc={rc} | {log}")


def run_summarize(args):
    fold_rows = []
    for fold in range(10):
        p = args.output_root / f"fold_{fold}" / "per_method_metrics.csv"
        if not p.is_file():
            raise FileNotFoundError(
                f"Missing {p}. Complete all 10 folds first."
            )
        df = pd.read_csv(p)
        fold_rows.append(df)

    all_df = pd.concat(fold_rows, ignore_index=True)
    all_df.to_csv(args.output_root / "per_fold_metrics.csv", index=False)

    summary = []
    for method in ALL_METHODS:
        z = all_df[all_df["method"] == method].sort_values("fold")
        if len(z) != 10:
            raise RuntimeError(f"{method}: expected 10 fold rows, got {len(z)}")
        m, s = mean_sd(z["final_auc"].to_numpy(float))
        im, isd = mean_sd(z["icl_auc"].to_numpy(float))
        summary.append({
            "method": method,
            "roc_auc_mean": m,
            "roc_auc_sd": s,
            "icl_auc_mean": im,
            "icl_auc_sd": isd,
        })

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(
        args.output_root / "summary_10fold_mean_sd.csv",
        index=False,
    )

    retri = (
        all_df[all_df["method"] == "retriantibody"]
        .sort_values("fold")["final_auc"]
        .to_numpy(float)
    )

    paired = []
    for method in METHODS:
        base = (
            all_df[all_df["method"] == method]
            .sort_values("fold")["final_auc"]
            .to_numpy(float)
        )
        d = retri - base
        dm, ds = mean_sd(d)
        paired.append({
            "contrast": f"RetriAntibody - {DISPLAY[method]}",
            "mean_delta_auc": dm,
            "sd_delta_auc": ds,
            "positive_folds": int(np.sum(d > 0)),
            "n_folds": 10,
        })

    paired_df = pd.DataFrame(paired)
    paired_df.to_csv(
        args.output_root / "paired_auc_deltas.csv",
        index=False,
    )

    retri_row = summary_df[
        summary_df["method"] == "retriantibody"
    ].iloc[0]

    # ------------------------------------------------------------------
    # Anchor identity
    # ------------------------------------------------------------------
    # The original §3.2 script did not persist an exact aggregate summary;
    # historical writing retained only an approximate rounded value
    # (~0.9039 ± 0.0087). Here the RetriAntibody branch is itself the
    # direct reconstruction of the original frozen §3.2 pipeline.
    #
    # Therefore:
    #   (1) use the directly recomputed exact 10-fold values as canonical;
    #   (2) require agreement at the paper reporting precision (3 decimals);
    #   (3) retain the historical 4-dp value as a diagnostic only.
    retri_mean_exact = float(retri_row["roc_auc_mean"])
    retri_sd_exact = float(retri_row["roc_auc_sd"])

    mean_round3 = round(retri_mean_exact, 3)
    sd_round3 = round(retri_sd_exact, 3)

    if mean_round3 != EXPECTED_ANCHOR_MEAN_3DP:
        raise RuntimeError(
            "RetriAntibody final mean fails §3.2 reporting-level identity: "
            f"{retri_mean_exact:.9f} -> {mean_round3:.3f}, "
            f"expected {EXPECTED_ANCHOR_MEAN_3DP:.3f}"
        )
    if sd_round3 != EXPECTED_ANCHOR_SD_3DP:
        raise RuntimeError(
            "RetriAntibody final SD fails §3.2 reporting-level identity: "
            f"{retri_sd_exact:.9f} -> {sd_round3:.3f}, "
            f"expected {EXPECTED_ANCHOR_SD_3DP:.3f}"
        )

    legacy_mean_delta = retri_mean_exact - LEGACY_REFERENCE_MEAN_4DP
    legacy_sd_delta = retri_sd_exact - LEGACY_REFERENCE_SD_4DP

    if abs(legacy_mean_delta) > LEGACY_REFERENCE_TOL:
        print(
            "WARNING: recomputed exact RetriAntibody mean differs from the "
            f"historical 4-dp reference by {legacy_mean_delta:+.6f}."
        )
    if abs(legacy_sd_delta) > LEGACY_REFERENCE_TOL:
        print(
            "WARNING: recomputed exact RetriAntibody SD differs from the "
            f"historical 4-dp reference by {legacy_sd_delta:+.6f}."
        )

    print("\n" + "=" * 132)
    print("PARATOPE §3.3 — FINAL RETRIEVAL-ONLY REPLACEMENT")
    print("Primary endpoint: residue-level ROC-AUC, 10-fold mean ± sample SD")
    print(
        "Frozen: §3.2 final ICL checkpoint + residue RAG; "
        "replaced: CDR-level Top-3 context selector only"
    )
    print("-" * 132)

    for method in ALL_METHODS:
        r = summary_df[summary_df["method"] == method].iloc[0]
        print(
            f"{DISPLAY[method]:20s}: "
            f"{float(r['roc_auc_mean']):.6f} ± "
            f"{float(r['roc_auc_sd']):.6f}"
        )

    print("\nPaired AUC deltas:")
    for _, r in paired_df.iterrows():
        print(
            f"{r['contrast']:44s}: "
            f"{float(r['mean_delta_auc']):+.6f} ± "
            f"{float(r['sd_delta_auc']):.6f} | "
            f"positive folds={int(r['positive_folds'])}/10"
        )
    print("=" * 132)
    print(
        f"ANCHOR IDENTITY: PASS | "
        f"RetriAntibody exact="
        f"{retri_mean_exact:.9f} ± {retri_sd_exact:.9f} | "
        f"paper(3dp)={mean_round3:.3f} ± {sd_round3:.3f}"
    )
    print(
        f"Historical 4-dp reference diagnostic: "
        f"{LEGACY_REFERENCE_MEAN_4DP:.4f} ± {LEGACY_REFERENCE_SD_4DP:.4f} | "
        f"delta={legacy_mean_delta:+.6f}, {legacy_sd_delta:+.6f}"
    )

    dump_json(
        {
            "experiment": "paratope_s33_retrieval_only_replacement_final",
            "primary_endpoint": "residue-level ROC-AUC",
            "reporting": "10-fold mean ± sample SD",
            "protocol": {
                "replaced_component": "CDR-level Top-3 context selector only",
                "frozen": [
                    "§3.2 final MultiHook ICL checkpoint",
                    "§3.2 Pure-SFT checkpoint",
                    "residue-level adapted-ESM retrieval",
                    "K_res=32",
                    "temperature=0.07",
                    "alpha=0.5",
                ],
                "generic_input": "full variable-chain sequence",
                "generic_exact_CDR_exclusion": True,
                "generic_same_parent_exclusion": False,
                "training": False,
                "test_tuning": False,
            },
            "summary": summary_df.to_dict(orient="records"),
            "paired_deltas": paired_df.to_dict(orient="records"),
            "anchor_identity": {
                "canonical_exact_source": (
                    "direct reconstruction of original §3.2 frozen pipeline"
                ),
                "recomputed_mean_exact": retri_mean_exact,
                "recomputed_sd_exact": retri_sd_exact,
                "mean_rounded_3dp": mean_round3,
                "sd_rounded_3dp": sd_round3,
                "expected_mean_3dp": EXPECTED_ANCHOR_MEAN_3DP,
                "expected_sd_3dp": EXPECTED_ANCHOR_SD_3DP,
                "legacy_reference_mean_4dp": LEGACY_REFERENCE_MEAN_4DP,
                "legacy_reference_sd_4dp": LEGACY_REFERENCE_SD_4DP,
                "legacy_mean_delta": legacy_mean_delta,
                "legacy_sd_delta": legacy_sd_delta,
                "pass": True,
            },
        },
        args.output_root / "final_summary.json",
    )


def main():
    args = parse_args()

    # Normalize paths.
    for name in (
        "raw_jsonl",
        "sft_data_root",
        "final_icl_data_root",
        "sft_model_root",
        "final_icl_model_root",
        "prepare_root",
        "output_root",
        "final_script",
        "prepare_script",
        "qwen_path",
        "esm_path",
        "mlp_ckpt",
    ):
        setattr(args, name, Path(getattr(args, name)).expanduser().resolve())

    if args.stage in ("preflight", "all"):
        run_preflight(args)
    if args.stage == "fold":
        run_fold(args, int(args.fold_idx))
    if args.stage in ("launch", "all"):
        run_launch(args)
    if args.stage in ("summarize", "all"):
        run_summarize(args)


if __name__ == "__main__":
    main()
