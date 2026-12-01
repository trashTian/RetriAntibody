#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Retrieval-strategy comparison for HER2 binding prediction.

Starting from the frozen final HER2 pipeline, only the Top-64 training-neighbor
selection strategy is replaced by:

    - Levenshtein similarity
    - BLOSUM62 similarity
    - pretrained ESM2 cosine similarity
    - AntiBERTy cosine similarity

The LMF representation, frozen lmf_full model/scaler, reference-predictor
logits, and fusion weight alpha=1 are kept fixed.

No model training or test-set tuning is performed.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
)

SEEDS = (42, 888, 2026)
METHODS = ("levenshtein", "blosum62", "esm2", "antiberty")
DISPLAY = {
    "levenshtein": "Levenshtein",
    "blosum62": "BLOSUM62",
    "esm2": "ESM2 cosine",
    "antiberty": "AntiBERTy cosine",
    "retriantibody": "RetriAntibody",
}

K = 64
WT_CDR3 = "WGGDGFYAMD"
TEMPERATURE = 1.0
BETA_POS = 0.5
BETA_EXACT = 1.0
BETA_ESM = 0.5
PRIOR_STRENGTH = 0.5
AA_RATE_PRIOR_STRENGTH = 2.0
FIXED_ALPHA = 1.0

EXPECTED_ANCHOR_MEAN = 0.926296296
EXPECTED_ANCHOR_SD = 0.001135394
EXPECTED_ANCHOR_PER_SEED = {
    42: 0.925796156,
    888: 0.925496835,
    2026: 0.927595897,
}

ROOT = Path("/data1/gpj/AIDD/unifyllm")
DEFAULT_H0_ROOT = ROOT / "analysis/her2_final_3seed_v1/stage_h05_puresft_frozen_cache"
DEFAULT_H2_ROOT = ROOT / "analysis/her2_final_3seed_v1/stage_h2_independent_lmf_v1"
DEFAULT_FINAL_ROOT = ROOT / "analysis/her2_final_3seed_v1/stage_final_frozen_test_v1"
DEFAULT_OLD_S33_ROOT = ROOT / "analysis/her2_retrieval_strategy_frozen_test_v1"
DEFAULT_OUTPUT_ROOT = ROOT / "analysis/her2_s33_retrieval_only_replacement_final"
HERE = Path(__file__).resolve().parent
DEFAULT_H2_SCRIPT = HERE / "train_lmf.py"

def parse_args():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--stage", choices=["preflight", "evaluate", "summarize", "all"], default="preflight")
    p.add_argument("--h0_root", default=str(DEFAULT_H0_ROOT))
    p.add_argument("--h2_root", default=str(DEFAULT_H2_ROOT))
    p.add_argument("--final_root", default=str(DEFAULT_FINAL_ROOT))
    p.add_argument("--old_s33_root", default=str(DEFAULT_OLD_S33_ROOT))
    p.add_argument("--output_root", default=str(DEFAULT_OUTPUT_ROOT))
    p.add_argument("--h2_script", default=str(DEFAULT_H2_SCRIPT))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--relation_batch_size", type=int, default=128)
    p.add_argument("--lmf_batch_size", type=int, default=512)
    p.add_argument("--anchor_auc_tol", type=float, default=5e-7)
    p.add_argument("--prob_tol", type=float, default=2e-5)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def load_module(path: Path, name: str):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def sample_sd(x):
    x = np.asarray(x, dtype=np.float64)
    return float(np.std(x, ddof=1)) if len(x) > 1 else 0.0


def sigmoid_np(x):
    x = np.asarray(x, dtype=np.float64)
    pos = x >= 0
    out = np.empty_like(x, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def safe_logit(p, eps=1e-8):
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p) - np.log1p(-p)


def metrics(y, p):
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    pred = (p >= 0.5).astype(np.int64)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "mcc_05": float(matthews_corrcoef(y, pred)),
        "f1_05": float(f1_score(y, pred, zero_division=0)),
        "accuracy_05": float(accuracy_score(y, pred)),
        "precision_05": float(precision_score(y, pred, zero_division=0)),
        "recall_05": float(recall_score(y, pred, zero_division=0)),
    }


def npz_dict(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def normalize_manifest(df: pd.DataFrame):
    out = df.copy()
    if "cdr3" not in out.columns:
        raise RuntimeError("Manifest missing cdr3")
    out["cdr3"] = out["cdr3"].astype(str).str.strip().str.upper()
    if "sample_id" in out.columns:
        out["sample_id"] = out["sample_id"].astype(str)
    if "label" in out.columns:
        out["label"] = out["label"].astype(int)
    return out


def require_seed_artifacts(args, seed):
    h0 = Path(args.h0_root) / f"seed_{seed}"
    h2 = Path(args.h2_root) / f"seed_{seed}"
    final = Path(args.final_root) / f"seed_{seed}"
    old = Path(args.old_s33_root) / f"seed_{seed}"

    req = [
        h0 / "train_manifest.csv",
        h0 / "train_retrieval_embeddings.npy",
        h2 / "lmf_feature_layout.json",
        h2 / "variant_lmf_full/model_state.pt",
        h2 / "variant_lmf_full/scaler.npz",
        final / "test_predictions.csv",
        final / "test_manifest.csv",
        final / "test_retrieval_embeddings.npy",
        final / "test_retrieval_graph.npz",
    ]
    for method in METHODS:
        req.append(old / f"{method}_test_retrieval_graph.npz")
    missing = [str(x) for x in req if not x.is_file()]
    if missing:
        raise FileNotFoundError(
            f"seed {seed}: missing required artifacts:\n" + "\n".join(missing)
        )


def load_seed_inputs(args, seed):
    require_seed_artifacts(args, seed)
    h0 = Path(args.h0_root) / f"seed_{seed}"
    h2 = Path(args.h2_root) / f"seed_{seed}"
    final = Path(args.final_root) / f"seed_{seed}"
    old = Path(args.old_s33_root) / f"seed_{seed}"

    train_manifest = normalize_manifest(pd.read_csv(h0 / "train_manifest.csv"))
    test_manifest = normalize_manifest(pd.read_csv(final / "test_manifest.csv"))
    pred = pd.read_csv(final / "test_predictions.csv")
    pred["sample_id"] = pred["sample_id"].astype(str)
    pred["cdr3"] = pred["cdr3"].astype(str).str.strip().str.upper()
    pred["label"] = pred["label"].astype(int)

    # Exact row-alignment audit.
    keys_m = test_manifest[["sample_id", "cdr3", "label"]].reset_index(drop=True)
    keys_p = pred[["sample_id", "cdr3", "label"]].reset_index(drop=True)
    if not keys_m.equals(keys_p):
        raise RuntimeError(f"seed {seed}: final TEST manifest/prediction row mismatch")

    train_emb = np.load(h0 / "train_retrieval_embeddings.npy").astype(np.float32)
    test_emb = np.load(final / "test_retrieval_embeddings.npy").astype(np.float32)
    if len(train_emb) != len(train_manifest) or len(test_emb) != len(test_manifest):
        raise RuntimeError(f"seed {seed}: embedding/manifest row mismatch")
    if train_emb.ndim != 2 or test_emb.ndim != 2 or train_emb.shape[1] != test_emb.shape[1]:
        raise RuntimeError(f"seed {seed}: invalid embedding shapes {train_emb.shape}/{test_emb.shape}")

    # These are frozen H0 retrieval embeddings and should already be normalized.
    tr_err = float(np.max(np.abs(np.linalg.norm(train_emb, axis=1) - 1.0)))
    te_err = float(np.max(np.abs(np.linalg.norm(test_emb, axis=1) - 1.0)))
    if tr_err > 1e-3 or te_err > 1e-3:
        raise RuntimeError(
            f"seed {seed}: adapted-ESM embeddings not normalized "
            f"(train={tr_err}, test={te_err})"
        )

    y = pred["label"].to_numpy(np.int64)
    z_sft = pred["pure_sft_logit"].to_numpy(np.float64)
    saved_lmf_prob = pred["lmf_full_prob"].to_numpy(np.float64)
    saved_fused_prob = pred["puresft_plus_lmf_alpha1_prob"].to_numpy(np.float64)

    y_train = train_manifest["label"].to_numpy(np.int64)
    train_prior = float(y_train.mean())

    original_graph = npz_dict(final / "test_retrieval_graph.npz")
    baseline_idx = {}
    for method in METHODS:
        g = npz_dict(old / f"{method}_test_retrieval_graph.npz")
        if "neighbor_idx" not in g:
            raise RuntimeError(f"{method} seed {seed}: old test graph missing neighbor_idx")
        idx = np.asarray(g["neighbor_idx"], dtype=np.int32)
        if idx.shape != (len(test_manifest), K):
            raise RuntimeError(
                f"{method} seed {seed}: expected neighbor_idx {(len(test_manifest), K)}, got {idx.shape}"
            )
        baseline_idx[method] = idx

    return {
        "h0": h0,
        "h2": h2,
        "final": final,
        "old": old,
        "train_manifest": train_manifest,
        "test_manifest": test_manifest,
        "train_emb": train_emb,
        "test_emb": test_emb,
        "y_train": y_train,
        "train_prior": train_prior,
        "y": y,
        "z_sft": z_sft,
        "saved_lmf_prob": saved_lmf_prob,
        "saved_fused_prob": saved_fused_prob,
        "original_graph": original_graph,
        "baseline_idx": baseline_idx,
    }


@torch.inference_mode()
def selected_cosine(train_emb, test_emb, idx, device, batch_size):
    """
    Cosine for a pre-selected [N,K] neighbor index matrix.
    Embeddings are already L2-normalized, so cosine = dot product.
    """
    out = np.empty(idx.shape, dtype=np.float32)
    bank_t = torch.from_numpy(train_emb).to(device=device, dtype=torch.float32)

    for s in range(0, len(test_emb), int(batch_size)):
        e = min(s + int(batch_size), len(test_emb))
        q = torch.from_numpy(test_emb[s:e]).to(device=device, dtype=torch.float32)
        ii = torch.from_numpy(idx[s:e].astype(np.int64)).to(device)
        neigh = bank_t[ii]
        out[s:e] = torch.sum(neigh * q[:, None, :], dim=-1).cpu().numpy().astype(np.float32)
        del q, ii, neigh

    del bank_t
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def build_canonical_graph_for_selected_neighbors(
    h2_mod,
    query_sequences,
    bank_sequences,
    bank_labels,
    train_prior,
    train_emb,
    test_emb,
    neighbor_idx,
    device,
    relation_batch_size,
):
    """
    Keep the baseline-selected neighbor identities, then restore the exact
    FINAL-H2 relation representation / weighting expected by the frozen lmf_full.

    No baseline retrieval score is passed downstream.
    """
    qseq = [str(x).strip().upper() for x in query_sequences]
    bseq = [str(x).strip().upper() for x in bank_sequences]

    qcodes = h2_mod.encode_sequences(qseq)
    bcodes = h2_mod.encode_sequences(bseq)
    wt_code = h2_mod.encode_sequences([WT_CDR3])[0]

    idx = np.asarray(neighbor_idx, dtype=np.int32)
    if idx.shape != (len(qseq), K):
        raise RuntimeError(f"neighbor_idx shape drift: {idx.shape}")

    neigh_codes = bcodes[idx]  # [N,K,10]
    ham = np.count_nonzero(
        neigh_codes != qcodes[:, None, :],
        axis=2,
    ).astype(np.uint8)

    # All retrieval caches should already exclude exact CDR-H3 matches.
    if np.any(ham == 0):
        where = np.argwhere(ham == 0)[0].tolist()
        raise RuntimeError(
            f"Exact CDR-H3 neighbor leaked into replacement set at query/rank={where}"
        )

    q_mut = qcodes != wt_code[None, :]
    n_mut = neigh_codes != wt_code[None, None, :]

    pos_inter = np.sum(n_mut & q_mut[:, None, :], axis=2)
    pos_union = np.sum(n_mut | q_mut[:, None, :], axis=2)
    posj = (pos_inter / np.maximum(pos_union, 1)).astype(np.float32)

    shared_exact = np.sum(
        n_mut
        & q_mut[:, None, :]
        & (neigh_codes == qcodes[:, None, :]),
        axis=2,
    )
    nmut_q = np.sum(q_mut, axis=1)[:, None]
    nmut_n = np.sum(n_mut, axis=2)
    exact_union = nmut_q + nmut_n - shared_exact
    exactj = (shared_exact / np.maximum(exact_union, 1)).astype(np.float32)

    esmcos = selected_cosine(
        train_emb, test_emb, idx, device, relation_batch_size
    )

    score = (
        -ham.astype(np.float32) / float(TEMPERATURE)
        + float(BETA_POS) * posj
        + float(BETA_EXACT) * exactj
        + float(BETA_ESM) * esmcos
    ).astype(np.float32)

    raww = np.exp(np.clip(score, -50.0, 20.0)).astype(np.float32)
    normw = raww / np.clip(
        raww.sum(axis=1, keepdims=True),
        h2_mod.EPS,
        None,
    )

    yy = np.asarray(bank_labels, dtype=np.float32)[idx]
    local_mass = raww.sum(axis=1).astype(np.float64)
    p_r = (
        np.sum(raww.astype(np.float64) * yy.astype(np.float64), axis=1)
        + float(PRIOR_STRENGTH) * float(train_prior)
    ) / np.clip(
        local_mass + float(PRIOR_STRENGTH),
        h2_mod.EPS,
        None,
    )
    p_r = np.clip(p_r, 1e-6, 1.0 - 1e-6).astype(np.float32)

    graph = {
        "neighbor_idx": idx.astype(np.int32),
        "hamming": ham.astype(np.uint8),
        "pos_jaccard": posj.astype(np.float32),
        "exact_jaccard": exactj.astype(np.float32),
        "esm_cosine": esmcos.astype(np.float32),
        "landscape_score": score.astype(np.float32),
        "raw_kernel_weight": raww.astype(np.float32),
        "normalized_topk_weight": normw.astype(np.float32),
        "p_r": p_r,
        "e_r": (
            h2_mod.safe_logit(p_r) - float(h2_mod.safe_logit(train_prior))
        ).astype(np.float32),
        "min_hamming_topk": ham.min(axis=1).astype(np.uint8),
        "mean_hamming_topk": ham.mean(axis=1).astype(np.float32),
        "effective_n": (
            (raww.sum(axis=1) ** 2)
            / np.clip(
                np.sum(raww ** 2, axis=1),
                h2_mod.EPS,
                None,
            )
        ).astype(np.float32),
    }
    return graph


def load_frozen_lmf(h2_mod, h2_seed_dir: Path, device):
    layout = load_json(h2_seed_dir / "lmf_feature_layout.json")
    scaler = np.load(h2_seed_dir / "variant_lmf_full/scaler.npz")
    mu = scaler["mu"].astype(np.float32)
    sd = scaler["sd"].astype(np.float32)

    model_args = SimpleNamespace(
        hidden_dim=128,
        num_heads=4,
        num_layers=2,
        ff_dim=256,
        dropout=0.10,
    )
    model = h2_mod.make_model(
        model_args,
        int(layout["token_dim"]),
    ).to(device)

    state = torch.load(
        h2_seed_dir / "variant_lmf_full/model_state.pt",
        map_location="cpu",
        weights_only=False,
    )
    model.load_state_dict(state, strict=True)
    model.eval()
    return layout, mu, sd, model


def frozen_lmf_predict(
    h2_mod,
    seed_inputs,
    graph,
    device,
    batch_size,
    loaded=None,
):
    h2_seed = seed_inputs["h2"]
    if loaded is None:
        layout_saved, mu, sd, model = load_frozen_lmf(h2_mod, h2_seed, device)
    else:
        layout_saved, mu, sd, model = loaded

    X, layout_now = h2_mod.build_lmf_tensor(
        seed_inputs["test_manifest"]["cdr3"].tolist(),
        graph,
        seed_inputs["train_manifest"]["cdr3"].tolist(),
        seed_inputs["y_train"],
        seed_inputs["train_prior"],
        AA_RATE_PRIOR_STRENGTH,
    )
    if layout_now != layout_saved:
        raise RuntimeError(
            "LMF layout drift:\n"
            f"saved={layout_saved}\n"
            f"current={layout_now}"
        )

    Xs = h2_mod.apply_scaler(X, mu, sd, layout_now)
    Xs = h2_mod.apply_variant_mask(Xs, "lmf_full", layout_now)
    z_lmf = h2_mod.predict_logits(
        model,
        Xs,
        device,
        int(batch_size),
    ).astype(np.float64)
    p_lmf = h2_mod.sigmoid_np(z_lmf).astype(np.float64)
    evidence = (
        h2_mod.safe_logit(p_lmf)
        - float(h2_mod.safe_logit(seed_inputs["train_prior"]))
    )
    p_fused = h2_mod.sigmoid_np(
        seed_inputs["z_sft"] + FIXED_ALPHA * evidence
    ).astype(np.float64)
    return p_lmf, p_fused, (layout_saved, mu, sd, model)


def seed_anchor_identity(args, seed, h2_mod, device, verbose=True):
    x = load_seed_inputs(args, seed)

    p_lmf, p_fused, loaded = frozen_lmf_predict(
        h2_mod,
        x,
        x["original_graph"],
        device,
        args.lmf_batch_size,
        loaded=None,
    )

    max_lmf_diff = float(np.max(np.abs(p_lmf - x["saved_lmf_prob"])))
    max_fused_diff = float(np.max(np.abs(p_fused - x["saved_fused_prob"])))
    auc = float(roc_auc_score(x["y"], p_fused))
    expected = float(EXPECTED_ANCHOR_PER_SEED[seed])
    auc_diff = abs(auc - expected)

    if max_lmf_diff > float(args.prob_tol):
        raise RuntimeError(
            f"seed {seed}: frozen lmf_full reproduction failed: "
            f"max |p_lmf-current - saved|={max_lmf_diff:.3e} > {args.prob_tol:.3e}"
        )
    if max_fused_diff > float(args.prob_tol):
        raise RuntimeError(
            f"seed {seed}: final fused probability reproduction failed: "
            f"max diff={max_fused_diff:.3e} > {args.prob_tol:.3e}"
        )
    if auc_diff > float(args.anchor_auc_tol):
        raise RuntimeError(
            f"seed {seed}: final AUC reproduction failed: "
            f"current={auc:.9f}, expected={expected:.9f}, diff={auc_diff:.3e}"
        )

    # Explicit neighbor cache audits for replacement branches.
    train_cdr = np.asarray(x["train_manifest"]["cdr3"].tolist(), dtype=object)
    test_cdr = np.asarray(x["test_manifest"]["cdr3"].tolist(), dtype=object)
    for method, idx in x["baseline_idx"].items():
        if np.any(idx < 0) or np.any(idx >= len(train_cdr)):
            raise RuntimeError(f"{method} seed {seed}: out-of-range neighbor index")
        selected = train_cdr[idx]
        exact = selected == test_cdr[:, None]
        if np.any(exact):
            q, r = np.argwhere(exact)[0]
            raise RuntimeError(
                f"{method} seed {seed}: exact CDR-H3 selected at query={q}, rank={r}"
            )

    if verbose:
        print(
            f"seed {seed}: PASS | final AUC={auc:.9f} | "
            f"max_lmf_prob_diff={max_lmf_diff:.3e} | "
            f"max_fused_prob_diff={max_fused_diff:.3e}"
        )

    return x, loaded, {
        "seed": seed,
        "roc_auc": auc,
        "max_lmf_prob_diff": max_lmf_diff,
        "max_fused_prob_diff": max_fused_diff,
    }


def run_preflight(args):
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.cuda.set_device(device)

    h2_mod = load_module(
        Path(args.h2_script),
        "her2_h2_s33_final_preflight",
    )

    print("\n" + "=" * 124)
    print("HER2 §3.3 RETRIEVAL-ONLY REPLACEMENT — PREFLIGHT")
    print("=" * 124)
    print("Frozen consumer : §3.2 H2 lmf_full scaler/model")
    print("Frozen fusion   : Pure-SFT + LMF evidence, alpha=1")
    print("Replaced        : Top-64 TRAIN neighbor-selection strategy only")
    print("Training        : NONE")
    print("-" * 124)

    rows = []
    for seed in SEEDS:
        _, loaded, row = seed_anchor_identity(
            args, seed, h2_mod, device, verbose=True
        )
        rows.append(row)
        del loaded
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    aucs = np.asarray([r["roc_auc"] for r in rows], dtype=np.float64)
    mean = float(aucs.mean())
    sd = sample_sd(aucs)

    if abs(mean - EXPECTED_ANCHOR_MEAN) > float(args.anchor_auc_tol):
        raise RuntimeError(
            f"Anchor mean drift: {mean:.9f} != {EXPECTED_ANCHOR_MEAN:.9f}"
        )
    if abs(sd - EXPECTED_ANCHOR_SD) > float(args.anchor_auc_tol):
        raise RuntimeError(
            f"Anchor SD drift: {sd:.9f} != {EXPECTED_ANCHOR_SD:.9f}"
        )

    out = Path(args.output_root)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "PASS",
        "scientific_question": (
            "In the final §3.2 HER2 prediction pipeline, what happens when only "
            "the Top-64 neighbor-selection retrieval strategy is replaced?"
        ),
        "frozen": [
            "Pure-SFT predictions/logits",
            "H2 canonical relation representation",
            "H2 canonical weighting inside selected support set",
            "H2 lmf_full scaler/model",
            "fusion alpha=1",
        ],
        "replaced": "Top-64 TRAIN neighbor identities",
        "anchor": {
            "roc_auc_mean": mean,
            "roc_auc_sd": sd,
            "per_seed": rows,
        },
        "training": False,
        "test_dependent_tuning": False,
    }
    dump_json(payload, out / "preflight.json")

    print("-" * 124)
    print(f"§3.2 anchor : {mean:.9f} ± {sd:.9f}")
    print("STATUS      : PASS")
    print("No model training will be performed.")
    print("=" * 124)


def evaluate_seed(args, seed, h2_mod, device):
    out = Path(args.output_root) / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    marker = out / "seed_summary.json"

    if marker.is_file() and not args.overwrite:
        print(f"[seed {seed}] reusing completed result: {marker}")
        return

    x, loaded, anchor = seed_anchor_identity(
        args, seed, h2_mod, device, verbose=True
    )

    rows = [{
        "seed": seed,
        "retriever": "retriantibody",
        **metrics(x["y"], x["saved_fused_prob"]),
    }]
    pred_out = pd.DataFrame({
        "row_index": np.arange(len(x["y"]), dtype=np.int64),
        "sample_id": x["test_manifest"]["sample_id"].astype(str),
        "cdr3": x["test_manifest"]["cdr3"].astype(str),
        "label": x["y"],
        "pure_sft_logit": x["z_sft"],
        "retriantibody_fused_prob": x["saved_fused_prob"],
    })

    method_summary = {
        "retriantibody": {
            "source": "§3.2 final frozen test artifact",
            "roc_auc": float(anchor["roc_auc"]),
        }
    }

    for method in METHODS:
        print(f"\n[seed {seed}] {DISPLAY[method]}: restoring §3.2 H2 consumer...")
        graph = build_canonical_graph_for_selected_neighbors(
            h2_mod=h2_mod,
            query_sequences=x["test_manifest"]["cdr3"].tolist(),
            bank_sequences=x["train_manifest"]["cdr3"].tolist(),
            bank_labels=x["y_train"],
            train_prior=x["train_prior"],
            train_emb=x["train_emb"],
            test_emb=x["test_emb"],
            neighbor_idx=x["baseline_idx"][method],
            device=device,
            relation_batch_size=args.relation_batch_size,
        )

        # Persist the exact graph consumed by the FINAL frozen LMF.
        h2_mod.save_graph(out / f"{method}_final_consumer_graph.npz", graph)

        p_lmf, p_fused, _ = frozen_lmf_predict(
            h2_mod,
            x,
            graph,
            device,
            args.lmf_batch_size,
            loaded=loaded,
        )
        mm = metrics(x["y"], p_fused)
        rows.append({"seed": seed, "retriever": method, **mm})

        pred_out[f"{method}_lmf_prob"] = p_lmf
        pred_out[f"{method}_fused_prob"] = p_fused

        method_summary[method] = {
            "roc_auc": mm["roc_auc"],
            "mean_hamming_top64": float(np.mean(graph["mean_hamming_topk"])),
            "mean_effective_n": float(np.mean(graph["effective_n"])),
        }
        print(
            f"  ROC-AUC={mm['roc_auc']:.9f} | "
            f"mean Hamming={method_summary[method]['mean_hamming_top64']:.4f}"
        )

    pd.DataFrame(rows).to_csv(out / "test_metrics.csv", index=False)
    pred_out.to_csv(out / "test_predictions.csv", index=False)

    payload = {
        "seed": seed,
        "anchor_identity": anchor,
        "methods": method_summary,
        "protocol": {
            "retrieval_bank": "TRAIN only",
            "k": K,
            "exact_cdr3_matches_excluded": True,
            "baseline_input": "canonical full antibody sequence",
            "retriantibody_input": "10-aa CDR-H3",
            "frozen_consumer": "§3.2 H2 lmf_full",
            "frozen_relation_features": True,
            "frozen_lmf_scaler_model": True,
            "fusion_alpha": FIXED_ALPHA,
            "training": False,
            "test_tuning": False,
        },
    }
    dump_json(payload, marker)

    del loaded
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def run_evaluate(args):
    # Require preflight to have passed first.
    preflight = Path(args.output_root) / "preflight.json"
    if not preflight.is_file():
        raise RuntimeError(
            f"Missing {preflight}. Run --stage preflight first."
        )
    pf = load_json(preflight)
    if pf.get("status") != "PASS":
        raise RuntimeError("Preflight status is not PASS")

    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.cuda.set_device(device)

    h2_mod = load_module(
        Path(args.h2_script),
        "her2_h2_s33_final_evaluate",
    )

    for seed in SEEDS:
        print("\n" + "=" * 124)
        print(f"HER2 §3.3 FINAL RETRIEVAL-ONLY REPLACEMENT | seed={seed}")
        print("=" * 124)
        evaluate_seed(args, seed, h2_mod, device)

    print("\nEVALUATION COMPLETE — no model training was performed.")


def run_summarize(args):
    out = Path(args.output_root)
    rows = []

    for seed in SEEDS:
        p = out / f"seed_{seed}/test_metrics.csv"
        if not p.is_file():
            raise FileNotFoundError(
                f"Missing {p}. Run --stage evaluate first."
            )
        df = pd.read_csv(p)
        rows.append(df)

    all_df = pd.concat(rows, ignore_index=True)
    need = {"seed", "retriever", "roc_auc"}
    miss = need - set(all_df.columns)
    if miss:
        raise RuntimeError(f"Metrics missing columns {sorted(miss)}")

    order = list(METHODS) + ["retriantibody"]
    summary_rows = []
    for method in order:
        z = all_df[all_df["retriever"] == method].sort_values("seed")
        if len(z) != len(SEEDS):
            raise RuntimeError(f"{method}: expected {len(SEEDS)} seed rows, got {len(z)}")
        auc = z["roc_auc"].to_numpy(np.float64)
        summary_rows.append({
            "retriever": method,
            "roc_auc_mean": float(auc.mean()),
            "roc_auc_sd": sample_sd(auc),
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "summary_3seed_mean_sd.csv", index=False)

    retri = (
        all_df[all_df["retriever"] == "retriantibody"]
        .sort_values("seed")
        .set_index("seed")["roc_auc"]
    )
    paired = []
    for method in METHODS:
        base = (
            all_df[all_df["retriever"] == method]
            .sort_values("seed")
            .set_index("seed")["roc_auc"]
        )
        if list(base.index) != list(retri.index):
            raise RuntimeError(f"{method}: seed alignment mismatch")
        d = retri.to_numpy(np.float64) - base.to_numpy(np.float64)
        paired.append({
            "contrast": f"RetriAntibody - {DISPLAY[method]}",
            "mean_delta_auc": float(d.mean()),
            "sd_delta_auc": sample_sd(d),
            "positive_seeds": int(np.sum(d > 0)),
            "n_seeds": int(len(d)),
        })
    paired_df = pd.DataFrame(paired)
    paired_df.to_csv(out / "paired_auc_deltas.csv", index=False)

    retri_row = summary[summary["retriever"] == "retriantibody"].iloc[0]
    if abs(float(retri_row["roc_auc_mean"]) - EXPECTED_ANCHOR_MEAN) > 5e-7:
        raise RuntimeError("Final RetriAntibody mean does not reproduce §3.2 anchor")
    if abs(float(retri_row["roc_auc_sd"]) - EXPECTED_ANCHOR_SD) > 5e-7:
        raise RuntimeError("Final RetriAntibody SD does not reproduce §3.2 anchor")

    print("\n" + "=" * 126)
    print("HER2 §3.3 — FINAL RETRIEVAL-ONLY REPLACEMENT")
    print("Primary endpoint: TEST ROC-AUC, 3-seed mean ± sample SD")
    print("Frozen: §3.2 Pure-SFT + H2 lmf_full + alpha=1; replaced: Top-64 neighbor selector only")
    print("-" * 126)
    for method in order:
        r = summary[summary["retriever"] == method].iloc[0]
        print(
            f"{DISPLAY[method]:24s}: "
            f"{float(r['roc_auc_mean']):.6f} ± {float(r['roc_auc_sd']):.6f}"
        )
    print("\nPaired AUC deltas:")
    for _, r in paired_df.iterrows():
        print(
            f"{r['contrast']:42s}: "
            f"{float(r['mean_delta_auc']):+.6f} ± {float(r['sd_delta_auc']):.6f} | "
            f"positive seeds={int(r['positive_seeds'])}/{int(r['n_seeds'])}"
        )
    print("=" * 126)

    payload = {
        "experiment": "her2_s33_retrieval_only_replacement_final",
        "primary_endpoint": "TEST ROC-AUC",
        "reporting": "3-seed mean ± sample SD",
        "protocol": {
            "anchor": "§3.2 final Pure-SFT + H2 lmf_full, alpha=1",
            "replaced_component": "Top-64 TRAIN neighbor-selection retrieval strategy",
            "frozen_downstream": [
                "Pure-SFT logits",
                "canonical H2 relation descriptors",
                "canonical H2 support weighting",
                "10x123 LMF representation",
                "lmf_full scaler/model",
                "alpha=1 fusion",
            ],
            "training": False,
            "test_tuning": False,
        },
        "summary": summary.to_dict(orient="records"),
        "paired_auc_deltas": paired_df.to_dict(orient="records"),
    }
    dump_json(payload, out / "final_summary.json")


def main():
    args = parse_args()

    if args.stage in ("preflight", "all"):
        run_preflight(args)
    if args.stage in ("evaluate", "all"):
        run_evaluate(args)
    if args.stage in ("summarize", "all"):
        run_summarize(args)


if __name__ == "__main__":
    main()
