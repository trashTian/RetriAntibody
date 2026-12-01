#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Retrieval-strategy comparison for SARS-CoV-2 status prediction.

Starting from the frozen final RetriAntibody pipeline, only the K=2 context
selector is replaced by Levenshtein, BLOSUM62, pretrained ESM2 cosine, or
AntiBERTy cosine retrieval.

The reference checkpoint, trained Same-Run ICL consumer, query population,
prediction-fusion correction, and all remaining components are kept fixed.
No model retraining or test-set tuning is performed.
"""

from __future__ import annotations

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import gc
from collections import defaultdict
import json
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_from_disk
from sklearn.metrics import roc_auc_score, average_precision_score

# Exact FINAL §3.2 ICL loader/inference implementation.
try:
    import run_main as fast
except Exception as exc:
    raise RuntimeError(
        "Cannot import task4_runlevel_postprocess_fastfill_v1.py from the "
        "current scripts directory. Put that validated file next to this script."
    ) from exc

# Reuse only the cached-neighbor episode dataset; NO training API is used.
try:
    import paired_context_utils as paired
except Exception as exc:
    raise RuntimeError(
        "Cannot import task4_rq2_paired_context_selection_10fold_v2_standalone.py "
        "from the current scripts directory."
    ) from exc

# Compatibility patch for the historical standalone module: some saved copies
# omitted `from collections import defaultdict`, although eligible_query_indices
# uses that symbol. Injecting it here changes no scientific behavior.
if not hasattr(paired, "defaultdict"):
    paired.defaultdict = defaultdict


ROOT = Path("/HARD-DRIVE/GPJ/drugDiscovery/sars")
K = 2
SEED = 888
EPS = 1e-8

METHODS = ("levenshtein", "blosum62", "esm2", "antiberty")
DISPLAY = {
    "levenshtein": "Levenshtein",
    "blosum62": "BLOSUM62",
    "esm2": "ESM2 cosine",
    "antiberty": "AntiBERTy cosine",
    "retriantibody": "RetriAntibody",
}

EXPECTED_ANCHOR_MEAN = 0.947184
EXPECTED_ANCHOR_SD = 0.023768
# This is intentionally looser than floating-point equality because the printed
# historical summary was rounded to 6 decimals.
ANCHOR_SUMMARY_TOL = 5e-6


def parse_args():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Task4 §3.3 final retrieval-only replacement audit",
    )
    p.add_argument(
        "--stage",
        choices=["preflight", "fold", "launch", "summarize", "all"],
        default="preflight",
    )
    p.add_argument("--outer_fold", type=int, default=0)
    p.add_argument("--folds", type=str, default="0,1,2,3,4,5,6,7,8,9")
    p.add_argument("--methods", type=str, default=",".join(METHODS))
    p.add_argument("--devices", type=str, default="0,1,2,3")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)

    p.add_argument(
        "--data_base_dir",
        type=str,
        default=str(ROOT / "QAS/stage2_sft_sars_10fold_seed888_clean"),
    )
    p.add_argument(
        "--pure_model_base_dir",
        type=str,
        default=str(ROOT / "trained_models/sft/sft_sars_clean_seed888"),
    )
    p.add_argument(
        "--pure_result_root",
        type=str,
        default=str(ROOT / "results/sars_pure_sft_seed888"),
    )
    p.add_argument(
        "--icl_model_root",
        type=str,
        default=str(
            ROOT
            / "trained_models/task4_repertoire_context_icl_k2_outer10_final_v1_seed888"
        ),
    )
    p.add_argument(
        "--cache_root",
        type=str,
        default=str(ROOT / "results/task4_retrieval_strategy_fullcache_v1"),
    )
    p.add_argument(
        "--anchor_icl_root",
        type=str,
        default=str(ROOT / "results/task4_fastfill_icl_rag_v1_seed888"),
    )
    p.add_argument(
        "--rag_root",
        type=str,
        default=str(ROOT / "results/task4_residual_retrieval_diagnostic_v1_seed888"),
    )
    p.add_argument(
        "--output_root",
        type=str,
        default=str(ROOT / "results/task4_s33_retrieval_only_replacement_final"),
    )

    # Fields required by the exact historical model constructor / tokenizer.
    p.add_argument(
        "--qwen_path",
        type=str,
        default="/HARD-DRIVE/GPJ/drugDiscovery/LLMModels/Qwen3-0.6B",
    )
    p.add_argument(
        "--esm_path",
        type=str,
        default="/HARD-DRIVE/GPJ/drugDiscovery/LLMModels/esm2_t33_650M_UR50D",
    )
    p.add_argument(
        "--mlp_ckpt",
        type=str,
        default=str(ROOT / "trained_models/pretrained/stage1_projector_weights.pt"),
    )
    p.add_argument("--esm_strategy", type=str, default="lora")
    p.add_argument("--qwen_strategy", type=str, default="lora")
    p.add_argument("--projector_lr", type=float, default=1e-4)
    p.add_argument("--esm_lr", type=float, default=5e-5)

    p.add_argument("--min_run_size", type=int, default=9)
    p.add_argument("--infer_batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def parse_csv_ints(x):
    vals = sorted({int(v.strip()) for v in str(x).split(",") if v.strip()})
    if not vals or any(v < 0 or v > 9 for v in vals):
        raise ValueError("--folds must contain values from 0..9")
    return vals


def parse_methods(x):
    vals = []
    for v in str(x).split(","):
        v = v.strip().lower()
        if not v:
            continue
        if v not in METHODS:
            raise ValueError(f"Unknown method {v!r}; allowed={METHODS}")
        if v not in vals:
            vals.append(v)
    if not vals:
        raise ValueError("No methods requested")
    return vals


def parse_devices(x):
    vals = [v.strip() for v in str(x).split(",") if v.strip()]
    if not vals:
        raise ValueError("--devices is empty")
    return vals


def dump_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=True)


def sigmoid_np(z):
    z = np.asarray(z, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def logit_np(p):
    p = np.asarray(p, dtype=np.float64)
    p = np.clip(p, EPS, 1.0 - EPS)
    return np.log(p) - np.log1p(-p)


def mean_sd(x):
    a = np.asarray(x, dtype=np.float64)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


def seq_metrics_from_logit(y, z):
    y = np.asarray(y, dtype=np.int64)
    z = np.asarray(z, dtype=np.float64)
    p = sigmoid_np(z)
    return {
        "AUC": float(roc_auc_score(y, p)),
        "PR_AUC": float(average_precision_score(y, p)),
    }


def fold_data(args, fold):
    p = Path(args.data_base_dir) / f"fold_{fold}"
    if not p.is_dir():
        raise FileNotFoundError(p)
    ds = load_from_disk(str(p))
    return ds["train"], ds["test"]


def cache_path(args, fold, method):
    return Path(args.cache_root) / f"fold_{fold}" / f"test_{method}_top2.npz"


def load_test_cache(args, fold, method, test_raw):
    p = cache_path(args, fold, method)
    if not p.is_file():
        raise FileNotFoundError(p)
    z = np.load(p, allow_pickle=False)
    idx = np.asarray(z["neighbor_idx"], dtype=np.int64)
    sim = np.asarray(z["neighbor_sim"], dtype=np.float32)
    sid = np.asarray(z["sample_id"], dtype=np.int64)
    expected = np.asarray(test_raw["sample_id"], dtype=np.int64)
    if idx.shape != (len(test_raw), K):
        raise RuntimeError(f"{p}: neighbor_idx shape={idx.shape}, expected={(len(test_raw), K)}")
    if sim.shape != (len(test_raw), K):
        raise RuntimeError(f"{p}: neighbor_sim shape={sim.shape}, expected={(len(test_raw), K)}")
    if not np.array_equal(sid, expected):
        raise RuntimeError(f"{p}: sample_id order mismatch")
    return idx, sim


def anchor_icl_path(args, fold):
    return (
        Path(args.anchor_icl_root)
        / "icl"
        / f"fold_{fold}"
        / "sequence_predictions_icl_draw0.csv.gz"
    )


def rag_prediction_path(args, fold):
    return Path(args.rag_root) / f"fold_{fold}" / "test_predictions_all_methods.csv"


def load_frozen_e0(args, fold):
    p = rag_prediction_path(args, fold)
    if not p.is_file():
        raise FileNotFoundError(p)
    df = pd.read_csv(p)
    required = {
        "sample_id",
        "label",
        "pure_sft_logit",
        "E0_vanilla_label_probability",
    }
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"{p}: missing columns {sorted(missing)}")
    df = df.copy()
    df["sample_id"] = df["sample_id"].astype(np.int64)
    df["label"] = df["label"].astype(np.int64)
    df["delta_e0"] = (
        logit_np(df["E0_vanilla_label_probability"].to_numpy(np.float64))
        - df["pure_sft_logit"].to_numpy(np.float64)
    )
    if not np.all(np.isfinite(df["delta_e0"].to_numpy(np.float64))):
        raise RuntimeError(f"{p}: non-finite E0 correction")
    return df[["sample_id", "label", "pure_sft_logit", "delta_e0"]]


def fuse_with_frozen_e0(pred, e0_df, source_name):
    required = {"sample_id", "label", "pure_logit", "model_logit"}
    missing = required - set(pred.columns)
    if missing:
        raise RuntimeError(f"{source_name}: missing prediction columns {sorted(missing)}")

    x = pred.copy()
    x["sample_id"] = x["sample_id"].astype(np.int64)
    x["label"] = x["label"].astype(np.int64)
    x = x.merge(
        e0_df,
        on="sample_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_e0"),
    )
    if x["delta_e0"].isna().any():
        bad = x.loc[x["delta_e0"].isna(), "sample_id"].head(10).tolist()
        raise RuntimeError(f"{source_name}: E0 alignment missing sample IDs: {bad}")
    if not np.array_equal(
        x["label"].to_numpy(np.int64),
        x["label_e0"].to_numpy(np.int64),
    ):
        raise RuntimeError(f"{source_name}: label mismatch after E0 merge")

    # Critical identity check: ICL predictions and E0 artifact must use exactly
    # the same Pure-SFT base logit for every evaluated query.
    base_diff = np.max(
        np.abs(
            x["pure_logit"].to_numpy(np.float64)
            - x["pure_sft_logit"].to_numpy(np.float64)
        )
    )
    if base_diff > 1e-5:
        raise RuntimeError(
            f"{source_name}: Pure-SFT base mismatch vs E0 artifact; max_abs={base_diff:.6g}"
        )

    x["final_logit"] = (
        x["model_logit"].to_numpy(np.float64)
        + x["delta_e0"].to_numpy(np.float64)
    )
    x["final_probability"] = sigmoid_np(x["final_logit"].to_numpy(np.float64))
    x["icl_probability"] = sigmoid_np(x["model_logit"].to_numpy(np.float64))
    return x, float(base_diff)


def load_anchor_fold(args, fold):
    p = anchor_icl_path(args, fold)
    if not p.is_file():
        raise FileNotFoundError(p)
    pred = pd.read_csv(p)
    e0 = load_frozen_e0(args, fold)
    fused, base_diff = fuse_with_frozen_e0(pred, e0, f"anchor fold {fold}")
    y = fused["label"].to_numpy(np.int64)
    m_icl = seq_metrics_from_logit(y, fused["model_logit"].to_numpy(np.float64))
    m_final = seq_metrics_from_logit(y, fused["final_logit"].to_numpy(np.float64))
    return fused, m_icl, m_final, base_diff


def assert_anchor_summary(args, verbose=True):
    rows = []
    for fold in parse_csv_ints(args.folds):
        fused, m_icl, m_final, base_diff = load_anchor_fold(args, fold)
        rows.append({
            "fold": fold,
            "n": int(len(fused)),
            "ICL_AUC": m_icl["AUC"],
            "ICL_PR_AUC": m_icl["PR_AUC"],
            "Final_AUC": m_final["AUC"],
            "Final_PR_AUC": m_final["PR_AUC"],
            "base_max_abs_diff": base_diff,
        })
    df = pd.DataFrame(rows).sort_values("fold")
    mean_auc, sd_auc = mean_sd(df["Final_AUC"])
    mean_icl, sd_icl = mean_sd(df["ICL_AUC"])

    if len(df) == 10:
        if abs(mean_auc - EXPECTED_ANCHOR_MEAN) > ANCHOR_SUMMARY_TOL:
            raise RuntimeError(
                "§3.2 anchor mean mismatch: "
                f"got {mean_auc:.9f}, expected ~{EXPECTED_ANCHOR_MEAN:.6f}"
            )
        if abs(sd_auc - EXPECTED_ANCHOR_SD) > ANCHOR_SUMMARY_TOL:
            raise RuntimeError(
                "§3.2 anchor SD mismatch: "
                f"got {sd_auc:.9f}, expected ~{EXPECTED_ANCHOR_SD:.6f}"
            )

    if verbose:
        print("\n" + "=" * 126)
        print("TASK4 §3.2 FINAL ANCHOR IDENTITY CHECK")
        print("=" * 126)
        print(f"ICL K=2          : {mean_icl:.6f} ± {sd_icl:.6f}")
        print(f"ICL K=2 + E0     : {mean_auc:.6f} ± {sd_auc:.6f}")
        print("STATUS            : PASS")
        print("=" * 126)
    return df


def preflight(args):
    folds = parse_csv_ints(args.folds)
    methods = parse_methods(args.methods)

    # Exact final anchor first. If this fails, baseline results are not allowed.
    anchor_df = assert_anchor_summary(args, verbose=True)

    rows = []
    for fold in folds:
        _, test_raw = fold_data(args, fold)
        test_ids = np.asarray(test_raw["sample_id"], dtype=np.int64)

        # Frozen final model artifacts.
        pure_model = fast.outer_pure_model_path(args, fold)
        icl_delta = fast.icl_delta_path(args, fold)
        pure_pred = fast.pure_prediction_path(args, fold)
        for p in (pure_model, icl_delta, pure_pred, anchor_icl_path(args, fold), rag_prediction_path(args, fold)):
            if not Path(p).is_file():
                raise FileNotFoundError(p)

        # Baseline caches.
        for method in methods:
            idx, _ = load_test_cache(args, fold, method, test_raw)
            ds = paired.GenericSimilarityEpisodeDataset(
                raw_ds=test_raw,
                neighbor_idx=idx,
                neighbor_sim=np.ones_like(idx, dtype=np.float32),
                K=K,
                min_run_size=args.min_run_size,
                context_repeat=0,
            )
            qrows = np.asarray(ds.query_indices, dtype=np.int64)
            qids = test_ids[qrows]

            anchor = pd.read_csv(anchor_icl_path(args, fold), usecols=["sample_id"])
            anchor_ids = anchor["sample_id"].to_numpy(np.int64)
            if not np.array_equal(qids, anchor_ids):
                raise RuntimeError(
                    f"fold {fold} {method}: query population/order differs from §3.2 anchor"
                )

        rows.append({
            "fold": fold,
            "n_test": int(len(test_raw)),
            "n_anchor_queries": int(anchor_df.loc[anchor_df.fold == fold, "n"].iloc[0]),
            "pure_model": str(pure_model),
            "icl_delta": str(icl_delta),
        })
        print(f"fold {fold}: PASS | baseline caches + frozen final model + anchor aligned")

    out = Path(args.output_root)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "preflight_by_fold.csv", index=False)
    anchor_df.to_csv(out / "anchor_per_fold.csv", index=False)

    manifest = {
        "experiment": "task4_s33_retrieval_only_replacement_final",
        "scientific_question": (
            "In the §3.2 final Task4 pipeline, what happens when only the K=2 "
            "context-retrieval strategy is replaced?"
        ),
        "frozen_components": [
            "outer-fold Pure-SFT checkpoint",
            "final trained K=2 ICL adapter",
            "final ICL architecture and prompt",
            "K=2 information budget",
            "query population",
            "frozen E0 per-query correction",
            "fusion z_final = z_ICL + delta_E0",
        ],
        "replaced_component": "K=2 context selector only",
        "baseline_methods": list(methods),
        "RetriAntibody_anchor": {
            "mean_sequence_AUC": EXPECTED_ANCHOR_MEAN,
            "sample_SD": EXPECTED_ANCHOR_SD,
        },
        "training_performed": False,
        "test_tuning": False,
    }
    dump_json(manifest, out / "protocol_manifest.json")

    print("\nPREFLIGHT PASS — no training will be performed.")


def infer_one_method(args, fold, method, model, qtok, etok, pure_logit_by_id, test_raw, device):
    idx, sim = load_test_cache(args, fold, method, test_raw)
    ds = paired.GenericSimilarityEpisodeDataset(
        raw_ds=test_raw,
        neighbor_idx=idx,
        neighbor_sim=sim,
        K=K,
        min_run_size=args.min_run_size,
        context_repeat=0,
    )

    collator = fast.RepertoireEpisodeCollator(etok, include_metadata=True)
    pred = fast.infer_episode_dataset(
        model,
        ds,
        collator,
        args.infer_batch_size,
        device,
        pure_logit_by_id,
        args.num_workers,
    )
    pred["retriever"] = method
    return pred


def run_fold(args, fold):
    fold = int(fold)
    methods = parse_methods(args.methods)
    if fold < 0 or fold > 9:
        raise ValueError("--outer_fold must be 0..9")

    outdir = Path(args.output_root) / f"fold_{fold}"
    outdir.mkdir(parents=True, exist_ok=True)
    done = outdir / "metrics.json"
    if done.exists() and not args.overwrite:
        print(f"[fold {fold}] complete -> SKIP: {done}")
        return

    _, test_raw = fold_data(args, fold)
    anchor_fused, anchor_icl_m, anchor_final_m, _ = load_anchor_fold(args, fold)
    anchor_ids = anchor_fused["sample_id"].to_numpy(np.int64)

    qtok, etok, neg_id, pos_id = fast.get_tokenizers(args)
    pure_df = fast.load_pure_test_predictions(args, fold, test_raw)
    pure_logit_by_id = {
        int(r.sample_id): float(r.logit)
        for r in pure_df.itertuples()
    }

    model = fast.load_icl_model(args, fold, qtok, neg_id, pos_id)
    device = torch.device(args.device)
    model.to(device)
    model.eval()

    e0 = load_frozen_e0(args, fold)
    result = {
        "fold": fold,
        "RetriAntibody": {
            "ICL": anchor_icl_m,
            "Final": anchor_final_m,
            "n": int(len(anchor_fused)),
        },
        "methods": {},
    }

    # Save exact §3.2 anchor alongside replacements for provenance.
    anchor_fused.to_csv(
        outdir / "retriantibody_final_predictions.csv.gz",
        index=False,
        compression="gzip",
    )

    for method in methods:
        print("\n" + "=" * 110)
        print(f"FOLD {fold} | {DISPLAY[method]} | FROZEN FINAL ICL ADAPTER | INFERENCE ONLY")
        print("=" * 110)

        pred = infer_one_method(
            args=args,
            fold=fold,
            method=method,
            model=model,
            qtok=qtok,
            etok=etok,
            pure_logit_by_id=pure_logit_by_id,
            test_raw=test_raw,
            device=device,
        )

        ids = pred["sample_id"].to_numpy(np.int64)
        if not np.array_equal(ids, anchor_ids):
            raise RuntimeError(
                f"fold {fold} {method}: prediction query population/order != §3.2 anchor"
            )

        fused, base_diff = fuse_with_frozen_e0(pred, e0, f"fold {fold} {method}")
        y = fused["label"].to_numpy(np.int64)
        icl_m = seq_metrics_from_logit(y, fused["model_logit"].to_numpy(np.float64))
        final_m = seq_metrics_from_logit(y, fused["final_logit"].to_numpy(np.float64))

        fused.to_csv(
            outdir / f"{method}_final_predictions.csv.gz",
            index=False,
            compression="gzip",
        )

        result["methods"][method] = {
            "ICL": icl_m,
            "Final": final_m,
            "n": int(len(fused)),
            "pure_base_max_abs_diff_vs_E0": base_diff,
        }
        print(
            f"fold={fold} {DISPLAY[method]} | "
            f"ICL AUC={icl_m['AUC']:.6f} | "
            f"FINAL(+frozen E0) AUC={final_m['AUC']:.6f}"
        )

    dump_json(result, done)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def child_cmd(args, fold):
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--stage", "fold",
        "--outer_fold", str(fold),
        "--folds", args.folds,
        "--methods", args.methods,
        "--device", "cuda:0",
        "--data_base_dir", args.data_base_dir,
        "--pure_model_base_dir", args.pure_model_base_dir,
        "--pure_result_root", args.pure_result_root,
        "--icl_model_root", args.icl_model_root,
        "--cache_root", args.cache_root,
        "--anchor_icl_root", args.anchor_icl_root,
        "--rag_root", args.rag_root,
        "--output_root", args.output_root,
        "--qwen_path", args.qwen_path,
        "--esm_path", args.esm_path,
        "--mlp_ckpt", args.mlp_ckpt,
        "--esm_strategy", args.esm_strategy,
        "--qwen_strategy", args.qwen_strategy,
        "--projector_lr", str(args.projector_lr),
        "--esm_lr", str(args.esm_lr),
        "--min_run_size", str(args.min_run_size),
        "--infer_batch_size", str(args.infer_batch_size),
        "--num_workers", str(args.num_workers),
        "--worker",
    ]
    if args.overwrite:
        cmd.append("--overwrite")
    return cmd


def run_logged(cmd, gpu, log_path):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as f:
        proc = subprocess.run(
            cmd,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if proc.returncode != 0:
        tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-100:])
        raise RuntimeError(
            f"Child failed on physical GPU {gpu}; log={log_path}\n{tail}"
        )


def launch(args):
    folds = parse_csv_ints(args.folds)
    devices = parse_devices(args.devices)
    queues = {gpu: [] for gpu in devices}
    for i, fold in enumerate(folds):
        queues[devices[i % len(devices)]].append(fold)

    def worker(gpu, fs):
        for fold in fs:
            done = Path(args.output_root) / f"fold_{fold}" / "metrics.json"
            if done.exists() and not args.overwrite:
                print(f"[SKIP] fold={fold} already complete")
                continue
            log = Path(args.output_root) / "logs" / f"fold_{fold}.log"
            print(f"[START] fold={fold} physical_gpu={gpu} log={log}", flush=True)
            run_logged(child_cmd(args, fold), gpu, log)
            print(f"[DONE ] fold={fold}", flush=True)

    failures = []
    with ThreadPoolExecutor(max_workers=len(devices)) as ex:
        futs = {ex.submit(worker, gpu, fs): (gpu, fs) for gpu, fs in queues.items() if fs}
        for fut in as_completed(futs):
            gpu, fs = futs[fut]
            try:
                fut.result()
            except Exception as exc:
                failures.append((gpu, fs, str(exc)))
    if failures:
        msg = "\n\n".join(f"gpu={g} folds={fs}\n{err}" for g, fs, err in failures)
        raise RuntimeError(f"One or more GPU queues failed:\n{msg}")


def summarize(args):
    folds = parse_csv_ints(args.folds)
    methods = parse_methods(args.methods)

    # Do not summarize any baseline until the final anchor passes again.
    anchor_df = assert_anchor_summary(args, verbose=False)

    rows = []
    for fold in folds:
        p = Path(args.output_root) / f"fold_{fold}" / "metrics.json"
        if not p.is_file():
            raise FileNotFoundError(p)
        x = json.loads(p.read_text(encoding="utf-8"))
        rows.append({
            "fold": fold,
            "method": "retriantibody",
            "AUC": float(x["RetriAntibody"]["Final"]["AUC"]),
            "PR_AUC": float(x["RetriAntibody"]["Final"]["PR_AUC"]),
        })
        for method in methods:
            m = x["methods"][method]["Final"]
            rows.append({
                "fold": fold,
                "method": method,
                "AUC": float(m["AUC"]),
                "PR_AUC": float(m["PR_AUC"]),
            })

    per_fold = pd.DataFrame(rows).sort_values(["method", "fold"]).reset_index(drop=True)
    out = Path(args.output_root)
    out.mkdir(parents=True, exist_ok=True)
    per_fold.to_csv(out / "per_fold_metrics.csv", index=False)

    summary_rows = []
    order = list(methods) + ["retriantibody"]
    for method in order:
        g = per_fold[per_fold.method == method].sort_values("fold")
        auc_mean, auc_sd = mean_sd(g.AUC)
        pr_mean, pr_sd = mean_sd(g.PR_AUC)
        summary_rows.append({
            "method": method,
            "display": DISPLAY[method],
            "roc_auc_mean": auc_mean,
            "roc_auc_sd": auc_sd,
            "pr_auc_mean": pr_mean,
            "pr_auc_sd": pr_sd,
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out / "summary_10fold_mean_sd.csv", index=False)

    retri = (
        per_fold[per_fold.method == "retriantibody"]
        .sort_values("fold")["AUC"]
        .to_numpy(np.float64)
    )
    delta_rows = []
    for method in methods:
        b = (
            per_fold[per_fold.method == method]
            .sort_values("fold")["AUC"]
            .to_numpy(np.float64)
        )
        d = retri - b
        dm, ds = mean_sd(d)
        delta_rows.append({
            "contrast": f"RetriAntibody - {DISPLAY[method]}",
            "mean_delta_auc": dm,
            "sd_delta_auc": ds,
            "positive_folds": int(np.sum(d > 0)),
            "n_folds": int(len(d)),
        })
    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(out / "paired_auc_deltas_vs_retriantibody.csv", index=False)

    print("\n" + "=" * 126)
    print("TASK4 §3.3 — FINAL RETRIEVAL-ONLY REPLACEMENT")
    print("Primary endpoint: sequence-level ROC-AUC, 10-fold mean ± sample SD")
    print("Frozen: final §3.2 ICL adapter + prompt + E0 correction; replaced: K=2 context selector only")
    print("-" * 126)
    for r in summary_df.itertuples():
        print(f"{r.display:<24s}: {r.roc_auc_mean:.6f} ± {r.roc_auc_sd:.6f}")
    print("\nPaired AUC deltas:")
    for r in delta_df.itertuples():
        print(
            f"{r.contrast:<42s}: {r.mean_delta_auc:+.6f} ± {r.sd_delta_auc:.6f} "
            f"| positive folds={r.positive_folds}/{r.n_folds}"
        )
    print("=" * 126)

    final = {
        "anchor_verified": True,
        "anchor_mean_auc": float(anchor_df.Final_AUC.mean()),
        "anchor_sd_auc": float(anchor_df.Final_AUC.std(ddof=1)),
        "summary": summary_rows,
        "paired_deltas": delta_rows,
    }
    dump_json(final, out / "final_summary.json")


def main():
    args = parse_args()
    if K != 2:
        raise RuntimeError("Frozen Task4 final protocol requires K=2")

    if args.stage == "preflight":
        preflight(args)
    elif args.stage == "fold":
        run_fold(args, args.outer_fold)
    elif args.stage == "launch":
        # Enforce anchor check once in the parent before launching GPU workers.
        preflight(args)
        launch(args)
    elif args.stage == "summarize":
        summarize(args)
    elif args.stage == "all":
        # launch() performs the mandatory anchor/preflight gate once.
        launch(args)
        summarize(args)
    else:
        raise ValueError(args.stage)


if __name__ == "__main__":
    main()
