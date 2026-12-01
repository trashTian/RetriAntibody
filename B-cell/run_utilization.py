#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
B-cell FINAL contextual ICL / ICL+RAG experiment
=================================================

Goal
----
Fill the two missing cells in the frozen B-cell 2x2 table as quickly and
cleanly as possible:

                    no RAG                   RAG
no ICL              Pure-SFT                 Pure-SFT + RAG   [already frozen]
ICL                 THIS: ICL                THIS: ICL + RAG

This script deliberately reuses the already-validated P4-1 context-consumer
machinery instead of inventing a new ICL interface.

Key protocol
------------
* Base initialization: exact retained HighCap-v3 Pure-SFT checkpoint.
* Candidate set: frozen Pure-SFT top-2 classes.
* Context consumer: Qwen LoRA/DoRA + Qwen Norm only.
* ESM, projector, Qwen input embeddings, Qwen lm_head: frozen.
* K = 8 references per candidate (16 total), frozen from the validated P4-1 recipe.
* Continuation training context is NON-RETRIEVAL:
    - references are class-conditioned TRAIN examples;
    - selection is deterministic pseudo-random / query-similarity independent;
    - exact query-sequence copies are excluded;
    - therefore training does not use RAG.
* Context dropout = 0.20, frozen from the validated P4-1 recipe.
* TRAIN is split by exact-sequence group into meta-train/meta-valid.
* Training candidate pairs come from frozen Pure-SFT TRAIN logits.
  If historical TRAIN cache does not contain logits (the common case), this
  script generates them once from the retained Pure-SFT checkpoint and caches
  them locally. No precomputed cross-fitted episodic artifact is required.
* The hard/easy episode schedule is rebuilt deterministically from retained TRAIN
  top-2 margins inside meta-train.
* Checkpoint selection uses meta-valid only.
* TEST is touched only after the checkpoint is frozen.

Two TEST views from the SAME trained checkpoint
-----------------------------------------------
1) ICL (no RAG):
   fixed global class-conditioned reference banks; no similarity search.

2) ICL + RAG:
   existing frozen CDR3_ESM TRAIN-only retrieval cache.

Context contribution is isolated exactly as in the validated P4-1 design:

    delta_context(q) = margin_context(q) - margin_no_context(q)

and fused onto the canonical frozen Pure-SFT top-2 margin with beta=1:

    margin_final = margin_PureSFT + delta_context

Thus this script measures context usefulness without replacing the strong
Pure-SFT predictor.

Required companion file
-----------------------
Place next to this script:
    bcell_icl_legacy_core_v2.py

The companion is a frozen copy of the previously validated
train_bcell_relational_grouped_icl_rag_v1.py utility/model implementation.

Recommended execution
---------------------
Use the supplied 3-GPU launcher / terminal commands.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("NCCL_P2P_DISABLE", "1")
os.environ.setdefault("NCCL_IB_DISABLE", "1")

import numpy as np
import torch


NUM_CLASSES = 6
LABEL_NAMES = {
    0: "Immature B cell",
    1: "Transitional B cell",
    2: "Mature B cell",
    3: "Plasmacytes PC",
    4: "Memory IgD-",
    5: "Memory IgD+",
}


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="FINAL B-cell contextual ICL / ICL+RAG 10-fold experiment",
    )

    p.add_argument("--fold_idx", type=int, default=0)
    p.add_argument("--seed", type=int, default=888)
    p.add_argument("--summarize_only", action="store_true")
    p.add_argument("--summary_folds", default="0,1,2,3,4,5,6,7,8,9")

    p.add_argument(
        "--legacy_core",
        default="./bcell_icl_legacy_core_v2.py",
        help="Frozen helper copied from validated P4-1 script.",
    )
    p.add_argument(
        "--sft_script",
        default="./sft_bcell_native_highcap_v3.py",
    )

    p.add_argument(
        "--data_base_dir",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/QAs/"
            "stage2_sft_bcell_10holdout_seed888_clean"
        ),
    )
    p.add_argument(
        "--prepared_base_dir",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/analysis/"
            "bcell_crossfitted_episodic_icl_v1"
        ),
    )
    p.add_argument(
        "--retained_cache_base_dir",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/analysis/"
            "bcell_highcap_retained_cache_v1"
        ),
    )
    p.add_argument(
        "--retrieval_base_dir",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/analysis/"
            "bcell_cdr3_aware_retrieval_crossfold_confirmation_v1"
        ),
    )
    p.add_argument(
        "--output_base_dir",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/trained_models/SFT/"
            "bcell_contextual_icl_and_rag_10fold_final_v3"
        ),
    )
    p.add_argument(
        "--projected_cache_base_dir",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/analysis/"
            "bcell_contextual_icl_and_rag_10fold_final_v3_projected_cache"
        ),
    )

    p.add_argument(
        "--qwen_path",
        default="/HARD-DATA/GPJ/LLMModels/models/Qwen/Qwen3-0.6B",
    )
    p.add_argument(
        "--esm_path",
        default=(
            "/HARD-DATA/GPJ/LLMModels/models/"
            "facebook/esm2_t33_650M_UR50D"
        ),
    )
    p.add_argument(
        "--mlp_ckpt",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/ImuneLLM_V1/trained_models/Pretrain/pretrained717/stage1_projector_weights.pt"
        ),
    )

    # Exact retained HighCap-v3 architecture.
    p.add_argument("--esm_lora_r", type=int, default=128)
    p.add_argument("--esm_lora_alpha", type=int, default=256)
    p.add_argument("--qwen_lora_r", type=int, default=128)
    p.add_argument("--qwen_lora_alpha", type=int, default=256)
    p.add_argument("--label_smoothing", type=float, default=0.05)

    # Frozen old successful ICL continuation recipe.
    p.add_argument("--demos_per_candidate", type=int, default=8)
    p.add_argument("--context_dropout", type=float, default=0.20)
    p.add_argument("--hard_fraction", type=float, default=0.50)
    p.add_argument("--episodes_per_epoch", type=int, default=12000)
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.05)

    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--eval_batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--logging_steps", type=int, default=20)
    p.add_argument("--max_esm_length", type=int, default=256)
    p.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=False)

    # Exact-sequence grouped inner split.
    p.add_argument("--meta_valid_fraction", type=float, default=0.10)

    # Frozen fusion coefficient. No TEST tuning.
    p.add_argument("--beta", type=float, default=1.0)

    # Projected cache runtime.
    p.add_argument("--projected_cache_batch_size", type=int, default=64)
    p.add_argument(
        "--puresft_logit_batch_size",
        type=int,
        default=32,
        help="Batch size used only when TRAIN Pure-SFT logits must be generated once.",
    )
    p.add_argument("--cache_wait_seconds", type=int, default=7200)

    # Compatibility fields used by the legacy projected-cache tag / scheduler.
    p.add_argument("--cache_verify_rows", type=int, default=8)
    p.add_argument("--cache_verify_max_abs_diff", type=float, default=2.0)
    p.add_argument("--cache_verify_max_pair_margin_diff", type=float, default=0.25)
    p.add_argument("--cache_verify_min_pair_pred_agreement", type=float, default=1.0)
    p.add_argument("--cache_verify_same_batch_hard_fail_margin", type=float, default=4.0)

    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--reuse_completed", action=argparse.BooleanOptionalAction, default=True)

    # Frozen table reference already established by the previous RAG experiment.
    p.add_argument("--pure_sft_rag_mean", type=float, default=0.583212259)
    p.add_argument("--pure_sft_rag_std", type=float, default=0.006845341)

    return p.parse_args()


# =============================================================================
# Loading helpers
# =============================================================================

def load_module(path: str, name: str):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_folds(text):
    return [int(x.strip()) for x in str(text).split(",") if x.strip()]


def dump_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def mean_sd(values):
    a = np.asarray(values, dtype=np.float64)
    if len(a) == 1:
        return float(a[0]), float("nan")
    return float(a.mean()), float(a.std(ddof=1))


def normalize_seq(x):
    return "".join(str(x).split()).upper()


# =============================================================================
# Exact-group inner split
# =============================================================================

def exact_group_meta_split(sequences, valid_fraction, seed):
    if not (0.0 < float(valid_fraction) < 0.5):
        raise ValueError("meta_valid_fraction must be in (0, 0.5)")

    groups = {}
    for i, seq in enumerate(sequences):
        key = normalize_seq(seq)
        groups.setdefault(key, []).append(i)

    train_mask = np.zeros(len(sequences), dtype=bool)
    valid_mask = np.zeros(len(sequences), dtype=bool)

    threshold = int(round(float(valid_fraction) * (2**64 - 1)))

    for seq_key, rows in groups.items():
        h = hashlib.sha256(f"{int(seed)}|{seq_key}".encode("utf-8")).digest()
        value = int.from_bytes(h[:8], byteorder="big", signed=False)
        use_valid = value <= threshold
        if use_valid:
            valid_mask[np.asarray(rows, dtype=np.int64)] = True
        else:
            train_mask[np.asarray(rows, dtype=np.int64)] = True

    if np.any(train_mask & valid_mask):
        raise RuntimeError("meta train/valid overlap")
    if not np.all(train_mask | valid_mask):
        raise RuntimeError("meta split is not a partition")
    if not train_mask.any() or not valid_mask.any():
        raise RuntimeError("meta split empty")

    return train_mask, valid_mask, len(groups)


# =============================================================================
# NON-RAG context construction
# =============================================================================

def _stable_uint64(*parts):
    text = "|".join(str(x) for x in parts)
    h = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(h[:8], byteorder="big", signed=False)


def make_class_pools(memory_labels, allowed_mask, seed):
    y = np.asarray(memory_labels, dtype=np.int64)
    allowed = np.asarray(allowed_mask, dtype=bool)
    if allowed.shape != (len(y),):
        raise RuntimeError("allowed_mask shape mismatch")

    pools = {}
    for c in range(NUM_CLASSES):
        idx = np.flatnonzero(allowed & (y == c)).astype(np.int64)
        if len(idx) < 8:
            raise RuntimeError(f"Class {c} has only {len(idx)} allowed memory rows")
        rng = np.random.default_rng(int(seed) + 1009 * (c + 1))
        idx = idx[rng.permutation(len(idx))]
        pools[c] = idx
    return pools


def _select_k_cyclic(pool, memory_sequences, query_sequence, k, start_seed):
    pool = np.asarray(pool, dtype=np.int64)
    n = len(pool)
    if n < k:
        raise RuntimeError(f"Pool has {n} rows, need {k}")

    q = normalize_seq(query_sequence)
    start = int(start_seed % n)

    selected = []
    seen_rows = set()
    seen_sequences = set()

    # First pass: unique rows + unique exact sequences + exclude query copy.
    for offset in range(n):
        row = int(pool[(start + offset) % n])
        if row in seen_rows:
            continue
        seq = normalize_seq(memory_sequences[row])
        if seq == q:
            continue
        if seq in seen_sequences:
            continue
        selected.append(row)
        seen_rows.add(row)
        seen_sequences.add(seq)
        if len(selected) == k:
            return selected

    # Second pass: permit duplicate exact sequence groups, still exclude query copy.
    for offset in range(n):
        row = int(pool[(start + offset) % n])
        if row in seen_rows:
            continue
        seq = normalize_seq(memory_sequences[row])
        if seq == q:
            continue
        selected.append(row)
        seen_rows.add(row)
        if len(selected) == k:
            return selected

    raise RuntimeError("Could not construct non-copy class-conditioned context")


def build_nonretrieval_pair_demos(
    candidate_pairs,
    query_sequences,
    memory_sequences,
    memory_labels,
    memory_allowed_mask,
    demos_per_candidate,
    seed,
    mode,
):
    """
    mode='train_varied': deterministic query-index-varying random-like banks.
    mode='test_fixed'  : one global class bank; query only affects exact-copy exclusion.

    Neither mode uses query similarity or any retrieval score.
    """
    cp = np.asarray(candidate_pairs, dtype=np.int64)
    ymem = np.asarray(memory_labels, dtype=np.int64)
    dpc = int(demos_per_candidate)
    n = len(cp)

    if len(query_sequences) != n:
        raise RuntimeError("query sequence / candidate pair length mismatch")

    # Remove exact-sequence groups carrying conflicting TRAIN labels.
    # This is a TRAIN-only hygiene filter, not retrieval.
    allowed = np.asarray(memory_allowed_mask, dtype=bool).copy()
    seq_to_labels = {}
    for r in np.flatnonzero(allowed):
        key = normalize_seq(memory_sequences[int(r)])
        seq_to_labels.setdefault(key, set()).add(int(ymem[int(r)]))
    conflicting = {k for k, labs in seq_to_labels.items() if len(labs) > 1}
    if conflicting:
        for r in np.flatnonzero(allowed):
            if normalize_seq(memory_sequences[int(r)]) in conflicting:
                allowed[int(r)] = False

    pools = make_class_pools(
        memory_labels=ymem,
        allowed_mask=allowed,
        seed=seed,
    )

    D = 2 * dpc
    out_idx = np.empty((n, D), dtype=np.int64)
    out_lab = np.empty((n, D), dtype=np.int64)
    out_sim = np.zeros((n, D), dtype=np.float64)

    for i in range(n):
        c1 = int(cp[i, 0])
        c2 = int(cp[i, 1])
        if c1 == c2:
            raise RuntimeError(f"Duplicate candidate pair at row {i}")

        if mode == "train_varied":
            s1 = _stable_uint64(seed, "train", i, c1)
            s2 = _stable_uint64(seed, "train", i, c2)
        elif mode == "test_fixed":
            # Same class bank for every query; only exact-copy exclusion may move
            # a reference to the next row in the fixed cyclic bank.
            s1 = _stable_uint64(seed, "fixed", c1)
            s2 = _stable_uint64(seed, "fixed", c2)
        else:
            raise ValueError(mode)

        a = _select_k_cyclic(
            pools[c1], memory_sequences, query_sequences[i], dpc, s1
        )
        b = _select_k_cyclic(
            pools[c2], memory_sequences, query_sequences[i], dpc, s2
        )

        idx = np.asarray(a + b, dtype=np.int64)
        lab = np.asarray([c1] * dpc + [c2] * dpc, dtype=np.int64)

        if not np.all(ymem[idx] == lab):
            raise RuntimeError(f"Non-RAG demo label mismatch at query {i}")

        out_idx[i] = idx
        out_lab[i] = lab

    return {
        "indices": out_idx,
        "labels": out_lab,
        "similarity": out_sim,
        "retrieval_valid_mask": np.ones(n, dtype=bool),
        "mode": mode,
    }


# =============================================================================
# Neutral prompt wrapper around validated P4-1 model
# =============================================================================

def make_neutral_model_class(old):
    class NeutralBoundaryICLModel(old.BoundaryConditionedICLModel):
        """Same validated architecture; prompt no longer claims references are retrieved."""

        def __init__(self, base_model, qwen_tokenizer, label_token_ids, num_demos, label_smoothing):
            super().__init__(
                base_model=base_model,
                qwen_tokenizer=qwen_tokenizer,
                label_token_ids=label_token_ids,
                num_demos=num_demos,
                label_smoothing=label_smoothing,
            )

            self.pair_header_ids = {}
            self.group_a_header_ids = {}
            self.group_b_header_ids = {}

            for c1 in range(NUM_CLASSES):
                for c2 in range(NUM_CLASSES):
                    if c1 == c2:
                        continue

                    self.pair_header_ids[(c1, c2)] = qwen_tokenizer.encode(
                        (
                            "<|im_start|>user\n"
                            "Task: B Cell Maturation Candidate Comparison\n"
                            "The frozen Pure-SFT model has narrowed this antibody to two "
                            "candidate B-cell states. Use the two labeled class-specific "
                            "reference sets as contextual evidence and decide which candidate "
                            "better matches the query.\n"
                            f"Candidate A: {c1} = {LABEL_NAMES[c1]}\n"
                            f"Candidate B: {c2} = {LABEL_NAMES[c2]}\n"
                        ),
                        add_special_tokens=False,
                    )

                    self.group_a_header_ids[(c1, c2)] = qwen_tokenizer.encode(
                        (
                            f"\nREFERENCE SET A — Candidate A ({c1}: {LABEL_NAMES[c1]})\n"
                        ),
                        add_special_tokens=False,
                    )

                    self.group_b_header_ids[(c1, c2)] = qwen_tokenizer.encode(
                        (
                            f"\nREFERENCE SET B — Candidate B ({c2}: {LABEL_NAMES[c2]})\n"
                        ),
                        add_special_tokens=False,
                    )

            self.ref_a_prefix_ids = [
                qwen_tokenizer.encode(
                    f"A-reference example {i+1}\nAntibody Sequence: ",
                    add_special_tokens=False,
                )
                for i in range(self.demos_per_candidate)
            ]

            self.ref_b_prefix_ids = [
                qwen_tokenizer.encode(
                    f"B-reference example {i+1}\nAntibody Sequence: ",
                    add_special_tokens=False,
                )
                for i in range(self.demos_per_candidate)
            ]

            self.after_reference_ids = qwen_tokenizer.encode(
                "\n", add_special_tokens=False
            )

            self.query_prefix_ids = qwen_tokenizer.encode(
                "\nQUERY ANTIBODY\nAntibody Sequence: ",
                add_special_tokens=False,
            )

            self.query_tail_ids = qwen_tokenizer.encode(
                (
                    "\nCompare the query with Reference Set A and Reference Set B. "
                    "Choose only Candidate A or Candidate B.\n"
                    "Output the corresponding numeric class label only.\n"
                    "Label:\n"
                    "<|im_end|>\n"
                    "<|im_start|>assistant\n"
                ),
                add_special_tokens=False,
            )

    return NeutralBoundaryICLModel


def build_context_model(old, args, train_module, qwen_tok, label_token_ids, retained_manifest):
    # Reuse the exact retained checkpoint loading and trainable-parameter policy.
    legacy_wrapped, state_path = old.build_model(
        args=args,
        train_module=train_module,
        qwen_tok=qwen_tok,
        label_token_ids=label_token_ids,
        retained_manifest=retained_manifest,
    )

    base = legacy_wrapped.base
    Neutral = make_neutral_model_class(old)

    model = Neutral(
        base_model=base,
        qwen_tokenizer=qwen_tok,
        label_token_ids=label_token_ids,
        num_demos=2 * int(args.demos_per_candidate),
        label_smoothing=args.label_smoothing,
    )

    # Trainability flags were already frozen/enabled by old.build_model().
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable <= 0:
        raise RuntimeError("No trainable context-consumer parameters")

    del legacy_wrapped
    return model, state_path


# =============================================================================
# Frozen Pure-SFT TRAIN logit cache
# =============================================================================

def _validate_logit_cache(path, labels, checkpoint_sha=None):
    path = Path(path)
    if not path.is_file():
        return None
    try:
        d = np.load(path, allow_pickle=False)
        if "label" not in d.files or "logits" not in d.files:
            return None
        y = np.asarray(d["label"], dtype=np.int64)
        z = np.asarray(d["logits"], dtype=np.float32)
        if not np.array_equal(y, np.asarray(labels, dtype=np.int64)):
            return None
        if z.shape != (len(y), NUM_CLASSES) or not np.all(np.isfinite(z)):
            return None
        if "index" in d.files:
            idx = np.asarray(d["index"], dtype=np.int64)
            if not np.array_equal(idx, np.arange(len(y), dtype=np.int64)):
                return None
        if checkpoint_sha and "checkpoint_sha256" in d.files:
            raw = d["checkpoint_sha256"]
            got = str(raw.item() if getattr(raw, "shape", ()) == () else raw.tolist())
            if got != str(checkpoint_sha):
                return None
        return z
    except Exception:
        return None


@torch.inference_mode()
def _infer_puresft_logits(base_model, esm_tokenizer, sequences, args, device):
    """Run the exact frozen Pure-SFT model on TRAIN and return [N,6] logits."""
    base_model.eval()
    base_model.to(device)
    out = []
    bs = max(1, int(getattr(args, "puresft_logit_batch_size", 32)))
    n = len(sequences)

    try:
        for st in range(0, n, bs):
            ed = min(n, st + bs)
            enc = esm_tokenizer(
                list(sequences[st:ed]),
                add_special_tokens=True,
                padding=True,
                truncation=True,
                max_length=int(args.max_esm_length),
                return_tensors="pt",
            )
            ids = enc["input_ids"].to(device, non_blocking=True)
            mask = enc["attention_mask"].to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = base_model(
                    esm_input_ids=ids,
                    esm_attention_mask=mask,
                    labels=None,
                )["logits"]
            out.append(logits.float().cpu().numpy().astype(np.float32))
            if ed == n or ed % max(bs * 50, 1) == 0:
                print(f"[Pure-SFT TRAIN logits] {ed:,}/{n:,}", flush=True)
    finally:
        base_model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    z = np.concatenate(out, axis=0)
    if z.shape != (n, NUM_CLASSES) or not np.all(np.isfinite(z)):
        raise RuntimeError(f"Generated TRAIN logits invalid: {z.shape}")
    return z


def load_or_build_train_puresft_logits(
    model,
    esm_tokenizer,
    train_sequences,
    y_train,
    retained_train,
    retained_manifest,
    fold_out,
    args,
):
    """Use historical TRAIN logits if present; otherwise generate/cache them once."""
    checkpoint_sha = retained_manifest.get("checkpoint_sha256")

    if "logits" in retained_train.files:
        z = np.asarray(retained_train["logits"], dtype=np.float32)
        if z.shape == (len(y_train), NUM_CLASSES) and np.all(np.isfinite(z)):
            print("[Pure-SFT TRAIN logits] reuse historical retained TRAIN logits")
            return z, "historical_retained_train_cache"

    cache_dir = Path(fold_out) / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "train_puresft_logits.npz"

    cached = _validate_logit_cache(cache_path, y_train, checkpoint_sha)
    if cached is not None:
        print(f"[Pure-SFT TRAIN logits] reuse generated cache: {cache_path}")
        return cached, str(cache_path)

    print(
        "[Pure-SFT TRAIN logits] historical TRAIN cache has no logits; "
        "generating once from frozen retained checkpoint ...",
        flush=True,
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA is required to generate TRAIN Pure-SFT logits")

    logits = _infer_puresft_logits(
        base_model=model.base,
        esm_tokenizer=esm_tokenizer,
        sequences=train_sequences,
        args=args,
        device=device,
    )

    payload = {
        "index": np.arange(len(y_train), dtype=np.int64),
        "label": np.asarray(y_train, dtype=np.int64),
        "logits": logits.astype(np.float32),
    }
    if checkpoint_sha:
        payload["checkpoint_sha256"] = np.asarray(str(checkpoint_sha))
    np.savez_compressed(cache_path, **payload)

    checked = _validate_logit_cache(cache_path, y_train, checkpoint_sha)
    if checked is None:
        raise RuntimeError(f"Failed to validate generated TRAIN logit cache: {cache_path}")

    train_acc = float(
        np.mean(np.argmax(checked, axis=1) == np.asarray(y_train, dtype=np.int64))
    )
    print(f"[Pure-SFT TRAIN logits] cached: {cache_path}")
    print(f"[Pure-SFT TRAIN logits] in-sample ACC={train_acc:.9f}")
    return checked, str(cache_path)



# =============================================================================
# Self-contained TRAIN candidate state / episode schedule
# =============================================================================

def build_local_episode_schedule(
    train_logits,
    y_train,
    train_candidate_pairs,
    train_query_mask,
    args,
    schedule_dir,
):
    """
    Self-contained replacement for the historical cross-fitted episodic artifact.

    The continuation learner only needs:
      1) truth-in-top2 eligible TRAIN query rows;
      2) a deterministic mixture of harder and natural rows.

    Hardness is defined from the *retained Pure-SFT TRAIN* top2 logit gap.
    Among eligible meta-train queries, rows at or below the median absolute
    candidate margin are the fixed hard pool.  This is TRAIN-only and is never
    tuned from TEST.
    """
    train_logits = np.asarray(train_logits, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.int64)
    cp = np.asarray(train_candidate_pairs, dtype=np.int64)
    mask = np.asarray(train_query_mask, dtype=bool)

    if train_logits.shape != (len(y_train), NUM_CLASSES):
        raise RuntimeError(f"TRAIN logit shape mismatch: {train_logits.shape}")
    if cp.shape != (len(y_train), 2):
        raise RuntimeError(f"TRAIN candidate-pair shape mismatch: {cp.shape}")
    if mask.shape != (len(y_train),):
        raise RuntimeError("train_query_mask shape mismatch")

    pair_ok = (
        (y_train == cp[:, 0])
        | (y_train == cp[:, 1])
    )
    eligible = mask & pair_ok
    eligible_rows = np.flatnonzero(eligible).astype(np.int64)
    if len(eligible_rows) == 0:
        raise RuntimeError("No eligible meta-train truth-in-top2 rows")

    rr = np.arange(len(y_train), dtype=np.int64)
    pair_margin = np.abs(
        train_logits[rr, cp[:, 0]]
        - train_logits[rr, cp[:, 1]]
    )
    hard_threshold = float(np.median(pair_margin[eligible_rows]))
    hard = eligible & (pair_margin <= hard_threshold)
    hard_rows = np.flatnonzero(hard).astype(np.int64)
    if len(hard_rows) == 0:
        hard_rows = eligible_rows.copy()

    n_total = int(args.episodes_per_epoch)
    n_hard = int(round(n_total * float(args.hard_fraction)))
    n_nat = n_total - n_hard

    rng = np.random.default_rng(int(args.seed))
    q_hard = rng.choice(
        hard_rows,
        size=n_hard,
        replace=(n_hard > len(hard_rows)),
    )
    q_nat = rng.choice(
        eligible_rows,
        size=n_nat,
        replace=(n_nat > len(eligible_rows)),
    )
    schedule = np.concatenate([q_hard, q_nat]).astype(np.int64)
    rng.shuffle(schedule)

    schedule_dir = Path(schedule_dir)
    schedule_dir.mkdir(parents=True, exist_ok=True)
    schedule_path = schedule_dir / (
        f"boundary_schedule_seed{int(args.seed)}_"
        f"n{n_total}_hard{float(args.hard_fraction):.3f}.npz"
    )
    meta_path = schedule_path.with_suffix(".json")

    np.savez_compressed(
        schedule_path,
        query_index=schedule,
        eligible_rows=eligible_rows,
        hard_rows=hard_rows,
        pair_margin=pair_margin.astype(np.float32),
    )
    dump_json(
        {
            "version": 3,
            "source": "retained_puresft_train_logits",
            "seed": int(args.seed),
            "episodes_per_epoch": n_total,
            "hard_fraction": float(args.hard_fraction),
            "eligible_n": int(len(eligible_rows)),
            "hard_n": int(len(hard_rows)),
            "hard_definition": "bottom half of abs retained-PureSFT top2 logit gap within eligible meta-train",
            "hard_margin_median": hard_threshold,
        },
        meta_path,
    )

    return schedule, schedule_path, eligible, hard

# =============================================================================
# Full-fold experiment
# =============================================================================

def run_fold(args, old):
    fold = int(args.fold_idx)
    if not (0 <= fold <= 9):
        raise ValueError("fold_idx must be 0..9")
    if int(args.demos_per_candidate) != 8:
        raise ValueError("Final protocol freezes demos_per_candidate=8")
    if float(args.beta) != 1.0:
        raise ValueError("Final protocol freezes beta=1.0")

    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    torch.cuda.manual_seed_all(int(args.seed))

    fold_out = Path(args.output_base_dir) / f"fold_{fold}"
    fold_out.mkdir(parents=True, exist_ok=True)
    final_json = fold_out / "final_metrics.json"

    if args.reuse_completed and final_json.is_file():
        print(f"[fold {fold}] final_metrics.json exists; skipping")
        return

    # ------------------------------------------------------------------
    # Dataset.
    # ------------------------------------------------------------------
    data_path = Path(args.data_base_dir) / f"fold_{fold}"
    train_sequences, y_train = old.read_arrow_split(data_path / "train")
    test_sequences, y_test = old.read_arrow_split(data_path / "test")

    # ------------------------------------------------------------------
    # Canonical retained Pure-SFT checkpoint / TRAIN+TEST logits.
    # This makes the final table script self-contained: the historical
    # bcell_crossfitted_episodic_icl_v1 artifact is no longer required.
    # ------------------------------------------------------------------
    retained_root = Path(args.retained_cache_base_dir) / f"fold_{fold}"
    manifest_path = retained_root / "cache_manifest.json"
    retained_train_path = retained_root / "cache" / "train.merged.npz"
    retained_test_path = retained_root / "cache" / "test.merged.npz"

    for required in [manifest_path, retained_train_path, retained_test_path]:
        if not required.is_file():
            raise FileNotFoundError(required)

    retained_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    retained_train = np.load(retained_train_path, allow_pickle=False)
    retained_test = np.load(retained_test_path, allow_pickle=False)

    # TRAIN cache historically stores labels/embeddings and may not have logits.
    if "label" not in retained_train.files:
        raise RuntimeError("Retained TRAIN cache must contain label")
    if not np.array_equal(retained_train["label"].astype(np.int64), y_train):
        raise RuntimeError("Retained TRAIN labels mismatch current dataset")

    # TEST cache is the canonical held-out Pure-SFT prediction cache.
    if "label" not in retained_test.files or "logits" not in retained_test.files:
        raise RuntimeError("Retained TEST cache must contain label + logits")
    if not np.array_equal(retained_test["label"].astype(np.int64), y_test):
        raise RuntimeError("Retained TEST labels mismatch current dataset")

    pure_logits = np.asarray(retained_test["logits"], dtype=np.float32)
    if pure_logits.shape != (len(y_test), NUM_CLASSES):
        raise RuntimeError(f"Retained TEST logit shape mismatch: {pure_logits.shape}")
    if not np.all(np.isfinite(pure_logits)):
        raise RuntimeError("Retained TEST logits contain non-finite values")

    pure_metrics = old.probs_metrics(pure_logits, y_test)

    # Build the exact retained model once. If TRAIN logits are absent, use its
    # official Pure-SFT forward to generate/cache them before continuation.
    train_module = old.import_module(args.sft_script)

    qwen_tok = old.AutoTokenizer.from_pretrained(
        args.qwen_path,
        trust_remote_code=True,
    )
    if qwen_tok.pad_token_id is None:
        qwen_tok.pad_token = qwen_tok.eos_token

    label_token_ids = [
        int(x) for x in train_module.get_label_token_ids(qwen_tok)
    ]
    esm_tok = old.AutoTokenizer.from_pretrained(args.esm_path)

    model, init_state_path = build_context_model(
        old=old,
        args=args,
        train_module=train_module,
        qwen_tok=qwen_tok,
        label_token_ids=label_token_ids,
        retained_manifest=retained_manifest,
    )

    train_logits, train_logits_source = load_or_build_train_puresft_logits(
        model=model,
        esm_tokenizer=esm_tok,
        train_sequences=train_sequences,
        y_train=y_train,
        retained_train=retained_train,
        retained_manifest=retained_manifest,
        fold_out=fold_out,
        args=args,
    )

    if train_logits.shape != (len(y_train), NUM_CLASSES):
        raise RuntimeError(f"TRAIN Pure-SFT logit shape mismatch: {train_logits.shape}")

    # Candidate pairs. TRAIN uses the retained Pure-SFT TRAIN logits only for
    # continuation-training episode construction; TEST stays fully held-out.
    train_candidate_pairs = old.candidate_top2_from_scores(train_logits)
    test_candidate_pairs = old.candidate_top2_from_scores(pure_logits)

    train_pair_eligible = old.truth_in_pair(y_train, train_candidate_pairs)

    # ------------------------------------------------------------------
    # Honest exact-group meta train / valid split.
    # ------------------------------------------------------------------
    meta_train_mask, meta_valid_mask, n_groups = exact_group_meta_split(
        train_sequences,
        valid_fraction=args.meta_valid_fraction,
        seed=args.seed,
    )

    train_query_mask = meta_train_mask & train_pair_eligible
    valid_query_mask = meta_valid_mask & train_pair_eligible
    valid_rows = np.flatnonzero(valid_query_mask).astype(np.int64)

    if len(valid_rows) == 0:
        raise RuntimeError("Meta-valid eligible subset is empty")

    # Continuation memory uses ONLY meta-train rows.
    memory_allowed_train = meta_train_mask.copy()

    # Non-RAG training context: deterministic query-varying class examples.
    train_nonrag = build_nonretrieval_pair_demos(
        candidate_pairs=train_candidate_pairs,
        query_sequences=train_sequences,
        memory_sequences=train_sequences,
        memory_labels=y_train,
        memory_allowed_mask=memory_allowed_train,
        demos_per_candidate=args.demos_per_candidate,
        seed=args.seed,
        mode="train_varied",
    )

    # Self-contained deterministic hard/easy schedule from retained TRAIN logits.
    schedule_dir = fold_out / "schedule"
    schedule_dir.mkdir(parents=True, exist_ok=True)
    schedule, schedule_path, eligible_rows, hard_rows = build_local_episode_schedule(
        train_logits=train_logits,
        y_train=y_train,
        train_candidate_pairs=train_candidate_pairs,
        train_query_mask=train_query_mask,
        args=args,
        schedule_dir=schedule_dir,
    )

    # ------------------------------------------------------------------
    # TEST ICL context: fixed global class banks, no similarity retrieval.
    # Full fold TRAIN is available as final external memory.
    # ------------------------------------------------------------------
    full_train_allowed = np.ones(len(y_train), dtype=bool)
    test_nonrag = build_nonretrieval_pair_demos(
        candidate_pairs=test_candidate_pairs,
        query_sequences=test_sequences,
        memory_sequences=train_sequences,
        memory_labels=y_train,
        memory_allowed_mask=full_train_allowed,
        demos_per_candidate=args.demos_per_candidate,
        seed=args.seed,
        mode="test_fixed",
    )

    # ------------------------------------------------------------------
    # TEST ICL+RAG context: frozen CDR3_ESM retrieval.
    # ------------------------------------------------------------------
    retrieval_path = (
        Path(args.retrieval_base_dir)
        / f"fold_{fold}"
        / "retrieval_CDR3_ESM.npz"
    )

    fallback = old.make_inert_pair_fallback(
        test_candidate_pairs,
        y_train,
        args.demos_per_candidate,
    )

    test_rag = old.pair_demos_from_pair_retrieval_cache(
        cache_path=retrieval_path,
        candidate_pairs=test_candidate_pairs,
        memory_labels=y_train,
        fallback_pair_demo=fallback,
        demos_per_candidate=args.demos_per_candidate,
        split_name=f"FOLD{fold}_TEST_CDR3_ESM",
    )

    rag_valid_mask = np.asarray(test_rag["retrieval_valid_mask"], dtype=bool)

    # ------------------------------------------------------------------
    # Projected-token cache. Only rows actually needed by this frozen run.
    # ------------------------------------------------------------------
    train_query_rows_needed = np.unique(
        np.concatenate([
            np.asarray(schedule, dtype=np.int64),
            valid_rows,
        ])
    )

    train_ref_rows_needed = np.unique(
        np.concatenate([
            train_nonrag["indices"][train_query_rows_needed].reshape(-1),
            test_nonrag["indices"].reshape(-1),
            test_rag["indices"].reshape(-1),
        ]).astype(np.int64)
    )

    train_needed_rows = np.unique(
        np.concatenate([
            train_query_rows_needed,
            train_ref_rows_needed,
        ])
    )

    test_needed_rows = np.arange(len(test_sequences), dtype=np.int64)

    cache_root, cache_paths = old.ensure_projected_caches(
        args=args,
        fold=fold,
        checkpoint_sha=retained_manifest.get("checkpoint_sha256"),
        model=model,
        esm_tokenizer=esm_tok,
        train_sequences=train_sequences,
        test_sequences=test_sequences,
        train_rows=train_needed_rows,
        test_rows=test_needed_rows,
    )

    train_store = old.ProjectedTokenStore(cache_paths["train"]["dir"])
    test_store = old.ProjectedTokenStore(cache_paths["test"]["dir"])

    collator = old.BoundaryEpisodeCollator(
        train_store=train_store,
        test_store=test_store,
    )

    # ------------------------------------------------------------------
    # Datasets.
    # ------------------------------------------------------------------
    train_ds = old.BoundaryEpisodeDataset(
        query_sequences=train_sequences,
        query_labels=y_train,
        candidate_pairs=train_candidate_pairs,
        demo_indices=train_nonrag["indices"],
        demo_labels=train_nonrag["labels"],
        schedule=np.asarray(schedule, dtype=np.int64),
        query_subset=None,
        query_store="train",
        mode="correct",
        seed=args.seed,
        context_dropout=args.context_dropout,
        context_allowed_mask=meta_train_mask,
    )

    valid_ds = old.BoundaryEpisodeDataset(
        query_sequences=train_sequences,
        query_labels=y_train,
        candidate_pairs=train_candidate_pairs,
        demo_indices=train_nonrag["indices"],
        demo_labels=train_nonrag["labels"],
        schedule=None,
        query_subset=valid_rows,
        query_store="train",
        mode="correct",
        seed=args.seed,
        context_dropout=0.0,
        context_allowed_mask=meta_valid_mask,
    )

    test_icl_ds = old.BoundaryEpisodeDataset(
        query_sequences=test_sequences,
        query_labels=y_test,
        candidate_pairs=test_candidate_pairs,
        demo_indices=test_nonrag["indices"],
        demo_labels=test_nonrag["labels"],
        schedule=None,
        query_subset=None,
        query_store="test",
        mode="correct",
        seed=args.seed,
        context_dropout=0.0,
        context_allowed_mask=np.ones(len(y_test), dtype=bool),
    )

    test_rag_ds = old.BoundaryEpisodeDataset(
        query_sequences=test_sequences,
        query_labels=y_test,
        candidate_pairs=test_candidate_pairs,
        demo_indices=test_rag["indices"],
        demo_labels=test_rag["labels"],
        schedule=None,
        query_subset=None,
        query_store="test",
        mode="correct",
        seed=args.seed,
        context_dropout=0.0,
        context_allowed_mask=rag_valid_mask,
    )

    # Same trained model, query-only, required for context-minus-no-context delta.
    test_noctx_ds = old.BoundaryEpisodeDataset(
        query_sequences=test_sequences,
        query_labels=y_test,
        candidate_pairs=test_candidate_pairs,
        demo_indices=test_nonrag["indices"],
        demo_labels=test_nonrag["labels"],
        schedule=None,
        query_subset=None,
        query_store="test",
        mode="query_only",
        seed=args.seed,
        context_dropout=0.0,
        context_allowed_mask=np.ones(len(y_test), dtype=bool),
    )

    # ------------------------------------------------------------------
    # Trainer. Hyperparameters are frozen; no TEST tuning.
    # ------------------------------------------------------------------
    run_dir = fold_out / "context_consumer"
    run_dir.mkdir(parents=True, exist_ok=True)

    optimizer = old.optimizer_for_model(model, args)

    targs = old.TrainingArguments(
        output_dir=str(run_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        num_train_epochs=args.epochs,
        bf16=True,
        gradient_checkpointing=bool(args.gradient_checkpointing),
        gradient_checkpointing_kwargs=(
            {"use_reentrant": False} if args.gradient_checkpointing else None
        ),
        logging_steps=args.logging_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        save_only_model=True,
        save_safetensors=False,
        remove_unused_columns=False,
        label_names=["labels"],
        report_to="none",
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=True,
        ddp_find_unused_parameters=False,
        seed=args.seed,
        data_seed=args.seed,
    )

    trainer = old.Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        data_collator=collator,
        compute_metrics=old.compute_pair_metrics,
        optimizers=(optimizer, None),
    )

    resume_ckpt = None
    if args.resume:
        try:
            resume_ckpt = old.get_last_checkpoint(str(run_dir))
        except Exception:
            resume_ckpt = None

    print("\n" + "=" * 120)
    print("FINAL CONTEXT-CONSUMER TRAINING")
    print("=" * 120)
    print(f"fold                         : {fold}")
    print(f"meta exact-sequence groups   : {n_groups:,}")
    print(f"meta-train eligible queries  : {int(train_query_mask.sum()):,}")
    print(f"meta-valid eligible queries  : {len(valid_rows):,}")
    print(f"episodes / epoch             : {args.episodes_per_epoch:,}")
    print(f"context dropout              : {args.context_dropout:.2f}")
    print(f"K / candidate                : {args.demos_per_candidate}")
    print("training context              : NON-RETRIEVAL class-conditioned examples")
    print("TEST outputs                  : ICL + ICL+RAG from same checkpoint")
    print("=" * 120)

    trainer.train(resume_from_checkpoint=resume_ckpt if resume_ckpt else None)

    # ------------------------------------------------------------------
    # ONE-SHOT TEST: same checkpoint, three context views.
    # ------------------------------------------------------------------
    print("\nRunning one-shot TEST views...")

    icl_out = trainer.predict(test_icl_ds, metric_key_prefix="icl_no_rag")
    rag_out = trainer.predict(test_rag_ds, metric_key_prefix="icl_rag")
    no_out = trainer.predict(test_noctx_ds, metric_key_prefix="no_context")

    icl_logits_ctx = np.asarray(icl_out.predictions, dtype=np.float32)
    rag_logits_ctx = np.asarray(rag_out.predictions, dtype=np.float32)
    no_logits_ctx = np.asarray(no_out.predictions, dtype=np.float32)

    icl_margin = old.pair_margin(icl_logits_ctx, test_candidate_pairs)
    rag_margin = old.pair_margin(rag_logits_ctx, test_candidate_pairs)
    no_margin = old.pair_margin(no_logits_ctx, test_candidate_pairs)

    delta_icl = icl_margin - no_margin
    delta_rag = rag_margin - no_margin

    # Invalid retrieval rows must contribute exactly zero RAG-context delta.
    delta_rag = np.asarray(delta_rag, dtype=np.float64)
    delta_rag[~rag_valid_mask] = 0.0

    icl_fused_logits = old.apply_pair_delta(
        base_logits=pure_logits,
        candidate_pairs=test_candidate_pairs,
        delta=delta_icl,
        beta=args.beta,
    )

    rag_fused_logits = old.apply_pair_delta(
        base_logits=pure_logits,
        candidate_pairs=test_candidate_pairs,
        delta=delta_rag,
        beta=args.beta,
    )

    icl_metrics = old.probs_metrics(icl_fused_logits, y_test)
    rag_metrics = old.probs_metrics(rag_fused_logits, y_test)

    # Direct context pair diagnostics are useful but not the table endpoint.
    pair_mask = old.truth_in_pair(y_test, test_candidate_pairs)
    pure_pair_margin = old.pair_margin(pure_logits, test_candidate_pairs)
    pure_pair_acc = old.pair_accuracy_from_margin(
        pure_pair_margin, test_candidate_pairs, y_test, mask=pair_mask
    )
    icl_pair_acc = old.pair_accuracy_from_margin(
        pure_pair_margin + delta_icl, test_candidate_pairs, y_test, mask=pair_mask
    )
    rag_pair_acc = old.pair_accuracy_from_margin(
        pure_pair_margin + delta_rag, test_candidate_pairs, y_test, mask=pair_mask
    )

    final = {
        "experiment": "bcell_contextual_icl_and_rag_10fold_final_v3",
        "fold": fold,
        "seed": int(args.seed),
        "checkpoint_path": str(init_state_path),
        "train_puresft_logits_source": str(train_logits_source),
        "projected_cache_root": str(cache_root),
        "protocol": {
            "candidate_space": "frozen Pure-SFT top2",
            "demos_per_candidate": int(args.demos_per_candidate),
            "total_demos": int(2 * args.demos_per_candidate),
            "continuation_training_context": "class-conditioned non-retrieval TRAIN examples",
            "icl_test_context": "fixed global class-conditioned TRAIN reference banks",
            "icl_rag_test_context": "frozen CDR3_ESM TRAIN-only retrieval",
            "context_dropout": float(args.context_dropout),
            "beta": float(args.beta),
            "beta_tuned_on_test": False,
            "test_used_for_checkpoint_selection": False,
            "meta_valid_fraction": float(args.meta_valid_fraction),
            "meta_split": "exact full-sequence group hash split",
            "training_candidate_source": "retained Pure-SFT TRAIN logits",
            "historical_prepared_episodic_artifact_required": False,
        },
        "counts": {
            "train_n": int(len(y_train)),
            "test_n": int(len(y_test)),
            "meta_train_eligible_n": int(train_query_mask.sum()),
            "meta_valid_eligible_n": int(len(valid_rows)),
            "test_rag_valid_n": int(rag_valid_mask.sum()),
            "test_truth_in_top2_n": int(pair_mask.sum()),
        },
        "pure_sft": pure_metrics,
        "icl": icl_metrics,
        "icl_rag": rag_metrics,
        "deltas": {
            "icl_minus_puresft_acc": float(icl_metrics["accuracy"] - pure_metrics["accuracy"]),
            "iclrag_minus_puresft_acc": float(rag_metrics["accuracy"] - pure_metrics["accuracy"]),
            "iclrag_minus_icl_acc": float(rag_metrics["accuracy"] - icl_metrics["accuracy"]),
        },
        "pair_accuracy_on_truth_in_top2": {
            "pure_sft": float(pure_pair_acc),
            "icl": float(icl_pair_acc),
            "icl_rag": float(rag_pair_acc),
        },
    }

    dump_json(final, final_json)

    np.savez_compressed(
        fold_out / "final_test_arrays.npz",
        labels=y_test.astype(np.int8),
        candidate_pairs=test_candidate_pairs.astype(np.int8),
        pure_logits=pure_logits.astype(np.float32),
        no_context_margin=no_margin.astype(np.float32),
        icl_context_margin=icl_margin.astype(np.float32),
        rag_context_margin=rag_margin.astype(np.float32),
        icl_delta=delta_icl.astype(np.float32),
        rag_delta=delta_rag.astype(np.float32),
        icl_fused_logits=np.asarray(icl_fused_logits, dtype=np.float32),
        rag_fused_logits=np.asarray(rag_fused_logits, dtype=np.float32),
        rag_valid_mask=rag_valid_mask.astype(np.uint8),
    )

    print("\n" + "=" * 120)
    print(f"FOLD {fold} — FINAL TABLE CELLS")
    print("=" * 120)
    print(f"Pure-SFT ACC           : {pure_metrics['accuracy']:.9f}")
    print(f"ICL ACC                : {icl_metrics['accuracy']:.9f}")
    print(f"ICL + RAG ACC          : {rag_metrics['accuracy']:.9f}")
    print(f"ICL - Pure             : {final['deltas']['icl_minus_puresft_acc']:+.9f}")
    print(f"ICL+RAG - ICL          : {final['deltas']['iclrag_minus_icl_acc']:+.9f}")
    print(f"RAG retrieval coverage : {rag_valid_mask.mean():.3%}")
    print(f"Saved                   : {final_json}")
    print("=" * 120)


# =============================================================================
# 10-fold summary
# =============================================================================

def summarize(args):
    folds = parse_folds(args.summary_folds)
    rows = []

    for fold in folds:
        path = Path(args.output_base_dir) / f"fold_{fold}" / "final_metrics.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        d = json.loads(path.read_text(encoding="utf-8"))
        rows.append({
            "fold": fold,
            "pure_sft_acc": float(d["pure_sft"]["accuracy"]),
            "icl_acc": float(d["icl"]["accuracy"]),
            "icl_rag_acc": float(d["icl_rag"]["accuracy"]),
            "icl_minus_pure": float(d["deltas"]["icl_minus_puresft_acc"]),
            "iclrag_minus_icl": float(d["deltas"]["iclrag_minus_icl_acc"]),
        })

    pure_m, pure_s = mean_sd([r["pure_sft_acc"] for r in rows])
    icl_m, icl_s = mean_sd([r["icl_acc"] for r in rows])
    ragicl_m, ragicl_s = mean_sd([r["icl_rag_acc"] for r in rows])
    d_icl_m, d_icl_s = mean_sd([r["icl_minus_pure"] for r in rows])
    d_rag_m, d_rag_s = mean_sd([r["iclrag_minus_icl"] for r in rows])

    summary = {
        "experiment": "bcell_contextual_icl_and_rag_10fold_final_v3",
        "folds": folds,
        "table": {
            "Pure-SFT": {"mean": pure_m, "std": pure_s},
            "ICL": {"mean": icl_m, "std": icl_s},
            "Pure-SFT+RAG": {
                "mean": float(args.pure_sft_rag_mean),
                "std": float(args.pure_sft_rag_std),
                "source": "frozen previous final B-cell RAG result",
            },
            "ICL+RAG": {"mean": ragicl_m, "std": ragicl_s},
        },
        "effects": {
            "ICL_minus_PureSFT_mean": d_icl_m,
            "ICL_minus_PureSFT_std": d_icl_s,
            "RAG_given_ICL_mean": d_rag_m,
            "RAG_given_ICL_std": d_rag_s,
        },
        "per_fold": rows,
    }

    out_root = Path(args.output_base_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    dump_json(summary, out_root / "10fold_final_table.json")

    with (out_root / "10fold_final_table.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n" + "=" * 120)
    print("B-CELL FINAL 2x2 TABLE")
    print("=" * 120)
    print(f"Pure-SFT       : {pure_m:.9f} ± {pure_s:.9f}")
    print(f"ICL            : {icl_m:.9f} ± {icl_s:.9f}")
    print(f"Pure-SFT + RAG : {args.pure_sft_rag_mean:.9f} ± {args.pure_sft_rag_std:.9f}  [FROZEN]")
    print(f"ICL + RAG      : {ragicl_m:.9f} ± {ragicl_s:.9f}")
    print("-" * 120)
    print(f"Delta ICL | no RAG : {d_icl_m:+.9f} ± {d_icl_s:.9f}")
    print(f"Delta RAG | ICL    : {d_rag_m:+.9f} ± {d_rag_s:.9f}")
    print("=" * 120)
    print(out_root / "10fold_final_table.json")


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()

    # Resolve helper relative to this script when run from another cwd.
    helper_path = Path(args.legacy_core)
    if not helper_path.is_file():
        alt = Path(__file__).resolve().parent / helper_path.name
        if alt.is_file():
            helper_path = alt

    old = load_module(str(helper_path), "bcell_icl_legacy_core_v2")

    if args.summarize_only:
        summarize(args)
    else:
        run_fold(args, old)


if __name__ == "__main__":
    main()
