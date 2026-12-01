# SARS-CoV-2 status prediction

This directory reproduces the SARS-CoV-2 status-prediction experiments in **RetriAntibody**.

## Files

| File                             | Purpose                                        |
| -------------------------------- | ---------------------------------------------- |
| `reference.py`                   | Train the benchmark reference predictor        |
| `infer_reference.py`             | Reference-predictor inference                  |
| `icl_core.py`                    | Same-Run ICL implementation                    |
| `train_icl.py`                   | Train the K=2 Same-Run ICL consumer            |
| `retrieval_fusion.py`            | Sequence-level retrieval and prediction fusion |
| `run_main.py`                    | Evaluate Same-Run ICL                          |
| `fuse_icl_retrieval.py`          | Combine ICL with prediction fusion             |
| `generic_retrieval_utils.py`     | Generic retrieval utilities                    |
| `retrieval_comparison_utils.py`  | Retrieval-strategy implementations             |
| `build_retrieval_cache.py`       | Build generic Top-2 retrieval caches           |
| `paired_context_utils.py`        | Cached-neighbor context utilities              |
| `run_retrieval_comparison.py`    | Retrieval-strategy comparison                  |
| `build_independent.py`           | Construct/audit the independent split          |
| `train_independent_reference.py` | Train the independent reference predictor      |
| `run_independent.py`             | Run the final independent pipeline             |
| `train_independent_baselines.py` | Train AbLang-H and AntiBERTy baselines         |
| `train_independent_esm2_fsdp.py` | Train the ESM2-650M baseline with FSDP         |

## 1. Benchmark

Train and evaluate the reference predictor:

```bash
python reference.py --help
python infer_reference.py --help
```

Train the K=2 Same-Run ICL consumer:

```bash
python train_icl.py --help
```

Run ICL and prediction fusion:

```bash
python run_main.py --help
python retrieval_fusion.py --help
python fuse_icl_retrieval.py --help
```



## 2. Retrieval-strategy comparison

Only the K=2 context selector is replaced; the trained ICL consumer, prediction-fusion correction, query population, and remaining pipeline are fixed.

Compared retrieval strategies are Levenshtein, BLOSUM62, ESM2 cosine similarity, AntiBERTy cosine similarity, and RetriAntibody Same-Run retrieval.

For exact reproduction, use the released retrieval caches:

```bash
python run_retrieval_comparison.py --help
```

To rebuild the generic retrieval caches:

```bash
python build_retrieval_cache.py --stage all --help
```

No model retraining or test-set tuning is performed in this comparison.

## 3. Independent evaluation

The frozen independent split contains:

| Split      | Sequences | Profiles |
| ---------- | --------: | -------: |
| Training   |    20,100 |      148 |
| Validation |     4,603 |       32 |
| Test       |     5,076 |       40 |

Train the reference predictor for seeds `42`, `888`, and `2026`:

```bash
python train_independent_reference.py --stage run --seed 42 ...
python train_independent_reference.py --stage run --seed 888 ...
python train_independent_reference.py --stage run --seed 2026 ...
python train_independent_reference.py --stage summarize
```

Run the final RetriAntibody pipeline:

```bash
python run_independent.py --stage run --seed 42 ...
python run_independent.py --stage run --seed 888 ...
python run_independent.py --stage run --seed 2026 ...
python run_independent.py --stage summarize
```

Profile-level scores are obtained by applying a 5% symmetric trimmed mean to the sequence-level probabilities produced by the same final ICL + prediction-fusion predictor.

`build_independent.py` is provided for split-construction and leakage-control auditing. Exact reproduction should use the released frozen split.

## 4. Independent baselines

Train AbLang-H and AntiBERTy:

```bash
python train_independent_baselines.py \
    --models ablang antiberty \
    --seeds 42 888 2026 \
    ...
```

Train ESM2-650M with two-GPU FSDP:

```bash
CUDA_VISIBLE_DEVICES=0,1 \
torchrun --standalone --nproc_per_node=2 \
train_independent_esm2_fsdp.py \
    --seed 42 ...
```

Repeat for seeds `888` and `2026`.

## Evaluation protocol

Same-Run context consists of unlabeled peer sequences available at inference time; peer labels are never supplied to the ICL model.

For independent evaluation, training data are used for model fitting and label-bearing retrieval memory, validation data are used for checkpoint and threshold selection, and the test set is used only for final evaluation.