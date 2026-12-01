# HER2 binding prediction

This directory reproduces the HER2 binding experiments in **RetriAntibody**.

## Files

| File                          | Purpose                                                      |
| ----------------------------- | ------------------------------------------------------------ |
| `reference.py`                | Train the HER2 reference predictor                           |
| `prepare_reference_cache.py`  | Prepare frozen reference representations and validation artifacts |
| `train_icl.py`                | Train the K=2 retrieved ICL predictor                        |
| `train_lmf.py`                | Train the Local Mutational Field (LMF) predictor             |
| `run_main.py`                 | Evaluate Reference / ICL / prediction fusion / ICL+fusion    |
| `run_retrieval_comparison.py` | Reproduce the retrieval-strategy comparison                  |
| `train_baselines.py`          | Train ESM2-650M, AbLang-H, and AntiBERTy baselines           |
| `run_cross_predictor.py`      | Evaluate frozen LMF evidence across alternative predictors   |

## 1. Reference predictor

Train the reference predictor for seeds `42`, `888`, and `2026`:

```
python reference.py --help
```

Prepare the frozen reference artifacts used by the retrieval-conditioned branches:

```
python prepare_reference_cache.py --help
```

## 2. Main RetriAntibody pipeline

Train the retrieved ICL branch:

```
python train_icl.py --stage all --help
```

Train the LMF branch:

```
python train_lmf.py --stage all --help
```

Evaluate the frozen configurations on the predefined held-out test set:

```
python run_main.py --stage preflight --help
python run_main.py --stage test --help
```

The final HER2 configuration is **Reference predictor + LMF prediction fusion** with fixed `alpha=1`.

## 3. Retrieval-strategy comparison

This experiment replaces only the Top-64 training-neighbor selector while keeping the frozen LMF consumer, reference-predictor logits, and fusion rule fixed.

Compared retrieval strategies:

- Levenshtein
- BLOSUM62
- pretrained ESM2 cosine
- AntiBERTy cosine
- RetriAntibody

For exact reproduction, use the released generic retrieval caches:

```
python run_retrieval_comparison.py --stage all --help
```

No model retraining or test-set tuning is performed.

## 4. Standalone baselines

Train the three standalone predictors:

```
python train_baselines.py --stage preflight --help
python train_baselines.py --stage launch --help
python train_baselines.py --stage summarize --help
```

The models are:

- ESM2-650M
- AbLang-H
- AntiBERTy

Checkpoint selection uses validation ROC-AUC. Decision thresholds are selected on validation data and fixed before test evaluation.

## 5. Cross-predictor transfer

Apply the same seed-matched frozen LMF evidence to the three alternative predictors:

```
python run_cross_predictor.py --stage all --help
```

No predictor-specific retrieval retraining, LMF retraining, or fusion-weight tuning is performed.

## Evaluation protocol

HER2 uses the predefined train, validation, and held-out test partitions.

Training data are used for model fitting and label-bearing retrieval. Validation data are used for checkpoint selection. The held-out test partition is accessed only after the corresponding prediction components and fusion settings are fixed.

Exact CDR-H3 matches are excluded from retrieval where specified by the frozen protocol.