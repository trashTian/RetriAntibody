# Paratope prediction

This directory reproduces the paratope-prediction experiments in **RetriAntibody**.

## Files

| File                            | Purpose                                            |
| ------------------------------- | -------------------------------------------------- |
| `reference.py`                  | Train the reference predictor                      |
| `infer_reference.py`            | Reference-predictor inference                      |
| `prepare_icl.py`                | Construct Top-3 CDR demonstrations                 |
| `train_icl.py`                  | Train the ICL predictor                            |
| `retrieval_fusion.py`           | Residue-level retrieval and prediction fusion      |
| `run_main.py`                   | Evaluate Reference / ICL / fusion / ICL+fusion     |
| `retrieval_comparison_utils.py` | Utilities for generic retrieval controls           |
| `run_retrieval_comparison.py`   | Reproduce the retrieval-strategy comparison        |
| `prepare_external.py`           | Reconstruct the ParaEM/SAbDab2 external set        |
| `filter_external_homology.py`   | Apply the 95% ATUE homology filter                 |
| `build_external_dataset.py`     | Build the external evaluation dataset              |
| `run_external.py`               | Evaluate frozen ATUE pipelines on the external set |
| `summarize_external.py`         | Summarize external results                         |
| `prepare_baseline_data.py`      | Prepare standalone-predictor data                  |
| `train_baseline_esm2.py`        | Train ESM2-650M baseline                           |
| `train_baseline_ablang.py`      | Train AbLang-H baseline                            |
| `train_baseline_antiberty.py`   | Train AntiBERTy baseline                           |
| `summarize_baselines.py`        | Summarize standalone baselines                     |
| `run_cross_predictor.py`        | Reproduce cross-predictor transfer                 |

## 1. Reference predictor

Train and evaluate the reference predictor for each ATUE fold:

```bash
python reference.py --help
python infer_reference.py --help
```

The benchmark uses 10 ATUE folds.

## 2. Main RetriAntibody pipeline

Prepare the Top-3 CDR demonstrations:

```bash
python prepare_icl.py --help
```

Train the ICL predictor:

```bash
python train_icl.py --help
```

Evaluate all four retrieval-conditioned prediction configurations:

```bash
python run_main.py --help
```

## 3. Retrieval-strategy comparison

This experiment replaces only the CDR-level demonstration selector while keeping the trained ICL predictor, residue-level prediction fusion, and remaining pipeline fixed.

```bash
python run_retrieval_comparison.py --stage all --help
```

Compared retrieval strategies:

- Levenshtein
- BLOSUM62
- ESM2 cosine similarity
- AntiBERTy cosine similarity
- RetriAntibody

No model retraining or test-set tuning is performed.

## 4. External evaluation

For exact reproduction, use the released frozen homology-controlled external dataset.

```bash
python build_external_dataset.py --help
python run_external.py --help
python summarize_external.py --help
```

The final external set contains **198 antibodies and 1,188 CDRs** after the 95% homology filter.

`prepare_external.py` and `filter_external_homology.py` are provided for dataset-construction provenance and are not required when using the released frozen external set.

## 5. Standalone baselines

Prepare the common fold data:

```bash
python prepare_baseline_data.py --help
```

Train the three standalone predictors:

```bash
python train_baseline_esm2.py --help
python train_baseline_ablang.py --help
python train_baseline_antiberty.py --help
```

Summarize the 10-fold external results:

```bash
python summarize_baselines.py --help
```

## 6. Cross-predictor transfer

Apply the same frozen residue-level retrieval component to the three alternative predictors:

```bash
python run_cross_predictor.py --stage all --help
```

## Evaluation protocol

Retrieval memories are restricted to the corresponding ATUE training partition.

The external evaluation uses the frozen homology-controlled test set without retraining or external-test tuning. The standalone predictors use internal validation data for checkpoint selection and access the external set only for final evaluation.