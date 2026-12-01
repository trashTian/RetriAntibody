# B-cell maturation

This directory reproduces the B-cell maturation experiments in **RetriAntibody**.

## Files

| File                                                         | Purpose                                                   |
| ------------------------------------------------------------ | --------------------------------------------------------- |
| `reference.py`                                               | Train the benchmark reference predictor                   |
| `run_main.py`                                                | Run the relational prediction pipeline                    |
| `train_bcell_top2_relational_reference_residual_v1.py`       | Top-2 relational correction                               |
| `train_bcell_p4_rank3_promotion_oofsafe_v1.py`               | Rank-3 promotion                                          |
| `sequence_memory.py`                                         | Apply the frozen whole-sequence memory                    |
| `bcell_icl_core.py`                                          | ICL implementation                                        |
| `run_utilization.py`                                         | Reproduce the retrieval-conditioned prediction comparison |
| `run_retrieval_comparison.py`                                | Reproduce the retrieval-strategy comparison               |
| `preflight_bcell_retrieval_strategy_final.py`                | Retrieval-comparison preflight checks                     |
| `audit_bcell_cdr3_aware_retrieval_feasibility_v1_2_robust.py` | CDR3 retrieval utilities                                  |
| `prepare_independent_split.py`                               | Optional audit of the frozen independent split            |
| `build_independent_dataset.py`                               | Build the independent DatasetDict                         |
| `train_independent_reference.py`                             | Train the independent reference predictor                 |
| `run_independent.py`                                         | Evaluate RetriAntibody on the independent test set        |
| `train_independent_baselines.py`                             | Train ESM2, AbLang-H, and AntiBERTy baselines             |
| `summarize_independent_baselines.py`                         | Summarize independent baseline results                    |
| `run_cross_predictor.py`                                     | Reproduce cross-predictor transfer                        |

## Required artifacts

Download the B-cell reproduction artifacts and organize them as:

```text
artifacts/
├── reference_cache/
├── canonical_retrieval/
├── independent_split/
├── crossfold_numbering_cache_anarci.pkl.gz
└── shared_pretrained_esm2_unique_sequences.npz
```

The frozen benchmark caches are the exact artifacts used in the reported downstream retrieval experiments.

## 1. Reference predictor

The benchmark reference predictor can be retrained with:

```bash
python reference.py --help
```

For exact reproduction of the downstream benchmark experiments, use the provided frozen reference caches.

## 2. Main benchmark

Run the relational prediction pipeline:

```bash
python run_main.py \
    --data_base_dir /path/to/bcell_folds \
    --retained_cache_base_dir ./artifacts/reference_cache \
    --retrieval_base_dir ./artifacts/canonical_retrieval \
    --output_base_dir ./outputs/main
```

Then apply the frozen whole-sequence memory:

```bash
python sequence_memory.py \
    --fold-root /path/to/bcell_folds \
    --pred-root ./outputs/main \
    --max-distance 6 \
    --purity-grid 1.0 \
    --outdir ./outputs/sequence_memory
```

Expected final 10-fold accuracy: **~0.583**.

## 3. Retrieval-conditioned prediction

```bash
python run_utilization.py --help
```

## 4. Retrieval-strategy comparison

```bash
python run_retrieval_comparison.py \
    --stage all \
    --data_base_dir /path/to/bcell_folds \
    --retained_cache_base_dir ./artifacts/reference_cache \
    --canonical_base_dir ./artifacts/canonical_retrieval \
    --numbering_cache ./artifacts/crossfold_numbering_cache_anarci.pkl.gz \
    --esm_cache ./artifacts/shared_pretrained_esm2_unique_sequences.npz \
    --esm_path /path/to/esm2_t33_650M_UR50D \
    --output_base_dir ./outputs/retrieval_comparison
```

The downstream prediction pipeline is fixed while the retrieval strategy is replaced by Levenshtein, BLOSUM62, ESM2 cosine similarity, AntiBERTy cosine similarity, or RetriAntibody retrieval.

## 5. Independent evaluation

Build the DatasetDict:

```bash
python build_independent_dataset.py \
    --source_root ./artifacts/independent_split \
    --output_root ./data/bcell_independent
```

Train the reference predictor with seeds `42`, `888`, and `2026`, then evaluate:

```bash
python run_independent.py --help
```

`prepare_independent_split.py` is provided for split auditing and is not required when using the released frozen split.

## 6. Independent baselines and cross-predictor transfer

Train the standalone predictors:

```bash
python train_independent_baselines.py --help
```

Summarize the three-seed results:

```bash
python summarize_independent_baselines.py --help
```

Then apply the same frozen whole-sequence retrieval rule to all three predictors:

```bash
python run_cross_predictor.py \
    --stage all \
    --data_path ./data/bcell_independent/fold_0 \
    --baseline_root ./outputs/baselines \
    --models esm2,ablang,antiberty \
    --seeds 42,888,2026 \
    --output_dir ./outputs/cross_predictor
```

## Evaluation protocol

The ATUE benchmark code preserves the implementation used to generate the reported benchmark results.

The independent evaluation uses separate training, validation, and frozen test partitions. Validation is used for checkpoint selection, the test set is used only for final evaluation, and label-bearing retrieval memory is restricted to the training partition.