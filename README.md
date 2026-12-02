# RetriAntibody

**RetriAntibody: Inference-Time Retrieval Across Heterogeneous Antibody Prediction**


![RetriAntibody pipeline](pipeline.png)

## Tasks

RetriAntibody is evaluated on four antibody prediction tasks spanning different prediction levels and retrieval contexts.

| Task | Prediction target | Retrieval context | Primary metric | Code |
|---|---|---|---|---|
| Paratope prediction | Residue | CDR-local neighborhoods | ROC-AUC | [`paratope/`](paratope/) |
| HER2 binding | CDR-H3 variant | Local mutational neighborhoods | ROC-AUC | [`her2/`](her2/) |
| B-cell maturation | Sequence | CDR3 neighborhoods | Accuracy | [`bcell/`](bcell/) |
| SARS-CoV-2 status | Sequence / profile | Same-Run context | ROC-AUC | [`sars_cov2/`](sars_cov2/) |

Each task directory contains a task-specific `README.md` with the corresponding execution order, evaluation protocol, and expected results.

## Repository structure

```text
RetriAntibody/
├── README.md
├── pipeline.png
├── requirements.txt
│
├── Paratope/
│   └── README.md
│
├── Her2/
│   └── README.md
│
├── B-cell/
│   └── README.md
│
└── Sars/
    └── README.md
```

## Installation

Install the Python dependencies from the repository root:

```bash
# create environment
conda create -n RetriAntibody python=3.10 -y
conda activate RetriAntibody

# CUDA 11.8
pip install pyarrow==17.0.0 -i https://pypi.tuna.tsinghua.edu.cn/simple

pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu118 -i https://pypi.tuna.tsinghua.edu.cn/simple

pip install pandas==2.0.3 -i https://pypi.tuna.tsinghua.edu.cn/simple

pip install numpy==1.24.1 -i https://pypi.tuna.tsinghua.edu.cn/simple

pip install transformers==4.57.3 -i https://pypi.tuna.tsinghua.edu.cn/simple

pip install fair-esm==2.0.0 -i https://pypi.tuna.tsinghua.edu.cn/simple

pip install datasets==2.19.1 -i https://pypi.tuna.tsinghua.edu.cn/simple

pip install accelerate==1.12.0 peft==0.18.0  -i https://pypi.tuna.tsinghua.edu.cn/simple

pip install scikit-learn -i https://pypi.tuna.tsinghua.edu.cn/simple
```


The main reference predictor uses:

- ESM2-650M
- Qwen3-0.6B
- a pretrained ESM-to-Qwen projector

Some baseline and transfer experiments additionally use AbLang-H and AntiBERTy.

Model and dataset paths are provided through the command-line arguments documented in each task directory.

## Reproduction

The recommended entry points are:

```text
paratope/README.md
her2/README.md
bcell/README.md
sars_cov2/README.md
```

The task-specific READMEs describe how to reproduce:

1. the reference predictor;
2. the final RetriAntibody pipeline;
3. the retrieval-strategy comparison;
4. independent or held-out evaluation;
5. standalone predictor baselines and cross-predictor transfer where applicable.

Released frozen caches and intermediate artifacts can be used for exact reproduction without recomputing expensive retrieval representations.

## Data

The original benchmark data are from the **ATUE (AnTibody Understanding Evaluation)** benchmark released with EATLM:

https://github.com/dqwang122/EATLM

The raw data used to construct the independent paratope evaluation set are from **ParaEM**:

https://github.com/kimtaegyuu/ParaEM/tree/main/data

Please follow the original repositories to obtain the corresponding datasets. Task-specific preprocessing and independent-test construction used in RetriAntibody are documented in the corresponding task directories.

## Main evaluation settings

The reported experiments use seeds:

```text
42, 888, 2026
```

Paratope benchmark experiments use the predefined 10-fold ATUE protocol.

HER2 uses the predefined train, validation, and held-out test partitions.

B-cell maturation uses the ATUE benchmark protocol together with a separately constructed independent evaluation split.

SARS-CoV-2 prediction uses sequence-level evaluation and profile-level aggregation, with Same-Run peer sequences supplied as unlabeled inference-time context.

