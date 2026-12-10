# CatRepBench

[![Tests](https://github.com/ITMO-NSS-team/CatRepBench/actions/workflows/test.yml/badge.svg)](https://github.com/ITMO-NSS-team/CatRepBench/actions/workflows/test.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-enabled-ee4c2c.svg)
[![Static Dashboard](https://img.shields.io/badge/dashboard-GitHub%20Pages-e11d48.svg)](https://itmo-nss-team.github.io/CatRepBench/)

**CatRepBench** is a modular Python benchmark (`genbench`) for systematically studying how categorical feature representations affect the training dynamics, distribution fidelity, and downstream utility of tabular generative models.

While categorical encoding has been extensively evaluated for supervised tabular prediction, its impact on synthetic data generation remains underexplored. CatRepBench evaluates encoders, generative architectures, and evaluation metrics on a unified experimental grid with fold-wise fitting (no data leakage) and consistent evaluation across models.

> **Interactive Results Dashboard (Static, No Backend):** [`docs/index.html`](docs/index.html) (hosted via GitHub Pages at [itmo-nss-team.github.io/CatRepBench](https://itmo-nss-team.github.io/CatRepBench/)) | **Frozen Dataset:** [`docs/data/results.csv`](docs/data/results.csv) &middot; [`docs/data/results.json`](docs/data/results.json)

---

## Benchmark Overview

- **12 Categorical Representations** implemented behind a common `BaseRepresentation` protocol (`fit` / `transform` / `inverse_transform` / state serialization).
- **3 Tabular Generative Models** on `main` (`CTGAN`, `TVAE`, `TabDDPM` Gaussian-Multinomial Diffusion) behind a unified `BaseGenerative` interface.
- **26 Mixed-Type Dataset Manifests** configured via OpenML (15) and UCI ML Repository (11) IDs (`scripts/dataset_ids/`), powering the 21-dataset CTGAN experimental grid (`experiments/ctgan/orchestrator_staff/ctgan_orchestrator_manifest.json`).
- **Dual Evaluation Suite** under K-fold cross-validation:
  - **Downstream Utility (TSTR):** Train-on-Synthetic, Test-on-Real evaluation via CatBoost (`TSTRCatBoostEvaluator`).
  - **Distribution Fidelity:** Marginal Wasserstein distance, marginal KL divergence, and correlation matrix Frobenius norm (`WassersteinDistanceMetric`, `MarginalKLDivergenceMetric`, `CorrelationFrobeniusMetric`).
- **Reproducible Experiment Tooling:** Optuna hyperparameter tuning, automated artifact logging to Google Drive / Sheets, tmux-friendly lease orchestrator, companion real-time dashboard ([`ctgan-monitor-railway`](https://github.com/IliaOknesavi/ctgan-monitor-railway)), and **246 unit/integration tests across 26 pytest modules** verified in GitHub Actions CI.

---

## Implemented Categorical Representations

All representations can be referenced by registry ID in `CategoricalRepresentationTransform` or inspected via `genbench.transforms.categorical.list_registered_representations()`.

| Registry ID | Class | Family | Summary |
|---|---|---|---|
| `one_hot_representation` | `OneHotRepresentation` | Classic | Standard binary indicator expansion with unknown-category handling |
| `ordinal_representation` | `OrdinalRepresentation` | Classic | Integer index encoding per category |
| `frequency_representation` | `FrequencyRepresentation` | Statistical | Category empirical frequency encoding |
| `binary_representation` | `BinaryRepresentation` | Compact | Base-2 bit representation of category indices |
| `hash_representation` | `HashRepresentation` | Hashing | Feature hashing into fixed-width buckets |
| `sum_representation` | `SumRepresentation` | Contrast | Deviation / sum contrast coding |
| `helmert_representation` | `HelmertRepresentation` | Contrast | Helmert contrast coding comparing each level to subsequent means |
| `backward_difference_representation` | `BackwardDifferenceRepresentation` | Contrast | Adjacent-level difference contrast coding |
| `polynomial_representation` | `PolynomialRepresentation` | Contrast | Orthogonal polynomial contrast coding |
| `gumbel_softmax_representation` | `GumbelSoftmaxRepresentation` | Relaxed / Neural | Differentiable Gumbel-Softmax continuous relaxation |
| `similarity_representation` | `SimilarityRepresentation` | String / Prototype | Character n-gram similarity features against category prototypes |
| `gel_representation` | `GELRepresentation` | Spectral | Spectral embeddings derived from a token co-occurrence matrix |

---

## Generative Models & Evaluation

### Generative Models (`genbench/generative/`)
- `CtganGenerative` (`genbench/generative/ctgan/`): Conditional Tabular GAN wrapper with Optuna tuning and loss-history tracking.
- `TvaeGenerative` (`genbench/generative/tvae/`): Tabular Variational Autoencoder wrapper.
- `TabDDPMGenerative` (`genbench/generative/tabddpm/`): Gaussian-Multinomial Denoising Diffusion Probabilistic Model for mixed-type tables (MLP / ResNet backbones).

### Evaluation (`genbench/evaluation/`)
- **Utility (`genbench/evaluation/utility/`):** `TSTRCatBoostEvaluator` measures downstream predictive performance when training CatBoost on synthetic data and testing on held-out real folds.
- **Distribution (`genbench/evaluation/distribution/`):**
  - `WassersteinDistanceMetric` (`compute_wasserstein_mean`)
  - `MarginalKLDivergenceMetric` (`compute_marginal_kl_mean`)
  - `CorrelationFrobeniusMetric` (`compute_corr_frobenius`)
- **Pipelines (`genbench/evaluation/pipeline/`):** `DistributionEvaluationPipeline` and `KFoldAggregateResult` for single-run and multi-fold aggregation.

---

## Results & Key Findings (Frozen Snapshot)

A frozen snapshot of **388 deduplicated 5-fold CV cells** across `CTGAN`, `TVAE`, and `TabDDPM` (12 core encoders across 20 grid datasets, of which **11 contain categorical features**) is stored directly in this repository:

- **Interactive Dashboard:** [`docs/index.html`](docs/index.html) (enable GitHub Pages from `main` -> `/docs`, or run `python3 -m http.server -d docs`)
- **Raw Aggregated Data:** [`docs/data/results.csv`](docs/data/results.csv) and [`docs/data/results.json`](docs/data/results.json)

![Mean Encoder Rank Heatmap](docs/figures/encoder_rank_heatmap.png)

![Encoding vs one-hot Across Models](docs/figures/encoding_vs_onehot.png)

### Main Empirical Takeaways

1. **No single encoder dominates across architectures.** Model choice shifts continuous WD and marginal KL roughly 2-3x more than encoder choice (median IQR/median across models is 0.91-0.99 vs 0.30-0.44 across encodings).
2. **Simple integer-output encodings (`ordinal`, `hash`, `binary`, `one-hot`) are the safest defaults.** Exotic float-output encodings rarely outperform `one-hot` on fidelity or downstream TSTR utility, and frequently hurt stability.
3. **Strong encoding x architecture interaction, especially in TVAE.** Only `TVAE` reaches strong Friedman significance across all four metrics (`p < 0.01`); float-output encoders (`backward-difference`, `gumbel-softmax`, `gel`, `similarity`, `polynomial`) degrade unencoded continuous marginal KL by +402% to +878% median vs `one-hot`.
4. **Predictive SOTA does not transfer directly to generation.** `polynomial` contrast coding (a strong encoder in predictive benchmarks) ranks near the bottom across models and numerically overflows during Optuna tuning on high-cardinality columns (`Seoul_Bike_Sharing_Demand`).

### Limitations & Methodological Notes

- **Unencoded distribution metrics only:** `wd_mean`, `kl_mean`, and `corr_mean` in [`docs/data/results.csv`](docs/data/results.csv) are computed on original unencoded numerical/discrete columns so dimensions stay comparable across encodings. They measure spillover onto continuous features rather than decoded categorical fidelity (e.g., categorical TVD after `inverse_transform`).
- **Integer vs float routing inside model wrappers:** `CtganGenerative` and `TvaeGenerative` pass integer-typed encoded columns (`ordinal`, `one-hot`, `binary`, `hash`, `frequency`) to `discrete_columns`, whereas float-output encoders enter TVAE's continuous VGM normalizer (driving the strong KL spillover above). In `TabDDPMGenerative`, single-column integer encodings that keep the original column name (`ordinal`) use native multinomial diffusion, while multi-column encodings creating new column names (including `one-hot`) fall through to Gaussian diffusion.
- **Coverage & statistical power:** 9 of the 20 grid datasets have no categorical features (skipped for non-baseline encoders). `CTGAN` did not complete `adult`, `bank-marketing`, or most of `Seoul_Bike_Sharing_Demand`. Across the 6-9 complete categorical datasets per metric, Friedman tests for `CTGAN` (`p = 0.28..0.94`) and `TabDDPM` (`p = 0.10..0.63`) stay within dataset variance.
- **Dataset & encoder edge cases:** `Forest_Fires` yields negative real-data CatBoost R2 (TRTR < 0), making `r2_pct_diff` uninformative (excluded from utility summaries by default). `FrequencyRepresentation` defaults to raw counts rather than normalized frequencies, causing `TabDDPM` sampling failures on large tables (`adult`, `bank-marketing`). `TabDDPM` also shows continuous-WD outliers on `eucalyptus` and `Credit_Approval`.
- **Branches not included in the frozen run:** Wave-1 generative-native encoders (`tabrep`, `analog-bits`, `dictionary`, `drop-categoricals`) and `TabPFGen` exist on feature branches (`feature/tabddpm-tabpfgen-integration`), with 0 cluster runs recorded in this snapshot.

---

## Repository Structure

```text
CatRepBench/
├── docs/
│   ├── index.html           # Static GitHub Pages results & plots dashboard (no backend)
│   ├── data/                # Frozen benchmark snapshot (results.csv, results.json)
│   └── figures/             # Pre-rendered summary PNG figures
├── genbench/
│   ├── data/                # TabularSchema inference, TabularDataModule, K-fold & holdout splits
│   ├── representations/     # BaseRepresentation protocol + 12 categorical encoders
│   ├── transforms/          # Leakage-safe TransformPipeline (missing, continuous, categorical, target)
│   ├── generative/          # BaseGenerative protocol + CTGAN, TVAE, TabDDPM
│   └── evaluation/          # TSTR (CatBoost), Wasserstein, Marginal KL, Correlation Frobenius, pipelines
├── experiments/
│   ├── CTGAN_EXPERIMENTS.md # Full runbook for launching, monitoring, and recovering CTGAN grids
│   ├── ctgan/               # Tuning, full CV runner, Google Drive recompute, lease orchestrator
│   └── tabddpm_tuning.py    # Optuna hyperparameter tuning entrypoint for TabDDPM
├── scripts/
│   ├── dataset_ids/         # OpenML (15) and UCI ML (11) dataset ID manifests
│   └── get_datasets.py      # Automated dataset downloader into datasets/raw/
├── examples/
│   └── one_hot_example.py   # Minimal end-to-end schema + transform + DataModule example
├── tests/                   # 26 pytest modules (246 tests) covering encoders, models, metrics, and orchestration
├── requirements.txt
└── .github/workflows/
    └── test.yml             # CI running pytest on Python 3.11
```

---

## Quick Start

### 1. Environment Setup

```bash
git clone https://github.com/ITMO-NSS-team/CatRepBench.git
cd CatRepBench

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Download Benchmark Datasets

Downloads the configured OpenML and UCI datasets into `datasets/raw/`:

```bash
python scripts/get_datasets.py
```

### 3. Minimal Python Usage

```python
from sklearn.datasets import fetch_openml

from genbench.data.schema import TabularSchema
from genbench.data.datamodule import TabularDataModule
from genbench.data.splits import SplitConfigKFold
from genbench.transforms.pipeline import TransformPipeline
from genbench.transforms.missing import DropMissingRows
from genbench.transforms.continuous import ContinuousStandardScaler
from genbench.transforms.categorical import (
    CategoricalRepresentationTransform,
    list_registered_representations,
)

print("Available encoders:", list_registered_representations())

df = fetch_openml(name="adult", version=2, as_frame=True).frame.copy()
schema = TabularSchema.infer_from_dataframe(df, target_col="class")

pipeline = TransformPipeline(
    transforms=[
        DropMissingRows(),
        ContinuousStandardScaler(),
        CategoricalRepresentationTransform(
            representation_name="gel_representation",
        ),
    ]
)

dm = TabularDataModule(df=df, schema=schema, transforms=pipeline, reset_index=True)
dm.prepare_kfold(SplitConfigKFold(n_splits=5, shuffle=True, random_seed=42))
fold0 = dm.get_fold(0)  # fold0.train / fold0.test fitted on train only
```

A runnable demo is available in [`examples/one_hot_example.py`](examples/one_hot_example.py).

### 4. Running Experiments

- **CTGAN / TVAE grid & orchestrator:** see [`experiments/CTGAN_EXPERIMENTS.md`](experiments/CTGAN_EXPERIMENTS.md) for dataset setup, Optuna tuning (`experiments/ctgan/ctgan_tuning.py`), full 5-fold runs (`experiments/ctgan/ctgan_full_experiment.py`), and lease-based orchestration.
- **TabDDPM Optuna tuning:** import `tune_tabddpm(...)` from `experiments/tabddpm_tuning.py`.

### 5. Running Tests

```bash
PYTHONPATH=. pytest tests/ -v
```

---

## Extending the Benchmark

- **Add a categorical representation:** implement `BaseRepresentation` (`genbench/representations/base.py`) and register it via `register_representation(name, YourRepresentation)` from `genbench.transforms.categorical`.
- **Add a generative model:** implement `BaseGenerative` (`genbench/generative/base.py`).
- **Add an evaluation metric:** implement `BaseMetric` or `BaseEvaluator` (`genbench/evaluation/base.py`).

---

## Affiliation

Developed by the **NSS Lab** research group at **ITMO University** (`ITMO-NSS-team`).
