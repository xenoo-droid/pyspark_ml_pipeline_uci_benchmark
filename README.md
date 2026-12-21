<div align="center">

# Distributed ML Pipeline and Benchmark on UCI Covertype with PySpark

**End-to-End RDD Exploration, Time-Calibrated Cross-Validation, and Class-Imbalance Benchmark of Logistic Regression, Random Forest, and Multilayer Perceptron**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Apache Spark](https://img.shields.io/badge/Apache%20Spark-4.0.4-E25A1C?logo=apachespark&logoColor=white)
![Runtime](https://img.shields.io/badge/Runtime-Kaggle%20CPU%20(4%20Cores%2C%2030%20GB)-20BEFF?logo=kaggle&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-UCI%20Covertype%20(581%2C012%20rows)-4B5563)
![Validation](https://img.shields.io/badge/Validation-Stratified%203--Fold%20CV-16A34A)
![CI](https://github.com/xenoo-droid/pyspark_ml_pipeline_uci_benchmark/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/License-MIT-0F766E)

| Best Configuration | Test Macro F1 | Test Accuracy | Test Weighted F1 | Test Balanced Accuracy | Final Fit Time |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **Random Forest (Imbalance, `weightCol`)** | **0.8749** | **0.9158** | **0.9184** | **0.9333** | **957.5 s** |

</div>

## Table of Contents

- [Overview](#overview)
- [Pipeline Architecture](#pipeline-architecture)
- [Dataset and Spark RDD Exploration](#dataset-and-spark-rdd-exploration)
- [Experimental Design and Fairness Controls](#experimental-design-and-fairness-controls)
- [Benchmark Results and Key Findings](#benchmark-results-and-key-findings)
  - [Overall Performance and Imbalance Trade-off](#overall-performance-and-imbalance-trade-off)
  - [Per-Class Minority Performance and Confusion Patterns](#per-class-minority-performance-and-confusion-patterns)
  - [Generalization Gap, Convergence, and Tuning Caveats](#generalization-gap-convergence-and-tuning-caveats)
  - [Feature Interpretation: RF vs LR](#feature-interpretation-rf-vs-lr)
  - [Calibration Learning Curves and Compute Trade-off](#calibration-learning-curves-and-compute-trade-off)
- [Software Engineering and Reproducibility Architecture](#software-engineering-and-reproducibility-architecture)
- [Quickstart](#quickstart)
- [Repository Structure](#repository-structure)
- [Contributors and Attribution](#contributors-and-attribution)
- [References](#references)

## Overview

This repository implements a reproducible distributed machine learning pipeline in Apache Spark (`pyspark.ml` and RDD API) to classify forest cover types on the full 581,012-row, 54-feature, 7-class [UCI Covertype dataset (ID 31)](https://archive.ics.uci.edu/dataset/31/covertype). Under severe natural class imbalance (**103.1x** ratio between the largest and smallest classes), the project benchmarks three built-in Spark classifier families:

1. **Multinomial Logistic Regression (`01_LR`)** as a fast, interpretable linear baseline.
2. **Multilayer Perceptron (`03_MLP`)** as a nonlinear neural comparison trained with L-BFGS.
3. **Random Forest (`02_RF`)** as a tree-based ensemble model.

Three methodological controls keep the comparison fair and auditable:

- **Shared RDD exploration and disjoint split (`00_shared`)**: 9 Spark RDD operators plus 2 integrity checks run once upstream, followed by a single stratified 80/20 split (`sampleBy` plus `left_anti` join on `row_id`, yielding `464,815` train and `116,197` held-out test rows).
- **Calibration-first budgeted tuning**: every model measures JVM warmup, a 4-point learning curve (`5%`, `20%`, `50%`, `80%`), and corner stress tests on `train` before executing a resumable, JSONL-checkpointed 3-fold `CrossValidator` loop under a strict 60-minute Kaggle CPU budget.
- **Controlled `baseline` vs `imbalance` evaluation**: imbalance handling reuses locked `baseline` hyperparameters on training data only, leaves `test.parquet` untouched until final scoring, and cross-verifies every stored metric against raw 7x7 confusion matrices (`tol <= 1e-9`).

## Pipeline Architecture

```mermaid
flowchart LR
    RAW["covtype.data<br/>(581,012 x 55)"] --> S0["00_shared<br/>9 RDD Ops + Integrity Checks<br/>Stratified 80/20 Split"]
    S0 --> TR["train.parquet<br/>(464,815 rows + strat_u)"]
    S0 --> TE["test.parquet<br/>(116,197 rows, held out)"]

    TR --> LR["01_LR<br/>StandardScaler (10 num)<br/>Multinomial LR"]
    TR --> MLP["03_MLP<br/>StandardScaler (10 num)<br/>MLP (L-BFGS)"]
    TR --> RF["02_RF<br/>Raw 54 features<br/>Random Forest"]

    LR --> LROUT["Calibration + 3-Fold CV<br/>Baseline & weightCol"]
    MLP --> MLPOUT["Calibration + 3-Fold CV<br/>Baseline & Resampling"]
    RF --> RFOUT["Calibration + 3-Fold CV<br/>Baseline & weightCol"]

    TE --> CMP["04_comparison<br/>1e-9 Confusion Matrix Audit<br/>Tables & 6 Benchmark Figures"]
    LROUT --> CMP
    MLPOUT --> CMP
    RFOUT --> CMP
```

## Dataset and Spark RDD Exploration

The UCI Covertype dataset describes `30m x 30m` forest patches from four wilderness areas in the Roosevelt National Forest, Colorado:

- **10 continuous cartographic features**: `Elevation`, `Aspect`, `Slope`, horizontal/vertical distance to hydrology, horizontal distance to roadways and fire points, and hillshade indices at 9am, noon, and 3pm.
- **44 binary one-hot indicators**: 4 `Wilderness_Area` columns and 40 `Soil_Type` columns.
- **7 forest cover classes**: `Cover_Type` 1–7 mapped to zero-indexed `label` 0–6.

Upstream exploration in [`notebooks/00_shared.ipynb`](notebooks/00_shared.ipynb) uses **9 Spark RDD operators** (`map`, `filter`, `countByValue`, `reduceByKey`, `flatMap`, `sortBy`/`takeOrdered`, `aggregate`, `distinct`, `zipWithIndex`) on the `.gz` input repartitioned into 16 partitions (`6.8 s` parse and cache):

- **Data integrity**: `0` missing values, `0` duplicate rows, and `0` invalid aspect, slope, hillshade, or label entries (`55,143` valid negative vertical distances to hydrology where patches lie below water level).
- **One-hot consistency**: all `581,012 / 581,012` rows contain exactly one active `Wilderness_Area` and exactly one active `Soil_Type`.
- **Feature sparsity**: all 40 soil types appear, ranging from `Soil_Type29` (`115,247` rows) down to `Soil_Type15` (`3` rows).
- **Severe class imbalance**: `Lodgepole Pine` (`283,301` rows) outnumbers `Cottonwood/Willow` (`2,747` rows) by **103.1x**.

<details>
<summary><b>Class Distribution Across Full, Train, and Test Splits</b></summary>

| Label | Class Name | Full Dataset | Share | Train (80%) | Test (20%) |
|:---:|---|---:|---:|---:|---:|
| 0 | Spruce/Fir | 211,840 | 36.46% | 169,332 | 42,508 |
| 1 | Lodgepole Pine | 283,301 | 48.76% | 226,813 | 56,488 |
| 2 | Ponderosa Pine | 35,754 | 6.15% | 28,545 | 7,209 |
| 3 | Cottonwood/Willow | 2,747 | 0.47% | 2,205 | 542 |
| 4 | Aspen | 9,493 | 1.63% | 7,562 | 1,931 |
| 5 | Douglas-fir | 17,367 | 2.99% | 13,898 | 3,469 |
| 6 | Krummholz | 20,510 | 3.53% | 16,460 | 4,050 |
| **Total** | | **581,012** | **100.00%** | **464,815** | **116,197** |

</details>

## Experimental Design and Fairness Controls

All model calibration and final runs executed on identical **Kaggle CPU** environments (4 CPU cores, 30.0 GB RAM, Python `3.13.18`, OpenJDK `21.0.12.1`, Apache Spark `4.0.4`, `18g` driver memory, `default_parallelism=4`, `shuffle_partitions=8`). Because built-in `pyspark.ml` algorithms run strictly on JVM CPU, GPU accelerators were disabled (`Accelerator: None`).

| Setting | Logistic Regression (`01_LR`) | Multilayer Perceptron (`03_MLP`) | Random Forest (`02_RF`) |
|---|---|---|---|
| Preprocessing | `StandardScaler` inside `Pipeline` on 10 numeric cols; 44 binary untouched; `standardization=True` | `StandardScaler` inside `Pipeline` on 10 numeric cols; 44 binary untouched | Raw 54 features, no scaling |
| CV Setup | 100% train, stratified 3-fold (`foldCol`) | 10% train subsample, stratified 3-fold (`foldCol`) | 20% train subsample, stratified 3-fold (`foldCol`) |
| Tuning Metric | Custom 49-row `MacroF1Evaluator` | Custom 49-row `MacroF1Evaluator` | Custom 49-row `MacroF1Evaluator` |
| Completed Candidates | 13 / 13 (40.5 min) | 2 / 4 (31.9 min, 60-min guard) | 4 / 12 (42.1 min, 60-min guard) |
| Best Hyperparameters | `regParam=0.0`, `elasticNetParam=0.0`, `maxIter=300` | `layers=[54, 128, 64, 7]`, `maxIter=200`, `solver="l-bfgs"`, `blockSize=128` | `numTrees=100`, `maxDepth=20`, `maxBins=64`, `featureSubsetStrategy="onethird"` |
| Imbalance Strategy (train only) | Inverse-frequency `weightCol="class_weight"` | Partial resampling (`464,815 -> 503,823` rows; `cap_ratio=1.0`, `floor_ratio=0.10`, `max_oversample_factor=5.0`) | Inverse-frequency `weightCol="class_weight"` |

Because Spark `MultilayerPerceptronClassifier` does not support `weightCol`, MLP applies training-only partial resampling. Train metrics for `MLP Imb` are deliberately evaluated on the unresampled `464,815`-row `train` split so train-vs-test generalization gaps remain directly comparable across all six configurations.

## Benchmark Results and Key Findings

### Overall Performance and Imbalance Trade-off

Evaluated once on the identical held-out test set (`116,197` rows), verified against raw 7x7 confusion matrices (`tol <= 1e-9`):

| Configuration | Test Accuracy | Test Macro F1 | Test Weighted F1 | Test Balanced Acc | Train Macro F1 | Overfit Gap (MF1) | Best CV MF1 | Tuning Time (s) | Final Fit (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LR Base | 0.7241 | 0.5333 | 0.7142 | 0.5134 | 0.5347 | +0.0013 | 0.5343 | 2,427.7 | 47.2 |
| LR Imb (`weightCol`) | 0.5979 | 0.5040 | 0.6271 | 0.7087 | 0.5036 | -0.0005 | reused | reused | 47.7 |
| MLP Base | 0.7981 | 0.6429 | 0.7926 | 0.6082 | 0.6446 | +0.0018 | 0.6433 | 1,916.3 | 3,281.2 |
| MLP Imb (Resampled) | 0.7958 | 0.6930 | 0.7967 | 0.7289 | 0.6951 | +0.0020 | reused | reused | 3,020.9 |
| RF Base | 0.9165 | 0.8722 | 0.9152 | 0.8380 | 0.9298 | +0.0576 | 0.8045 | 2,525.8 | 905.3 |
| **RF Imb (`weightCol`)** | **0.9158** | **0.8749** | **0.9184** | **0.9333** | **0.9189** | **+0.0440** | reused | reused | **957.5** |

**Imbalance delta (`imbalance - baseline`):**

| Model | Delta Test Macro F1 | Delta Test Accuracy | Delta Test Weighted F1 | Delta Test Balanced Acc | Delta Final Fit (s) |
|---|---:|---:|---:|---:|---:|
| LR | -0.0293 | -0.1262 | -0.0871 | +0.1953 | +0.5 |
| MLP | **+0.0502** | -0.0024 | +0.0041 | +0.1207 | -260.2 |
| RF | +0.0027 | -0.0008 | +0.0031 | +0.0953 | +52.2 |

![Overall Performance Comparison](results/04_comparison/figures/01_overall_metrics_comparison.png)

- **Random Forest leads across every aggregate metric**: `RF Imb` achieves **0.8749** Test Macro F1, **91.58%** accuracy, and **93.33%** balanced accuracy while fitting **3.2x faster** than `MLP Imb` on Spark JVM CPU (`957.5 s` vs `3,020.9 s`).
- **MLP benefits most from imbalance handling**: partial resampling raises Test Macro F1 by **+0.0502** (`0.6429 -> 0.6930`) and balanced accuracy by **+12.07 pp** with only a `-0.24 pp` accuracy dip, because nonlinear boundaries can expand around minority patches without swamping majority classes.
- **Linear weighting trades precision for recall aggressively**: `LR Imb` fits in `47.7 s` (`63x` faster than `MLP Imb`) and boosts balanced accuracy by **+19.53 pp** (`51.34% -> 70.87%`), yet Test Macro F1 drops `-0.0293` and accuracy drops `-12.62 pp` because linear hyperplanes cannot isolate minority regions without absorbing heavy majority false positives.

### Per-Class Minority Performance and Confusion Patterns

The four minority classes highlight the practical gap between linear, neural, and tree decision boundaries:

- **`Aspen` (n = 1,931)**: `LR Base` collapses to `0.0111` F1 (`0.57%` recall, `22.45%` precision). `LR Imb` raises recall to `78.77%` but floods false positives (`10.66%` precision, `0.1877` F1). `MLP` improves cleanly from `0.3545` to `0.5346` F1 (`+0.1801`). `RF Base` scores `0.6496` F1 (`92.79%` precision, `49.97%` recall), while `RF Imb` pushes recall to `93.94%` at `46.52%` precision (`0.6223` F1).
- **`Cottonwood/Willow` (n = 542)**: `RF Imb` reaches `0.8931` F1 (`91.70%` recall), ahead of `MLP Imb` (`0.6142`) and `LR Base` (`0.5200`).
- **`Douglas-fir` (n = 3,469)**: `RF Imb` achieves `0.8768` F1 (`92.82%` recall), vs `MLP Imb` (`0.5431`) and `LR Imb` (`0.4462`).
- **`Krummholz` (n = 4,050)**: `RF Base` reaches `0.9490` F1 (`RF Imb` `0.9481` with `98.12%` recall), vs `MLP Imb` (`0.7967`) and `LR Base` (`0.6365`).
- **Dominant ecological overlap**: `Spruce/Fir <-> Lodgepole Pine` is the single largest confusion pair in every model, falling from `12,142` (`LR Base`) and `12,562` (`LR Imb`) down to `9,232` (`MLP Base`), `8,444` (`MLP Imb`), `4,879` (`RF Base`), and `2,945` (`RF Imb`).

![Per-Class F1 Heatmap and Imbalance Deltas](results/04_comparison/figures/02_per_class_f1_heatmap.png)

<details>
<summary><b>Full Per-Class Test F1 Table, 2x3 Normalized Confusion Matrices, and Top Misclassified Pairs</b></summary>

| Class | Test Support | LR Base | LR Imb | MLP Base | MLP Imb | RF Base | RF Imb |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0: Spruce/Fir | 42,508 | 0.7029 | 0.6699 | 0.7910 | 0.7941 | 0.9108 | 0.9210 |
| 1: Lodgepole Pine | 56,488 | 0.7732 | 0.6296 | 0.8361 | 0.8327 | 0.9258 | 0.9246 |
| 2: Ponderosa Pine | 7,209 | 0.7409 | 0.6226 | 0.7790 | 0.7357 | 0.9369 | 0.9387 |
| 3: Cottonwood/Willow | 542 | 0.5200 | 0.4287 | 0.5274 | 0.6142 | 0.8640 | 0.8931 |
| 4: Aspen | 1,931 | 0.0111 | 0.1877 | 0.3545 | 0.5346 | 0.6496 | 0.6223 |
| 5: Douglas-fir | 3,469 | 0.3485 | 0.4462 | 0.4334 | 0.5431 | 0.8694 | 0.8768 |
| 6: Krummholz | 4,050 | 0.6365 | 0.5436 | 0.7787 | 0.7967 | 0.9490 | 0.9481 |

![Row-Normalized Test Confusion Matrices](results/04_comparison/figures/03_confusion_matrices_all.png)

Top-1 error pair per configuration (full top-8 exported in [`results/04_comparison/top_confused_pairs.csv`](results/04_comparison/top_confused_pairs.csv)):

| Configuration | Top Misclassified Pair (True -> Pred) | Count | % of True Class | % of All Model Errors |
|---|---|---:|---:|---:|
| LR Base | Spruce/Fir -> Lodgepole Pine | 12,142 | 28.6% | 37.9% |
| LR Imb | Lodgepole Pine -> Spruce/Fir | 12,562 | 22.2% | 26.9% |
| MLP Base | Spruce/Fir -> Lodgepole Pine | 9,232 | 21.7% | 39.4% |
| MLP Imb | Spruce/Fir -> Lodgepole Pine | 8,444 | 19.9% | 35.6% |
| RF Base | Spruce/Fir -> Lodgepole Pine | 4,879 | 11.5% | 50.3% |
| RF Imb | Lodgepole Pine -> Spruce/Fir | 2,945 | 5.2% | 30.1% |

</details>

### Generalization Gap, Convergence, and Tuning Caveats

- **Bias vs variance profile**: `LR` (`+0.0013` baseline / `-0.0005` imbalance Macro F1 gap) and `MLP` (`+0.0018` / `+0.0020`) show virtually zero overfitting, indicating capacity and iteration constraints rather than memorization. Depth-20 `RF` exhibits a moderate generalization gap (`+0.0576` baseline / `+0.0440` imbalance Macro F1) while still beating `MLP Imb` on test Macro F1 by `+0.1819`.
- **Transparent tuning limits**: the 60-minute time guard intentionally halted `RF` after `4/12` priority-ordered candidates (`42.1 min`) and `MLP` after `2/4` priority-ordered candidates (`31.9 min`). Both `LR` (`maxIter=300`) and `MLP` (`maxIter=200`) reached `hit_max_iter=True`; the MLP L-BFGS objective loss curve was still descending at iteration 200 (`0.4830` baseline, `0.4954` imbalance). Larger iteration budgets or deeper trees (e.g., RF `maxDepth=25` reached `0.7353` on the 20% calibration corner test) would likely improve scores further with more compute.

<details>
<summary><b>Overfitting Gap Chart, MLP 200-Iteration Loss Curve, and CV Tuning Summary</b></summary>

![Train vs Test Gap and MLP Loss Curve](results/04_comparison/figures/04_overfitting_gap.png)

| Model | Subsample | Folds | Completed / Total | Stopped Early | Best CV MF1 | Total Wall Time (s) | Mean Cand Time (s) | Final `hit_max_iter` |
|---|---:|---:|:---:|:---:|---:|---:|---:|:---:|
| LR | 1.00 | 3 | 13 / 13 | False | 0.5343 | 2,427.7 | 186.7 | True (300 iter) |
| MLP | 0.10 | 3 | 2 / 4 | True | 0.6433 | 1,916.3 | 958.2 | True (200 iter) |
| RF | 0.20 | 3 | 4 / 12 | True | 0.8045 | 2,525.8 | 631.4 | N/A (tree) |

</details>

### Feature Interpretation: RF vs LR

Feature rankings remain highly stable within each model across `baseline` and `imbalance` conditions (Spearman rank correlation `0.9443` for RF and `0.7795` for LR across all 54 features). Across the two model families, however, raw rankings invert (`-0.6009` across all 54 features): because unregularized LR (`regParam=0.0`) fits steep log-odds shifts for sparse one-hot columns, rare indicators (`Soil_Type14`, `Soil_Type37`, `Soil_Type1`, `Soil_Type5`, `Soil_Type15`) top LR's `mean |coef|` list despite tiny coverage.

Comparing only the **10 standardized numeric features** removes the sparsity artifact (Spearman `0.2485`) and reveals clear agreement on the dominant cartographic driver:

- **`Elevation`**: **40.46%** of RF numeric Gini importance vs **39.67%** of LR numeric `mean |coef|` share.
- **`Horizontal_Distance_To_Roadways`**: **14.49%** (RF) vs **8.65%** (LR).
- **`Horizontal_Distance_To_Fire_Points`**: **13.55%** (RF) vs **5.48%** (LR).

PySpark `MultilayerPerceptronClassifier` exposes `interpret=None`, so per-feature attributions are not extracted for MLP.

![Feature Interpretation RF vs LR](results/04_comparison/figures/05_feature_interpretation_rf_vs_lr.png)

### Calibration Learning Curves and Compute Trade-off

All calibration runs share the fixed `92,961`-row stratified validation pool (`strat_u >= 0.8`):

- **LR** (calibration `regParam=0.01`, `maxIter=100`) plateaus flat around `~0.44` validation Macro F1 from `5%` (`23k` rows) to `80%` (`372k` rows), confirming strong underfitting under L2 penalty; switching to unregularized `regParam=0.0, maxIter=300` in corner testing immediately lifts validation Macro F1 to `0.5339` (`17.1 s`).
- **MLP** (`[54, 64, 7]`, `maxIter=100`) scales almost linearly in runtime (`48.3 s -> 397.3 s`) while plateauing near `~0.61` Macro F1; upgrading to `[54, 128, 64, 7]` at `maxIter=200` raises corner-test validation Macro F1 to `0.6389` (`736.0 s`).
- **RF** (`numTrees=50`, `maxDepth=15`) climbs steadily from `0.6029` to `0.6709` (`19.9 s -> 96.8 s`), and corner tests confirm strong capacity gains with depth (`0.7045` at `d=20`, `0.7353` at `d=25`).

![Calibration Learning Curves and Final Trade-off](results/04_comparison/figures/06_learning_and_scaling_curves.png)

## Software Engineering and Reproducibility Architecture

Rather than duplicating boilerplate across five monolithic notebooks, the codebase separates reusable logic, build automation, and static verification:

- **Lazy-imported shared library (`common/`)**: `schema.py`, `spark_env.py`, `splits.py`, `metrics.py`, `tuning.py`, and `results_io.py` defer all `pyspark` imports inside functions, allowing local linting, schema auditing, and notebook verification without installing Java or Spark.
- **Standalone notebook compiler (`tools/build_notebooks.py`)**: parses clean cell-marked Python sources in `notebooks_src/*.py`, injects only the required `common/` modules into cell `## 0. Helper bersama`, strips title comments and internal imports, and outputs self-contained `.ipynb` files to `notebooks/` ready for Kaggle.
- **Automated verifier (`tools/verify_notebooks.py`)**: enforces `ast.parse`, cross-cell `pyflakes` `UndefinedName` checks, sequential numbered Markdown headings, zero docstrings, title-only comments in `.py` framework files, and zero comment tokens (`tokenize.COMMENT == 0`) inside notebook code cells.
- **Tamper-evident metric storage (`common/results_io.py`)**: recomputes accuracy, macro F1, weighted F1, balanced accuracy, and per-class F1 directly from raw 7x7 integer confusion matrices on both save and load (`tol <= 1e-9`).
- **Automated contract testing and CI (`tests/test_pipeline_contracts.py`, `.github/workflows/ci.yml`)**: runs static verification plus six unit and artifact contract tests on every push and pull request (schema invariants, zero-division metric guards, tampered-metric rejection, split parity across all six Kaggle JSONs, notebook-to-source sync, and zero student-ID leakage).

## Quickstart

### Reproduce on Kaggle CPU

1. Attach the UCI Covertype dataset (`covtype.data` or `covtype.data.gz`) via `Add Input` and run `notebooks/00_shared.ipynb` with `Accelerator: None` using **`Save & Run All`**.
2. Upload and run `notebooks/01_LR.ipynb`, `notebooks/02_RF.ipynb`, and `notebooks/03_MLP.ipynb` (each with `Accelerator: None`), attaching the `00_shared` notebook output via **`Add Input -> Notebooks`**.
3. Run `notebooks/04_comparison.ipynb` with the outputs of `00_shared`–`03_MLP` attached (or a single dataset containing `results/`).

Always upload compiled `.ipynb` files from `notebooks/`, never raw scripts from `notebooks_src/`. Detailed troubleshooting lives in [`docs/GUIDE.md`](docs/GUIDE.md).

### Verify and Re-run Comparison Locally

No Spark installation is needed to audit code hygiene or regenerate `04_comparison` from the checked-in JSON artifacts:

```bash
pip install -r requirements.txt
python tools/build_notebooks.py 04_comparison
python tools/verify_notebooks.py
python -m unittest discover -s tests -v
jupyter nbconvert --to notebook --execute --inplace notebooks/04_comparison.ipynb
```

If `pytest` is installed, `pytest -v` executes the same contract suite.

## Repository Structure

```text
pyspark_ml_pipeline_uci_benchmark/
├── .github/workflows/
│   └── ci.yml                  # Automated verification & contract test workflow
├── common/                     # Shared helper modules (lazy PySpark imports)
│   ├── schema.py
│   ├── spark_env.py
│   ├── splits.py
│   ├── metrics.py
│   ├── tuning.py
│   └── results_io.py
├── tools/
│   ├── build_notebooks.py      # Compiles notebooks_src/*.py + common/ -> notebooks/*.ipynb
│   └── verify_notebooks.py     # AST, pyflakes, heading & comment hygiene verifier
├── tests/
│   └── test_pipeline_contracts.py
├── notebooks_src/              # Clean Python sources with cell markers
├── notebooks/                  # Standalone executed notebooks (Kaggle CPU outputs preserved)
│   ├── 00_shared.ipynb
│   ├── 01_LR.ipynb
│   ├── 02_RF.ipynb
│   ├── 03_MLP.ipynb
│   └── 04_comparison.ipynb
├── results/                    # Branched lightweight outputs (JSON, JSONL, CSV, PNG)
│   ├── 00_shared/
│   ├── 01_LR/
│   ├── 02_RF/
│   ├── 03_MLP/
│   └── 04_comparison/
├── docs/
│   ├── DECISIONS.md            # Locked experimental design decisions
│   ├── FRAMEWORK.md            # Module architecture and build workflow
│   └── GUIDE.md                # Team execution & Kaggle troubleshooting guide
├── LICENSE                     # MIT License
├── requirements.txt            # Local build, verification, test & comparison deps
└── README.md
```

## Contributors and Attribution

| Contributor | Role and Module Ownership |
|---|---|
| Haryo Seno Raihan Maulana Luqman | Pipeline architecture (`common/`, `tools/`), shared RDD exploration and split (`00_shared`), Multinomial Logistic Regression (`01_LR`), cross-model comparison (`04_comparison`) |
| Muhammad Hafizh Basita Sutanto | Random Forest calibration, tuning, imbalance evaluation, and feature importance analysis (`02_RF`) |
| Fahmi Dzulqarnaini | Multilayer Perceptron calibration, tuning, convergence tracking, and partial resampling strategy (`03_MLP`) |

Developed as a collaborative distributed machine learning project in the Undergraduate Data Science program at Telkom University Surabaya.

## References

1. J. A. Blackard and D. J. Dean, "Comparative accuracies of artificial neural networks and discriminant analysis in predicting forest cover types from cartographic variables," *Computers and Electronics in Agriculture*, vol. 24, no. 3, pp. 131–151, 1999. Dataset: [UCI Covertype (ID 31)](https://archive.ics.uci.edu/dataset/31/covertype).
2. Apache Software Foundation, [Apache Spark MLlib / ML Programming Guide](https://spark.apache.org/docs/latest/ml-guide.html).
