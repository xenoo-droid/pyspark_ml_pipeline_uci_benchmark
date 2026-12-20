# PySpark Covertype Pipeline Framework

This document describes the modular codebase architecture behind the standalone Kaggle PySpark notebooks.

## 1. Repository Structure

```text
pyspark_ml_pipeline_uci_benchmark/
├── .github/workflows/
│   └── ci.yml
├── common/
│   ├── __init__.py
│   ├── schema.py
│   ├── spark_env.py
│   ├── splits.py
│   ├── metrics.py
│   ├── tuning.py
│   └── results_io.py
├── tools/
│   ├── build_notebooks.py
│   └── verify_notebooks.py
├── tests/
│   └── test_pipeline_contracts.py
├── notebooks_src/
│   ├── 00_shared.py
│   ├── 01_LR.py
│   ├── 02_RF.py
│   ├── 03_MLP.py
│   └── 04_comparison.py
├── notebooks/
│   ├── 00_shared.ipynb
│   ├── 01_LR.ipynb
│   ├── 02_RF.ipynb
│   ├── 03_MLP.ipynb
│   └── 04_comparison.ipynb
├── results/
│   ├── 00_shared/
│   ├── 01_LR/
│   ├── 02_RF/
│   ├── 03_MLP/
│   └── 04_comparison/
├── docs/
│   ├── DECISIONS.md
│   ├── FRAMEWORK.md
│   └── GUIDE.md
├── LICENSE
├── requirements.txt
└── README.md
```

Each folder under `results/` stores lightweight JSON metrics, JSONL CV logs, CSV tables (in `04_comparison/`), and a dedicated `figures/` subfolder. Heavy Parquet splits (`shared/`), raw archives, and temporary caches are excluded via `.gitignore`.

## 2. Responsibilities of `common/` Modules

| Module | Responsibility |
|---|---|
| `schema.py` | Lists the 54 feature names, 7 forest cover class names, label column constants, and CSV line parser `parse_line` |
| `spark_env.py` | Builds the local `SparkSession`, collects hardware/Spark metadata (`env_info`), locates Covertype on Kaggle or UCI (`locate_covtype`), locates shared Parquet splits (`locate_shared_dir`), and wraps `save_json` / `load_json` |
| `splits.py` | Implements disjoint stratified 80/20 split via `sampleBy` + `left_anti` join (`split_train_test_sample_by`), deterministic `strat_u` column (`add_stratified_u`), stratified CV subsampling & fold assignment (`subsample_with_folds`), and inverse-frequency class weights (`add_class_weights`) |
| `metrics.py` | Aggregates Spark predictions into a 7x7 confusion matrix (`confusion_matrix_from_df`), computes centralized metrics (`compute_metrics_from_cm`), and provides the custom `MacroF1Evaluator` via `make_macro_f1_evaluator` |
| `tuning.py` | Runs one `CrossValidator` per candidate with resumable JSONL logging and a time-budget guard (`run_cv_with_budget`), plus `apply_stage_params` |
| `results_io.py` | Builds and strictly validates model result JSON schemas (`build_model_result`, `validate_model_result`, `save_model_result`, `load_model_result`) and calibration JSON payloads (`build_calibration_result`, `save_calibration_result`, `load_calibration_result`) |

All PySpark imports sit lazily inside functions so every helper module can be imported, linted, and tested locally without Spark or Java installed.

## 3. Build and Verification Workflow in `tools/`

- `tools/build_notebooks.py`: parses cell-marked scripts from `notebooks_src/<name>.py`, injects the selected `common/` modules into cell `## 0. Helper bersama`, strips title `#` comments and internal `common.` imports while deduplicating top-level imports, and writes standalone `.ipynb` files to `notebooks/`.
- `tools/verify_notebooks.py`: audits every `common/*.py`, `tools/*.py`, and `notebooks/*.ipynb` file for syntax errors, undefined cross-cell names, docstring violations, comment rules, and sequential numbered Markdown headings.
- `tests/test_pipeline_contracts.py`: runs six `unittest`/`pytest`-compatible contract checks without Spark/Java (schema constants, zero-division metric guards, tampered-metric rejection, split/runtime parity across all six Kaggle JSONs, notebook-to-source sync, and zero student-ID leakage), executed automatically in GitHub Actions via `.github/workflows/ci.yml`.

## 4. Comment and Code Hygiene Rules

- Framework `.py` files under `common/` and `tools/` allow `#` comments only on line 1 (program title) and exactly 1 standalone title line directly above each `def` or `class` at matching indentation. Inline comments, body comments, and docstrings are prohibited.
- Notebook code cells under `notebooks/` and `notebooks_src/` must contain zero comments (`tokenize.COMMENT == 0`), zero docstrings, pass `ast.parse`, have zero undefined names across cells, and be preceded by sequential numbered Markdown headings (`## N. Title`).
