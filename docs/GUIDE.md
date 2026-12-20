# Team Execution & Reproducibility Guide: Distributed ML with PySpark (Covertype)

This guide keeps the experimental workflows of Seno, Hafizh, and Fahmi parallel, fair to compare, and ready to merge into the benchmark comparison, academic report, and 8-minute presentation.

## 1. Project Overview & Ownership

- Dataset: UCI Covertype (ID 31), 581,012 rows, 54 features, 7 classes (`Cover_Type` 1–7 mapped to `label` 0–6).
- Notebook pipeline:

| Notebook | Scope | Owner |
|---|---|---|
| `00_shared` | Data loading, 9 RDD operators + validation, EDA, stratified 80/20 split, `meta.json` | Haryo Seno Raihan Maulana Luqman (Seno, executed once and shared) |
| `01_LR` | Logistic Regression (linear baseline) | Haryo Seno Raihan Maulana Luqman (Seno) |
| `02_RF` | Random Forest (primary model) | Muhammad Hafizh Basita Sutanto (Hafizh) |
| `03_MLP` | Multilayer Perceptron (neural comparison against trees) | Fahmi Dzulqarnaini (Fahmi) |
| `04_comparison` | Unified cross-validation audit, comparison tables, and figures | Shared |

## 2. Mandatory Fairness Constraints

Every model notebook (`01_LR`, `02_RF`, `03_MLP`) must follow these shared constraints:

1. **Identical input splits**: load `train.parquet`, `test.parquet`, and `meta.json` from the `00_shared` output using `locate_shared_dir()`. On Kaggle, attach the `00_shared` notebook output (saved via `Save & Run All`) through `Add Input -> Notebooks`; `locate_shared_dir()` discovers it automatically under `/kaggle/input`. Never reload raw CSVs or re-split the dataset.
2. **Single-use test set**: never read `test.parquet` during time calibration, feature selection, or hyperparameter tuning.
3. **Fixed 54 original features**: all primary pipelines consume `FEATURE_COLS` (54 columns). Engineered features are allowed only as a separate bonus experiment after mandatory runs finish.
4. **Scaling rules**:
   - **LR and MLP**: place `StandardScaler` inside the `Pipeline` acting strictly on the 10 numeric columns (`NUMERIC_COLS`), leaving the 44 binary one-hot columns untouched (0/1), then combine with `VectorAssembler`. Fitting the scaler inside `Pipeline` prevents leakage across CV folds. LR keeps Spark's default `standardization=True`.
   - **RF**: consume all 54 raw features without scaling.
5. **Centralized metrics and evaluator**: tune inside `CrossValidator` using `make_macro_f1_evaluator()`. Report accuracy, weighted F1, macro F1, balanced accuracy, and per-class precision/recall/F1 computed from raw 7x7 confusion matrices via the shared helpers.
6. **Kaggle CPU runtime for official numbers**: built-in PySpark MLlib runs on CPU only, so local GPUs do not accelerate training. Local laptops are strictly for debugging on small samples. All benchmark scores and timings entering reports must come from Kaggle CPU (`Accelerator: None`).
7. **Two mandatory conditions (`baseline` and `imbalance`)**:
   - **`baseline`**: no imbalance handling; run calibration and CV tuning to select `best_params`, then refit on 100% of `train.parquet`.
   - **`imbalance`**: reuse `best_params` from `baseline` without re-tuning, then refit on `train.parquet` with imbalance handling applied strictly to training rows (test remains natural distribution):
     - LR and RF: pass `weightCol="class_weight"` from `add_class_weights(train)`.
     - MLP: Spark `MultilayerPerceptronClassifier` does not support `weightCol`, so use training-only partial resampling (capping majority classes and gently oversampling minority classes). Record every resampling parameter inside `final_fit.imbalance_method`.
8. **Notebook hygiene**: zero `#` comments and zero docstrings inside code cells, sequential numbered Markdown headings (`## N. Title`) before every code cell, and pass `python tools/verify_notebooks.py`.

## 3. Time Calibration Protocol & 60-Minute Budget

Run calibration at the top of each model notebook on Kaggle CPU before launching CV tuning (without touching `test.parquet`).

### Temporary calibration split
Use the `strat_u` column already stored in `train.parquet`:
- **Calibration train pool**: `train.filter(F.col("strat_u") < 0.8)` (up to ~372k rows).
- **Fixed calibration validation**: `train.filter(F.col("strat_u") >= 0.8)` (~93k stratified rows).

### Three-step test sequence
1. **JVM warmup (1% data)**: fit once on `strat_u < 0.01` with light settings and discard the timing.
2. **Size curve (4 points: 5%, 20%, 50%, 80%)**: fit once per point using one mid-range configuration on `strat_u < 0.05`, `< 0.20`, `< 0.50`, and `< 0.80`. Log row count, `fit_seconds`, `train_macro_f1`, and fixed validation metrics. Measure one custom evaluator call at the 20% point. These runs double as bonus learning-curve data.
3. **Corner stress tests (at 20% data)**: test the heaviest candidate settings on `strat_u < 0.20` to catch memory or runtime bottlenecks before locking the grid:
   - **LR (Seno)**: compare pure L2 (`elasticNetParam=0.0, regParam=0.01`) vs pure L1 (`elasticNetParam=1.0, regParam=0.01`) at `maxIter=100`, plus unregularized `regParam=0.0` checking `summary.totalIterations`; retest at `maxIter=300` if capped at `100`.
   - **RF (Hafizh)**: test `(numTrees=50, maxDepth=15)`, `(100, 20)`, and `(100, 25)` with `maxBins=64`; drop any setting that risks OOM or exceeds budget.
   - **MLP (Fahmi)**: test small `layers=[54, 64, 7], maxIter=100` vs deep `layers=[54, 128, 64, 7], maxIter=200` with `blockSize=128, stepSize=0.03`.

### Sizing `k`, subsample fraction, and grid under 60 minutes
- Default starting point: `subsample_with_folds(train, 0.2, 3)` (`k = 3` folds).
- Default tuning budget: **60 minutes (3,600 seconds)** per model.
- Rough per-candidate CV cost: `k * fit_time_at_20pct`.
- Max candidate budget: `floor(3600 / (k * fit_time_at_20pct))` (leave headroom for full-train final fits).

## 4. Using Shared Helpers (`common/`)

> [!WARNING]
> **Always upload `.ipynb` files from `notebooks/`, NOT `.py` scripts from `notebooks_src/`.** Files inside `notebooks_src/` are raw sources without the auto-injected `## 0. Helper bersama` cell. On Kaggle, always execute sequentially from the top using `Run All` or `Save & Run All`.

Standard helper call sequence:
1. Setup & load: `build_spark(...)`, `env_info(spark)`, `resolve_dirs()`, `locate_shared_dir()`, `load_json(shared_dir / "meta.json")`.
2. Prepare CV split: `train_sub = subsample_with_folds(train, frac, k)` (creates column `fold`).
3. Budgeted tuning: `evaluator = make_macro_f1_evaluator()`, then `tuning_info = run_cv_with_budget(pipeline, model_stage, train_sub, candidates, evaluator, log_path, k, frac, budget_seconds=3600)`.
4. Final fits & evaluation: apply winning params via `apply_stage_params(model_stage, tuning_info["best_params"])`, fit on full `train` (or weighted/resampled `train` for `imbalance`), measure fit seconds, and collect `cm_train` and `cm_test` with `confusion_matrix_from_df`.
5. Save validated JSONs: `build_model_result(...)` + `save_model_result(...)`, and `build_calibration_result(...)` + `save_calibration_result(...)`.

## 5. Branched Deliverables Schema

Notebooks write to `/kaggle/working/results/` on Kaggle. Inside the Git repository, results are organized into branched stage folders so outputs never collide:

- `results/00_shared/` (plus `figures/`): `eda_rdd.json`, `shared_meta.json`, distribution & elevation plots.
- `results/01_LR/` (plus `figures/`): `calibration_lr.json`, `lr_baseline.json`, `lr_imbalance.json`, `lr_cv_log.jsonl`, LR plots.
- `results/02_RF/` (plus `figures/`): `calibration_rf.json`, `rf_baseline.json`, `rf_imbalance.json`, `rf_cv_log.jsonl`, RF plots.
- `results/03_MLP/` (plus `figures/`): `calibration_mlp.json`, `mlp_baseline.json`, `mlp_imbalance.json`, `mlp_cv_log.jsonl`, MLP plots.
- `results/04_comparison/` (plus `figures/`): consolidated summary JSON, CSV tables, and 6 benchmark figures.

Required `interpret` payload per model:
- `lr`: `{"feature_names": ..., "class_names": ..., "coefficients": model.coefficientMatrix.toArray().tolist(), "intercepts": model.interceptVector.toArray().tolist()}`
- `rf`: `{"feature_names": ..., "feature_importances": model.featureImportances.toArray().tolist()}`
- `mlp`: `None`

## 6. Common Kaggle Troubleshooting

- **`NameError` on helper functions (`resolve_dirs`, `build_spark`, `locate_shared_dir`, etc.)**: caused by uploading a `.py` file from `notebooks_src/` instead of `notebooks/*.ipynb`, or skipping cell `## 0. Helper bersama`. Upload the built `.ipynb` and run with `Run All` / `Save & Run All`.
- **`FileNotFoundError` for `covtype.data` or `shared/`**: the raw dataset or `00_shared` notebook output was not attached via `Add Input`, or `00_shared` was saved with Quick Save instead of `Save & Run All`.
- **`pip install pyspark` fails**: Kaggle `Internet` toggle in the right sidebar is still `OFF`.
- **JVM `OutOfMemoryError` during RF or MLP training**: lower `maxDepth`/`numTrees` (RF) or layer size/subsample (MLP) and remove failing settings after corner stress tests.
- **`BrokenPipeError: [Errno 32]` in `pyspark/daemon.py`**: harmless cleanup noise on Python 3.13 + Spark 4.x when worker sockets close between stages. Monitor Spark stage progress rather than daemon stderr.
- **Session disconnects during tuning**: `run_cv_with_budget` checkpoints every completed candidate to JSONL. Re-run with the same JSONL log path to resume from remaining candidates.
