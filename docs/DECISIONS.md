# Project Decision Record

Task: Distributed Machine Learning implementation with Apache Spark (PySpark) on a UCI Machine Learning Repository dataset.
Dataset: Covertype (UCI ID 31), 581,012 rows, 54 features, 7 classes.
Team: Haryo Seno Raihan Maulana Luqman (Seno), Muhammad Hafizh Basita Sutanto (Hafizh), Fahmi Dzulqarnaini (Fahmi) — 3 members, 3 models.

Status: All decisions below are locked and agreed upon. Any future change must be discussed with the team and recorded here.

## 1. Model Ownership

| Member | Model | Analytical Role |
|---|---|---|
| Haryo Seno Raihan Maulana Luqman (Seno) | Logistic Regression | Linear baseline |
| Muhammad Hafizh Basita Sutanto (Hafizh) | Random Forest | Primary model |
| Fahmi Dzulqarnaini (Fahmi) | Multilayer Perceptron | Nonlinear neural comparison against trees |

## 2. Data and Split

- Source: Private Kaggle Dataset (manually uploaded from UCI). Fallback: download `https://archive.ics.uci.edu/static/public/31/covertype.zip` inside the notebook.
- Compressed `.gz` inputs cannot be split during read, so `repartition` is mandatory right after loading.
- Target label: `Cover_Type - 1` (classes `0` through `6`).
- Split: Stratified 80/20 via `sampleBy` with seed `42` and disjoint `left_anti` join on `row_id` from `zipWithIndex`.
- Split outputs are saved as Parquet files and shared across all model notebooks.
- The held-out test set is touched strictly once for final scoring.

## 3. Features and Preprocessing

- All models use the 54 original features (`FEATURE_COLS`). No engineered features enter the main pipeline. Feature engineering for RF is allowed only as a separate bonus experiment.
- `StandardScaler` is applied only to the 10 numeric columns (`NUMERIC_COLS`), leaving the 44 binary one-hot columns untouched, for LR and MLP. The scaler must sit inside the `Pipeline` so statistics are fitted per CV fold.
- RF consumes all 54 raw features without scaling.
- LR keeps Spark's default `standardization=True`.

## 4. Class Imbalance Handling

Two experimental conditions:

| Condition | LR | RF | MLP |
|---|---|---|---|
| `baseline` | No handling | No handling | No handling |
| `imbalance` | `weightCol` | `weightCol` | Partial resampling on train only |

- Hyperparameter tuning runs strictly on the `baseline` condition. The `imbalance` condition reuses the locked `baseline` best hyperparameters without re-tuning. This simplification must be documented transparently in reports.
- Imbalance handling applies strictly to the training split. The test set preserves the natural class distribution.
- MLP resampling parameters (majority cap ratio and minority oversampling factor) are managed by Fahmi, provided they apply only to `train` and every parameter is logged inside the result JSON.

## 5. Metrics

- Primary metric for tuning and model selection: **Macro F1** (custom `MacroF1Evaluator` inside `CrossValidator`).
- Reporting metrics: accuracy, weighted F1, macro F1, balanced accuracy, per-class precision/recall/F1, 7x7 confusion matrices, and training wall time.

## 6. Validation and Tuning

- `CrossValidator` runs on a stratified subsample of `train` with stratified folds via `foldCol`.
- Exact `k`, subsample fraction, and grid size are determined after time calibration on Kaggle CPU.
- Tuning loops call the shared `run_cv_with_budget` helper: one `CrossValidator` per candidate using `foldCol` and the custom Macro F1 evaluator, checkpointing each completed candidate to a resumable JSONL log, and stopping cleanly when remaining budget drops below `1.5x` the slowest completed candidate.
- The winning configuration is refitted on 100% of `train`.
- No guessed runtimes: every duration estimate originates from measured calibration runs.
- Standardized calibration protocol (at the start of each model notebook, without touching `test.parquet`): calibration train rows come from `strat_u < 0.8` and fixed validation rows come from `strat_u >= 0.8`. Test sequence: (1) 1% JVM warmup (discard timing), (2) 4-point size curve (`5%`, `20%`, `50%`, `80%`) with one evaluator timing check at `20%`, and (3) corner stress tests at `20%`. Default tuning budget is **60 minutes (3,600 seconds)** per model.

## 7. Runtime Environment

- All calibration and final runs execute on **Kaggle CPU** (`Accelerator: None`). GPUs are unused because built-in PySpark MLlib algorithms execute on JVM CPU only.
- Local machines are reserved for debugging on small samples and generating the final comparison notebook (`04_comparison`).
- Only Kaggle CPU numbers (including fit and tuning durations) enter official benchmark reports.

## 8. Spark RDD Exploration

Nine RDD operators implemented in `00_shared`:

`map`, `filter`, `countByValue`, `reduceByKey`, `flatMap`, `sortBy` / `takeOrdered`, `aggregate`, `distinct`, `zipWithIndex`.

Plus two domain integrity checks: every row has exactly one active `Wilderness_Area` and one active `Soil_Type`, and zero out-of-range cartographic values exist.

## 9. Notebook Architecture

| Notebook | Contents | Owner |
|---|---|---|
| `00_shared` | Data loading, 9 RDD operators, EDA, preprocessing, split, `strat_u` | Shared |
| `01_LR` | Pipeline, calibration, tuning, evaluation for LR | Seno |
| `02_RF` | Pipeline, calibration, tuning, evaluation for RF | Hafizh |
| `03_MLP` | Pipeline, calibration, tuning, evaluation for MLP | Fahmi |
| `04_comparison` | Unified cross-validation audit, tables, and benchmark figures | Shared |

Course submissions are packaged as a `.zip` archive so all five executed notebooks remain cleanly modular.

Shared helpers live once in `common/` and are automatically injected as cell `## 0. Helper bersama` into standalone notebooks by `tools/build_notebooks.py`. Each team member manages their own model pipeline while complying with the constraints in `docs/GUIDE.md`.

## 10. Result Schema & Branched Storage

- Custom `MacroF1Evaluator` aggregates `(label, prediction)` counts inside Spark into at most 49 rows (`7x7`) before computing Macro F1 in Python with safe zero-division guards.
- Each model notebook writes JSON outputs to `/kaggle/working/results/` during Kaggle execution, then stores them in branched repository folders (`results/00_shared/`, `results/01_LR/`, `results/02_RF/`, `results/03_MLP/`, `results/04_comparison/`, each with its own `figures/` subfolder):
  - `results/<stage>/calibration_<model>.json`: runtime environment info, size-curve runs, and corner stress tests.
  - `results/<stage>/<model>_<condition>.json`: schema version, model/owner identity, tuning summary and all candidates, final fit duration, imbalance method, raw 7x7 train and test confusion matrices, centralized metrics, and interpretability payload (LR coefficients or RF feature importances).
- `04_comparison` recomputes every metric from the raw confusion matrices and fails loudly if any mismatch exceeds `1e-9`.

## 11. Reporting Scope & Privacy

Required analyses: three-model comparison table, per-class F1, row-normalized confusion matrices, best hyperparameters and CV scores, train-vs-test generalization gaps, RF feature importances, LR coefficients, top misclassified class pairs, and bonus learning curves from calibration side outputs.

- Academic report: Indonesian paper formatted with `Template Engineering.docx` (E-Proc Engineering style, A4, single-spaced, 1-paragraph abstract of 150–200 words, max 6 keywords, max 5,000 words, IEEE references).
- Presentation: 8-minute visual slide deck (~15 slides covering dataset & RDD findings, 3 models, calibration method, baseline vs imbalance results, per-class F1, error analysis, overfitting, feature interpretation, limitations, conclusions).
- Public GitHub portfolio: full English `README.md`, code, verified metrics, and charts with **zero student IDs (NIMs)** and no large model or Parquet files.

## 12. Code Conventions

- Framework `.py` files in `common/` and `tools/` may contain `#` comments only on line 1 (program title) and exactly 1 standalone title line directly above each `def` or `class` at matching indentation — zero inline comments, zero body comments, and zero docstrings.
- Built notebooks live in `notebooks/`. Every code cell is immediately preceded by a numbered Markdown heading (`## N. Title`).
- Notebook code cells contain zero comments (`tokenize.COMMENT == 0`) and zero docstrings (`common/` title comments are stripped automatically by `tools/build_notebooks.py`).
- Before handing off any notebook, run `python tools/verify_notebooks.py` (`ast.parse`, cross-cell undefined-name audit via `pyflakes`, sequential heading check, and zero comment tokens).

## 13. Final Status & Remaining Deliverables

- All three model configurations and final Kaggle CPU runs are locked, executed, and cross-validated:
  - LR: 100% train, stratified 3-fold CV, `maxIter=300`, 13/13 candidates (`best: regParam=0.0, elasticNetParam=0.0, maxIter=300`).
  - RF: 20% subsample, stratified 3-fold CV, priority 12-candidate grid (4/12 completed before the 60-minute guard; `best: numTrees=100, maxDepth=20, maxBins=64, featureSubsetStrategy="onethird"`).
  - MLP: 10% subsample, stratified 3-fold CV, priority 4-candidate grid (2/4 completed before the 60-minute guard; `best: layers=[54, 128, 64, 7], maxIter=200, solver="l-bfgs", blockSize=128`, with `partial_resampling` on train for `imbalance`).
- Remaining deliverables: final English portfolio `README.md` (no NIMs), local academic `.docx` report (student IDs strictly inside the local `.docx` only), 8-minute `.pptx` presentation, and final `.zip` archive for LMS submission.
