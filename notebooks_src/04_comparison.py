# %% [markdown]
# # 04 Comparison: Cross-Validation Audit and Three-Model Benchmark (UCI Covertype)
#
# This notebook consolidates, cross-validates, and analyzes all experimental artifacts produced by `00_shared`, `01_LR` (Haryo Seno Raihan Maulana Luqman), `02_RF` (Muhammad Hafizh Basita Sutanto), and `03_MLP` (Fahmi Dzulqarnaini) on the UCI Covertype dataset.
# No Spark session or model retraining runs here; every table and figure is generated directly from validated JSON artifacts under `results/` using Python, NumPy, Pandas, and Matplotlib.
#
# Checklist for Kaggle execution (identical behavior to local runs):
# 1. Upload `notebooks/04_comparison.ipynb` to Kaggle (do not upload `notebooks_src/04_comparison.py`).
# 2. Attach the outputs of `00_shared`, `01_LR`, `02_RF`, and `03_MLP` via `Add Input -> Notebooks` (or a single Kaggle Dataset preserving the `results/` folder structure).
# 3. Keep Accelerator set to `None` (CPU) because this notebook only parses JSON files and renders figures.
# 4. Run all cells sequentially with `Save & Run All`. Outputs are written to `/kaggle/working/results/04_comparison/`.
#
# Checklist for local execution:
# 1. Open `notebooks/04_comparison.ipynb` in JupyterLab from the repository root or `notebooks/`, then select `Run All`.
# 2. Alternatively run `jupyter nbconvert --to notebook --execute --inplace notebooks/04_comparison.ipynb`.
# 3. Outputs are written directly to `results/04_comparison/` and `results/04_comparison/figures/`.

# %% [markdown]
# ## 1. Environment setup and dual local/Kaggle path resolver
# Detects whether execution happens on Kaggle or inside the local repository, configures unified Matplotlib styling, and defines artifact lookup helpers supporting both branched repository folders (`results/<stage>/`) and flat Kaggle notebook outputs. `resolve_dirs()` is intentionally bypassed so local runs never create stray `shared/` directories.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["font.size"] = 9.5
plt.rcParams["axes.titlesize"] = 11
plt.rcParams["axes.labelsize"] = 9.5
plt.rcParams["legend.fontsize"] = 8.5

IS_KAGGLE = Path("/kaggle/working").exists()


def find_repo_results_dir():
    cwd = Path.cwd().resolve()
    candidates = [cwd / "results"]
    for parent in cwd.parents:
        candidates.append(parent / "results")
    for cand in candidates:
        if (cand / "01_LR" / "lr_baseline.json").exists():
            return cand
    return cwd / "results"


def resolve_comparison_io():
    if IS_KAGGLE:
        out_dir = Path("/kaggle/working/results/04_comparison")
        input_roots = [
            Path("/kaggle/working/results"),
            Path("/kaggle/working"),
            Path("/kaggle/input"),
        ]
    else:
        repo_results = find_repo_results_dir()
        out_dir = repo_results / "04_comparison"
        input_roots = [repo_results]
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    return input_roots, out_dir, fig_dir


INPUT_ROOTS, OUT_DIR, FIG_DIR = resolve_comparison_io()


def locate_artifact(rel_subpath, required=True):
    rel_path = Path(rel_subpath)
    filename = rel_path.name
    for root in INPUT_ROOTS:
        if not root.exists():
            continue
        direct = root / rel_path
        if direct.is_file():
            return direct
    for root in INPUT_ROOTS:
        if not root.exists():
            continue
        hits = sorted(p for p in root.rglob(filename) if p.is_file())
        if hits:
            return hits[0]
    if required:
        searched = ", ".join(str(r) for r in INPUT_ROOTS)
        raise FileNotFoundError(
            f"Artifact file '{rel_subpath}' was not found. "
            f"Searched locations: {searched}. "
            "On Kaggle, confirm that the outputs of notebooks 00_shared, 01_LR, 02_RF, and 03_MLP "
            "are attached via 'Add Input -> Notebooks' (saved using Save & Run All). "
            "Locally, confirm that results/<stage>/ contains all expected files."
        )
    return None


def load_jsonl(path):
    if path is None or not Path(path).exists():
        return []
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text:
            rows.append(json.loads(text))
    return rows


def format_imbalance_label(final_fit):
    method = final_fit.get("imbalance_method")
    if not method:
        return "none (baseline)"
    if isinstance(method, dict):
        name = method.get("method", "custom")
        if name == "inverse_frequency_class_weight":
            return f"weightCol ({method.get('weight_col', 'class_weight')})"
        if name == "partial_resampling":
            return f"partial_resampling ({method.get('n_before')} -> {method.get('n_after')})"
        return str(name)
    return str(method)


def spearman_rank_corr(vals_a, vals_b):
    s_a = pd.Series(vals_a).rank(method="average")
    s_b = pd.Series(vals_b).rank(method="average")
    corr = s_a.corr(s_b)
    return float(corr) if pd.notna(corr) else 0.0


EXEC_ENV = env_info(spark=None)
print("IS_KAGGLE:", IS_KAGGLE)
print("INPUT_ROOTS:", [str(r) for r in INPUT_ROOTS])
print("OUT_DIR:", OUT_DIR)
print("FIG_DIR:", FIG_DIR)
print("EXEC_ENV:", json.dumps(EXEC_ENV, indent=2))

# %% [markdown]
# ## 2. Load and cross-validate all team JSON artifacts
# Loads the `00_shared` RDD exploration summary, `shared_meta.json` split metadata, 3 calibration JSON files, 3 resumable CV JSONL logs, and 6 model result JSON files (`baseline` and `imbalance`). Each model JSON is re-verified with `load_model_result()`, which recomputes every metric directly from the 7x7 confusion matrices (`tol <= 1e-9`). This cell also asserts identical test counts (`116,197` rows), identical train evaluation counts (`464,815` rows), identical Kaggle CPU platform, and identical Spark version across all six runs.

# %%
MODEL_SPECS = [
    ("lr", "Logistic Regression", "01_LR", "Haryo Seno Raihan Maulana Luqman"),
    ("mlp", "Multilayer Perceptron", "03_MLP", "Fahmi Dzulqarnaini"),
    ("rf", "Random Forest", "02_RF", "Muhammad Hafizh Basita Sutanto"),
]
MODEL_COLORS = {"lr": "#4c78a8", "mlp": "#e45756", "rf": "#54a24b"}
COND_COLORS = {"baseline": "#4c78a8", "imbalance": "#f58518"}
COND_SHORT = {"baseline": "Base", "imbalance": "Imb"}
CLASS_SHORT = ["Spruce", "Lodgep", "Ponder", "Cotton", "Aspen", "DougFir", "Krummh"]

eda_path = locate_artifact("00_shared/eda_rdd.json")
meta_path = locate_artifact("00_shared/shared_meta.json", required=False)
if meta_path is None:
    meta_path = locate_artifact("00_shared/meta.json")

eda_rdd = load_json(eda_path)
shared_meta = load_json(meta_path)

expected_train_counts = [int(shared_meta["class_counts_train"][str(i)]) for i in range(N_CLASSES)]
expected_test_counts = [int(shared_meta["class_counts_test"][str(i)]) for i in range(N_CLASSES)]
n_train_expected = sum(expected_train_counts)
n_test_expected = sum(expected_test_counts)

calibrations = {}
cv_logs = {}
results = {}
validation_rows = []
platforms_seen = set()
sparks_seen = set()

for key, label, folder, expected_owner in MODEL_SPECS:
    cal_path = locate_artifact(f"{folder}/calibration_{key}.json")
    cal_obj = load_calibration_result(cal_path)
    calibrations[key] = cal_obj

    cv_log_path = locate_artifact(f"{folder}/{key}_cv_log.jsonl", required=False)
    cv_logs[key] = load_jsonl(cv_log_path)
    validation_rows.append(
        {
            "artifact": f"calibration_{key}.json",
            "path": str(cal_path),
            "status": "OK",
            "note": f"size_runs={len(cal_obj.get('size_runs', []))}, corner_runs={len(cal_obj.get('corner_runs', []))}, cv_log={len(cv_logs[key])}",
        }
    )

    results[key] = {}
    for cond in ("baseline", "imbalance"):
        res_path = locate_artifact(f"{folder}/{key}_{cond}.json")
        res = load_model_result(res_path, n_classes=N_CLASSES)
        results[key][cond] = res

        tr_sums = [sum(row) for row in res["confusion"]["train"]]
        te_sums = [sum(row) for row in res["confusion"]["test"]]
        assert tr_sums == expected_train_counts, (
            f"Train class counts for {key}_{cond} do not match shared_meta: {tr_sums}"
        )
        assert te_sums == expected_test_counts, (
            f"Test class counts for {key}_{cond} do not match shared_meta: {te_sums}"
        )
        assert res["env"].get("platform") == "kaggle", (
            f"{key}_{cond} did not execute on Kaggle: {res['env'].get('platform')}"
        )
        platforms_seen.add(res["env"].get("platform"))
        sparks_seen.add(res["env"].get("spark_version"))
        assert res["owner"] == expected_owner, f"Unexpected owner on {key}_{cond}: {res['owner']}"

        validation_rows.append(
            {
                "artifact": f"{key}_{cond}.json",
                "path": str(res_path),
                "status": "VALIDATED",
                "note": f"train={sum(tr_sums)}, test={sum(te_sums)}, spark={res['env'].get('spark_version')}",
            }
        )

assert len(platforms_seen) == 1, f"Inconsistent runtime platforms: {platforms_seen}"
assert len(sparks_seen) == 1, f"Inconsistent Spark versions: {sparks_seen}"

validation_df = pd.DataFrame(validation_rows)
print(f"Dataset: {shared_meta['dataset']} | total={eda_rdd['n_rows']} | train={n_train_expected} | test={n_test_expected}")
print(f"Class imbalance ratio: {eda_rdd['class_imbalance_ratio']}x | platform={sorted(platforms_seen)} | spark={sorted(sparks_seen)}")
print("Note: mlp_imbalance was fitted on 503,823 partially resampled train rows, then evaluated on the original 464,815 train rows for fair train-test gap comparison.")
print()
print(validation_df[["artifact", "status", "note"]].to_string(index=False))

# %% [markdown]
# ## 3. Overall benchmark table (3 models x 2 conditions) and imbalance impact
# Builds the primary comparison table on the identical held-out test set (`116,197` rows) along with the `imbalance - baseline` delta table for Macro F1, Accuracy, Weighted F1, Balanced Accuracy, and final fit time. Figure `01_overall_metrics_comparison.png` displays the three headline metrics side by side.

# %%
overall_rows = []
for key, label, folder, owner in MODEL_SPECS:
    for cond in ("baseline", "imbalance"):
        res = results[key][cond]
        mt = res["metrics"]["train"]
        me = res["metrics"]["test"]
        tuning = res["tuning"]
        ff = res["final_fit"]
        overall_rows.append(
            {
                "model": key,
                "model_label": label,
                "condition": cond,
                "tag": f"{key.upper()} {COND_SHORT[cond]}",
                "owner": owner,
                "test_accuracy": float(me["accuracy"]),
                "test_macro_f1": float(me["macro_f1"]),
                "test_weighted_f1": float(me["weighted_f1"]),
                "test_balanced_accuracy": float(me["balanced_accuracy"]),
                "train_accuracy": float(mt["accuracy"]),
                "train_macro_f1": float(mt["macro_f1"]),
                "train_balanced_accuracy": float(mt["balanced_accuracy"]),
                "overfit_gap_macro_f1": float(mt["macro_f1"] - me["macro_f1"]),
                "overfit_gap_accuracy": float(mt["accuracy"] - me["accuracy"]),
                "best_cv_score": float(tuning["best_cv_score"]),
                "tuning_wall_seconds": float(tuning["total_wall_seconds"]),
                "fit_seconds": float(ff["fit_seconds"]),
                "imbalance_method": format_imbalance_label(ff),
            }
        )

overall_df = pd.DataFrame(overall_rows)
display_cols = [
    "tag",
    "test_accuracy",
    "test_macro_f1",
    "test_weighted_f1",
    "test_balanced_accuracy",
    "train_macro_f1",
    "overfit_gap_macro_f1",
    "fit_seconds",
    "imbalance_method",
]
print("=== OVERALL BENCHMARK TABLE (TEST SET = 116,197 ROWS) ===")
print(overall_df[display_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

delta_rows = []
for key, label, folder, owner in MODEL_SPECS:
    base = overall_df[(overall_df["model"] == key) & (overall_df["condition"] == "baseline")].iloc[0]
    imb = overall_df[(overall_df["model"] == key) & (overall_df["condition"] == "imbalance")].iloc[0]
    delta_rows.append(
        {
            "model": key.upper(),
            "model_label": label,
            "delta_macro_f1": float(imb["test_macro_f1"] - base["test_macro_f1"]),
            "delta_accuracy": float(imb["test_accuracy"] - base["test_accuracy"]),
            "delta_weighted_f1": float(imb["test_weighted_f1"] - base["test_weighted_f1"]),
            "delta_balanced_accuracy": float(imb["test_balanced_accuracy"] - base["test_balanced_accuracy"]),
            "delta_fit_seconds": float(imb["fit_seconds"] - base["fit_seconds"]),
        }
    )

delta_df = pd.DataFrame(delta_rows)
print("\n=== IMBALANCE HANDLING IMPACT (IMBALANCE - BASELINE) ===")
print(delta_df.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.9))
metric_specs = [
    ("test_macro_f1", "Test Macro F1 (Primary Metric)"),
    ("test_accuracy", "Test Accuracy"),
    ("test_balanced_accuracy", "Test Balanced Accuracy"),
]
x = np.arange(len(MODEL_SPECS))
width = 0.35

for ax, (col, title) in zip(axes, metric_specs):
    base_vals = [
        overall_df[(overall_df["model"] == k) & (overall_df["condition"] == "baseline")][col].iloc[0]
        for k, _, _, _ in MODEL_SPECS
    ]
    imb_vals = [
        overall_df[(overall_df["model"] == k) & (overall_df["condition"] == "imbalance")][col].iloc[0]
        for k, _, _, _ in MODEL_SPECS
    ]
    bars_b = ax.bar(x - width / 2, base_vals, width, label="Baseline", color=COND_COLORS["baseline"])
    bars_i = ax.bar(x + width / 2, imb_vals, width, label="Imbalance", color=COND_COLORS["imbalance"])
    for bar in list(bars_b) + list(bars_i):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.014, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(["LR", "MLP", "RF"])
    ax.set_ylim(0, 1.08)
    ax.set_title(title)
    ax.set_ylabel("Score")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(loc="upper left")

fig.suptitle("Three-Model PySpark Performance on UCI Covertype (Test Set = 116,197)", y=1.02, fontsize=12.5)
fig.tight_layout()
fig.savefig(FIG_DIR / "01_overall_metrics_comparison.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 4. Per-class F1, Precision, and Recall analysis (7 classes x 6 configurations)
# Breaks down classification quality across all seven forest cover types, focusing on the four minority classes (`Cottonwood/Willow`, `Aspen`, `Douglas-fir`, `Krummholz`). Figure `02_per_class_f1_heatmap.png` combines the annotated Test F1 heatmap with the class-level imbalance delta chart.

# %%
per_class_rows = []
for key, label, folder, owner in MODEL_SPECS:
    for cond in ("baseline", "imbalance"):
        tag = f"{key.upper()} {COND_SHORT[cond]}"
        for item in results[key][cond]["metrics"]["test"]["per_class"]:
            per_class_rows.append(
                {
                    "model": key,
                    "condition": cond,
                    "tag": tag,
                    "class_id": int(item["class_id"]),
                    "class_name": item["class_name"],
                    "support": int(item["support"]),
                    "precision": float(item["precision"]),
                    "recall": float(item["recall"]),
                    "f1": float(item["f1"]),
                }
            )

per_class_df = pd.DataFrame(per_class_rows)
tag_order = [f"{k.upper()} {COND_SHORT[c]}" for k, _, _, _ in MODEL_SPECS for c in ("baseline", "imbalance")]

f1_pivot = per_class_df.pivot(index="class_id", columns="tag", values="f1")[tag_order]
recall_pivot = per_class_df.pivot(index="class_id", columns="tag", values="recall")[tag_order]
precision_pivot = per_class_df.pivot(index="class_id", columns="tag", values="precision")[tag_order]
support_series = per_class_df.groupby("class_id")["support"].first()

f1_export = f1_pivot.copy()
f1_export.insert(0, "class_name", [CLASS_NAMES[i] for i in f1_export.index])
f1_export.insert(1, "support_test", [int(support_series[i]) for i in f1_export.index])

print("=== PER-CLASS TEST F1 ===")
print(f1_export.to_string(float_format=lambda x: f"{x:.4f}"))

minority_ids = [3, 4, 5, 6]
min_rows = []
for cid in minority_ids:
    row = {"class": f"{cid}: {CLASS_NAMES[cid]}", "support": int(support_series[cid])}
    for key, _, _, _ in MODEL_SPECS:
        b = per_class_df[(per_class_df["model"] == key) & (per_class_df["condition"] == "baseline") & (per_class_df["class_id"] == cid)].iloc[0]
        im = per_class_df[(per_class_df["model"] == key) & (per_class_df["condition"] == "imbalance") & (per_class_df["class_id"] == cid)].iloc[0]
        row[f"{key.upper()}_dRecall"] = float(im["recall"] - b["recall"])
        row[f"{key.upper()}_dPrec"] = float(im["precision"] - b["precision"])
        row[f"{key.upper()}_dF1"] = float(im["f1"] - b["f1"])
    min_rows.append(row)

minority_delta_df = pd.DataFrame(min_rows)
print("\n=== MINORITY CLASS RECALL, PRECISION, AND F1 DELTAS (IMBALANCE - BASELINE) ===")
print(minority_delta_df.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))

fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), gridspec_kw={"width_ratios": [1.25, 1.0]})

heat_vals = f1_pivot.values
im = axes[0].imshow(heat_vals, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
y_labels = [f"{i}: {CLASS_NAMES[i]} (n={int(support_series[i]):,})" for i in f1_pivot.index]
axes[0].set_yticks(range(N_CLASSES))
axes[0].set_yticklabels(y_labels)
axes[0].set_xticks(range(len(tag_order)))
axes[0].set_xticklabels(tag_order, rotation=20, ha="right")
for i in range(N_CLASSES):
    for j in range(len(tag_order)):
        val = heat_vals[i, j]
        txt_color = "white" if val >= 0.62 else "#111111"
        axes[0].text(j, i, f"{val:.3f}", ha="center", va="center", color=txt_color, fontsize=8.5)
axes[0].set_title("Per-Class Test F1 Heatmap (7 Classes x 6 Configurations)")
cbar = fig.colorbar(im, ax=axes[0], fraction=0.042, pad=0.03)
cbar.set_label("F1-score")

y_pos = np.arange(N_CLASSES)
bar_h = 0.25
for idx_m, (key, label, _, _) in enumerate(MODEL_SPECS):
    deltas = [
        float(f1_pivot.loc[i, f"{key.upper()} Imb"] - f1_pivot.loc[i, f"{key.upper()} Base"])
        for i in range(N_CLASSES)
    ]
    offset = (idx_m - 1) * bar_h
    axes[1].barh(y_pos + offset, deltas, height=bar_h, label=key.upper(), color=MODEL_COLORS[key])

axes[1].axvline(0.0, color="#333333", linewidth=1.0)
axes[1].set_yticks(y_pos)
axes[1].set_yticklabels([f"{i}: {CLASS_NAMES[i]}" for i in range(N_CLASSES)])
axes[1].invert_yaxis()
axes[1].set_xlabel("Delta Test F1 (Imbalance - Baseline)")
axes[1].set_title("Imbalance Handling Impact on Per-Class Test F1")
axes[1].grid(axis="x", alpha=0.28)
axes[1].legend(loc="lower right")

fig.tight_layout()
fig.savefig(FIG_DIR / "02_per_class_f1_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 5. Row-normalized test confusion matrices (2x3) and top misclassified pairs
# Renders row-normalized test confusion matrices (percentage of true class support) across a `2x3` grid in `03_confusion_matrices_all.png` so minority-class recall and spillover errors remain readable. Also extracts the top `(true_class -> predicted_class)` error pairs for every model and condition.

# %%
fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.2))
for row_idx, cond in enumerate(("baseline", "imbalance")):
    for col_idx, (key, label, _, _) in enumerate(MODEL_SPECS):
        ax = axes[row_idx, col_idx]
        cm = np.array(results[key][cond]["confusion"]["test"], dtype=float)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_pct = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0) * 100.0
        ax.imshow(cm_pct, cmap="Blues", vmin=0.0, vmax=100.0)
        for i in range(N_CLASSES):
            for j in range(N_CLASSES):
                val = cm_pct[i, j]
                txt_color = "white" if val >= 52.0 else "#111111"
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", color=txt_color, fontsize=7.5)
        me = results[key][cond]["metrics"]["test"]
        ax.set_title(
            f"{key.upper()} {COND_SHORT[cond]} | Acc={me['accuracy']:.3f} | MF1={me['macro_f1']:.3f}"
        )
        ax.set_xticks(range(N_CLASSES))
        ax.set_yticks(range(N_CLASSES))
        ax.set_xticklabels(CLASS_SHORT, rotation=30, ha="right", fontsize=8)
        ax.set_yticklabels(CLASS_SHORT, fontsize=8)
        if col_idx == 0:
            ax.set_ylabel("True Class")
        if row_idx == 1:
            ax.set_xlabel("Predicted Class")

fig.suptitle("Row-Normalized Test Confusion Matrices (%) - Top: Baseline, Bottom: Imbalance", y=1.01, fontsize=13)
fig.tight_layout()
fig.savefig(FIG_DIR / "03_confusion_matrices_all.png", dpi=150, bbox_inches="tight")
plt.show()

confused_rows = []
for key, label, _, _ in MODEL_SPECS:
    for cond in ("baseline", "imbalance"):
        cm = results[key][cond]["confusion"]["test"]
        total_errors = sum(cm[i][j] for i in range(N_CLASSES) for j in range(N_CLASSES) if i != j)
        pairs = []
        for i in range(N_CLASSES):
            support_i = sum(cm[i])
            for j in range(N_CLASSES):
                if i == j or cm[i][j] == 0:
                    continue
                cnt = int(cm[i][j])
                pairs.append(
                    {
                        "model": key.upper(),
                        "condition": cond,
                        "tag": f"{key.upper()} {COND_SHORT[cond]}",
                        "true_id": i,
                        "true_name": CLASS_NAMES[i],
                        "pred_id": j,
                        "pred_name": CLASS_NAMES[j],
                        "count": cnt,
                        "pct_of_true_class": float(cnt / support_i * 100.0) if support_i > 0 else 0.0,
                        "pct_of_model_errors": float(cnt / total_errors * 100.0) if total_errors > 0 else 0.0,
                    }
                )
        pairs.sort(key=lambda d: d["count"], reverse=True)
        for rank_idx, item in enumerate(pairs[:8], start=1):
            item["rank"] = rank_idx
            confused_rows.append(item)

confused_pairs_df = pd.DataFrame(confused_rows)
print("=== TOP-5 MISCLASSIFIED CLASS PAIRS PER CONFIGURATION ===")
for tag in tag_order:
    sub = confused_pairs_df[(confused_pairs_df["tag"] == tag) & (confused_pairs_df["rank"] <= 5)]
    print(f"\n[{tag}]")
    print(
        sub[["rank", "true_name", "pred_name", "count", "pct_of_true_class", "pct_of_model_errors"]].to_string(
            index=False,
            float_format=lambda x: f"{x:.1f}%",
        )
    )

# %% [markdown]
# ## 6. Cross-validation tuning summary, best hyperparameters, and time-guard status
# Summarizes CV subsampling settings, candidates completed within the 60-minute budget, `stopped_early` flags, selected hyperparameters, `hit_max_iter` convergence status on final fits, and candidate duration statistics from the JSONL checkpoints.

# %%
tuning_rows = []
for key, label, folder, owner in MODEL_SPECS:
    t = results[key]["baseline"]["tuning"]
    ff_base = results[key]["baseline"]["final_fit"]
    ff_imb = results[key]["imbalance"]["final_fit"]
    logs = cv_logs[key]
    cand_times = [float(r["fit_seconds"]) for r in logs if "fit_seconds" in r]
    mean_cand_s = float(np.mean(cand_times)) if cand_times else None
    max_cand_s = float(np.max(cand_times)) if cand_times else None
    hit_max = ff_base.get("hit_max_iter")
    hit_max_str = "N/A (tree)" if hit_max is None else f"{hit_max} ({ff_base.get('total_iterations')} iter)"
    tuning_rows.append(
        {
            "model": key.upper(),
            "owner": owner,
            "subsample_frac": float(t["subsample_frac"]),
            "k_folds": int(t["k"]),
            "n_completed": int(t["n_completed"]),
            "n_candidates": int(t["n_candidates"]),
            "stopped_early": bool(t["stopped_early"]),
            "best_cv_score": float(t["best_cv_score"]),
            "total_wall_seconds": float(t["total_wall_seconds"]),
            "mean_candidate_seconds": mean_cand_s,
            "max_candidate_seconds": max_cand_s,
            "best_params": json.dumps(t["best_params"], sort_keys=True),
            "final_hit_max_iter": hit_max_str,
            "imbalance_strategy": format_imbalance_label(ff_imb),
        }
    )

tuning_df = pd.DataFrame(tuning_rows)
print("=== CV TUNING SUMMARY (60-MINUTE / 3,600-SECOND BUDGET PER MODEL) ===")
print(
    tuning_df[
        [
            "model",
            "subsample_frac",
            "k_folds",
            "n_completed",
            "n_candidates",
            "stopped_early",
            "best_cv_score",
            "total_wall_seconds",
            "mean_candidate_seconds",
            "final_hit_max_iter",
        ]
    ].to_string(index=False, float_format=lambda x: f"{x:.3f}")
)
print("\nSelected best hyperparameters and imbalance strategies:")
for _, r in tuning_df.iterrows():
    print(f"- {r['model']}: best_params={r['best_params']} | imbalance={r['imbalance_strategy']}")

print("\n=== TUNING AND CONVERGENCE CAVEATS ===")
print("- LR: 13/13 candidates completed (40.5 min), reached hit_max_iter=True at maxIter=300.")
print("- RF: 4/12 candidates completed (42.1 min, stopped_early=True by 60-min guard); highest-priority candidates ran first.")
print("- MLP: 2/4 candidates completed (31.9 min, stopped_early=True by 60-min guard); reached hit_max_iter=True at maxIter=200.")

for key, _, _, _ in MODEL_SPECS:
    logs = cv_logs[key]
    if not logs:
        continue
    df_log = pd.DataFrame(
        [
            {
                "cv_score": float(r["cv_score"]),
                "fit_seconds": float(r["fit_seconds"]),
                "params": json.dumps(r["params"], sort_keys=True),
            }
            for r in logs
        ]
    ).sort_values("cv_score", ascending=False)
    print(f"\n--- CV Log {key.upper()} ({len(df_log)} candidates, sorted by best score) ---")
    print(df_log.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# %% [markdown]
# ## 7. Overfitting analysis (Train vs Test gap) and MLP loss convergence
# Compares train and test metrics to diagnose underfitting (near-zero gap at low score) versus overfitting (wide train-test gap). The right panel plots the 200-iteration L-BFGS objective loss curve for MLP baseline and imbalance to verify whether optimization remained active at the iteration cap.

# %%
overfit_cols = [
    "tag",
    "train_macro_f1",
    "test_macro_f1",
    "overfit_gap_macro_f1",
    "train_accuracy",
    "test_accuracy",
    "overfit_gap_accuracy",
]
print("=== TRAIN VS TEST GENERALIZATION GAP ===")
print(overall_df[overfit_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.0), gridspec_kw={"width_ratios": [1.15, 1.0]})

x_tags = np.arange(len(overall_df))
w = 0.36
tr_f1 = overall_df["train_macro_f1"].values
te_f1 = overall_df["test_macro_f1"].values
gaps = overall_df["overfit_gap_macro_f1"].values

axes[0].bar(x_tags - w / 2, tr_f1, w, label="Train Macro F1", color="#4c78a8")
axes[0].bar(x_tags + w / 2, te_f1, w, label="Test Macro F1", color="#54a24b")
for idx_g in range(len(overall_df)):
    top_y = max(tr_f1[idx_g], te_f1[idx_g])
    axes[0].text(x_tags[idx_g], top_y + 0.018, f"gap\n{gaps[idx_g]:+.3f}", ha="center", va="bottom", fontsize=7.5)
axes[0].set_xticks(x_tags)
axes[0].set_xticklabels(overall_df["tag"], rotation=20, ha="right")
axes[0].set_ylim(0, 1.09)
axes[0].set_ylabel("Macro F1")
axes[0].set_title("Train vs Test Macro F1 and Generalization Gap")
axes[0].grid(axis="y", alpha=0.28)
axes[0].legend(loc="upper left")

mlp_base_hist = results["mlp"]["baseline"]["final_fit"].get("objective_history", [])
mlp_imb_hist = results["mlp"]["imbalance"]["final_fit"].get("objective_history", [])
if mlp_base_hist:
    axes[1].plot(
        range(1, len(mlp_base_hist) + 1),
        mlp_base_hist,
        label=f"MLP Baseline (final={mlp_base_hist[-1]:.4f})",
        color=COND_COLORS["baseline"],
        linewidth=1.8,
    )
if mlp_imb_hist:
    axes[1].plot(
        range(1, len(mlp_imb_hist) + 1),
        mlp_imb_hist,
        label=f"MLP Imbalance (final={mlp_imb_hist[-1]:.4f})",
        color=COND_COLORS["imbalance"],
        linewidth=1.8,
    )
axes[1].set_xlabel("L-BFGS Iteration")
axes[1].set_ylabel("Objective Value (Loss)")
axes[1].set_title("MLP Training Loss Curves (200 L-BFGS Iterations)")
axes[1].grid(True, alpha=0.28)
axes[1].legend(loc="upper right")

fig.tight_layout()
fig.savefig(FIG_DIR / "04_overfitting_gap.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 8. Feature interpretation: RF Gini Importances vs LR Coefficients
# Compares feature influence between Random Forest (Gini `feature_importances`) and Logistic Regression (`mean |coef|` across 7 classes). Because unregularized LR (`regParam=0.0`) assigns large weights to rare one-hot `Soil_Type` columns, the right panel compares RF and LR relative contribution shares strictly across the 10 standardized numeric features. PySpark `MultilayerPerceptronClassifier` exposes `interpret=None` and is recorded as a black-box model.

# %%
rf_feat_names = results["rf"]["baseline"]["interpret"]["feature_names"]
rf_imp_base = np.array(results["rf"]["baseline"]["interpret"]["feature_importances"], dtype=float)
rf_imp_imb = np.array(results["rf"]["imbalance"]["interpret"]["feature_importances"], dtype=float)

lr_feat_names = results["lr"]["baseline"]["interpret"]["feature_names"]
lr_coef_base = np.array(results["lr"]["baseline"]["interpret"]["coefficients"], dtype=float)
lr_coef_imb = np.array(results["lr"]["imbalance"]["interpret"]["coefficients"], dtype=float)

assert rf_feat_names == FEATURE_COLS and lr_feat_names == FEATURE_COLS, "Interpretation feature order mismatch"

lr_mean_abs_base = np.mean(np.abs(lr_coef_base), axis=0)
lr_mean_abs_imb = np.mean(np.abs(lr_coef_imb), axis=0)

feat_df = pd.DataFrame(
    {
        "feature": FEATURE_COLS,
        "feature_group": ["numeric" if c in NUMERIC_COLS else "binary" for c in FEATURE_COLS],
        "rf_imp_base": rf_imp_base,
        "rf_imp_imb": rf_imp_imb,
        "lr_abs_coef_base": lr_mean_abs_base,
        "lr_abs_coef_imb": lr_mean_abs_imb,
    }
)

rf_base_imb_corr = spearman_rank_corr(feat_df["rf_imp_base"], feat_df["rf_imp_imb"])
lr_base_imb_corr = spearman_rank_corr(feat_df["lr_abs_coef_base"], feat_df["lr_abs_coef_imb"])
rf_lr_all_corr = spearman_rank_corr(feat_df["rf_imp_base"], feat_df["lr_abs_coef_base"])

rf_top15 = feat_df.sort_values("rf_imp_base", ascending=False).head(15).copy()
lr_top15 = feat_df.sort_values("lr_abs_coef_base", ascending=False).head(15).copy()

num_df = feat_df[feat_df["feature_group"] == "numeric"].copy()
num_df["rf_share_pct"] = num_df["rf_imp_base"] / num_df["rf_imp_base"].sum() * 100.0
num_df["lr_share_pct"] = num_df["lr_abs_coef_base"] / num_df["lr_abs_coef_base"].sum() * 100.0
num_df = num_df.sort_values("rf_share_pct", ascending=False)
rf_lr_num_corr = spearman_rank_corr(num_df["rf_imp_base"], num_df["lr_abs_coef_base"])

print(f"Spearman rank correlation RF Base vs RF Imb (54 features): {rf_base_imb_corr:.4f}")
print(f"Spearman rank correlation LR Base vs LR Imb (54 features): {lr_base_imb_corr:.4f}")
print(f"Spearman rank correlation RF Base vs LR Base (54 features): {rf_lr_all_corr:.4f}")
print(f"Spearman rank correlation RF Base vs LR Base (10 numeric features): {rf_lr_num_corr:.4f}")
print("MLP note: interpret=None (PySpark MultilayerPerceptronClassifier is black-box per input feature).")

print("\n=== TOP-15 RANDOM FOREST FEATURES (BASELINE VS IMBALANCE) ===")
print(rf_top15[["feature", "feature_group", "rf_imp_base", "rf_imp_imb"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\n=== TOP-15 LOGISTIC REGRESSION FEATURES (MEAN |COEF| ACROSS 7 CLASSES) ===")
print(lr_top15[["feature", "feature_group", "lr_abs_coef_base", "lr_abs_coef_imb"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\n=== 10 STANDARDIZED NUMERIC FEATURES COMPARISON (%) ===")
print(num_df[["feature", "rf_share_pct", "lr_share_pct"]].to_string(index=False, float_format=lambda x: f"{x:.2f}%"))

fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.0))

y_rf = np.arange(len(rf_top15))
h_rf = 0.38
axes[0].barh(y_rf - h_rf / 2, rf_top15["rf_imp_base"], height=h_rf, label="RF Base", color="#54a24b")
axes[0].barh(y_rf + h_rf / 2, rf_top15["rf_imp_imb"], height=h_rf, label="RF Imb", color="#9edae5")
axes[0].set_yticks(y_rf)
axes[0].set_yticklabels(rf_top15["feature"], fontsize=8)
axes[0].invert_yaxis()
axes[0].set_xlabel("Gini Feature Importance")
axes[0].set_title("Top-15 RF Features (Baseline vs Imbalance)")
axes[0].grid(axis="x", alpha=0.28)
axes[0].legend(loc="lower right")

y_lr = np.arange(len(lr_top15))
bar_colors_lr = ["#4c78a8" if grp == "numeric" else "#f58518" for grp in lr_top15["feature_group"]]
axes[1].barh(y_lr, lr_top15["lr_abs_coef_base"], color=bar_colors_lr)
axes[1].set_yticks(y_lr)
axes[1].set_yticklabels(lr_top15["feature"], fontsize=8)
axes[1].invert_yaxis()
axes[1].set_xlabel("Mean |Coefficient| (regParam=0.0)")
axes[1].set_title("Top-15 LR Baseline Features (Orange=Binary, Blue=Numeric)")
axes[1].grid(axis="x", alpha=0.28)

y_num = np.arange(len(num_df))
h_num = 0.36
axes[2].barh(y_num - h_num / 2, num_df["rf_share_pct"], height=h_num, label="RF Base Share (%)", color="#54a24b")
axes[2].barh(y_num + h_num / 2, num_df["lr_share_pct"], height=h_num, label="LR Base Share (%)", color="#4c78a8")
axes[2].set_yticks(y_num)
axes[2].set_yticklabels(num_df["feature"], fontsize=8)
axes[2].invert_yaxis()
axes[2].set_xlabel("Relative Contribution Share (%)")
axes[2].set_title("10 Standardized Numeric Features (RF vs LR Share)")
axes[2].grid(axis="x", alpha=0.28)
axes[2].legend(loc="lower right")

fig.tight_layout()
fig.savefig(FIG_DIR / "05_feature_interpretation_rf_vs_lr.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 9. Bonus: calibration learning curves (5%-80%) and compute efficiency trade-off
# Aggregates the four-point calibration size runs (`5%`, `20%`, `50%`, `80%`) across all three models on the fixed `92,961`-row validation split (`strat_u >= 0.8`), alongside the final fit time versus Test Macro F1 trade-off scatter plot in `06_learning_and_scaling_curves.png`.

# %%
cal_rows = []
corner_rows = []
for key, label, _, _ in MODEL_SPECS:
    cal = calibrations[key]
    for sr in cal.get("size_runs", []):
        cal_rows.append(
            {
                "model": key,
                "model_label": label,
                "frac": float(sr["frac"]),
                "n_train": int(sr["n_train"]),
                "n_val": int(sr["n_val"]),
                "fit_seconds": float(sr["fit_seconds"]),
                "val_macro_f1": float(sr["val_macro_f1"]),
                "val_accuracy": float(sr["val_accuracy"]),
                "val_balanced_accuracy": float(sr.get("val_balanced_accuracy", 0.0)),
            }
        )
    for cr in cal.get("corner_runs", []):
        corner_rows.append(
            {
                "model": key.upper(),
                "name": cr.get("name"),
                "fit_seconds": float(cr["fit_seconds"]),
                "val_macro_f1": float(cr["val_macro_f1"]),
                "params": json.dumps(cr.get("params", {}), sort_keys=True),
            }
        )

cal_df = pd.DataFrame(cal_rows)
corner_df = pd.DataFrame(corner_rows)

print("=== CALIBRATION SIZE CURVE RESULTS (FIXED VAL = 92,961 ROWS) ===")
print(cal_df[["model", "frac", "n_train", "fit_seconds", "val_macro_f1", "val_accuracy"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\n=== CALIBRATION CORNER STRESS TESTS ===")
print(corner_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

for key, label, _, _ in MODEL_SPECS:
    sub = cal_df[cal_df["model"] == key].sort_values("n_train")
    axes[0].plot(sub["n_train"] / 1000.0, sub["fit_seconds"], marker="o", label=key.upper(), color=MODEL_COLORS[key], linewidth=1.8)
    axes[1].plot(sub["n_train"] / 1000.0, sub["val_macro_f1"], marker="o", label=f"{key.upper()} Macro F1", color=MODEL_COLORS[key], linewidth=1.8)
    axes[1].plot(sub["n_train"] / 1000.0, sub["val_accuracy"], marker="s", linestyle="--", label=f"{key.upper()} Acc", color=MODEL_COLORS[key], linewidth=1.2, alpha=0.75)

axes[0].set_xlabel("Training Rows (thousands)")
axes[0].set_ylabel("Calibration Fit Time (s)")
axes[0].set_title("Calibration Fit Time Scalability (5%-80%)")
axes[0].grid(True, alpha=0.28)
axes[0].legend(loc="upper left")

axes[1].set_xlabel("Training Rows (thousands)")
axes[1].set_ylabel("Validation Score")
axes[1].set_ylim(0.35, 0.90)
axes[1].set_title("Calibration Learning Curves (Fixed Val = 92,961)")
axes[1].grid(True, alpha=0.28)
axes[1].legend(loc="lower right", ncol=2, fontsize=7.3)

markers = {"baseline": "o", "imbalance": "D"}
label_offsets = {
    "LR Base": (8, 5),
    "LR Imb": (8, -12),
    "MLP Base": (-62, -13),
    "MLP Imb": (-62, 6),
    "RF Base": (-18, -15),
    "RF Imb": (-18, 8),
}
for _, row in overall_df.iterrows():
    m_key = row["model"]
    cond = row["condition"]
    tag = row["tag"]
    axes[2].scatter(
        row["fit_seconds"],
        row["test_macro_f1"],
        s=95,
        marker=markers[cond],
        color=MODEL_COLORS[m_key],
        edgecolor="#222222",
        linewidth=0.7,
        zorder=4,
    )
    dx, dy = label_offsets.get(tag, (6, 4))
    axes[2].annotate(tag, (row["fit_seconds"], row["test_macro_f1"]), xytext=(dx, dy), textcoords="offset points", fontsize=8)

axes[2].set_xscale("log")
axes[2].set_xlabel("Final Fit Time (seconds, log scale)")
axes[2].set_ylabel("Test Macro F1")
axes[2].set_ylim(0.45, 0.96)
axes[2].set_title("Final Fit Time vs Test Macro F1 Trade-off")
axes[2].grid(True, which="both", alpha=0.25)

fig.tight_layout()
fig.savefig(FIG_DIR / "06_learning_and_scaling_curves.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 10. Export comparison_summary.json, CSV tables, and verify artifact inventory
# Writes 4 summary CSV files and 1 consolidated JSON report to `results/04_comparison/`, reloads the JSON to confirm integrity, and checks that all 5 data files and 6 PNG figures exist and are non-empty.

# %%
csv_paths = {
    "overall": OUT_DIR / "comparison_overall.csv",
    "per_class_f1": OUT_DIR / "comparison_per_class_f1.csv",
    "tuning": OUT_DIR / "comparison_tuning.csv",
    "confused_pairs": OUT_DIR / "top_confused_pairs.csv",
}
overall_df.to_csv(csv_paths["overall"], index=False)
f1_export.reset_index().to_csv(csv_paths["per_class_f1"], index=False)
tuning_df.to_csv(csv_paths["tuning"], index=False)
confused_pairs_df.to_csv(csv_paths["confused_pairs"], index=False)

expected_pngs = [
    "01_overall_metrics_comparison.png",
    "02_per_class_f1_heatmap.png",
    "03_confusion_matrices_all.png",
    "04_overfitting_gap.png",
    "05_feature_interpretation_rf_vs_lr.png",
    "06_learning_and_scaling_curves.png",
]
artifact_inventory = []
for name in expected_pngs:
    p = FIG_DIR / name
    assert p.exists() and p.stat().st_size > 0, f"Missing or empty figure: {p}"
    artifact_inventory.append({"file": f"figures/{name}", "bytes": int(p.stat().st_size)})

for csv_p in csv_paths.values():
    assert csv_p.exists() and csv_p.stat().st_size > 0, f"Missing or empty CSV: {csv_p}"
    artifact_inventory.append({"file": csv_p.name, "bytes": int(csv_p.stat().st_size)})

top_confused_dict = {}
for tag in tag_order:
    sub = confused_pairs_df[(confused_pairs_df["tag"] == tag) & (confused_pairs_df["rank"] <= 5)]
    top_confused_dict[tag] = sub.to_dict(orient="records")

summary_obj = {
    "schema_version": SCHEMA_VERSION,
    "generated_at": datetime.now(timezone.utc).isoformat(),
    "execution_env": EXEC_ENV,
    "dataset": {
        "name": shared_meta["dataset"],
        "n_rows": int(eda_rdd["n_rows"]),
        "n_train": int(n_train_expected),
        "n_test": int(n_test_expected),
        "class_imbalance_ratio": float(eda_rdd["class_imbalance_ratio"]),
        "seed": int(shared_meta["seed"]),
    },
    "validation_checks": {
        "all_model_jsons_validated": True,
        "n_model_jsons": 6,
        "uniform_test_counts": expected_test_counts,
        "uniform_train_counts": expected_train_counts,
        "platforms": sorted(platforms_seen),
        "spark_versions": sorted(sparks_seen),
    },
    "overall_metrics": overall_df.to_dict(orient="records"),
    "imbalance_deltas": delta_df.to_dict(orient="records"),
    "per_class_test_f1": f1_export.reset_index().to_dict(orient="records"),
    "minority_class_deltas": minority_delta_df.to_dict(orient="records"),
    "top_confused_pairs": top_confused_dict,
    "tuning_summary": tuning_df.to_dict(orient="records"),
    "feature_interpretation": {
        "rf_base_vs_imb_spearman": rf_base_imb_corr,
        "lr_base_vs_imb_spearman": lr_base_imb_corr,
        "rf_vs_lr_all54_spearman": rf_lr_all_corr,
        "rf_vs_lr_numeric10_spearman": rf_lr_num_corr,
        "rf_top15": rf_top15.to_dict(orient="records"),
        "lr_top15": lr_top15.to_dict(orient="records"),
        "numeric10_comparison": num_df[["feature", "rf_imp_base", "rf_share_pct", "lr_abs_coef_base", "lr_share_pct"]].to_dict(orient="records"),
        "mlp_note": "interpret=None (PySpark MultilayerPerceptronClassifier does not expose directly interpretable per-feature weights)",
    },
    "calibration_curves": cal_df.to_dict(orient="records"),
    "corner_tests": corner_df.to_dict(orient="records"),
    "artifacts": artifact_inventory,
}

summary_path = OUT_DIR / "comparison_summary.json"
save_json(summary_obj, summary_path)
reloaded = load_json(summary_path)
assert reloaded["validation_checks"]["all_model_jsons_validated"] is True
assert summary_path.stat().st_size > 0

artifact_inventory.append({"file": summary_path.name, "bytes": int(summary_path.stat().st_size)})
inv_df = pd.DataFrame(artifact_inventory)
inv_df["size_kb"] = inv_df["bytes"] / 1024.0
print("=== 04_comparison ARTIFACT INVENTORY ===")
print(inv_df[["file", "size_kb"]].to_string(index=False, float_format=lambda x: f"{x:.1f} KB"))
print(f"\nDONE: {len(expected_pngs)} PNG figures, {len(csv_paths)} CSV tables, and comparison_summary.json saved to {OUT_DIR}")
