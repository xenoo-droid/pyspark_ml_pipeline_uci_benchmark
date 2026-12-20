# %% [markdown]
# # 04 Comparison: Validasi Silang dan Perbandingan Tiga Model PySpark (Covertype)
#
# Notebook ini menggabungkan, memvalidasi silang, dan menganalisis seluruh hasil eksperimen `00_shared`, `01_LR` (Haryo Seno Raihan Maulana Luqman), `02_RF` (Muhammad Hafizh Basita Sutanto), dan `03_MLP` (Fahmi Dzulqarnaini) pada dataset UCI Covertype.
# Tidak ada sesi Spark atau training ulang yang dijalankan di sini; seluruh tabel dan grafik dibangun langsung dari artefak JSON tervalidasi di `results/` menggunakan Python, NumPy, Pandas, dan Matplotlib.
#
# Checklist menjalankan di Kaggle (identik dengan lokal):
# 1. Unggah file `notebooks/04_comparison.ipynb` ke Kaggle (bukan `notebooks_src/04_comparison.py`).
# 2. Lampirkan output notebook `00_shared`, `01_LR`, `02_RF`, dan `03_MLP` lewat `Add Input -> Notebooks` (atau satu Kaggle Dataset berisi struktur folder `results/`).
# 3. Pastikan Accelerator disetel ke `None` (CPU) karena notebook ini hanya membaca JSON dan membuat grafik.
# 4. Jalankan seluruh sel berurutan lewat `Save & Run All`. Hasil akan tersimpan di `/kaggle/working/results/04_comparison/`.
#
# Checklist menjalankan di lokal:
# 1. Buka langsung `notebooks/04_comparison.ipynb` di JupyterLab dari root repo atau folder `notebooks/`, lalu `Run All`.
# 2. Atau jalankan perintah `jupyter nbconvert --to notebook --execute --inplace notebooks/04_comparison.ipynb`.
# 3. Hasil otomatis tersimpan ke `results/04_comparison/` dan `results/04_comparison/figures/`.

# %% [markdown]
# ## 1. Setup lingkungan dan resolver direktori lokal maupun Kaggle
# Mendeteksi apakah notebook berjalan di Kaggle atau di repo lokal, mengatur gaya grafik Matplotlib agar seragam, lalu menyiapkan fungsi pencari file artefak lintas struktur folder bercabang (`results/<tahap>/`) maupun output datar Kaggle. Notebook ini sengaja tidak memanggil `resolve_dirs()` agar tidak membuat folder `shared/` liar saat dieksekusi lokal.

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
            f"File artefak '{rel_subpath}' tidak ditemukan. "
            f"Lokasi yang dicek: {searched}. "
            "Di Kaggle, pastikan output notebook 00_shared, 01_LR, 02_RF, dan 03_MLP "
            "sudah dilampirkan lewat 'Add Input -> Notebooks' (disimpan dengan Save & Run All). "
            "Di lokal, pastikan struktur folder results/<tahap>/ lengkap."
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
# ## 2. Muat dan validasi silang seluruh file JSON hasil tim
# Memuat ringkasan EDA `00_shared`, metadata split `shared_meta.json`, 3 file kalibrasi, 3 log CV JSONL, dan 6 file hasil model (`baseline` dan `imbalance`). Setiap file hasil model divalidasi ulang lewat `load_model_result()` yang menghitung ulang seluruh metrik dari confusion matrix 7x7 (`tol <= 1e-9`). Notebook juga memastikan semua model memakai test set identik (`116.197` baris), evaluasi train identik (`464.815` baris), platform Kaggle CPU, dan versi Spark yang sama.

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
            f"Distribusi train {key}_{cond} tidak cocok dengan shared_meta: {tr_sums}"
        )
        assert te_sums == expected_test_counts, (
            f"Distribusi test {key}_{cond} tidak cocok dengan shared_meta: {te_sums}"
        )
        assert res["env"].get("platform") == "kaggle", (
            f"{key}_{cond} bukan dari Kaggle: {res['env'].get('platform')}"
        )
        platforms_seen.add(res["env"].get("platform"))
        sparks_seen.add(res["env"].get("spark_version"))
        assert res["owner"] == expected_owner, f"Owner tidak cocok pada {key}_{cond}: {res['owner']}"

        validation_rows.append(
            {
                "artifact": f"{key}_{cond}.json",
                "path": str(res_path),
                "status": "VALIDATED",
                "note": f"train={sum(tr_sums)}, test={sum(te_sums)}, spark={res['env'].get('spark_version')}",
            }
        )

assert len(platforms_seen) == 1, f"Platform tidak seragam: {platforms_seen}"
assert len(sparks_seen) == 1, f"Versi Spark tidak seragam: {sparks_seen}"

validation_df = pd.DataFrame(validation_rows)
print(f"Dataset: {shared_meta['dataset']} | total={eda_rdd['n_rows']} | train={n_train_expected} | test={n_test_expected}")
print(f"Rasio imbalance kelas: {eda_rdd['class_imbalance_ratio']}x | platform={sorted(platforms_seen)} | spark={sorted(sparks_seen)}")
print("Catatan: mlp_imbalance dilatih pada 503.823 baris resampling train, namun dievaluasi pada 464.815 baris train asli agar gap train-test sebanding.")
print()
print(validation_df[["artifact", "status", "note"]].to_string(index=False))

# %% [markdown]
# ## 3. Tabel perbandingan utama 3 model x 2 kondisi dan dampak penanganan imbalance
# Menyusun tabel performa utama pada test set identik (`116.197` baris) serta tabel selisih (`imbalance - baseline`) per model untuk melihat perubahan macro F1, accuracy, weighted F1, balanced accuracy, dan waktu fit final. Grafik `01_overall_metrics_comparison.png` membandingkan ketiga metrik kunci secara berdampingan.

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
print("=== TABEL PERBANDINGAN UTAMA (TEST SET = 116.197 BARIS) ===")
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
print("\n=== DAMPAK PENANGANAN IMBALANCE (IMBALANCE - BASELINE) ===")
print(delta_df.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.9))
metric_specs = [
    ("test_macro_f1", "Test Macro F1 (Metrik Utama)"),
    ("test_accuracy", "Test Accuracy"),
    ("test_balanced_accuracy", "Test Balanced Accuracy"),
]
x = np.arange(len(MODEL_SPECS))
width = 0.35
model_xticks = [label for _, label, _, _ in MODEL_SPECS]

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
    ax.set_ylabel("Skor")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(loc="upper left")

fig.suptitle("Perbandingan Performa Tiga Model PySpark pada UCI Covertype (Test Set = 116.197)", y=1.02, fontsize=12.5)
fig.tight_layout()
fig.savefig(FIG_DIR / "01_overall_metrics_comparison.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 4. Perbandingan F1, Precision, dan Recall per kelas (7 kelas x 6 konfigurasi)
# Membedah performa di setiap jenis tutupan hutan, terutama empat kelas minoritas (`Cottonwood/Willow`, `Aspen`, `Douglas-fir`, `Krummholz`), lalu memvisualisasikan heatmap F1 dan perubahan F1 akibat penanganan imbalance pada `02_per_class_f1_heatmap.png`.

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

print("=== TEST F1 PER KELAS ===")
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
print("\n=== PERUBAHAN RECALL, PRECISION, DAN F1 KELAS MINORITAS (IMBALANCE - BASELINE) ===")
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
axes[0].set_title("Heatmap Test F1 per Kelas (7 Kelas x 6 Konfigurasi)")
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
axes[1].set_title("Dampak Imbalance terhadap Test F1 per Kelas")
axes[1].grid(axis="x", alpha=0.28)
axes[1].legend(loc="lower right")

fig.tight_layout()
fig.savefig(FIG_DIR / "02_per_class_f1_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 5. Confusion matrix test 2x3 dan analisis pasangan kelas paling sering tertukar
# Memplot confusion matrix test ternormalisasi baris (persentase terhadap jumlah aktual tiap kelas) dalam grid `2x3` (`03_confusion_matrices_all.png`) supaya performa dan pola salah klasifikasi kelas minoritas tetap terlihat jelas. Sel ini juga mengekstrak pasangan `(kelas_aktual -> kelas_prediksi)` dengan jumlah kesalahan terbesar pada setiap model dan kondisi.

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
            ax.set_ylabel("Kelas Aktual")
        if row_idx == 1:
            ax.set_xlabel("Kelas Prediksi")

fig.suptitle("Confusion Matrix Test Ternormalisasi Baris (%) — Baris Atas: Baseline, Baris Bawah: Imbalance", y=1.01, fontsize=13)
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
print("=== TOP-5 PASANGAN KELAS PALING SERING TERTUKAR PER KONFIGURASI ===")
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
# ## 6. Ringkasan tuning CV, hyperparameter terbaik, dan status pagar waktu
# Merangkum setup validasi silang, jumlah kandidat yang sempat selesai dalam anggaran 60 menit, status `stopped_early`, hyperparameter terbaik, status `hit_max_iter` pada fit final, serta waktu rata-rata dan maksimum per kandidat dari log JSONL.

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
print("=== RINGKASAN TUNING CV (ANGGARAN 60 MENIT / 3600 DETIK PER MODEL) ===")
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
print("\nHyperparameter terbaik dan strategi imbalance:")
for _, r in tuning_df.iterrows():
    print(f"- {r['model']}: best_params={r['best_params']} | imbalance={r['imbalance_strategy']}")

print("\n=== CATATAN KETERBATASAN TUNING & KONVERGENSI ===")
print("- LR: 13/13 kandidat selesai penuh (40,5 menit), tetapi hit_max_iter=True pada maxIter=300.")
print("- RF: 4/12 kandidat selesai (42,1 menit, stopped_early=True oleh pagar waktu 60 menit); kandidat prioritas terkuat dijalankan di urutan awal.")
print("- MLP: 2/4 kandidat selesai (31,9 menit, stopped_early=True oleh pagar waktu 60 menit); hit_max_iter=True pada maxIter=200.")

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
    print(f"\n--- Log CV {key.upper()} ({len(df_log)} kandidat, urut skor terbaik) ---")
    print(df_log.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# %% [markdown]
# ## 7. Analisis overfitting (Train vs Test gap) dan kurva konvergensi loss MLP
# Membandingkan skor train dan test untuk mendeteksi apakah model mengalami underfitting (gap mendekati nol dengan skor rendah) atau overfitting (gap lebar). Panel kanan menampilkan kurva loss `objective_history` 200 iterasi MLP baseline vs imbalance untuk membuktikan apakah optimasi sudah melandai atau masih turun saat mencapai batas iterasi.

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
print("=== GAP TRAIN VS TEST (OVERFITTING CHECK) ===")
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
axes[0].set_title("Train vs Test Macro F1 dan Gap Generalisasi")
axes[0].grid(axis="y", alpha=0.28)
axes[0].legend(loc="upper left")

mlp_base_hist = results["mlp"]["baseline"]["final_fit"].get("objective_history", [])
mlp_imb_hist = results["mlp"]["imbalance"]["final_fit"].get("objective_history", [])
if mlp_base_hist:
    axes[1].plot(
        range(1, len(mlp_base_hist) + 1),
        mlp_base_hist,
        label=f"MLP Baseline (akhir={mlp_base_hist[-1]:.4f})",
        color=COND_COLORS["baseline"],
        linewidth=1.8,
    )
if mlp_imb_hist:
    axes[1].plot(
        range(1, len(mlp_imb_hist) + 1),
        mlp_imb_hist,
        label=f"MLP Imbalance (akhir={mlp_imb_hist[-1]:.4f})",
        color=COND_COLORS["imbalance"],
        linewidth=1.8,
    )
axes[1].set_xlabel("Iterasi L-BFGS")
axes[1].set_ylabel("Nilai Fungsi Objektif (Loss)")
axes[1].set_title("Kurva Loss Training MLP (200 Iterasi, Masih Menurun)")
axes[1].grid(True, alpha=0.28)
axes[1].legend(loc="upper right")

fig.tight_layout()
fig.savefig(FIG_DIR / "04_overfitting_gap.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 8. Interpretasi fitur: RF Feature Importances vs LR Coefficients
# Membandingkan fitur yang paling memengaruhi Random Forest (`feature_importances` Gini) dan Logistic Regression (`mean |coef|` lintas 7 kelas). Karena LR terbaik memakai `regParam=0.0`, kolom biner tanah (`Soil_Type`) yang sangat jarang bisa memperoleh bobot absolut sangat besar; karena itu, selain Top-15 keseluruhan, panel kanan menyandingkan porsi kontribusi RF dan LR secara adil khusus pada 10 fitur numerik terstandarisasi. MLP dicatat sebagai model black-box karena PySpark `MultilayerPerceptronClassifier` tidak mengekspos `interpret`.

# %%
rf_feat_names = results["rf"]["baseline"]["interpret"]["feature_names"]
rf_imp_base = np.array(results["rf"]["baseline"]["interpret"]["feature_importances"], dtype=float)
rf_imp_imb = np.array(results["rf"]["imbalance"]["interpret"]["feature_importances"], dtype=float)

lr_feat_names = results["lr"]["baseline"]["interpret"]["feature_names"]
lr_coef_base = np.array(results["lr"]["baseline"]["interpret"]["coefficients"], dtype=float)
lr_coef_imb = np.array(results["lr"]["imbalance"]["interpret"]["coefficients"], dtype=float)

assert rf_feat_names == FEATURE_COLS and lr_feat_names == FEATURE_COLS, "Urutan nama fitur interpretasi tidak cocok"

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

print(f"Korelasi peringkat Spearman RF Base vs RF Imb (54 fitur): {rf_base_imb_corr:.4f}")
print(f"Korelasi peringkat Spearman LR Base vs LR Imb (54 fitur): {lr_base_imb_corr:.4f}")
print(f"Korelasi peringkat Spearman RF Base vs LR Base (54 fitur): {rf_lr_all_corr:.4f}")
print(f"Korelasi peringkat Spearman RF Base vs LR Base (10 fitur numerik): {rf_lr_num_corr:.4f}")
print("Catatan MLP: interpret=None (PySpark MultilayerPerceptronClassifier bersifat black-box per fitur).")

print("\n=== TOP-15 FITUR RANDOM FOREST (BASELINE VS IMBALANCE) ===")
print(rf_top15[["feature", "feature_group", "rf_imp_base", "rf_imp_imb"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\n=== TOP-15 FITUR LOGISTIC REGRESSION (MEAN |COEF| LINTAS 7 KELAS) ===")
print(lr_top15[["feature", "feature_group", "lr_abs_coef_base", "lr_abs_coef_imb"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\n=== PERBANDINGAN ADIL PADA 10 FITUR NUMERIK TERSTANDARISASI (%) ===")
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
axes[0].set_title("Top-15 Fitur RF (Base vs Imbalance)")
axes[0].grid(axis="x", alpha=0.28)
axes[0].legend(loc="lower right")

y_lr = np.arange(len(lr_top15))
bar_colors_lr = ["#4c78a8" if grp == "numeric" else "#f58518" for grp in lr_top15["feature_group"]]
axes[1].barh(y_lr, lr_top15["lr_abs_coef_base"], color=bar_colors_lr)
axes[1].set_yticks(y_lr)
axes[1].set_yticklabels(lr_top15["feature"], fontsize=8)
axes[1].invert_yaxis()
axes[1].set_xlabel("Mean |Koefisien| (regParam=0.0)")
axes[1].set_title("Top-15 Fitur LR Base (Oranye=Biner, Biru=Numerik)")
axes[1].grid(axis="x", alpha=0.28)

y_num = np.arange(len(num_df))
h_num = 0.36
axes[2].barh(y_num - h_num / 2, num_df["rf_share_pct"], height=h_num, label="RF Base Share (%)", color="#54a24b")
axes[2].barh(y_num + h_num / 2, num_df["lr_share_pct"], height=h_num, label="LR Base Share (%)", color="#4c78a8")
axes[2].set_yticks(y_num)
axes[2].set_yticklabels(num_df["feature"], fontsize=8)
axes[2].invert_yaxis()
axes[2].set_xlabel("Porsi Kontribusi Relatif (%)")
axes[2].set_title("Perbandingan 10 Fitur Numerik (RF vs LR)")
axes[2].grid(axis="x", alpha=0.28)
axes[2].legend(loc="lower right")

fig.tight_layout()
fig.savefig(FIG_DIR / "05_feature_interpretation_rf_vs_lr.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 9. Bonus: kurva belajar kalibrasi (5%-80%) dan trade-off efisiensi komputasi
# Menggabungkan seluruh hasil uji ukuran data kalibrasi (`5%`, `20%`, `50%`, `80%`) dari ketiga model pada validasi tetap `92.961` baris (`strat_u >= 0.8`), serta memetakan trade-off antara waktu fit final dan skor test Macro F1 untuk keenam model final pada `06_learning_and_scaling_curves.png`.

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

print("=== HASIL KALIBRASI UKURAN DATA (VAL TETAP = 92.961 BARIS) ===")
print(cal_df[["model", "frac", "n_train", "fit_seconds", "val_macro_f1", "val_accuracy"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\n=== HASIL UJI POJOK KALIBRASI (CORNER TESTS) ===")
print(corner_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

for key, label, _, _ in MODEL_SPECS:
    sub = cal_df[cal_df["model"] == key].sort_values("n_train")
    axes[0].plot(sub["n_train"] / 1000.0, sub["fit_seconds"], marker="o", label=key.upper(), color=MODEL_COLORS[key], linewidth=1.8)
    axes[1].plot(sub["n_train"] / 1000.0, sub["val_macro_f1"], marker="o", label=f"{key.upper()} Macro F1", color=MODEL_COLORS[key], linewidth=1.8)
    axes[1].plot(sub["n_train"] / 1000.0, sub["val_accuracy"], marker="s", linestyle="--", label=f"{key.upper()} Acc", color=MODEL_COLORS[key], linewidth=1.2, alpha=0.75)

axes[0].set_xlabel("Jumlah Baris Latih (ribu)")
axes[0].set_ylabel("Waktu Fit Kalibrasi (detik)")
axes[0].set_title("Skalabilitas Waktu Fit (Kalibrasi 5%-80%)")
axes[0].grid(True, alpha=0.28)
axes[0].legend(loc="upper left")

axes[1].set_xlabel("Jumlah Baris Latih (ribu)")
axes[1].set_ylabel("Skor Validasi Tetap")
axes[1].set_ylim(0.35, 0.90)
axes[1].set_title("Kurva Belajar Kalibrasi (Val = 92.961)")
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
axes[2].set_xlabel("Waktu Fit Final (detik, skala log)")
axes[2].set_ylabel("Test Macro F1")
axes[2].set_ylim(0.45, 0.96)
axes[2].set_title("Trade-off Waktu Fit Final vs Test Macro F1")
axes[2].grid(True, which="both", alpha=0.25)

fig.tight_layout()
fig.savefig(FIG_DIR / "06_learning_and_scaling_curves.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 10. Simpan comparison_summary.json, tabel CSV, dan verifikasi kelengkapan artefak
# Menyimpan 4 tabel CSV siap pakai dan 1 file JSON ringkasan terpadu ke `results/04_comparison/`, membaca ulang JSON untuk memastikan tidak korup, lalu memverifikasi seluruh 5 file data dan 6 file grafik PNG sudah terbentuk dengan ukuran lebih dari 0 byte.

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
    assert p.exists() and p.stat().st_size > 0, f"Grafik hilang atau kosong: {p}"
    artifact_inventory.append({"file": f"figures/{name}", "bytes": int(p.stat().st_size)})

for csv_p in csv_paths.values():
    assert csv_p.exists() and csv_p.stat().st_size > 0, f"CSV hilang atau kosong: {csv_p}"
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
        "mlp_note": "interpret=None (PySpark MultilayerPerceptronClassifier tidak mengekspos bobot fitur yang mudah diinterpretasikan per fitur)",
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
print("=== INVENTARIS ARTEFAK 04_comparison ===")
print(inv_df[["file", "size_kb"]].to_string(index=False, float_format=lambda x: f"{x:.1f} KB"))
print(f"\nSELESAI: {len(expected_pngs)} grafik PNG, {len(csv_paths)} CSV, dan comparison_summary.json tersimpan di {OUT_DIR}")
