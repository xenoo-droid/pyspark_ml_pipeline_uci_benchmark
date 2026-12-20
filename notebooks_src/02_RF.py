# %% [markdown]
# # 02 RF: Kalibrasi, Tuning CV, dan Evaluasi Random Forest
#
# Pemilik model: Muhammad Hafizh Basita Sutanto.
# Notebook ini menjalankan seluruh eksperimen model Random Forest Classifier di Kaggle CPU:
# 1. Fase 1: kalibrasi waktu, kurva ukuran data, dan uji pojok `maxBins=64` tanpa menyentuh `test.parquet`.
# 2. Fase 2: tuning 3-fold CV terstratifikasi pada subsample 20% `train.parquet` dalam batas anggaran 60 menit (log JSONL resumable).
# 3. Fit final pada 100% data train untuk kondisi `baseline` dan kondisi `imbalance` (`class_weight` inverse frequency tanpa tuning ulang).
# 4. Evaluasi final satu kali pada `test.parquet`, validasi serta simpan file JSON hasil, ekstrak `feature_importances`, dan buat grafik perbandingan.
#
# Checklist menjalankan di Kaggle:
# 1. Unggah file `notebooks/02_RF.ipynb` ke Kaggle (bukan `notebooks_src/02_RF.py`).
# 2. Lampirkan output notebook `00_shared` melalui menu `Add Input -> Notebooks`.
# 3. Pastikan opsi Accelerator berada pada `None` (CPU) karena PySpark MLlib bawaan berjalan di CPU.
# 4. Jalankan seluruh sel secara berurutan lewat `Save & Run All`.

# %% [markdown]
# ## 1. Setup Spark dan cek lingkungan
# Memasang PySpark jika belum tersedia, menginisialisasi SparkSession `local[*]`, menetapkan parameter eksperimen RF, serta memeriksa versi Spark dan kapasitas CPU/RAM.

# %%
try:
    import pyspark
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", PYSPARK_SPEC], check=True)
    import pyspark

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import functions as F

SEED = 42
MODEL_NAME = "rf"
OWNER_NAME = "Muhammad Hafizh Basita Sutanto"
BUDGET_SECONDS = 3600
CV_FRAC = 0.20
CV_K = 3
RUN_TUNING = True

_, RESULTS_DIR, FIG_DIR = resolve_dirs()

spark = build_spark("covertype_rf")
spark.sparkContext.setLogLevel("ERROR")

env = env_info(spark)
print(json.dumps(env, indent=2))

major, minor = (int(x) for x in spark.version.split(".")[:2])
assert (major, minor) >= (3, 1), "foldCol butuh Spark 3.1 ke atas"

# %% [markdown]
# ## 2. Muat train.parquet dan meta.json dari output 00_shared
# Membaca `train.parquet` dan kontrak `meta.json` dari output `00_shared` serta memeriksa kelengkapan kolom. File `test.parquet` baru akan dibuka sekali pada sel evaluasi final setelah kedua model selesai dilatih.

# %%
try:
    shared_dir = locate_shared_dir()
except FileNotFoundError as exc:
    raise FileNotFoundError(
        "Direktori output 00_shared tidak ditemukan. "
        "Pastikan output notebook 00_shared sudah dilampirkan lewat menu 'Add Input -> Notebooks' di Kaggle, "
        "dan notebook 00_shared tersebut sebelumnya sudah dijalankan dengan 'Save & Run All' (bukan Quick Save)."
    ) from exc

meta = load_json(shared_dir / "meta.json")
train = spark.read.parquet(str(shared_dir / "train.parquet"))

assert meta["feature_cols"] == FEATURE_COLS, "Urutan fitur di meta.json tidak cocok dengan skema"
required_cols = FEATURE_COLS + [LABEL_COL, "strat_u"]
missing_cols = [c for c in required_cols if c not in train.columns]
assert not missing_cols, f"Kolom wajib hilang di train.parquet: {missing_cols}"

n_train = train.count()
assert n_train == int(meta["n_train"]), f"Jumlah baris train ({n_train}) tidak cocok dengan meta.json ({meta['n_train']})"

print("shared_dir:", shared_dir)
print("jumlah baris train:", n_train)
print("konfirmasi: test.parquet belum dibuka hingga sel evaluasi final")

# %% [markdown]
# ## 3. Siapkan split kalibrasi dan fungsi pembangun pipeline RF
# Split kalibrasi memakai kolom `strat_u`: baris dengan `strat_u >= 0.8` menjadi validasi tetap, sedangkan baris dengan `strat_u < 0.8` menjadi sumber latih kalibrasi.
# Pipeline RF memakai seluruh 54 fitur mentah tanpa scaling (`VectorAssembler` -> `RandomForestClassifier`) dengan `impurity="gini"` dan opsional `weightCol`.

# %%
cal_val = train.filter(F.col("strat_u") >= 0.8).cache()
n_cal_val = cal_val.count()
n_cal_train_max = train.filter(F.col("strat_u") < 0.8).count()
print("cal_train_max (<0.8):", n_cal_train_max, "| cal_val (>=0.8):", n_cal_val)

evaluator = make_macro_f1_evaluator(label_col=LABEL_COL, prediction_col="prediction", n_classes=N_CLASSES)


def build_rf_pipeline(num_trees, max_depth, feature_subset_strategy, max_bins, weight_col=None):
    assembler = VectorAssembler(inputCols=FEATURE_COLS, outputCol="features")
    rf_kwargs = {
        "featuresCol": "features",
        "labelCol": LABEL_COL,
        "numTrees": int(num_trees),
        "maxDepth": int(max_depth),
        "featureSubsetStrategy": str(feature_subset_strategy),
        "maxBins": int(max_bins),
        "impurity": "gini",
        "seed": SEED,
    }
    if weight_col is not None:
        rf_kwargs["weightCol"] = weight_col
    rf = RandomForestClassifier(**rf_kwargs)
    return Pipeline(stages=[assembler, rf])


def build_final_pipeline(best_params, weight_col=None):
    base_pipe = build_rf_pipeline(50, 15, "sqrt", 64, weight_col=weight_col)
    stages = list(base_pipe.getStages())
    stages[-1] = apply_stage_params(stages[-1], best_params)
    return Pipeline(stages=stages)


def run_rf_probe(train_df, val_df, n_tr, n_va, num_trees, max_depth, feature_subset_strategy, max_bins, measure_eval=False):
    pipeline = build_rf_pipeline(num_trees, max_depth, feature_subset_strategy, max_bins)
    t0 = time.monotonic()
    model = pipeline.fit(train_df)
    fit_seconds = round(time.monotonic() - t0, 3)

    pred_tr = model.transform(train_df)
    pred_va = model.transform(val_df)

    if measure_eval:
        t_eval = time.monotonic()
        eval_score = float(evaluator.evaluate(pred_va))
        eval_seconds = round(time.monotonic() - t_eval, 3)
    else:
        eval_score = None
        eval_seconds = None

    cm_tr = confusion_matrix_from_df(pred_tr, label_col=LABEL_COL, prediction_col="prediction", n_classes=N_CLASSES)
    cm_va = confusion_matrix_from_df(pred_va, label_col=LABEL_COL, prediction_col="prediction", n_classes=N_CLASSES)
    m_tr = compute_metrics_from_cm(cm_tr, class_names=CLASS_NAMES)
    m_va = compute_metrics_from_cm(cm_va, class_names=CLASS_NAMES)

    if eval_score is not None:
        assert abs(eval_score - m_va["macro_f1"]) < 1e-9

    return {
        "n_train": int(n_tr),
        "n_val": int(n_va),
        "params": {
            "numTrees": int(num_trees),
            "maxDepth": int(max_depth),
            "featureSubsetStrategy": str(feature_subset_strategy),
            "maxBins": int(max_bins),
        },
        "fit_seconds": fit_seconds,
        "eval_seconds": eval_seconds,
        "train_macro_f1": round(m_tr["macro_f1"], 6),
        "val_macro_f1": round(m_va["macro_f1"], 6),
        "val_accuracy": round(m_va["accuracy"], 6),
        "val_weighted_f1": round(m_va["weighted_f1"], 6),
        "val_balanced_accuracy": round(m_va["balanced_accuracy"], 6),
        "status": "ok",
    }

# %% [markdown]
# ## 4. Fase 1 Tes 1 pemanasan JVM Spark (1% data)
# Menjalankan 1 kali fit ringan pada 1% data (`strat_u < 0.01`) untuk memanaskan JVM Spark dan kompilasi awal sebelum pengukuran waktu sebenarnya. Durasi pemanasan ini dibuang.

# %%
warm_df = train.filter(F.col("strat_u") < 0.01).cache()
n_warm = warm_df.count()
t_warm = time.monotonic()
_warm_model = build_rf_pipeline(20, 10, "sqrt", 32).fit(warm_df)
warm_seconds = round(time.monotonic() - t_warm, 3)
warm_df.unpersist()

print(f"pemanasan 1% ({n_warm} baris) selesai dalam {warm_seconds} detik (waktu dibuang)")

# %% [markdown]
# ## 5. Fase 1 Tes 2 kurva ukuran data (5%, 20%, 50%, 80%)
# Menguji setelan menengah (`numTrees=50`, `maxDepth=15`, `featureSubsetStrategy="sqrt"`, `maxBins=64`) pada empat ukuran data latih dan mengevaluasinya pada validasi tetap `cal_val`. Pada titik 20%, waktu satu kali evaluasi `MacroF1Evaluator` ikut diukur.

# %%
SIZE_FRACS = [0.05, 0.20, 0.50, 0.80]
size_runs = []

for frac in SIZE_FRACS:
    sub_df = train.filter(F.col("strat_u") < frac).cache()
    n_sub = sub_df.count()
    res = run_rf_probe(
        sub_df,
        cal_val,
        n_sub,
        n_cal_val,
        num_trees=50,
        max_depth=15,
        feature_subset_strategy="sqrt",
        max_bins=64,
        measure_eval=(frac == 0.20),
    )
    res["frac"] = float(frac)
    size_runs.append(res)
    sub_df.unpersist()
    print(
        f"frac={frac:.2f} | n={n_sub} | fit={res['fit_seconds']}s | eval={res['eval_seconds']}s "
        f"| train_f1={res['train_macro_f1']} | val_f1={res['val_macro_f1']}"
    )

size_table = pd.DataFrame(
    [
        {
            "frac": r["frac"],
            "n_train": r["n_train"],
            "fit_seconds": r["fit_seconds"],
            "eval_seconds": r["eval_seconds"],
            "train_macro_f1": r["train_macro_f1"],
            "val_macro_f1": r["val_macro_f1"],
            "val_accuracy": r["val_accuracy"],
        }
        for r in size_runs
    ]
)
print(size_table.to_string(index=False))

# %% [markdown]
# ## 6. Fase 1 Tes 3 uji pojok di 20% data (maxBins=64)
# Menguji tiga kombinasi pada 20% data (`strat_u < 0.20`) sesuai panduan tim: `(numTrees=50, maxDepth=15)`, `(100, 20)`, dan `(100, 25)` dengan `maxBins=64` dan `featureSubsetStrategy="sqrt"`. Jika konfigurasi terberat memicu error memori, status error dicatat tanpa menghentikan notebook.

# %%
corner_df = train.filter(F.col("strat_u") < 0.20).cache()
n_corner = corner_df.count()
corner_configs = [
    ("t50_d15_b64", 50, 15, "sqrt", 64),
    ("t100_d20_b64", 100, 20, "sqrt", 64),
    ("t100_d25_b64", 100, 25, "sqrt", 64),
]
corner_runs = []

for tag, n_trees, m_depth, fss, m_bins in corner_configs:
    try:
        res_c = run_rf_probe(
            corner_df,
            cal_val,
            n_corner,
            n_cal_val,
            num_trees=n_trees,
            max_depth=m_depth,
            feature_subset_strategy=fss,
            max_bins=m_bins,
            measure_eval=False,
        )
        res_c["name"] = tag
        res_c["frac"] = 0.20
        corner_runs.append(res_c)
        print(
            f"{res_c['name']} | fit={res_c['fit_seconds']}s | train_f1={res_c['train_macro_f1']} "
            f"| val_f1={res_c['val_macro_f1']}"
        )
    except Exception as exc:
        err_rec = {
            "name": tag,
            "frac": 0.20,
            "n_train": int(n_corner),
            "n_val": int(n_cal_val),
            "params": {
                "numTrees": int(n_trees),
                "maxDepth": int(m_depth),
                "featureSubsetStrategy": str(fss),
                "maxBins": int(m_bins),
            },
            "fit_seconds": None,
            "eval_seconds": None,
            "train_macro_f1": None,
            "val_macro_f1": None,
            "val_accuracy": None,
            "val_weighted_f1": None,
            "val_balanced_accuracy": None,
            "status": f"error: {type(exc).__name__}: {exc}",
        }
        corner_runs.append(err_rec)
        print(f"{tag} GAGAL -> {err_rec['status']}")

corner_df.unpersist()

corner_table = pd.DataFrame(
    [
        {
            "name": r["name"],
            "numTrees": r["params"]["numTrees"],
            "maxDepth": r["params"]["maxDepth"],
            "maxBins": r["params"]["maxBins"],
            "fit_seconds": r["fit_seconds"],
            "train_macro_f1": r["train_macro_f1"],
            "val_macro_f1": r["val_macro_f1"],
            "status": r["status"],
        }
        for r in corner_runs
    ]
)
print(corner_table.to_string(index=False))

# %% [markdown]
# ## 7. Simpan calibration_rf.json, grafik kurva kalibrasi, dan lepas cache kalibrasi
# Menyimpan hasil kalibrasi terstruktur ke `results/calibration_rf.json`, memverifikasi pembacaan ulang JSON, menggambar grafik waktu fit serta kurva belajar macro F1 terhadap jumlah baris latih, lalu melepas `cal_val` dari cache sebelum memulai Fase 2.

# %%
cal_result = build_calibration_result(
    model=MODEL_NAME,
    owner=OWNER_NAME,
    env=env,
    size_runs=size_runs,
    corner_runs=corner_runs,
)
cal_path = RESULTS_DIR / "calibration_rf.json"
save_calibration_result(cal_result, cal_path)
loaded_cal = load_calibration_result(cal_path)
print("tersimpan dan terverifikasi:", cal_path)

x_rows = [r["n_train"] for r in size_runs]
y_fit = [r["fit_seconds"] for r in size_runs]
y_tr_f1 = [r["train_macro_f1"] for r in size_runs]
y_va_f1 = [r["val_macro_f1"] for r in size_runs]

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(x_rows, y_fit, marker="o", color="#4c78a8")
axes[0].set_xlabel("jumlah baris latih")
axes[0].set_ylabel("waktu fit (detik)")
axes[0].set_title("RF: waktu fit vs ukuran data")
axes[0].grid(True, alpha=0.3)

axes[1].plot(x_rows, y_tr_f1, marker="o", label="train macro_f1", color="#f58518")
axes[1].plot(x_rows, y_va_f1, marker="s", label="val macro_f1", color="#54a24b")
axes[1].set_xlabel("jumlah baris latih")
axes[1].set_ylabel("macro F1")
axes[1].set_title("RF: kurva belajar macro F1 vs ukuran data")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig(FIG_DIR / "rf_calibration_curve.png", dpi=150)
plt.show()

t_20 = next((r["fit_seconds"] for r in size_runs if r["frac"] == 0.20), None)
if t_20 and t_20 > 0:
    est_k = int(BUDGET_SECONDS // (CV_K * t_20))
    print(f"estimasi biaya 1 kandidat CV (3-fold di 20%): ~{CV_K * t_20:.1f}s | kapasitas maks dalam 60 menit: ~{est_k} kandidat")

cal_val.unpersist()

# %% [markdown]
# ## 8. Fase 2 Siapkan 3-fold CV pada subsample stratified dan daftar kandidat
# Tuning RF memakai subsample stratified 20% (`CV_FRAC=0.20`) dengan 3 fold stratified (`CV_K=3`). Daftar 12 kandidat diprioritaskan berdasarkan hasil eksplorasi lokal: `featureSubsetStrategy="onethird"` dan `maxDepth` 15 atau 20 dijalankan lebih dulu (konfigurasi `maxDepth=10` tidak dimasukkan karena jauh tertinggal) agar pagar waktu 60 menit fokus pada kandidat terkuat.

# %%
train_cv = subsample_with_folds(train, CV_FRAC, CV_K).cache()
n_cv = train_cv.count()

fold_dist = (
    train_cv.groupBy(LABEL_COL, "fold")
    .count()
    .toPandas()
    .pivot(index=LABEL_COL, columns="fold", values="count")
    .sort_index()
)
fold_dist.index = [f"{i} ({CLASS_NAMES[i]})" for i in fold_dist.index]
print(f"distribusi kelas pada {CV_K} fold CV (subsample {CV_FRAC:.0%}, total {n_cv} baris):")
print(fold_dist.to_string())

CANDIDATES = [
    {"numTrees": 50, "maxDepth": 20, "maxBins": 64, "featureSubsetStrategy": "onethird"},
    {"numTrees": 50, "maxDepth": 20, "maxBins": 32, "featureSubsetStrategy": "onethird"},
    {"numTrees": 50, "maxDepth": 15, "maxBins": 64, "featureSubsetStrategy": "onethird"},
    {"numTrees": 100, "maxDepth": 20, "maxBins": 64, "featureSubsetStrategy": "onethird"},
    {"numTrees": 100, "maxDepth": 20, "maxBins": 32, "featureSubsetStrategy": "onethird"},
    {"numTrees": 100, "maxDepth": 15, "maxBins": 64, "featureSubsetStrategy": "onethird"},
    {"numTrees": 50, "maxDepth": 15, "maxBins": 32, "featureSubsetStrategy": "onethird"},
    {"numTrees": 100, "maxDepth": 15, "maxBins": 32, "featureSubsetStrategy": "onethird"},
    {"numTrees": 50, "maxDepth": 20, "maxBins": 64, "featureSubsetStrategy": "sqrt"},
    {"numTrees": 100, "maxDepth": 20, "maxBins": 64, "featureSubsetStrategy": "sqrt"},
    {"numTrees": 50, "maxDepth": 15, "maxBins": 64, "featureSubsetStrategy": "sqrt"},
    {"numTrees": 100, "maxDepth": 15, "maxBins": 64, "featureSubsetStrategy": "sqrt"},
]

assert len(CANDIDATES) == 12, f"jumlah kandidat harus 12, terbaca {len(CANDIDATES)}"
print(f"\ndaftar {len(CANDIDATES)} kandidat hyperparameter RF (prioritas kandidat terkuat):")
print(pd.DataFrame(CANDIDATES).to_string(index=True))

# %% [markdown]
# ## 9. Jalankan tuning CV baseline berpagar waktu 60 menit
# Menjalankan `run_cv_with_budget` satu kandidat per iterasi dengan log JSONL checkpoint di `results/rf_cv_log.jsonl`, evaluator macro F1 custom, `parallelism=1` untuk menjaga stabilitas memori JVM pada RF, dan pagar waktu 60 menit (`BUDGET_SECONDS=3600`, `safety_factor=1.5`).

# %%
if not RUN_TUNING:
    train_cv.unpersist()
    raise SystemExit("RUN_TUNING=False: berhenti rapi setelah kalibrasi dan inspeksi grid.")

cv_pipeline = build_rf_pipeline(50, 15, "sqrt", 64)
cv_rf_stage = cv_pipeline.getStages()[-1]
cv_log_path = RESULTS_DIR / "rf_cv_log.jsonl"

t_cv_start = time.monotonic()
tuning_info = run_cv_with_budget(
    pipeline=cv_pipeline,
    model_stage=cv_rf_stage,
    train_sub=train_cv,
    candidates=CANDIDATES,
    evaluator=evaluator,
    log_path=cv_log_path,
    k=CV_K,
    subsample_frac=CV_FRAC,
    fold_col="fold",
    parallelism=1,
    seed=SEED,
    budget_seconds=BUDGET_SECONDS,
    safety_factor=1.5,
)
total_cv_seconds = round(time.monotonic() - t_cv_start, 2)
tuning_info["total_wall_seconds"] = total_cv_seconds

train_cv.unpersist()

cv_table = pd.DataFrame(
    [
        {
            "numTrees": c["params"]["numTrees"],
            "maxDepth": c["params"]["maxDepth"],
            "maxBins": c["params"]["maxBins"],
            "featureSubsetStrategy": c["params"]["featureSubsetStrategy"],
            "cv_macro_f1": round(c["cv_score"], 6),
            "cv_std": round(c["cv_std"], 6) if c["cv_std"] is not None else None,
            "fit_seconds": c["fit_seconds"],
        }
        for c in tuning_info["candidates"]
    ]
).sort_values("cv_macro_f1", ascending=False)

print(
    f"tuning selesai dalam {total_cv_seconds}s | selesai {tuning_info['n_completed']}/{tuning_info['n_candidates']} "
    f"| stopped_early={tuning_info['stopped_early']}"
)
print("best_params:", tuning_info["best_params"], "| best_cv_score:", round(tuning_info["best_cv_score"], 6))
print(cv_table.to_string(index=False))

# %% [markdown]
# ## 10. Fit final kondisi baseline pada 100% data train
# Melatih ulang pipeline RF dengan `best_params` pada seluruh `train.parquet` tanpa pembobotan kelas, mencatat durasi fit, dan mengekstrak `featureImportances` untuk interpretasi fitur.

# %%
train_full = train.cache()
n_train_full = train_full.count()
assert n_train_full == n_train

best_params = tuning_info["best_params"]
baseline_pipe = build_final_pipeline(best_params, weight_col=None)

t0 = time.monotonic()
baseline_model = baseline_pipe.fit(train_full)
baseline_fit_seconds = round(time.monotonic() - t0, 3)

baseline_rf = baseline_model.stages[-1]
baseline_importances = [float(v) for v in baseline_rf.featureImportances.toArray().tolist()]
assert len(baseline_importances) == N_FEATURES

print(f"baseline final fit selesai: {baseline_fit_seconds}s | numTrees={baseline_rf.getNumTrees}")

# %% [markdown]
# ## 11. Fit final kondisi imbalance (class weight) pada 100% data train
# Menghitung bobot kelas `class_weight` berbanding terbalik terhadap frekuensi di `train.parquet` melalui `add_class_weights`, lalu melatih ulang pipeline RF memakai `best_params` dari kondisi baseline (tanpa tuning ulang, sesuai keputusan tim) dan `weightCol="class_weight"`.

# %%
train_weighted = add_class_weights(
    train_full,
    label_col=LABEL_COL,
    weight_col="class_weight",
    n_classes=N_CLASSES,
).cache()
assert train_weighted.filter(F.col("class_weight").isNull()).count() == 0

weight_rows = (
    train_weighted.groupBy(LABEL_COL)
    .agg(F.count(F.lit(1)).alias("count"), F.first("class_weight").alias("class_weight"))
    .orderBy(LABEL_COL)
    .collect()
)
class_weights_map = {int(r[LABEL_COL]): round(float(r["class_weight"]), 6) for r in weight_rows}

weight_table = pd.DataFrame(
    [
        {
            "label": int(r[LABEL_COL]),
            "class_name": CLASS_NAMES[int(r[LABEL_COL])],
            "count": int(r["count"]),
            "class_weight": round(float(r["class_weight"]), 4),
        }
        for r in weight_rows
    ]
)
print("bobot kelas pada data train:")
print(weight_table.to_string(index=False))

imbalance_pipe = build_final_pipeline(best_params, weight_col="class_weight")

t0 = time.monotonic()
imbalance_model = imbalance_pipe.fit(train_weighted)
imbalance_fit_seconds = round(time.monotonic() - t0, 3)

imbalance_rf = imbalance_model.stages[-1]
imbalance_importances = [float(v) for v in imbalance_rf.featureImportances.toArray().tolist()]
assert len(imbalance_importances) == N_FEATURES

print(f"imbalance final fit selesai: {imbalance_fit_seconds}s | numTrees={imbalance_rf.getNumTrees}")

# %% [markdown]
# ## 12. Evaluasi final pada train dan test.parquet, lalu simpan JSON tervalidasi
# Membuka `test.parquet` satu kali untuk evaluasi akhir pada distribusi asli, menghitung confusion matrix train dan test untuk kondisi `baseline` dan `imbalance`, memvalidasi konsistensi metrik, menyimpan `results/rf_baseline.json` serta `results/rf_imbalance.json`, lalu melepas seluruh cache Spark.

# %%
test = spark.read.parquet(str(shared_dir / "test.parquet")).cache()
n_test = test.count()
assert n_test == int(meta["n_test"]), f"Jumlah baris test ({n_test}) tidak cocok dengan meta.json ({meta['n_test']})"
assert all(c in test.columns for c in FEATURE_COLS + [LABEL_COL])

cm_train_base = confusion_matrix_from_df(
    baseline_model.transform(train_full),
    label_col=LABEL_COL,
    prediction_col="prediction",
    n_classes=N_CLASSES,
)
cm_test_base = confusion_matrix_from_df(
    baseline_model.transform(test),
    label_col=LABEL_COL,
    prediction_col="prediction",
    n_classes=N_CLASSES,
)
cm_train_imb = confusion_matrix_from_df(
    imbalance_model.transform(train_full),
    label_col=LABEL_COL,
    prediction_col="prediction",
    n_classes=N_CLASSES,
)
cm_test_imb = confusion_matrix_from_df(
    imbalance_model.transform(test),
    label_col=LABEL_COL,
    prediction_col="prediction",
    n_classes=N_CLASSES,
)

data_info = {
    "dataset": meta["dataset"],
    "seed": int(meta["seed"]),
    "n_train": int(n_train_full),
    "n_test": int(n_test),
    "split_method": meta["split_method"],
}
features_info = {
    "n_features": int(N_FEATURES),
    "numeric_cols": NUMERIC_COLS,
    "binary_cols": BINARY_COLS,
    "scaling": "tanpa scaling (54 fitur asli mentah untuk Random Forest)",
}

base_final_fit_info = {
    "params": best_params,
    "impurity": "gini",
    "seed": SEED,
    "fit_seconds": baseline_fit_seconds,
    "imbalance_method": None,
}
imb_final_fit_info = {
    "params": best_params,
    "impurity": "gini",
    "seed": SEED,
    "fit_seconds": imbalance_fit_seconds,
    "imbalance_method": {
        "method": "inverse_frequency_class_weight",
        "weight_col": "class_weight",
        "weights": class_weights_map,
        "tuning_reused_from": "baseline",
    },
}

res_baseline = build_model_result(
    model=MODEL_NAME,
    condition="baseline",
    owner=OWNER_NAME,
    data_info=data_info,
    features_info=features_info,
    tuning_info=tuning_info,
    final_fit_info=base_final_fit_info,
    cm_train=cm_train_base,
    cm_test=cm_test_base,
    env=env,
    interpret={
        "feature_names": FEATURE_COLS,
        "feature_importances": baseline_importances,
    },
    class_names=CLASS_NAMES,
)

imb_tuning_info = dict(tuning_info)
imb_tuning_info["reused_from_baseline"] = True

res_imbalance = build_model_result(
    model=MODEL_NAME,
    condition="imbalance",
    owner=OWNER_NAME,
    data_info=data_info,
    features_info=features_info,
    tuning_info=imb_tuning_info,
    final_fit_info=imb_final_fit_info,
    cm_train=cm_train_imb,
    cm_test=cm_test_imb,
    env=env,
    interpret={
        "feature_names": FEATURE_COLS,
        "feature_importances": imbalance_importances,
    },
    class_names=CLASS_NAMES,
)

base_path = RESULTS_DIR / "rf_baseline.json"
imb_path = RESULTS_DIR / "rf_imbalance.json"
save_model_result(res_baseline, base_path, n_classes=N_CLASSES)
save_model_result(res_imbalance, imb_path, n_classes=N_CLASSES)

loaded_base = load_model_result(base_path, n_classes=N_CLASSES)
loaded_imb = load_model_result(imb_path, n_classes=N_CLASSES)
print("tersimpan dan lolos validasi konsistensi:", base_path)
print("tersimpan dan lolos validasi konsistensi:", imb_path)

train_weighted.unpersist()
train_full.unpersist()
test.unpersist()

# %% [markdown]
# ## 13. Ringkasan perbandingan baseline vs imbalance, F1 per kelas, dan grafik
# Menampilkan tabel perbandingan metrik train dan test, F1 per kelas untuk melihat dampak `class_weight` pada kelas minoritas, serta menyimpan grafik confusion matrix ternormalisasi (`rf_confusion_matrices.png`) dan F1 per kelas (`rf_per_class_f1.png`).

# %%
summary_rows = []
for cond_name, res_obj in (("baseline", loaded_base), ("imbalance", loaded_imb)):
    mt = res_obj["metrics"]["train"]
    ms = res_obj["metrics"]["test"]
    summary_rows.append(
        {
            "kondisi": cond_name,
            "train_acc": round(mt["accuracy"], 4),
            "test_acc": round(ms["accuracy"], 4),
            "train_macro_f1": round(mt["macro_f1"], 4),
            "test_macro_f1": round(ms["macro_f1"], 4),
            "gap_macro_f1": round(mt["macro_f1"] - ms["macro_f1"], 4),
            "test_weighted_f1": round(ms["weighted_f1"], 4),
            "test_balanced_acc": round(ms["balanced_accuracy"], 4),
            "fit_seconds": res_obj["final_fit"]["fit_seconds"],
        }
    )
print("ringkasan metrik baseline vs imbalance:")
print(pd.DataFrame(summary_rows).to_string(index=False))

base_pc = loaded_base["metrics"]["test"]["per_class"]
imb_pc = loaded_imb["metrics"]["test"]["per_class"]
pc_rows = []
for b_item, i_item in zip(base_pc, imb_pc):
    pc_rows.append(
        {
            "class_id": b_item["class_id"],
            "class_name": b_item["class_name"],
            "support": b_item["support"],
            "base_f1": round(b_item["f1"], 4),
            "imb_f1": round(i_item["f1"], 4),
            "delta_f1": round(i_item["f1"] - b_item["f1"], 4),
            "imb_precision": round(i_item["precision"], 4),
            "imb_recall": round(i_item["recall"], 4),
        }
    )
print("\nF1 per kelas pada test set:")
print(pd.DataFrame(pc_rows).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, title, cm in (
    (axes[0], "RF Baseline (test row-norm)", loaded_base["confusion"]["test"]),
    (axes[1], "RF Imbalance class_weight (test row-norm)", loaded_imb["confusion"]["test"]),
):
    cm_arr = np.array(cm, dtype=float)
    row_sum = cm_arr.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_arr, row_sum, out=np.zeros_like(cm_arr), where=row_sum > 0)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_title(title)
    ax.set_xlabel("prediksi")
    ax.set_ylabel("aktual")
    ax.set_xticks(range(N_CLASSES))
    ax.set_yticks(range(N_CLASSES))
    ax.set_xticklabels([f"{i}" for i in range(N_CLASSES)])
    ax.set_yticklabels([f"{i} {CLASS_NAMES[i]}" for i in range(N_CLASSES)])
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            val = cm_norm[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="white" if val > 0.5 else "black", fontsize=8)
fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
fig.tight_layout()
fig.savefig(FIG_DIR / "rf_confusion_matrices.png", dpi=150)
plt.show()

x_pos = np.arange(N_CLASSES)
width = 0.36
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(x_pos - width / 2, [r["base_f1"] for r in pc_rows], width, label="Baseline", color="#4c78a8")
ax.bar(x_pos + width / 2, [r["imb_f1"] for r in pc_rows], width, label="Imbalance (class_weight)", color="#f58518")
ax.set_xticks(x_pos)
ax.set_xticklabels([f"{r['class_id']}\n{r['class_name']}" for r in pc_rows], fontsize=8)
ax.set_ylim(0.0, 1.0)
ax.set_ylabel("F1 test set")
ax.set_title("RF: perbandingan F1 per kelas (baseline vs imbalance)")
ax.legend()
ax.grid(True, axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(FIG_DIR / "rf_per_class_f1.png", dpi=150)
plt.show()

# %% [markdown]
# ## 14. Analisis feature importance Random Forest dan grafik top 15 fitur
# Menampilkan 15 fitur dengan skor importance tertinggi dari kondisi `baseline` dan `imbalance`, lalu menyimpan grafiknya ke `rf_feature_importances.png`.

# %%
fi_df = pd.DataFrame(
    {
        "feature": FEATURE_COLS,
        "baseline_importance": loaded_base["interpret"]["feature_importances"],
        "imbalance_importance": loaded_imb["interpret"]["feature_importances"],
    }
).sort_values("baseline_importance", ascending=False)

top15 = fi_df.head(15).copy()
print("Top 15 feature importance Random Forest:")
print(top15.to_string(index=False))

top15_plot = top15.iloc[::-1]
y_pos = np.arange(len(top15_plot))
h = 0.38
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(y_pos + h / 2, top15_plot["baseline_importance"], h, label="Baseline", color="#4c78a8")
ax.barh(y_pos - h / 2, top15_plot["imbalance_importance"], h, label="Imbalance (class_weight)", color="#f58518")
ax.set_yticks(y_pos)
ax.set_yticklabels(top15_plot["feature"], fontsize=8)
ax.set_xlabel("feature importance (Gini)")
ax.set_title("RF: Top 15 fitur paling penting (baseline vs imbalance)")
ax.legend()
ax.grid(True, axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(FIG_DIR / "rf_feature_importances.png", dpi=150)
plt.show()

# %% [markdown]
# ## 15. Daftar file keluaran dan cetak ringkasan JSON hasil
# Menampilkan seluruh file di folder `results/` yang harus diunduh atau dimasukkan ke `results/02_RF/`, lalu mencetak ringkasan kompak hasil `rf_baseline.json` dan `rf_imbalance.json` agar mudah dibagikan untuk `04_comparison` dan laporan.

# %%
print("Daftar file di results/:")
for p in sorted(RESULTS_DIR.rglob("*")):
    if p.is_file():
        print(f"{p.relative_to(RESULTS_DIR.parent)}  {p.stat().st_size / 1024:.1f} KB")

summary_report = {
    "env": env,
    "tuning": loaded_base["tuning"],
    "baseline": {
        "final_fit": loaded_base["final_fit"],
        "metrics": loaded_base["metrics"],
        "confusion": loaded_base["confusion"],
    },
    "imbalance": {
        "final_fit": loaded_imb["final_fit"],
        "metrics": loaded_imb["metrics"],
        "confusion": loaded_imb["confusion"],
    },
}

print("\n=== SALIN RINGKASAN JSON HASIL RF DI BAWAH INI UNTUK ANALISIS & LAPORAN ===")
print(json.dumps(summary_report, indent=2))
