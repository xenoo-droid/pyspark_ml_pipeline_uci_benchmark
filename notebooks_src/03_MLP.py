# %% [markdown]
# # 03 MLP: Kalibrasi, Tuning CV, dan Evaluasi Multilayer Perceptron
#
# Pemilik model: Fahmi Dzulqarnaini.
# Notebook ini menjalankan seluruh eksperimen model Multilayer Perceptron (`MultilayerPerceptronClassifier`) sebagai pembanding terhadap model pohon:
# 1. Fase 1: kalibrasi waktu, kurva ukuran data, dan uji pojok arsitektur kecil vs besar tanpa menyentuh `test.parquet`.
# 2. Fase 2: tuning 3-fold CV terstratifikasi pada subsample 10% `train.parquet` dalam batas anggaran 60 menit (log JSONL resumable).
# 3. Fit final pada 100% data train untuk kondisi `baseline` dan kondisi `imbalance` (resampling sebagian pada train, tanpa tuning ulang).
# 4. Evaluasi final satu kali pada `test.parquet`, validasi serta simpan file JSON hasil, lalu buat grafik perbandingan dan kurva loss.
#
# Pipeline: `StandardScaler` hanya pada 10 kolom numerik di dalam `Pipeline` (di-fit per fold), 44 kolom biner dibiarkan 0/1, lalu digabung menjadi 54 fitur.
# Spark `MultilayerPerceptronClassifier` tidak mendukung `weightCol`, sehingga kondisi `imbalance` memakai resampling sebagian yang hanya diterapkan pada data train.
#
# Mode `QUICK` aktif otomatis di luar Kaggle (laptop lokal) untuk debug cepat: fraksi data, `maxIter`, dan anggaran waktu diperkecil, dan `test.parquet` diganti validasi tetap (`strat_u >= 0.8`) agar test set asli tidak tersentuh selama debug. Angka dari mode `QUICK` tidak boleh masuk laporan.
#
# Checklist menjalankan di Kaggle:
# 1. Unggah file `notebooks/03_MLP.ipynb` ke Kaggle (bukan `notebooks_src/03_MLP.py`).
# 2. Lampirkan output notebook `00_shared` melalui menu `Add Input -> Notebooks`.
# 3. Pastikan opsi Accelerator berada pada `None` (CPU) karena PySpark MLlib bawaan berjalan di CPU.
# 4. Jalankan seluruh sel secara berurutan lewat `Save & Run All`.

# %% [markdown]
# ## 1. Setup Spark, parameter eksperimen, dan cek lingkungan
# Memasang PySpark jika belum tersedia, menginisialisasi SparkSession `local[*]`, menetapkan parameter eksperimen MLP (termasuk mode `QUICK` untuk debug lokal), serta memeriksa versi Spark dan kapasitas CPU/RAM.
# Solver yang dipakai adalah `l-bfgs` (default Spark). Parameter `stepSize=0.03` dari panduan tim tetap dicatat, tetapi hanya berpengaruh pada solver `gd`.

# %%
try:
    import pyspark
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", PYSPARK_SPEC], check=True)
    import pyspark

from functools import reduce

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import MultilayerPerceptronClassifier
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import functions as F

IS_KAGGLE = Path("/kaggle/working").exists()
QUICK = not IS_KAGGLE

SEED = 42
MODEL_NAME = "mlp"
OWNER_NAME = "Fahmi Dzulqarnaini"
CV_K = 3
RUN_TUNING = True

SOLVER = "l-bfgs"
BLOCK_SIZE = 128
STEP_SIZE = 0.03
TOL = 1e-6

LAYERS_SMALL = [N_FEATURES, 64, N_CLASSES]
LAYERS_BIG = [N_FEATURES, 128, 64, N_CLASSES]
LAYERS_WARM = [N_FEATURES, 32, N_CLASSES]

if QUICK:
    BUDGET_SECONDS = 300
    CV_FRAC = 0.05
    SIZE_FRACS = [0.02, 0.05]
    CORNER_FRAC = 0.05
    ITER_WARM = 5
    ITER_MID = 15
    ITER_HEAVY = 25
    FINAL_TRAIN_FRAC = 0.10
else:
    BUDGET_SECONDS = 3600
    CV_FRAC = 0.10
    SIZE_FRACS = [0.05, 0.20, 0.50, 0.80]
    CORNER_FRAC = 0.20
    ITER_WARM = 10
    ITER_MID = 100
    ITER_HEAVY = 200
    FINAL_TRAIN_FRAC = 1.0

RESAMPLE_CFG = {
    "cap_ratio": 1.0,
    "floor_ratio": 0.10,
    "max_oversample_factor": 5.0,
    "seed": SEED,
}

_, RESULTS_DIR, FIG_DIR = resolve_dirs()

spark = build_spark("covertype_mlp")
spark.sparkContext.setLogLevel("ERROR")

env = env_info(spark)
print(json.dumps(env, indent=2))

major, minor = (int(x) for x in spark.version.split(".")[:2])
assert (major, minor) >= (3, 1), "foldCol dan summary MLP butuh Spark 3.1 ke atas"

if QUICK:
    print("MODE QUICK AKTIF: hanya untuk debug lokal, angka hasil TIDAK boleh masuk laporan.")
print(
    f"IS_KAGGLE={IS_KAGGLE} | QUICK={QUICK} | CV_FRAC={CV_FRAC} | BUDGET={BUDGET_SECONDS}s "
    f"| ITER_MID={ITER_MID} | ITER_HEAVY={ITER_HEAVY} | FINAL_TRAIN_FRAC={FINAL_TRAIN_FRAC}"
)

# %% [markdown]
# ## 2. Muat train.parquet dan meta.json dari output 00_shared
# Membaca `train.parquet` dan kontrak `meta.json` dari output `00_shared` serta memeriksa kelengkapan kolom. File `test.parquet` baru dibuka sekali pada sel evaluasi final.
# Di Windows, `spark.read.parquet` membutuhkan `winutils.exe`/`hadoop.dll`, sehingga parquet dibaca lewat pandas lalu diubah menjadi DataFrame Spark. Di Kaggle (Linux) tetap memakai `spark.read.parquet`.

# %%
def read_shared_parquet(path):
    if sys.platform == "win32":
        spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")
        return spark.createDataFrame(pd.read_parquet(path))
    return spark.read.parquet(str(path))


try:
    shared_dir = locate_shared_dir()
except FileNotFoundError as exc:
    raise FileNotFoundError(
        "Direktori output 00_shared tidak ditemukan. "
        "Di Kaggle: lampirkan output notebook 00_shared lewat menu 'Add Input -> Notebooks' "
        "(notebook 00_shared harus sudah dijalankan dengan 'Save & Run All'). "
        "Di lokal: letakkan folder shared/ berisi train.parquet, test.parquet, dan meta.json di folder kerja."
    ) from exc

meta = load_json(shared_dir / "meta.json")
train = read_shared_parquet(shared_dir / "train.parquet")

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
# ## 3. Siapkan split kalibrasi dan fungsi pembangun pipeline MLP
# Split kalibrasi memakai kolom `strat_u`: baris dengan `strat_u >= 0.8` menjadi validasi tetap, sedangkan baris dengan `strat_u < 0.8` menjadi sumber latih kalibrasi.
# Pipeline MLP: `VectorAssembler` (10 numerik) -> `StandardScaler` -> `VectorAssembler` (numerik terskala + 44 biner) -> `MultilayerPerceptronClassifier`. Lapisan input selalu 54 neuron dan lapisan output 7 neuron.

# %%
cal_val = train.filter(F.col("strat_u") >= 0.8).cache()
n_cal_val = cal_val.count()
n_cal_train_max = train.filter(F.col("strat_u") < 0.8).count()
print("cal_train_max (<0.8):", n_cal_train_max, "| cal_val (>=0.8):", n_cal_val)

evaluator = make_macro_f1_evaluator(label_col=LABEL_COL, prediction_col="prediction", n_classes=N_CLASSES)


def build_mlp_pipeline(layers, max_iter):
    layers = [int(x) for x in layers]
    assert layers[0] == N_FEATURES and layers[-1] == N_CLASSES, f"layers tidak valid: {layers}"
    num_assembler = VectorAssembler(inputCols=NUMERIC_COLS, outputCol="num_raw")
    num_scaler = StandardScaler(inputCol="num_raw", outputCol="num_scaled", withMean=True, withStd=True)
    feat_assembler = VectorAssembler(inputCols=["num_scaled"] + BINARY_COLS, outputCol="features")
    mlp = MultilayerPerceptronClassifier(
        featuresCol="features",
        labelCol=LABEL_COL,
        layers=layers,
        maxIter=int(max_iter),
        blockSize=BLOCK_SIZE,
        stepSize=STEP_SIZE,
        solver=SOLVER,
        tol=TOL,
        seed=SEED,
    )
    return Pipeline(stages=[num_assembler, num_scaler, feat_assembler, mlp])


def build_final_pipeline(best_params):
    base_pipe = build_mlp_pipeline(LAYERS_SMALL, ITER_MID)
    stages = list(base_pipe.getStages())
    stages[-1] = apply_stage_params(stages[-1], best_params)
    return Pipeline(stages=stages)


def mlp_fit_stats(mlp_model, max_iter):
    summary = mlp_model.summary()
    total_iterations = int(summary.totalIterations)
    obj_hist = [float(v) for v in summary.objectiveHistory]
    return {
        "total_iterations": total_iterations,
        "hit_max_iter": bool(total_iterations >= int(max_iter)),
        "objective_final": obj_hist[-1] if obj_hist else None,
        "objective_history": obj_hist,
    }


def run_mlp_probe(train_df, val_df, n_tr, n_va, layers, max_iter, measure_eval=False):
    pipeline = build_mlp_pipeline(layers, max_iter)
    t0 = time.monotonic()
    model = pipeline.fit(train_df)
    fit_seconds = round(time.monotonic() - t0, 3)
    stats = mlp_fit_stats(model.stages[-1], max_iter)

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
            "layers": [int(x) for x in layers],
            "maxIter": int(max_iter),
            "blockSize": BLOCK_SIZE,
            "stepSize": STEP_SIZE,
            "solver": SOLVER,
        },
        "fit_seconds": fit_seconds,
        "eval_seconds": eval_seconds,
        "total_iterations": stats["total_iterations"],
        "hit_max_iter": stats["hit_max_iter"],
        "objective_final": stats["objective_final"],
        "train_macro_f1": round(m_tr["macro_f1"], 6),
        "val_macro_f1": round(m_va["macro_f1"], 6),
        "val_accuracy": round(m_va["accuracy"], 6),
        "val_weighted_f1": round(m_va["weighted_f1"], 6),
        "val_balanced_accuracy": round(m_va["balanced_accuracy"], 6),
        "status": "ok",
    }

# %% [markdown]
# ## 4. Fase 1 Tes 1 pemanasan JVM Spark (1% data)
# Menjalankan 1 kali fit ringan (`layers=[54, 32, 7]`) pada 1% data (`strat_u < 0.01`) untuk memanaskan JVM Spark sebelum pengukuran waktu sebenarnya. Durasi pemanasan ini dibuang.

# %%
warm_df = train.filter(F.col("strat_u") < 0.01).cache()
n_warm = warm_df.count()
t_warm = time.monotonic()
_warm_model = build_mlp_pipeline(LAYERS_WARM, ITER_WARM).fit(warm_df)
warm_seconds = round(time.monotonic() - t_warm, 3)
warm_df.unpersist()

print(f"pemanasan 1% ({n_warm} baris) selesai dalam {warm_seconds} detik (waktu dibuang)")

# %% [markdown]
# ## 5. Fase 1 Tes 2 kurva ukuran data (5%, 20%, 50%, 80%)
# Menguji setelan menengah (`layers=[54, 64, 7]`, `maxIter=100`) pada empat ukuran data latih dan mengevaluasinya pada validasi tetap `cal_val`. Pada titik 20%, waktu satu kali evaluasi `MacroF1Evaluator` ikut diukur. Kolom `hit_max_iter` menunjukkan apakah optimisasi berhenti karena batas iterasi sebelum konvergen.

# %%
size_runs = []

for frac in SIZE_FRACS:
    sub_df = train.filter(F.col("strat_u") < frac).cache()
    n_sub = sub_df.count()
    res = run_mlp_probe(
        sub_df,
        cal_val,
        n_sub,
        n_cal_val,
        layers=LAYERS_SMALL,
        max_iter=ITER_MID,
        measure_eval=(frac == CORNER_FRAC),
    )
    res["frac"] = float(frac)
    size_runs.append(res)
    sub_df.unpersist()
    print(
        f"frac={frac:.2f} | n={n_sub} | fit={res['fit_seconds']}s | eval={res['eval_seconds']}s "
        f"| iter={res['total_iterations']} | train_f1={res['train_macro_f1']} | val_f1={res['val_macro_f1']}"
    )

size_table = pd.DataFrame(
    [
        {
            "frac": r["frac"],
            "n_train": r["n_train"],
            "fit_seconds": r["fit_seconds"],
            "eval_seconds": r["eval_seconds"],
            "total_iterations": r["total_iterations"],
            "hit_max_iter": r["hit_max_iter"],
            "train_macro_f1": r["train_macro_f1"],
            "val_macro_f1": r["val_macro_f1"],
            "val_accuracy": r["val_accuracy"],
        }
        for r in size_runs
    ]
)
print(size_table.to_string(index=False))

# %% [markdown]
# ## 6. Fase 1 Tes 3 uji pojok di 20% data (arsitektur kecil vs besar)
# Menguji dua konfigurasi pada 20% data (`strat_u < 0.20`) sesuai panduan tim: arsitektur kecil `layers=[54, 64, 7], maxIter=100` dan arsitektur besar `layers=[54, 128, 64, 7], maxIter=200`, keduanya dengan `blockSize=128`. Jika konfigurasi terberat memicu error memori, status error dicatat tanpa menghentikan notebook.

# %%
corner_df = train.filter(F.col("strat_u") < CORNER_FRAC).cache()
n_corner = corner_df.count()
corner_configs = [
    ("small_h64", LAYERS_SMALL, ITER_MID),
    ("big_h128_h64", LAYERS_BIG, ITER_HEAVY),
]
corner_runs = []

for tag, c_layers, c_iter in corner_configs:
    try:
        res_c = run_mlp_probe(
            corner_df,
            cal_val,
            n_corner,
            n_cal_val,
            layers=c_layers,
            max_iter=c_iter,
            measure_eval=False,
        )
        res_c["name"] = tag
        res_c["frac"] = float(CORNER_FRAC)
        corner_runs.append(res_c)
        print(
            f"{res_c['name']} | fit={res_c['fit_seconds']}s | iter={res_c['total_iterations']} "
            f"| hit_max_iter={res_c['hit_max_iter']} | train_f1={res_c['train_macro_f1']} | val_f1={res_c['val_macro_f1']}"
        )
    except Exception as exc:
        err_rec = {
            "name": tag,
            "frac": float(CORNER_FRAC),
            "n_train": int(n_corner),
            "n_val": int(n_cal_val),
            "params": {
                "layers": [int(x) for x in c_layers],
                "maxIter": int(c_iter),
                "blockSize": BLOCK_SIZE,
                "stepSize": STEP_SIZE,
                "solver": SOLVER,
            },
            "fit_seconds": None,
            "eval_seconds": None,
            "total_iterations": None,
            "hit_max_iter": None,
            "objective_final": None,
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
            "layers": str(r["params"]["layers"]),
            "maxIter": r["params"]["maxIter"],
            "fit_seconds": r["fit_seconds"],
            "total_iterations": r["total_iterations"],
            "hit_max_iter": r["hit_max_iter"],
            "train_macro_f1": r["train_macro_f1"],
            "val_macro_f1": r["val_macro_f1"],
            "status": r["status"],
        }
        for r in corner_runs
    ]
)
print(corner_table.to_string(index=False))

# %% [markdown]
# ## 7. Simpan calibration_mlp.json, grafik kurva kalibrasi, dan estimasi kapasitas grid
# Menyimpan hasil kalibrasi terstruktur ke `results/calibration_mlp.json`, memverifikasi pembacaan ulang JSON, menggambar grafik waktu fit serta kurva belajar macro F1 terhadap jumlah baris latih, memperkirakan biaya tiap kandidat grid terhadap anggaran 60 menit, lalu melepas `cal_val` dari cache.
# Estimasi biaya grid memakai rumus panduan tim (`k x waktu fit kalibrasi di 20% data`) dan hanya bersifat kasar. Di satu sisi, CV memakai subsample `CV_FRAC` (10%) sehingga data latih per fold lebih kecil dari 20%. Di sisi lain, `CrossValidator` dengan `foldCol` menambah overhead karena fold disaring lewat Python UDF di PySpark. Perbandingan estimasi ini dengan waktu nyata di `mlp_cv_log.jsonl` dapat dibahas di laporan.

# %%
cal_result = build_calibration_result(
    model=MODEL_NAME,
    owner=OWNER_NAME,
    env=env,
    size_runs=size_runs,
    corner_runs=corner_runs,
)
cal_result["quick_mode"] = bool(QUICK)
cal_path = RESULTS_DIR / "calibration_mlp.json"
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
axes[0].set_title("MLP: waktu fit vs ukuran data")
axes[0].grid(True, alpha=0.3)

axes[1].plot(x_rows, y_tr_f1, marker="o", label="train macro_f1", color="#f58518")
axes[1].plot(x_rows, y_va_f1, marker="s", label="val macro_f1", color="#54a24b")
axes[1].set_xlabel("jumlah baris latih")
axes[1].set_ylabel("macro F1")
axes[1].set_title("MLP: kurva belajar macro F1 vs ukuran data")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig(FIG_DIR / "mlp_calibration_curve.png", dpi=150)
plt.show()

corner_ok = {r["name"]: r for r in corner_runs if r["status"] == "ok"}
t_small = corner_ok["small_h64"]["fit_seconds"] if "small_h64" in corner_ok else None
t_big = corner_ok["big_h128_h64"]["fit_seconds"] if "big_h128_h64" in corner_ok else None
if t_small and t_small > 0:
    est_k = int(BUDGET_SECONDS // (CV_K * t_small))
    print(
        f"estimasi rumus panduan 1 kandidat CV kecil ({CV_K}-fold, fit di {CORNER_FRAC:.0%}): ~{CV_K * t_small:.1f}s "
        f"| kapasitas kasar: ~{est_k} kandidat kecil"
    )
if t_small and t_big:
    est_grid = CV_K * (t_small + 2 * t_small + t_big / 2 + t_big)
    print(f"estimasi rumus panduan total 4 kandidat grid (fit di {CORNER_FRAC:.0%}): ~{est_grid:.0f}s dari anggaran {BUDGET_SECONDS}s")
print(
    f"catatan: angka di atas kasar. CV memakai subsample {CV_FRAC:.0%} (lebih kecil dari titik kalibrasi), tetapi CrossValidator dengan foldCol "
    "menyaring fold lewat Python UDF sehingga ada overhead tambahan (uji lokal Windows: ~8,7x). "
    "Pagar waktu run_cv_with_budget tetap menghentikan tuning dengan aman, dan waktu nyata tiap kandidat tercatat di mlp_cv_log.jsonl."
)

cal_val.unpersist()

# %% [markdown]
# ## 8. Fase 2 Siapkan 3-fold CV pada subsample stratified dan daftar kandidat
# Tuning MLP memakai subsample stratified 10% (`CV_FRAC=0.10`) dengan 3 fold stratified (`CV_K=3`). Grid mengikuti panduan tim: `layers` {[54, 64, 7], [54, 128, 64, 7]} x `maxIter` {100, 200} dengan `blockSize=128`.
#
# Ukuran subsample dan urutan kandidat ditetapkan dari kalibrasi Kaggle CPU (run kalibrasi terpisah sebelum run ini, 4 core):
# - Arsitektur kecil `[54, 64, 7]` (maxIter 100) mentok di macro F1 validasi sekitar 0,61 sejak 20% data (5%: 0,586, 20%: 0,605, 50%: 0,612, 80%: 0,609), dengan skor train hampir sama dengan validasi. Model ini dibatasi kapasitasnya (underfitting), bukan oleh jumlah data, sehingga subsample 10% cukup untuk membandingkan kandidat.
# - Arsitektur besar `[54, 128, 64, 7]` (maxIter 200) lebih baik (0,638) tetapi butuh 667 detik per fit di 20% data. Dengan subsample 20%, batas bawah biaya 4 kandidat (sekitar 4000 detik, belum termasuk overhead `foldCol`) sudah melebihi anggaran 3600 detik.
# - Kandidat diurutkan dari yang paling menjanjikan ke yang paling lemah, sehingga bila pagar waktu memotong tuning, yang terlewat adalah kandidat terlemah.
# - Kedua arsitektur belum konvergen pada batas `maxIter` saat kalibrasi. `maxIter=300` tidak diuji karena keterbatasan anggaran waktu, dan hal ini dicatat sebagai keterbatasan.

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
    {"layers": LAYERS_BIG, "maxIter": ITER_HEAVY},
    {"layers": LAYERS_BIG, "maxIter": ITER_MID},
    {"layers": LAYERS_SMALL, "maxIter": ITER_HEAVY},
    {"layers": LAYERS_SMALL, "maxIter": ITER_MID},
]

print(f"\ndaftar {len(CANDIDATES)} kandidat hyperparameter MLP (urut dari yang paling menjanjikan):")
print(pd.DataFrame([{"layers": str(c["layers"]), "maxIter": c["maxIter"]} for c in CANDIDATES]).to_string(index=True))

# %% [markdown]
# ## 9. Jalankan tuning CV baseline berpagar waktu 60 menit
# Menjalankan `run_cv_with_budget` satu kandidat per iterasi dengan log JSONL checkpoint di `results/mlp_cv_log.jsonl`, evaluator macro F1 custom, `parallelism=1` agar setiap fit memakai seluruh core, dan pagar waktu 60 menit (`BUDGET_SECONDS=3600`, `safety_factor=1.5`). Pada mode `QUICK`, log lama dihapus dulu agar setiap debug dimulai bersih.

# %%
if not RUN_TUNING:
    train_cv.unpersist()
    raise SystemExit("RUN_TUNING=False: berhenti rapi setelah kalibrasi dan inspeksi grid.")

cv_pipeline = build_mlp_pipeline(LAYERS_SMALL, ITER_MID)
cv_mlp_stage = cv_pipeline.getStages()[-1]
cv_log_path = RESULTS_DIR / "mlp_cv_log.jsonl"
if QUICK and cv_log_path.exists():
    cv_log_path.unlink()

t_cv_start = time.monotonic()
tuning_info = run_cv_with_budget(
    pipeline=cv_pipeline,
    model_stage=cv_mlp_stage,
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
            "layers": str(c["params"]["layers"]),
            "maxIter": c["params"]["maxIter"],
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
# Melatih ulang pipeline MLP dengan `best_params` pada seluruh `train.parquet` tanpa penanganan imbalance, lalu mencatat durasi fit, jumlah iterasi, apakah batas `maxIter` tercapai, dan riwayat nilai loss.

# %%
if QUICK:
    train_full = train.filter(F.col("strat_u") < FINAL_TRAIN_FRAC).cache()
else:
    train_full = train.cache()
n_train_full = train_full.count()
if not QUICK:
    assert n_train_full == n_train

best_params = tuning_info["best_params"]
best_max_iter = int(best_params["maxIter"])
baseline_pipe = build_final_pipeline(best_params)

t0 = time.monotonic()
baseline_model = baseline_pipe.fit(train_full)
baseline_fit_seconds = round(time.monotonic() - t0, 3)

baseline_stats = mlp_fit_stats(baseline_model.stages[-1], best_max_iter)

print(
    f"baseline final fit selesai: {baseline_fit_seconds}s | n={n_train_full} | iter={baseline_stats['total_iterations']} "
    f"| hit_max_iter={baseline_stats['hit_max_iter']} | loss={baseline_stats['objective_final']}"
)

# %% [markdown]
# ## 11. Fit final kondisi imbalance (resampling sebagian) pada 100% data train
# Karena `MultilayerPerceptronClassifier` tidak mendukung `weightCol`, kondisi `imbalance` memakai resampling sebagian yang hanya diterapkan pada data train (test tetap distribusi asli):
# - Batas atas: kelas dengan jumlah di atas `cap_ratio x jumlah kelas terbesar` di-undersample tanpa pengembalian sampai batas tersebut.
# - Batas bawah: kelas dengan jumlah di bawah `floor_ratio x jumlah kelas terbesar` di-oversample dengan pengembalian (seluruh baris asli tetap dipertahankan), dengan faktor penggandaan maksimal `max_oversample_factor`.
# - Kelas di antara kedua batas dibiarkan.
#
# Setelan final `cap_ratio=1.0`, `floor_ratio=0.10`, `max_oversample_factor=5` berarti tidak ada data kelas mayoritas yang dibuang: hanya kelas yang jumlahnya di bawah 10% kelas terbesar yang diperbanyak, dengan penggandaan paling banyak 5 kali. Setelan ini dipilih berdasarkan macro F1 dari perbandingan 8 setelan resampling plus 1 pembanding tanpa resampling. Model `[54, 64, 7]`, `maxIter=100` dilatih pada `strat_u < 0.2` dan dinilai pada validasi tetap `strat_u >= 0.8`, tanpa menyentuh test set. Macro F1 validasinya 0,624, dibanding 0,600 tanpa resampling dan 0,604–0,616 untuk setelan lain. Setelah resampling, partisi digabung kembali (`coalesce`) ke jumlah partisi data train asli. Penggabungan potongan per kelas melipatgandakan jumlah partisi, dan overhead tiap partisi membebani setiap iterasi `l-bfgs`. Hasil model praktis tidak berubah karena gradien dihitung dari seluruh data sekaligus (paling jauh selisih pembulatan floating-point).
#
# Hyperparameter memakai `best_params` dari kondisi baseline tanpa tuning ulang, sesuai keputusan tim. Seluruh parameter dan jumlah baris per kelas sebelum dan sesudah resampling dicatat di `final_fit.imbalance_method`.

# %%
def class_counts(df):
    rows = df.groupBy(LABEL_COL).count().collect()
    return {int(r[LABEL_COL]): int(r["count"]) for r in rows}


def resample_partial(df, cap_ratio, floor_ratio, max_oversample_factor, seed):
    counts = class_counts(df)
    n_max = max(counts.values())
    cap_count = int(round(cap_ratio * n_max))
    floor_count = int(round(floor_ratio * n_max))
    parts = []
    actions = {}
    for c in sorted(counts):
        n_c = counts[c]
        part = df.filter(F.col(LABEL_COL) == c)
        if n_c > cap_count:
            part = part.sample(withReplacement=False, fraction=cap_count / n_c, seed=seed + c)
            actions[c] = {"action": "undersample", "fraction": round(cap_count / n_c, 6)}
        elif n_c < floor_count:
            factor = min(float(max_oversample_factor), floor_count / n_c)
            extra = part.sample(withReplacement=True, fraction=factor - 1.0, seed=seed + c)
            part = part.unionByName(extra)
            actions[c] = {"action": "oversample", "factor": round(factor, 6)}
        else:
            actions[c] = {"action": "keep"}
        parts.append(part)
    out = reduce(lambda a, b: a.unionByName(b), parts)
    info = {
        "method": "partial_resampling",
        "cap_ratio": float(cap_ratio),
        "floor_ratio": float(floor_ratio),
        "max_oversample_factor": float(max_oversample_factor),
        "seed": int(seed),
        "cap_count": cap_count,
        "floor_count": floor_count,
        "actions": {str(k): v for k, v in actions.items()},
        "counts_before": {str(k): v for k, v in sorted(counts.items())},
        "applied_to": "train saja, test tetap distribusi asli",
        "tuning_reused_from": "baseline",
    }
    return out, info


train_resampled, resample_info = resample_partial(
    train_full,
    cap_ratio=RESAMPLE_CFG["cap_ratio"],
    floor_ratio=RESAMPLE_CFG["floor_ratio"],
    max_oversample_factor=RESAMPLE_CFG["max_oversample_factor"],
    seed=RESAMPLE_CFG["seed"],
)
n_partitions_target = train_full.rdd.getNumPartitions()
train_resampled = train_resampled.coalesce(n_partitions_target).cache()
resample_info["coalesce_partitions"] = int(n_partitions_target)
counts_after = class_counts(train_resampled)
resample_info["counts_after"] = {str(k): v for k, v in sorted(counts_after.items())}
resample_info["n_before"] = int(n_train_full)
resample_info["n_after"] = int(sum(counts_after.values()))

resample_table = pd.DataFrame(
    [
        {
            "label": c,
            "class_name": CLASS_NAMES[c],
            "before": resample_info["counts_before"][str(c)],
            "after": resample_info["counts_after"][str(c)],
            "action": resample_info["actions"][str(c)]["action"],
        }
        for c in range(N_CLASSES)
    ]
)
print(f"cap_count={resample_info['cap_count']} | floor_count={resample_info['floor_count']}")
print(resample_table.to_string(index=False))
print(f"total baris train: {resample_info['n_before']} -> {resample_info['n_after']}")

imbalance_pipe = build_final_pipeline(best_params)

t0 = time.monotonic()
imbalance_model = imbalance_pipe.fit(train_resampled)
imbalance_fit_seconds = round(time.monotonic() - t0, 3)

imbalance_stats = mlp_fit_stats(imbalance_model.stages[-1], best_max_iter)

print(
    f"imbalance final fit selesai: {imbalance_fit_seconds}s | iter={imbalance_stats['total_iterations']} "
    f"| hit_max_iter={imbalance_stats['hit_max_iter']} | loss={imbalance_stats['objective_final']}"
)

# %% [markdown]
# ## 12. Evaluasi final pada train dan test.parquet, lalu simpan JSON tervalidasi
# Membuka `test.parquet` satu kali untuk evaluasi akhir pada distribusi asli, menghitung confusion matrix train (distribusi asli) dan test untuk kondisi `baseline` dan `imbalance`, memvalidasi konsistensi metrik, menyimpan `results/mlp_baseline.json` serta `results/mlp_imbalance.json`, lalu melepas seluruh cache Spark. Pada mode `QUICK`, validasi tetap (`strat_u >= 0.8`) dipakai sebagai pengganti test agar test set asli tidak tersentuh selama debug.

# %%
if QUICK:
    test = train.filter(F.col("strat_u") >= 0.8).cache()
    n_test = test.count()
    print("MODE QUICK: memakai validasi tetap (strat_u >= 0.8) sebagai pengganti test.parquet")
else:
    test = read_shared_parquet(shared_dir / "test.parquet").cache()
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
    "scaling": "StandardScaler(withMean=True, withStd=True) di dalam Pipeline pada 10 kolom numerik; 44 kolom biner dibiarkan",
}


def build_final_fit_info(fit_seconds, stats, imbalance_method):
    return {
        "params": best_params,
        "solver": SOLVER,
        "blockSize": BLOCK_SIZE,
        "stepSize": STEP_SIZE,
        "stepSize_note": "stepSize hanya dipakai solver gd; solver l-bfgs mengabaikannya",
        "tol": TOL,
        "seed": SEED,
        "fit_seconds": fit_seconds,
        "total_iterations": stats["total_iterations"],
        "hit_max_iter": stats["hit_max_iter"],
        "objective_final": stats["objective_final"],
        "objective_history": stats["objective_history"],
        "quick_mode": bool(QUICK),
        "imbalance_method": imbalance_method,
    }


base_final_fit_info = build_final_fit_info(baseline_fit_seconds, baseline_stats, None)
imb_final_fit_info = build_final_fit_info(imbalance_fit_seconds, imbalance_stats, resample_info)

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
    interpret=None,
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
    interpret=None,
    class_names=CLASS_NAMES,
)

base_path = RESULTS_DIR / "mlp_baseline.json"
imb_path = RESULTS_DIR / "mlp_imbalance.json"
save_model_result(res_baseline, base_path, n_classes=N_CLASSES)
save_model_result(res_imbalance, imb_path, n_classes=N_CLASSES)

loaded_base = load_model_result(base_path, n_classes=N_CLASSES)
loaded_imb = load_model_result(imb_path, n_classes=N_CLASSES)
print("tersimpan dan lolos validasi konsistensi:", base_path)
print("tersimpan dan lolos validasi konsistensi:", imb_path)

train_resampled.unpersist()
train_full.unpersist()
test.unpersist()

# %% [markdown]
# ## 13. Ringkasan perbandingan baseline vs imbalance, F1 per kelas, dan grafik
# Menampilkan tabel perbandingan metrik train dan test, F1 per kelas untuk melihat dampak resampling pada kelas minoritas, serta menyimpan grafik confusion matrix ternormalisasi (`mlp_confusion_matrices.png`) dan F1 per kelas (`mlp_per_class_f1.png`).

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
    (axes[0], "MLP Baseline (test row-norm)", loaded_base["confusion"]["test"]),
    (axes[1], "MLP Imbalance resampling (test row-norm)", loaded_imb["confusion"]["test"]),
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
fig.savefig(FIG_DIR / "mlp_confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.show()

x_pos = np.arange(N_CLASSES)
width = 0.36
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(x_pos - width / 2, [r["base_f1"] for r in pc_rows], width, label="Baseline", color="#4c78a8")
ax.bar(x_pos + width / 2, [r["imb_f1"] for r in pc_rows], width, label="Imbalance (resampling)", color="#f58518")
ax.set_xticks(x_pos)
ax.set_xticklabels([f"{r['class_id']}\n{r['class_name']}" for r in pc_rows], fontsize=8)
ax.set_ylim(0.0, 1.0)
ax.set_ylabel("F1 test set")
ax.set_title("MLP: perbandingan F1 per kelas (baseline vs imbalance)")
ax.legend()
ax.grid(True, axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(FIG_DIR / "mlp_per_class_f1.png", dpi=150)
plt.show()

# %% [markdown]
# ## 14. Kurva loss training dan distribusi kelas sebelum vs sesudah resampling
# MLP tidak memiliki `featureImportances` atau koefisien yang mudah ditafsirkan (`interpret=None`), sehingga sel ini menampilkan kurva nilai loss per iterasi optimisasi `l-bfgs` untuk kedua kondisi sebagai bukti konvergensi, serta perbandingan jumlah baris per kelas sebelum dan sesudah resampling. Grafik disimpan ke `mlp_loss_curve.png` dan `mlp_resampling_distribution.png`.

# %%
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(loaded_base["final_fit"]["objective_history"], label="Baseline", color="#4c78a8")
ax.plot(loaded_imb["final_fit"]["objective_history"], label="Imbalance (resampling)", color="#f58518")
ax.set_xlabel("iterasi l-bfgs")
ax.set_ylabel("nilai loss (cross-entropy)")
ax.set_title("MLP: kurva loss training fit final")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(FIG_DIR / "mlp_loss_curve.png", dpi=150)
plt.show()

rs_info = loaded_imb["final_fit"]["imbalance_method"]
before_vals = [rs_info["counts_before"][str(c)] for c in range(N_CLASSES)]
after_vals = [rs_info["counts_after"][str(c)] for c in range(N_CLASSES)]
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(x_pos - width / 2, before_vals, width, label="Sebelum resampling", color="#4c78a8")
ax.bar(x_pos + width / 2, after_vals, width, label="Sesudah resampling", color="#f58518")
ax.set_xticks(x_pos)
ax.set_xticklabels([f"{c}\n{CLASS_NAMES[c]}" for c in range(N_CLASSES)], fontsize=8)
ax.set_yscale("log")
ax.set_ylabel("jumlah baris train (skala log)")
ax.set_title("MLP: distribusi kelas train sebelum vs sesudah resampling sebagian")
ax.legend()
ax.grid(True, axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(FIG_DIR / "mlp_resampling_distribution.png", dpi=150)
plt.show()

# %% [markdown]
# ## 15. Daftar file keluaran dan cetak ringkasan JSON hasil
# Menampilkan seluruh file di folder `results/` yang harus diunduh atau dimasukkan ke `results/03_MLP/`, lalu mencetak ringkasan kompak hasil `mlp_baseline.json` dan `mlp_imbalance.json` agar mudah dibagikan untuk `04_comparison` dan laporan.

# %%
print("Daftar file di results/:")
for p in sorted(RESULTS_DIR.rglob("*")):
    if p.is_file():
        print(f"{p.relative_to(RESULTS_DIR.parent)}  {p.stat().st_size / 1024:.1f} KB")


def compact_final_fit(final_fit):
    return {k: v for k, v in final_fit.items() if k != "objective_history"}


summary_report = {
    "env": env,
    "quick_mode": bool(QUICK),
    "tuning": loaded_base["tuning"],
    "baseline": {
        "final_fit": compact_final_fit(loaded_base["final_fit"]),
        "metrics": loaded_base["metrics"],
        "confusion": loaded_base["confusion"],
    },
    "imbalance": {
        "final_fit": compact_final_fit(loaded_imb["final_fit"]),
        "metrics": loaded_imb["metrics"],
        "confusion": loaded_imb["confusion"],
    },
}

if QUICK:
    print("\nPERINGATAN: hasil di bawah berasal dari mode QUICK (debug lokal) dan tidak boleh masuk laporan.")
print("\n=== SALIN RINGKASAN JSON HASIL MLP DI BAWAH INI UNTUK ANALISIS & LAPORAN ===")
print(json.dumps(summary_report, indent=2))
