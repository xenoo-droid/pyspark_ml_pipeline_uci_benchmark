# %% [markdown]
# # 00 Shared: Load, Eksplorasi RDD, Preprocessing, dan Split
#
# Proyek: Implementasi Distributed Machine Learning dengan PySpark pada dataset UCI Covertype.
# Notebook ini dijalankan sekali di Kaggle oleh Seno. Hasilnya (`train.parquet`, `test.parquet`, `meta.json`) dipakai bersama oleh `01_LR`, `02_RF`, dan `03_MLP`.
#
# Isi notebook:
# 1. Setup Spark dan cek lingkungan
# 2. Load data sebagai RDD, lalu eksplorasi dengan 9 operator RDD dan 2 pengecekan validasi
# 3. Konversi ke DataFrame, EDA singkat, dan simpan data dasar
# 4. Split stratified 80/20 memakai `sampleBy` dengan seed 42, plus kolom `strat_u` untuk kalibrasi, subsample, dan fold CV
# 5. Simpan `meta.json` dan ringkasan eksplorasi RDD untuk laporan

# %% [markdown]
# ## 1. Setup Spark dan cek lingkungan
# Sel ini memasang PySpark kalau belum ada, membuat Spark session mode `local[*]`, lalu mencetak info lingkungan (versi Spark, Java, core, RAM). Info ini juga disimpan ke `meta.json`. Spark minimal 3.1 karena kita pakai `foldCol` di cross-validation.

# %%
try:
    import pyspark
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", PYSPARK_SPEC], check=True)
    import pyspark

import time
import matplotlib.pyplot as plt
import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, LongType, StructField, StructType

SEED = 42
TRAIN_FRAC = 0.8
SHARED_DIR, RESULTS_DIR, FIG_DIR = resolve_dirs()

spark = build_spark("covertype_shared")
sc = spark.sparkContext
sc.setLogLevel("ERROR")

env = env_info(spark)
print(json.dumps(env, indent=2))

major, minor = (int(x) for x in spark.version.split(".")[:2])
assert (major, minor) >= (3, 1), "foldCol butuh Spark 3.1 ke atas"

rdd_summary = {}

# %% [markdown]
# ## 2. Load data mentah sebagai RDD
# Data dibaca dengan `sc.textFile`. Kalau file-nya `.gz`, Spark hanya membuat 1 partisi karena gzip tidak bisa dipecah, jadi semua kerja akan berjalan di satu task. Karena itu nanti kita `repartition` supaya paralelisme benar-benar terpakai.

# %%
data_path = locate_covtype()
print("file data:", data_path)

raw = sc.textFile(str(data_path))
partitions_raw = raw.getNumPartitions()
print("jumlah partisi saat dibaca:", partitions_raw)

# %% [markdown]
# ## 3. Operator RDD: filter, zipWithIndex, map, repartition
# Empat operator pertama dipakai untuk membangun RDD bersih:
# - `filter` membuang baris kosong atau header (kalau ada).
# - `zipWithIndex` memberi `row_id` berdasarkan urutan baris di file asli. Id ini stabil dan dipakai untuk split dan pelacakan.
# - `map` mengubah teks CSV jadi tuple angka lewat `parse_line`.
# - `repartition` menyebar data ke banyak partisi, lalu di-`cache` karena RDD ini dipakai berulang.

# %%
N_PART = (os.cpu_count() or 2) * 4

clean = raw.filter(lambda line: len(line) > 0 and (line[0].isdigit() or line[0] == "-"))
indexed = clean.zipWithIndex()
rows = indexed.map(lambda t: (t[1], parse_line(t[0]))).repartition(N_PART).cache()

t0 = time.time()
n_rows = rows.count()
load_seconds = round(time.time() - t0, 1)
bad_fields = rows.filter(lambda t: len(t[1]) != N_FIELDS).count()

print("jumlah baris:", n_rows)
print("partisi setelah repartition:", rows.getNumPartitions())
print("waktu load + parse + cache:", load_seconds, "detik")
print("baris dengan jumlah kolom salah:", bad_fields)
assert n_rows == 581012 and bad_fields == 0

rdd_summary["n_rows"] = n_rows
rdd_summary["partitions_raw"] = partitions_raw
rdd_summary["partitions_after_repartition"] = rows.getNumPartitions()
rdd_summary["load_parse_cache_seconds"] = load_seconds

feats = rows.map(lambda t: t[1])

# %% [markdown]
# ## 4. Operator RDD: countByValue (distribusi kelas)
# Pertanyaan: seberapa tidak seimbang 7 kelas tutupan hutan? Hasil ini jadi alasan kita memakai macro F1 dan menyiapkan dua kondisi eksperimen (baseline vs penanganan imbalance).

# %%
class_counts = dict(sorted(feats.map(lambda r: r[54]).countByValue().items()))

class_table = pd.DataFrame(
    {
        "kelas": list(class_counts),
        "nama": [CLASS_NAMES[k - 1] for k in class_counts],
        "jumlah": list(class_counts.values()),
    }
)
class_table["persen"] = (class_table["jumlah"] / n_rows * 100).round(2)
print(class_table.to_string(index=False))

ratio = max(class_counts.values()) / min(class_counts.values())
print("rasio kelas terbesar : terkecil =", round(ratio, 1))

rdd_summary["class_counts"] = {int(k): int(v) for k, v in class_counts.items()}
rdd_summary["class_imbalance_ratio"] = round(ratio, 1)

# %% [markdown]
# ## 5. Operator RDD: filter (elevation tinggi)
# Pertanyaan: kalau elevation di atas 3000 meter, kelas apa yang dominan? Ini memberi gambaran awal bahwa elevation sangat membedakan kelas.

# %%
HIGH_ELEVATION = 3000

high = feats.filter(lambda r: r[0] > HIGH_ELEVATION)
n_high = high.count()
high_by_class = dict(sorted(high.map(lambda r: r[54]).countByValue().items()))

print(f"baris dengan elevation > {HIGH_ELEVATION}: {n_high} ({n_high / n_rows * 100:.1f}% dari data)")
for k, v in high_by_class.items():
    print(f"  kelas {k} ({CLASS_NAMES[k - 1]}): {v} ({v / n_high * 100:.1f}%)")

rdd_summary["elevation_above_3000"] = {
    "threshold": HIGH_ELEVATION,
    "count": int(n_high),
    "by_class": {int(k): int(v) for k, v in high_by_class.items()},
}

# %% [markdown]
# ## 6. Operator RDD: reduceByKey (rata-rata elevation dan slope per kelas)
# Pertanyaan: seberapa beda elevation dan slope antar kelas? Kita pakai `reduceByKey` (bukan `groupByKey`) supaya penjumlahan dilakukan lokal di tiap partisi dulu sebelum digabung, jadi lebih hemat shuffle.

# %%
sums = feats.map(lambda r: (r[54], (r[0], r[2], 1))).reduceByKey(
    lambda a, b: (a[0] + b[0], a[1] + b[1], a[2] + b[2])
)
class_means = sums.mapValues(lambda v: (v[0] / v[2], v[1] / v[2])).sortByKey().collect()

mean_table = pd.DataFrame(
    {
        "kelas": [k for k, _ in class_means],
        "nama": [CLASS_NAMES[k - 1] for k, _ in class_means],
        "mean_elevation": [round(v[0], 1) for _, v in class_means],
        "mean_slope": [round(v[1], 2) for _, v in class_means],
    }
)
print(mean_table.to_string(index=False))

rdd_summary["class_means"] = {
    int(k): {"elevation": float(v[0]), "slope": float(v[1])} for k, v in class_means
}

# %% [markdown]
# ## 7. Operator RDD: flatMap, sortBy, dan takeOrdered (soil type)
# Ada 40 kolom one-hot untuk soil type. Dengan `flatMap`, tiap baris dipecah jadi pasangan (soil, kelas) untuk soil yang aktif. Lalu `reduceByKey` menghitung frekuensi, `sortBy` mengurutkan dari yang paling sering (top 10), dan `takeOrdered` mengambil 5 soil paling jarang. Soil yang sangat jarang penting karena menjadi alasan kita hanya men-scale 10 fitur numerik, bukan kolom biner.

# %%
soil_pairs = feats.flatMap(lambda r: [((i - 13), r[54]) for i in range(14, 54) if r[i] == 1]).cache()

soil_freq = soil_pairs.map(lambda p: (p[0], 1)).reduceByKey(lambda a, b: a + b)
top_soil = soil_freq.sortBy(lambda p: p[1], ascending=False).take(10)
rare_soil = soil_freq.takeOrdered(5, key=lambda p: p[1])
n_soil_types_seen = soil_freq.count()

pair_counts = soil_pairs.map(lambda p: (p, 1)).reduceByKey(lambda a, b: a + b).collect()
dominant = {}
for (soil, cls), c in pair_counts:
    if soil not in dominant or c > dominant[soil][1]:
        dominant[soil] = (cls, c)

top_table = pd.DataFrame(
    {
        "soil_type": [s for s, _ in top_soil],
        "jumlah": [c for _, c in top_soil],
        "persen_data": [round(c / n_rows * 100, 2) for _, c in top_soil],
        "kelas_dominan": [dominant[s][0] for s, _ in top_soil],
        "persen_kelas_dominan": [round(dominant[s][1] / c * 100, 1) for s, c in top_soil],
    }
)
print("jumlah soil type yang muncul:", n_soil_types_seen)
print("\ntop 10 soil type:")
print(top_table.to_string(index=False))
print("\n5 soil type paling jarang:", rare_soil)

soil_pairs.unpersist()

rdd_summary["soil"] = {
    "n_types_seen": int(n_soil_types_seen),
    "top10": [{"soil": int(s), "count": int(c)} for s, c in top_soil],
    "rarest5": [{"soil": int(s), "count": int(c)} for s, c in rare_soil],
}

# %% [markdown]
# ## 8. Operator RDD: aggregate (statistik 10 fitur numerik dalam satu pass)
# `aggregate` menghitung min, max, jumlah, dan jumlah kuadrat semua fitur numerik sekaligus, jadi data hanya dibaca satu kali. Dari situ kita turunkan mean dan standar deviasi tanpa memuat data ke driver.

# %%
K = len(NUMERIC_COLS)
zero = ([float("inf")] * K, [float("-inf")] * K, [0.0] * K, [0.0] * K, 0)


def seq_op(acc, r):
    mn, mx, s, s2, n = acc
    return (
        [min(mn[i], r[i]) for i in range(K)],
        [max(mx[i], r[i]) for i in range(K)],
        [s[i] + r[i] for i in range(K)],
        [s2[i] + r[i] * r[i] for i in range(K)],
        n + 1,
    )


def comb_op(a, b):
    return (
        [min(x, y) for x, y in zip(a[0], b[0])],
        [max(x, y) for x, y in zip(a[1], b[1])],
        [x + y for x, y in zip(a[2], b[2])],
        [x + y for x, y in zip(a[3], b[3])],
        a[4] + b[4],
    )


agg_min, agg_max, agg_sum, agg_sum2, agg_n = feats.aggregate(zero, seq_op, comb_op)

stats_rows = []
for i, col in enumerate(NUMERIC_COLS):
    mean = agg_sum[i] / agg_n
    std = max(agg_sum2[i] / agg_n - mean * mean, 0.0) ** 0.5
    stats_rows.append(
        {"fitur": col, "min": agg_min[i], "max": agg_max[i], "mean": round(mean, 2), "std": round(std, 2)}
    )
stats_table = pd.DataFrame(stats_rows)
print("jumlah baris yang diproses aggregate:", agg_n)
print(stats_table.to_string(index=False))

rdd_summary["numeric_stats"] = stats_rows

# %% [markdown]
# ## 9. Operator RDD: distinct (nilai unik dan baris duplikat)
# Dua pertanyaan: berapa nilai unik tiap fitur numerik (untuk gambaran kardinalitas), dan apakah ada baris duplikat penuh.

# %%
unique_counts = {
    col: feats.map(lambda r, i=i: r[i]).distinct().count() for i, col in enumerate(NUMERIC_COLS)
}
n_distinct_rows = feats.distinct().count()
n_duplicates = n_rows - n_distinct_rows

print(pd.Series(unique_counts, name="nilai_unik").to_string())
print("baris unik:", n_distinct_rows, "| baris duplikat:", n_duplicates)

rdd_summary["unique_counts"] = {k: int(v) for k, v in unique_counts.items()}
rdd_summary["n_duplicate_rows"] = int(n_duplicates)

# %% [markdown]
# ## 10. Pengecekan validasi dengan map, countByValue, dan filter
# Dua hal yang dicek:
# - Setiap baris harus punya tepat satu wilderness area dan tepat satu soil type aktif. Kalau benar, hasil `countByValue` untuk jumlah kolom aktif hanya `{1: n_rows}`.
# - Nilai tak wajar: aspect di luar 0 sampai 360, hillshade di luar 0 sampai 255, slope di luar 0 sampai 90, label di luar 1 sampai 7. Vertical distance ke air boleh negatif, jadi cuma dihitung sebagai informasi.

# %%
wild_active = dict(feats.map(lambda r: sum(r[10:14])).countByValue())
soil_active = dict(feats.map(lambda r: sum(r[14:54])).countByValue())

bad_aspect = feats.filter(lambda r: r[1] < 0 or r[1] > 360).count()
bad_hillshade = feats.filter(lambda r: any(r[i] < 0 or r[i] > 255 for i in (6, 7, 8))).count()
bad_slope = feats.filter(lambda r: r[2] < 0 or r[2] > 90).count()
bad_label = feats.filter(lambda r: r[54] < 1 or r[54] > 7).count()
negative_vertical = feats.filter(lambda r: r[4] < 0).count()

print("jumlah wilderness aktif per baris:", wild_active)
print("jumlah soil aktif per baris:", soil_active)
print("aspect di luar rentang:", bad_aspect)
print("hillshade di luar rentang:", bad_hillshade)
print("slope di luar rentang:", bad_slope)
print("label di luar 1..7:", bad_label)
print("vertical distance negatif (wajar):", negative_vertical)

rdd_summary["validation"] = {
    "wilderness_active_counts": {int(k): int(v) for k, v in wild_active.items()},
    "soil_active_counts": {int(k): int(v) for k, v in soil_active.items()},
    "bad_aspect": int(bad_aspect),
    "bad_hillshade": int(bad_hillshade),
    "bad_slope": int(bad_slope),
    "bad_label": int(bad_label),
    "negative_vertical_distance": int(negative_vertical),
}

# %% [markdown]
# ## 11. Konversi RDD ke DataFrame dan simpan data dasar
# Semua baris dengan `row_id` dijadikan DataFrame bertipe eksplisit (bukan hasil tebakan Spark), kolom `label = Cover_Type - 1` ditambahkan karena Spark butuh label mulai dari 0, lalu semuanya ditulis ke parquet. Split berikutnya dibaca dari file parquet ini supaya konsisten.

# %%
fields = (
    [StructField("row_id", LongType(), False)]
    + [StructField(c, IntegerType(), False) for c in FEATURE_COLS]
    + [StructField(RAW_LABEL_COL, IntegerType(), False)]
)
schema = StructType(fields)

df_source = rows.map(lambda t: (t[0],) + tuple(t[1]))
df = spark.createDataFrame(df_source, schema).withColumn(LABEL_COL, F.col(RAW_LABEL_COL) - 1)

BASE_PATH = SHARED_DIR / "base.parquet"
df.repartition(8).write.mode("overwrite").parquet(str(BASE_PATH))

base = spark.read.parquet(str(BASE_PATH))
print("baris di base.parquet:", base.count())
base.printSchema()

# %% [markdown]
# ## 12. EDA DataFrame singkat
# Cek null, ringkasan statistik fitur numerik, dan cocokkan distribusi kelas dari DataFrame dengan hasil `countByValue` di RDD tadi. Kalau dua-duanya sama, konversi data berjalan benar.

# %%
null_row = base.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in base.columns]).first()
total_nulls = int(sum(v or 0 for v in null_row))
print("total nilai null:", total_nulls)

describe = base.select(NUMERIC_COLS).describe().toPandas().set_index("summary").T
print(describe.to_string())

df_counts = {
    int(r["label"]) + 1: int(r["count"]) for r in base.groupBy("label").count().collect()
}
assert df_counts == {int(k): int(v) for k, v in class_counts.items()}
print("distribusi kelas DataFrame sama dengan RDD: OK")

rdd_summary["total_nulls"] = total_nulls

# %% [markdown]
# ## 13. Split stratified 80/20 dengan sampleBy dan seed 42
# Data `train` diambil memakai `base.stat.sampleBy` per kelas dengan fraksi 0.8 dan seed 42 lewat helper `split_train_test_sample_by`. Hasilnya ditulis dulu ke `train.parquet` lalu dibaca ulang sebelum membentuk `test` lewat `left_anti` join pada `row_id`, supaya `sampleBy` hanya dieksekusi sekali dan train serta test pasti saling lepas.
#
# Di dalam train juga otomatis ditambahkan kolom `strat_u` di [0, 1) berbasis ranking per kelas (`xxhash64(row_id, seed)`), yang dipakai bersama untuk kalibrasi waktu, subsample CV, dan `foldCol` stratified.

# %%
TRAIN_PATH = SHARED_DIR / "train.parquet"
TEST_PATH = SHARED_DIR / "test.parquet"

train, test = split_train_test_sample_by(
    base,
    spark,
    TRAIN_PATH,
    TEST_PATH,
    label_col=LABEL_COL,
    id_col="row_id",
    train_frac=TRAIN_FRAC,
    n_classes=N_CLASSES,
    seed=SEED,
)
print("train:", train.count(), "| test:", test.count())

# %% [markdown]
# ## 14. Verifikasi split
# Tiga cek: karena `sampleBy` bersifat sampling acak per kelas, proporsi tiap kelas di train dicek mendekati 80% dalam toleransi 0.04 (4 poin persen), `row_id` di train dan test tidak boleh beririsan, dan jumlah train + test harus sama dengan seluruh data.

# %%
def per_class(d, name):
    pdf = d.groupBy("label").count().orderBy("label").toPandas()
    return pdf.set_index("label")["count"].rename(name)


split_table = pd.concat([per_class(base, "semua"), per_class(train, "train"), per_class(test, "test")], axis=1)
split_table["frac_train"] = (split_table["train"] / split_table["semua"]).round(4)
split_table.index = [f"{i} ({CLASS_NAMES[i]})" for i in split_table.index]
print(split_table.to_string())

n_train = train.count()
n_test = test.count()
max_frac_dev = (split_table["frac_train"] - TRAIN_FRAC).abs().max()
overlap = train.select("row_id").intersect(test.select("row_id")).count()

print("selisih proporsi maksimum dari 0.80 per kelas:", round(float(max_frac_dev), 4))
print("irisan row_id train dan test:", overlap)
assert max_frac_dev <= 0.04
assert overlap == 0
assert n_train + n_test == n_rows

# %% [markdown]
# ## 15. Demo subsample, fold stratified, dan potongan kalibrasi
# Contoh pemakaian `subsample_with_folds`: subsample 20% dari train dengan 3 fold. Tabel di bawah harus menunjukkan tiap kelas tersebar hampir rata di tiap fold, termasuk kelas 4 yang paling kecil. Di bawahnya juga ditampilkan ukuran potongan latih kalibrasi (`strat_u < 0.8`) dan validasi tetap kalibrasi (`strat_u >= 0.8`).

# %%
demo = subsample_with_folds(train, 0.2, 3)
fold_table = demo.groupBy("label", "fold").count().toPandas().pivot(index="label", columns="fold", values="count")
fold_table.index = [f"{i} ({CLASS_NAMES[i]})" for i in fold_table.index]
print(fold_table.to_string())
print("total baris subsample:", int(fold_table.to_numpy().sum()))

cal_train_count = train.filter(F.col("strat_u") < 0.8).count()
cal_val_count = train.filter(F.col("strat_u") >= 0.8).count()
print("potongan kalibrasi -> latih (<0.8):", cal_train_count, "| validasi tetap (>=0.8):", cal_val_count)

# %% [markdown]
# ## 16. Grafik untuk laporan
# Dua grafik disimpan ke `results/figures`: distribusi kelas (skala log supaya kelas kecil kelihatan) dan rata-rata elevation per kelas.

# %%
labels = [f"{k}\n{CLASS_NAMES[k - 1]}" for k in class_counts]

fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(labels, list(class_counts.values()), color="#4c78a8")
ax.set_yscale("log")
ax.set_ylabel("jumlah baris (skala log)")
ax.set_title("Distribusi kelas Cover_Type")
fig.tight_layout()
fig.savefig(FIG_DIR / "class_distribution.png", dpi=150)
plt.show()

fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(labels, [v[0] for _, v in class_means], color="#f58518")
ax.set_ylabel("rata-rata elevation (m)")
ax.set_title("Rata-rata elevation per kelas")
fig.tight_layout()
fig.savefig(FIG_DIR / "elevation_by_class.png", dpi=150)
plt.show()

# %% [markdown]
# ## 17. Simpan meta.json dan ringkasan eksplorasi RDD
# `meta.json` adalah kontrak untuk notebook model: nama fitur, nama kelas, seed, ukuran data, aturan subsample, fold, dan kalibrasi, serta info lingkungan. `eda_rdd.json` menyimpan semua temuan eksplorasi RDD untuk laporan.

# %%
meta = {
    "schema_version": 1,
    "dataset": "UCI Covertype (id 31)",
    "data_file": str(data_path),
    "seed": SEED,
    "train_frac": TRAIN_FRAC,
    "label_offset": 1,
    "label_col": LABEL_COL,
    "feature_cols": FEATURE_COLS,
    "numeric_cols": NUMERIC_COLS,
    "binary_cols": BINARY_COLS,
    "class_names": CLASS_NAMES,
    "n_rows": int(n_rows),
    "n_train": int(n_train),
    "n_test": int(n_test),
    "class_counts_all": {int(k): int(v) for k, v in split_table["semua"].reset_index(drop=True).items()},
    "class_counts_train": {int(k): int(v) for k, v in split_table["train"].reset_index(drop=True).items()},
    "class_counts_test": {int(k): int(v) for k, v in split_table["test"].reset_index(drop=True).items()},
    "split_method": "stratified 80/20 via sampleBy(label, seed=42) dan left_anti join pada row_id",
    "subsample_rule": "strat_u < f",
    "fold_rule": "min(floor(strat_u / f * k), k - 1)",
    "calibration_split_rule": "train: strat_u < 0.8, val: strat_u >= 0.8",
    "files": {"train": "train.parquet", "test": "test.parquet", "base": "base.parquet"},
    "env": env,
}

save_json(meta, SHARED_DIR / "meta.json")
save_json(rdd_summary, RESULTS_DIR / "eda_rdd.json")
print("meta.json dan eda_rdd.json tersimpan")

# %% [markdown]
# ## 18. Ringkasan file keluaran
# Daftar file yang dihasilkan notebook ini. Folder `shared/` dibagikan ke Hafizh dan Fahmi (misalnya sebagai Kaggle Dataset privat dari output notebook ini). Terakhir, cache RDD dilepas.

# %%
for folder in (SHARED_DIR, RESULTS_DIR):
    for p in sorted(folder.rglob("*")):
        if p.is_file():
            print(f"{p.relative_to(folder.parent)}  {p.stat().st_size / 1024:.1f} KB")

rows.unpersist()
