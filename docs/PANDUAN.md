# Panduan Kerja Tim: Distributed ML PySpark (Covertype)

Dokumen ini menjadi pegangan bersama untuk Seno, Hafizh, dan Fahmi agar proses eksperimen masing-masing model tetap paralel, adil saat dibandingkan, dan siap digabung ke laporan serta presentasi 8 menit.

## 1. Ringkasan Proyek & Pembagian Peran

- Dataset: UCI Covertype (id 31), 581.012 baris, 54 fitur, 7 kelas (`Cover_Type` 1 sampai 7, diubah menjadi `label` 0 sampai 6).
- Alur notebook:

| Notebook | Isi | Pemegang |
|---|---|---|
| `00_shared` | Load data, 9 operator RDD + validasi, EDA, split stratified 80/20, `meta.json` | Haryo Seno Raihan Maulana Luqman (Seno, dijalankan sekali lalu dibagikan) |
| `01_LR` | Logistic Regression (tolok ukur linear) | Haryo Seno Raihan Maulana Luqman (Seno) |
| `02_RF` | Random Forest (model andalan) | Muhammad Hafizh Basita Sutanto (Hafizh) |
| `03_MLP` | Multilayer Perceptron (pembanding terhadap model pohon) | Fahmi Dzulqarnaini (Fahmi) |
| `04_comparison` | Tabel perbandingan, grafik, dan analisis gabungan | bersama |

## 2. Aturan Wajib (Constraint) Agar Perbandingan Adil

Setiap notebook model (`01_LR`, `02_RF`, `03_MLP`) wajib mematuhi batas bersama berikut:

1. **Data input wajib sama**: baca `train.parquet`, `test.parquet`, dan `meta.json` dari output `00_shared` (lewat `locate_shared_dir()`). Cara paling praktis di Kaggle: setelah `00_shared` selesai dijalankan dengan `Save & Run All` oleh Seno, lampirkan langsung output notebook `00_shared` tersebut lewat menu `Add Input -> Notebooks` (`locate_shared_dir()` otomatis mendeteksinya di `/kaggle/input`). Dilarang memuat CSV mentah lalu membagi data ulang sendiri.
2. **Test set hanya disentuh sekali di akhir**: `test.parquet` dilarang keras dipakai saat kalibrasi waktu, pemilihan fitur, maupun tuning hyperparameter.
3. **Fitur pipeline utama tetap 54 kolom asli**: semua model memakai 54 fitur asli (`FEATURE_COLS`). Fitur turunan tidak masuk pipeline utama (hanya boleh dibuat sebagai eksperimen bonus terpisah untuk RF setelah hasil wajib selesai).
4. **Aturan scaling**:
   - **LR dan MLP**: wajib memakai `StandardScaler` di dalam `Pipeline` hanya pada 10 kolom numerik (`NUMERIC_COLS`), sedangkan 44 kolom biner dibiarkan 0/1 (lalu digabung dengan `VectorAssembler`). Scaler wajib di dalam `Pipeline` supaya di-fit per fold CV, bukan sebelum CV. LR tetap memakai `standardization=True` (default Spark).
   - **RF**: memakai data mentah 54 kolom tanpa scaling.
5. **Metrik utama tuning dan evaluasi**: gunakan `make_macro_f1_evaluator()` untuk tuning di `CrossValidator`. Semua metrik pelaporan (accuracy, weighted F1, macro F1, balanced accuracy, precision/recall/F1 per kelas) dihitung otomatis dari confusion matrix lewat fungsi bersama.
6. **Runtime final wajib Kaggle CPU**: PySpark MLlib bawaan hanya berjalan di CPU, jadi GPU lokal (termasuk RTX 5060 milik Fahmi) tidak terpakai. Laptop lokal hanya boleh dipakai untuk debug pada sampel kecil. Semua angka skor dan waktu training yang masuk laporan wajib berasal dari sesi Kaggle CPU agar setara.
7. **Dua kondisi wajib (`baseline` dan `imbalance`)**:
   - **Kondisi `baseline`**: tanpa penanganan imbalance, jalankan kalibrasi dan tuning CV untuk mencari `best_params`, lalu fit ulang di 100% `train.parquet`.
   - **Kondisi `imbalance`**: gunakan `best_params` dari `baseline` tanpa tuning ulang, lalu fit ulang di 100% `train.parquet` dengan penanganan imbalance (hanya di data train, test tetap distribusi asli):
     - LR dan RF: pakai kolom bobot dari `add_class_weights(train)` lewat parameter `weightCol="class_weight"`.
     - MLP: Spark `MultilayerPerceptronClassifier` tidak mendukung `weightCol`, jadi Fahmi bebas merancang resampling sebagian pada `train` saja (misalnya batas atas kelas mayoritas dan oversampling ringan kelas minoritas). Semua parameter resamplingnya wajib dicatat jelas di `final_fit.imbalance_method`.
8. **Konvensi kode notebook**: sel kode di notebook tidak boleh memakai komentar `#` maupun docstring `"""..."""`, setiap sel kode diawali sel Markdown bernomor (`## N. Judul`), dan harus lolos `python tools/verify_notebooks.py`.

## 3. Protokol Kalibrasi Waktu & Tolok Ukur Awal per Model

Sebelum menjalankan tuning, setiap anggota wajib menjalankan blok kalibrasi di awal notebook masing-masing (di Kaggle CPU, tanpa menyentuh `test.parquet`).

### Split sementara khusus kalibrasi
Manfaatkan kolom `strat_u` di `train.parquet`:
- **Data latih kalibrasi**: `train.filter(F.col("strat_u") < 0.8)` (sekitar 372 ribu baris penuh, atau potongan lebih kecil dari situ).
- **Data validasi tetap kalibrasi**: `train.filter(F.col("strat_u") >= 0.8)` (sekitar 93 ribu baris, tetap stratified).

### Urutan 3 tes pendek
1. **Tes pemanasan (1% data)**: ambil `strat_u < 0.01`, fit model 1 kali dengan setelan ringan, lalu buang waktunya (tujuannya memanaskan JVM Spark).
2. **Tes ukuran data (4 titik: 5%, 20%, 50%, 80%)**: pakai satu setelan menengah, fit 1 kali per titik pada `strat_u < 0.05`, `< 0.20`, `< 0.50`, dan `< 0.80`. Catat jumlah baris, `fit_seconds`, `macro_f1` train, dan `macro_f1` validasi tetap. Di titik 20%, ukur juga waktu satu kali pemanggilan evaluator macro F1. Hasil ini otomatis menjadi bahan grafik bonus kurva akurasi vs ukuran data.
3. **Tes setelan paling berat (uji pojok di 20% data)**: jalankan pada `strat_u < 0.20` untuk memastikan konfigurasi terberat tidak kehabisan RAM atau kelewat lama sebelum masuk grid:
   - **Seno (LR)**: uji L2 murni (`elasticNetParam=0.0`, `regParam=0.01`) vs L1 murni (`elasticNetParam=1.0`, `regParam=0.01`) dengan `maxIter=100`. Cek `summary.totalIterations`; kalau mentok di 100, uji sekali lagi dengan `maxIter=300`.
   - **Hafizh (RF)**: uji tiga kombinasi `(numTrees=50, maxDepth=15)`, `(100, 20)`, dan `(100, 25)` dengan `maxBins=64`. Jika `maxDepth=25` terlalu lambat atau memicu error memori, coret dari draf grid.
   - **Fahmi (MLP)**: uji arsitektur kecil `layers=[54, 64, 7], maxIter=100` vs arsitektur besar `layers=[54, 128, 64, 7], maxIter=200` dengan `blockSize=128`, `stepSize=0.03`.

### Cara menentukan `k`, subsample, dan ukuran grid dari anggaran 60 menit
- Patokan awal CV: subsample `frac = 0.2` (`subsample_with_folds(train, 0.2, 3)`) dan `k = 3` fold.
- Target anggaran waktu tuning default: **60 menit (3600 detik)** per model.
- Perkiraan biaya 1 kandidat CV: `k * waktu_1_fit_di_20%`.
- Jumlah kandidat maksimal: `floor(3600 / (k * waktu_1_fit_di_20%))` (sisakan ruang aman untuk fit final 100% train).
- Draf grid awal sebelum disesuaikan angka kalibrasi:
  - **LR (Seno)**: 7 kombinasi (`regParam=0` 1 kali, plus `{0.001, 0.01}` x `{0.0, 0.5, 1.0}`), atau random search jika waktu sangat longgar.
  - **RF (Hafizh)**: mulai dari `numTrees` `{50, 100}`, `maxDepth` `{10, 15, 20}`, `featureSubsetStrategy` `{"sqrt", "onethird"}`, `maxBins` `{32, 64}` lalu pangkas sampai muat anggaran 60 menit.
  - **MLP (Fahmi)**: `layers` `{[54, 64, 7], [54, 128, 64, 7]}`, `maxIter` `{100, 200}`, `blockSize=128`.

## 4. Alur Pemakaian Helper Bersama (`common/`)

> [!WARNING]
> **File yang diunggah ke Kaggle selalu file `.ipynb` dari folder `notebooks/`, BUKAN file `.py` dari folder `notebooks_src/`.** Folder `notebooks_src/` hanya bahan mentah sebelum dirakit dan belum berisi sel `## 0. Helper bersama`. Saat menjalankan di Kaggle, selalu jalankan dari awal (`Run All` atau `Save & Run All`), jangan melompat langsung ke sel 1.

Fungsi-fungsi di `common/` otomatis disisipkan ke sel `## 0. Helper bersama` di awal notebook hasil build:

1. Setup & muat data: `build_spark(...)`, `env_info(spark)`, `resolve_dirs()`, `locate_shared_dir()`, `load_json(shared_dir / "meta.json")`.
2. Siapkan subsample CV: `train_sub = subsample_with_folds(train, frac, k)` (otomatis mengisi kolom `fold`).
3. Evaluator & tuning berpagar waktu: `evaluator = make_macro_f1_evaluator()`, lalu `tuning_info = run_cv_with_budget(pipeline, model_stage, train_sub, candidates, evaluator, log_path, k, frac, budget_seconds=3600)`.
4. Fit final & evaluasi: terapkan `best_params` lewat `apply_stage_params(model_stage, tuning_info["best_params"])`, fit ke `train` penuh (atau `add_class_weights(train)` / resampled train untuk kondisi `imbalance`), ukur waktu fit, lalu hitung `cm_train = confusion_matrix_from_df(pred_train)` dan `cm_test = confusion_matrix_from_df(pred_test)`.
5. Simpan hasil tervalidasi: `res = build_model_result(...)` lalu `save_model_result(res, results_dir / f"{model}_{cond}.json")`, serta `save_calibration_result(build_calibration_result(...), results_dir / f"calibration_{model}.json")`.

## 5. Daftar Keluaran yang Dikumpulkan Tiap Anggota

Saat dijalankan di Kaggle, kode notebook tetap menulis hasil ke `/kaggle/working/results/` agar tidak perlu mengubah helper bersama. Saat dimasukkan ke repo GitHub, hasil dirapikan ke cabang folder masing-masing supaya tidak tercampur:

- `results/00_shared/` (termasuk `figures/`): `eda_rdd.json`, `shared_meta.json`, grafik distribusi kelas & elevation
- `results/01_LR/` (termasuk `figures/`): `calibration_lr.json`, `lr_baseline.json`, `lr_imbalance.json`, `lr_cv_log.jsonl`, grafik LR
- `results/02_RF/` (termasuk `figures/`): `calibration_rf.json`, `rf_baseline.json`, `rf_imbalance.json`, `rf_cv_log.jsonl`, grafik RF
- `results/03_MLP/` (termasuk `figures/`): `calibration_mlp.json`, `mlp_baseline.json`, `mlp_imbalance.json`, `mlp_cv_log.jsonl`, grafik MLP
- `results/04_comparison/` (termasuk `figures/`): tabel dan grafik perbandingan gabungan

Setiap anggota menyerahkan:
1. Notebook masing-masing (sumber di `notebooks_src/` dan `.ipynb` final beserta output Kaggle di `notebooks/`).
2. Tiga file JSON wajib (plus log CV JSONL dan folder `figures/`) ke cabang folder masing-masing:
   - `results/<tahap_model>/calibration_<model>.json`
   - `results/<tahap_model>/<model>_baseline.json`
   - `results/<tahap_model>/<model>_imbalance.json`
3. Isi field `interpret` sesuai model:
   - `lr`: `{"coefficients": model.coefficientMatrix.toArray().tolist(), "intercepts": model.interceptVector.toArray().tolist()}`
   - `rf`: `{"feature_importances": model.featureImportances.toArray().tolist()}`
   - `mlp`: `None`

## 6. Troubleshooting Umum di Kaggle

- **`NameError` pada fungsi helper (`resolve_dirs`, `build_spark`, `locate_shared_dir`, dll.)**: penyebabnya hampir pasti salah mengunggah file `.py` dari `notebooks_src/`, atau menjalankan sel 1 langsung sebelum sel `## 0. Helper bersama` dieksekusi. Pastikan mengunggah file `.ipynb` dari folder `notebooks/` dan jalankan lewat `Run All` atau `Save & Run All`.
- **`FileNotFoundError` untuk `covtype.data` atau folder `shared/`**: dataset input atau output notebook `00_shared` belum dilampirkan lewat `Add Input` di panel kanan Kaggle, atau notebook `00_shared` baru disimpan dengan Quick Save (bukan `Save & Run All`).
- **Gagal `pip install pyspark`**: opsi `Internet` di panel kanan Kaggle masih `OFF`. Nyalakan dulu (butuh verifikasi nomor telepon di akun Kaggle).
- **`OutOfMemoryError` atau JVM Spark mati saat melatih RF atau MLP**: kurangi beban konfigurasi (`maxDepth` atau `numTrees` pada RF, atau ukuran layer/subsample) dan coret konfigurasi yang gagal dari grid setelah uji pojok kalibrasi.
- **Sesi Kaggle terputus saat tuning berlangsung**: fungsi `run_cv_with_budget` sudah mencatat tiap kandidat yang selesai ke log JSONL. Jalankan ulang dengan file log JSONL yang sama untuk melanjutkan sisa kandidat tanpa mengulang dari awal.
