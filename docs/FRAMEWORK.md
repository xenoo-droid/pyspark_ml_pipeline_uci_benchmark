# Framework Proyek PySpark Covertype

Dokumen ini menjelaskan struktur kerangka kerja di repo sebelum notebook ditulis.

## 1. Struktur Folder

```text
pyspark_ml_pipeline_uci_benchmark/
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
├── notebooks_src/
├── notebooks/
├── results/
└── docs/
    ├── DECISIONS.md
    └── FRAMEWORK.md
```

## 2. Fungsi Tiap Modul di `common/`

| Modul | Tanggung jawab |
|---|---|
| `schema.py` | Daftar 54 nama fitur, 7 nama kelas, indeks kolom label, dan fungsi `parse_line` untuk mengurai CSV |
| `spark_env.py` | Pembuat `SparkSession`, pencatat info hardware dan Spark (`env_info`), pencari dataset di Kaggle/UCI (`locate_covtype`), pencari folder parquet bersama (`locate_shared_dir`), serta `save_json` / `load_json` |
| `splits.py` | Split stratified 80/20 via `sampleBy` dan `left_anti` join (`split_train_test_sample_by`), kolom `strat_u` (`add_stratified_u`), subsample dan fold stratified (`subsample_with_folds`), serta bobot kelas (`add_class_weights`) |
| `metrics.py` | Agregasi confusion matrix 7x7 di Spark (`confusion_matrix_from_df`), perhitungan terpusat semua metrik (`compute_metrics_from_cm`), dan evaluator custom `MacroF1Evaluator` lewat `make_macro_f1_evaluator` |
| `tuning.py` | Loop `CrossValidator` satu kandidat per iterasi dengan log JSONL yang bisa dilanjutkan dan pagar waktu (`run_cv_with_budget`), plus helper `apply_stage_params` |
| `results_io.py` | Pembangun dan validator konsistensi JSON hasil model (`build_model_result`, `validate_model_result`, `save_model_result`, `load_model_result`) serta JSON kalibrasi (`build_calibration_result`) |

Semua import PySpark berada di dalam fungsi agar modul tetap bisa di-import dan diuji lokal tanpa Spark terpasang.

## 3. Alur Build dan Verifikasi di `tools/`

- `tools/build_notebooks.py`: membaca sumber sel dari `notebooks_src/<nama>.py`, menyisipkan modul `common/` sesuai profil notebook ke sel `## 0. Helper bersama`, membersihkan komentar judul serta import internal `common.`, lalu menulis `.ipynb` mandiri ke `notebooks/`.
- `tools/verify_notebooks.py`: memeriksa seluruh `common/*.py`, `tools/*.py`, dan `notebooks/*.ipynb`.

## 4. Aturan Komentar dan Kebersihan Kode

- File `.py` di `common/` dan `tools/` hanya memakai komentar `#` untuk judul program di baris 1 dan tepat 1 baris judul di atas setiap `def` atau `class` pada indentasi yang sama. Tidak ada komentar inline, komentar di dalam body, atau docstring.
- Sel kode di `notebooks/` dan `notebooks_src/` wajib nol komentar (`tokenize.COMMENT == 0`), nol docstring, lolos `ast.parse`, tidak punya variabel tak terdefinisi lintas sel, dan setiap sel kode diawali sel Markdown bernomor `## N. Judul`.
