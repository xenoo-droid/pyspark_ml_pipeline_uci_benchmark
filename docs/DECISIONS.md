# Catatan Keputusan Proyek

Tugas: implementasi distributed machine learning dengan PySpark pada dataset UCI.
Dataset: Covertype (UCI id 31), 581.012 baris, 54 fitur, 7 kelas.
Tim: Haryo Seno Raihan Maulana Luqman (Seno), Muhammad Hafizh Basita Sutanto (Hafizh), Fahmi Dzulqarnaini (Fahmi), 3 anggota, 3 model.

Status: keputusan di bawah sudah disepakati. Perubahan harus didiskusikan dengan seluruh tim dan dicatat di sini.

## 1. Pembagian model

| Anggota | Model | Peran di analisis |
|---|---|---|
| Haryo Seno Raihan Maulana Luqman (Seno) | Logistic Regression | tolok ukur linear |
| Muhammad Hafizh Basita Sutanto (Hafizh) | Random Forest | model andalan |
| Fahmi Dzulqarnaini (Fahmi) | Multilayer Perceptron | pembanding terhadap model pohon |

## 2. Data dan split

- Sumber: Kaggle Dataset privat (unggah manual dari UCI). Cadangan: unduh `https://archive.ics.uci.edu/static/public/31/covertype.zip` di notebook.
- File `.gz` tidak bisa dipecah, jadi setelah load wajib `repartition`.
- Label: `Cover_Type - 1` (kelas 0 sampai 6).
- Split: stratified 80/20 lewat `sampleBy`, seed 42, memakai row id dari `zipWithIndex`.
- Hasil split disimpan sebagai parquet dan dipakai bersama oleh semua notebook model.
- Test set hanya dipakai sekali untuk skor final.

## 3. Fitur dan preprocessing

- Semua model memakai 54 kolom asli. Tidak ada fitur turunan di pipeline utama. Eksperimen fitur turunan khusus RF hanya bonus.
- StandardScaler dipasang di 10 kolom numerik saja, kolom biner dibiarkan, untuk LR dan MLP. Scaler wajib berada di dalam Pipeline supaya di-fit per fold.
- RF memakai data mentah tanpa scaling.
- LR tetap memakai `standardization=True` (default Spark).

## 4. Imbalance

Dua kondisi:

| Kondisi | LR | RF | MLP |
|---|---|---|---|
| baseline | tanpa penanganan | tanpa penanganan | tanpa penanganan |
| imbalance | weightCol | weightCol | resampling sebagian di train |

- Tuning hanya dilakukan di kondisi baseline. Kondisi imbalance memakai hyperparameter terbaik dari baseline tanpa tuning ulang. Penyederhanaan ini wajib ditulis di laporan.
- Penanganan imbalance hanya di data train. Test dibiarkan dengan distribusi asli.
- Parameter resampling MLP (batas atas kelas besar dan oversampling kelas kecil) diserahkan ke Fahmi, dengan syarat hanya diterapkan pada data train dan semua parameternya dicatat di file JSON hasil.

## 5. Metrik

- Metrik utama untuk tuning dan pemilihan model: macro F1 (evaluator custom di CrossValidator).
- Metrik pelaporan: accuracy, weighted F1, macro F1, balanced accuracy, precision, recall, dan F1 per kelas, confusion matrix, waktu training.

## 6. Validasi dan tuning

- CrossValidator pada subsample stratified dari train. Fold stratified lewat `foldCol`.
- Nilai k, ukuran subsample, dan ukuran grid ditentukan setelah kalibrasi waktu di Kaggle.
- Loop tuning memakai fungsi bersama `run_cv_with_budget`: satu CrossValidator per kandidat dengan `foldCol` dan evaluator macro F1 custom, menulis hasil tiap kandidat ke log JSONL yang bisa dilanjutkan, dan berhenti rapi jika sisa waktu sesi kurang dari 1,5 kali durasi kandidat terlama sebelumnya.
- Konfigurasi terbaik dilatih ulang di seluruh train.
- Tidak ada tebakan durasi. Semua angka waktu berasal dari kalibrasi.
- Protokol kalibrasi waktu seragam (di awal notebook model, tanpa menyentuh test set): data latih kalibrasi diambil dari `strat_u < 0.8` dan data validasi tetap dari `strat_u >= 0.8`. Urutan tes: (1) pemanasan 1% data (waktu dibuang), (2) tes ukuran data pada 4 titik (5%, 20%, 50%, 80%) masing-masing 1 kali setelah pemanasan sekaligus ukur waktu evaluator di titik 20%, dan (3) tes setelan paling berat (pojok) di 20% data. Target anggaran waktu tuning default adalah 60 menit per model.

## 7. Runtime

- Semua run final dan kalibrasi di Kaggle (CPU). GPU tidak dipakai karena PySpark MLlib bawaan hanya berjalan di CPU.
- Laptop Fahmi hanya untuk development di sampel kecil.
- Angka yang masuk laporan, termasuk waktu training, hanya dari Kaggle.

## 8. Eksplorasi RDD

Sembilan operator di `00_shared`:

`map`, `filter`, `countByValue`, `reduceByKey`, `flatMap`, `sortBy` atau `takeOrdered`, `aggregate`, `distinct`, `zipWithIndex`.

Ditambah dua pengecekan validasi: tiap baris punya tepat satu wilderness dan satu soil aktif, dan tidak ada nilai tak wajar.

## 9. Struktur notebook

| Notebook | Isi | Pemilik |
|---|---|---|
| `00_shared` | load, RDD, EDA, preprocessing, split, fold | bersama |
| `01_LR` | pipeline, tuning, evaluasi LR | Seno |
| `02_RF` | pipeline, tuning, evaluasi RF | Hafizh |
| `03_MLP` | pipeline, tuning, evaluasi MLP | Fahmi |
| `04_comparison` | tabel dan grafik perbandingan | bersama |

Pengumpulan tugas direncanakan dalam bentuk arsip .zip sehingga kelima notebook dapat diserahkan terpisah (tetap bisa digabung jika sewaktu-waktu diminta satu file).

Fungsi bersama ditulis sekali di `common/`, lalu disisipkan otomatis sebagai sel helper di awal tiap notebook oleh skrip di `tools/`. Masing-masing anggota mengurus pipeline modelnya sendiri dengan mematuhi tolok ukur awal dan batasan bersama yang akan dirangkum di `docs/PANDUAN.md`.

## 10. Skema hasil

- Evaluator macro F1 custom (`MacroF1Evaluator`) mengagregasi pasangan `(label, prediction)` di Spark menjadi tabel paling banyak 49 baris (7x7) sebelum menghitung macro F1 di Python dengan penanganan aman untuk kelas tanpa prediksi.
- Tiap notebook model menulis dua jenis skema JSON ringkas ke `/kaggle/working/results/` saat dijalankan di Kaggle, lalu disimpan di repo secara bercabang per tahap/model (`results/00_shared/`, `results/01_LR/`, `results/02_RF/`, `results/03_MLP/`, `results/04_comparison/` beserta subfolder `figures/` masing-masing):
  - `results/<tahap>/calibration_<model>.json`: info lingkungan, hasil uji ukuran data, dan hasil uji pojok.
  - `results/<tahap>/<model>_<kondisi>.json`: versi skema, identitas model dan pemilik, ringkasan tuning dan semua kandidat, durasi fit final, metode imbalance, confusion matrix train dan test 7x7, ringkasan metrik dari fungsi bersama, serta data interpretasi koefisien LR atau feature importance RF.
- `04_comparison` menghitung ulang seluruh metrik dari confusion matrix dan berhenti jika ada selisih dengan ringkasan tersimpan.

## 11. Isi analisis laporan

Tabel perbandingan tiga model, F1 per kelas, confusion matrix, hyperparameter terbaik dan skor CV, skor train vs test, feature importance RF, koefisien LR, analisis pasangan kelas yang sering tertukar. Bonus: kurva akurasi vs ukuran data latih (hasil sampingan kalibrasi).

- Format laporan: paper Bahasa Indonesia memakai template `Template Engineering.docx` (Gaya Selingkung E-Proc Engineering, kertas A4, spasi 1, abstrak 1 paragraf 150-200 kata, maks 6 kata kunci, maks 5000 kata, sitasi gaya IEEE). Struktur bab: Pendahuluan, Kajian Teori, Metode (termasuk eksplorasi 9 operator RDD, preprocessing, split, kalibrasi, tuning, dan imbalance), Hasil dan Pembahasan, Kesimpulan, Daftar Pustaka.
- Format presentasi 8 menit: sekitar 15 slide visual mengikuti pola `Slide Presentasi Kelompok 8.pptx` (dataset & temuan RDD, 3 model, metode & kalibrasi, hasil baseline vs imbalance, F1 per kelas, kesalahan klasifikasi, overfitting, interpretasi fitur, keterbatasan, kesimpulan).
- Repo GitHub publik menampung source code, grafik hasil, dan `README.md` ringkas tanpa NIM dan tanpa file model terlatih berukuran besar.

## 12. Konvensi kode

- File `.py` framework di `common/` dan `tools/` hanya boleh memakai komentar `#` untuk judul program di baris 1 dan tepat 1 baris judul di atas tiap `def` atau `class`, tanpa komentar di dalam body, tanpa komentar inline, dan tanpa docstring.
- Notebook ada di `notebooks/`. Tiap sel kode diawali sel Markdown bernomor (`## N. Judul`).
- Sel kode di notebook wajib nol komentar dan nol docstring (komentar judul dari `common/` otomatis dibersihkan saat disisipkan oleh `tools/build_notebooks.py`).
- Sebelum notebook diserahkan: jalankan `tools/verify_notebooks.py` (`ast.parse` semua sel kode, audit variabel tak terdefinisi lintas sel, cek urutan heading, dan cek nol token komentar).

## 13. Masih terbuka

- Konfigurasi final dan hasil Kaggle CPU ketiga model sudah selesai dan tervalidasi:
  - LR: 100% train, 3-fold CV stratified, `maxIter=300`, 13/13 kandidat (`best: regParam=0.0, elasticNetParam=0.0, maxIter=300`).
  - RF: subsample 20%, 3-fold CV stratified, grid prioritas 12 kandidat (4/12 selesai sebelum pagar waktu 60 menit; `best: numTrees=100, maxDepth=20, maxBins=64, featureSubsetStrategy="onethird"`).
  - MLP: subsample 10%, 3-fold CV stratified, grid prioritas 4 kandidat (2/4 selesai sebelum pagar waktu 60 menit; `best: layers=[54, 128, 64, 7], maxIter=200, solver="l-bfgs", blockSize=128`, dengan `partial_resampling` pada train untuk kondisi `imbalance`).
- Penyusunan `README.md` portofolio final (tanpa NIM), laporan akademik `.docx` lokal (NIM hanya dicantumkan di laporan lokal), slide presentasi 8 menit, dan paket `.zip` pengumpulan LMS.
