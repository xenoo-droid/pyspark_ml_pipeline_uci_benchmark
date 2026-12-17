# Utilitas sesi Spark, info lingkungan, lokasi dataset, dan baca tulis JSON

import json
import os
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

DATA_URL = "https://archive.ics.uci.edu/static/public/31/covertype.zip"
PYSPARK_SPEC = "pyspark>=3.5,<4"


# Baca total RAM sistem dalam satuan gigabyte
def read_total_ram_gb():
    try:
        import psutil

        return psutil.virtual_memory().total / 1024 ** 3
    except ImportError:
        pass
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return None


# Baca batas memori cgroup kontainer dalam satuan gigabyte
def read_cgroup_limit_gb():
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = Path(p).read_text().strip()
        except OSError:
            continue
        if raw.isdigit() and int(raw) < 1 << 50:
            return int(raw) / 1024 ** 3
    return None


# Hitung RAM tersedia dari nilai minimum sistem dan cgroup
def available_ram_gb():
    values = [v for v in (read_total_ram_gb(), read_cgroup_limit_gb()) if v]
    return min(values) if values else None


# Ambil baris pertama versi Java yang terpasang
def java_version_text():
    try:
        out = subprocess.run(["java", "-version"], capture_output=True, text=True)
    except OSError:
        return None
    text = (out.stderr or out.stdout).strip()
    return text.splitlines()[0] if text else None


# Bangun SparkSession lokal standar dengan konfigurasi memori dan partisi
def build_spark(app_name="covertype", mem_fraction=0.6, shuffle_partitions=None):
    from pyspark.sql import SparkSession

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    cores = os.cpu_count() or 2
    ram = available_ram_gb()
    builder = SparkSession.builder.master("local[*]").appName(app_name)
    if ram:
        builder = builder.config("spark.driver.memory", f"{max(1, int(ram * mem_fraction))}g")
    builder = builder.config("spark.sql.shuffle.partitions", str(shuffle_partitions or cores * 2))
    builder = builder.config("spark.driver.maxResultSize", "2g")
    builder = builder.config("spark.ui.enabled", "false")
    return builder.getOrCreate()


# Kumpulkan metadata lingkungan Python, Java, hardware, dan Spark
def env_info(spark=None):
    ram = available_ram_gb()
    info = {
        "python": sys.version.split()[0],
        "java": java_version_text(),
        "cores": os.cpu_count(),
        "ram_gb": round(ram, 1) if ram else None,
        "platform": "kaggle" if Path("/kaggle").exists() else sys.platform,
    }
    if spark is not None:
        conf = spark.sparkContext.getConf()
        info["spark_version"] = spark.version
        info["driver_memory"] = conf.get("spark.driver.memory", None)
        info["default_parallelism"] = spark.sparkContext.defaultParallelism
        info["shuffle_partitions"] = spark.conf.get("spark.sql.shuffle.partitions")
    return info


# Siapkan direktori kerja untuk file shared, hasil JSON, dan gambar
def resolve_dirs():
    base = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
    shared = base / "shared"
    results = base / "results"
    figures = results / "figures"
    for d in (shared, results, figures):
        d.mkdir(parents=True, exist_ok=True)
    return shared, results, figures


# Cari file dataset Covertype di Kaggle atau unduh cadangan dari UCI
def locate_covtype(search_roots=("/kaggle/input",), cache_dir=None):
    for root in search_roots:
        root_path = Path(root)
        if root_path.exists():
            for pattern in ("covtype.data", "covtype.data.gz"):
                hits = sorted(root_path.rglob(pattern))
                if hits:
                    return hits[0]
    cache = Path(cache_dir) if cache_dir else Path.cwd() / "data_cache"
    cache.mkdir(parents=True, exist_ok=True)
    existing = sorted(cache.rglob("covtype.data*"))
    if existing:
        return existing[0]
    zip_path = cache / "covertype.zip"
    urllib.request.urlretrieve(DATA_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(cache)
    found = sorted(cache.rglob("covtype.data*"))
    if not found:
        raise FileNotFoundError("covtype.data tidak ditemukan setelah unduh dari UCI")
    return found[0]


# Cari direktori shared yang berisi train.parquet, test.parquet, dan meta.json
def locate_shared_dir(search_roots=("/kaggle/input", "/kaggle/working")):
    candidates = [Path(r) for r in search_roots] + [Path.cwd() / "shared", Path.cwd()]
    for root_path in candidates:
        if not root_path.exists():
            continue
        for meta_path in sorted(root_path.rglob("meta.json")):
            parent = meta_path.parent
            if (parent / "train.parquet").exists() and (parent / "test.parquet").exists():
                return parent
    raise FileNotFoundError("direktori shared berisi train.parquet, test.parquet, dan meta.json tidak ditemukan")


# Simpan objek Python menjadi file JSON terformat
def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


# Muat objek Python dari file JSON
def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
