# Pembangun, validator konsistensi, dan I/O skema JSON hasil dan kalibrasi

from datetime import datetime, timezone

from common.metrics import compute_metrics_from_cm
from common.spark_env import load_json, save_json

SCHEMA_VERSION = 1


# Susun kamus hasil model sesuai kontrak skema bersama
def build_model_result(
    model,
    condition,
    owner,
    data_info,
    features_info,
    tuning_info,
    final_fit_info,
    cm_train,
    cm_test,
    env,
    interpret=None,
    class_names=None,
):
    return {
        "schema_version": SCHEMA_VERSION,
        "model": model,
        "condition": condition,
        "owner": owner,
        "data": data_info,
        "features": features_info,
        "tuning": tuning_info,
        "final_fit": final_fit_info,
        "confusion": {"train": cm_train, "test": cm_test},
        "metrics": {
            "train": compute_metrics_from_cm(cm_train, class_names=class_names),
            "test": compute_metrics_from_cm(cm_test, class_names=class_names),
        },
        "interpret": interpret,
        "env": env,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# Validasi kelengkapan field dan konsistensi metrik terhadap confusion matrix
def validate_model_result(result, n_classes=7, tol=1e-9):
    required = (
        "schema_version",
        "model",
        "condition",
        "owner",
        "data",
        "features",
        "tuning",
        "final_fit",
        "confusion",
        "metrics",
        "env",
    )
    missing = [k for k in required if k not in result]
    if missing:
        raise ValueError(f"field wajib hilang: {missing}")
    if result["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"schema_version tidak cocok: {result['schema_version']}")
    for split_name in ("train", "test"):
        cm = result["confusion"].get(split_name)
        if not isinstance(cm, list) or len(cm) != n_classes:
            raise ValueError(f"ukuran confusion {split_name} bukan {n_classes}x{n_classes}")
        for row in cm:
            if not isinstance(row, list) or len(row) != n_classes:
                raise ValueError(f"baris confusion {split_name} bukan panjang {n_classes}")
            if any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in row):
                raise ValueError(f"nilai confusion {split_name} harus integer non-negatif")
        stored = result["metrics"].get(split_name)
        if not isinstance(stored, dict):
            raise ValueError(f"metrics {split_name} harus berupa dict")
        recomputed = compute_metrics_from_cm(cm)
        for key in ("accuracy", "macro_f1", "weighted_f1", "balanced_accuracy"):
            if abs(float(stored[key]) - recomputed[key]) > tol:
                raise ValueError(f"selisih metrik {split_name}.{key}: {stored[key]} != {recomputed[key]}")
        stored_pc = stored.get("per_class", [])
        if len(stored_pc) != n_classes:
            raise ValueError(f"jumlah per_class {split_name} bukan {n_classes}")
        for s_item, r_item in zip(stored_pc, recomputed["per_class"]):
            if abs(float(s_item["f1"]) - r_item["f1"]) > tol:
                raise ValueError(
                    f"selisih f1 kelas {r_item['class_id']} pada {split_name}: {s_item['f1']} != {r_item['f1']}"
                )


# Validasi lalu simpan hasil model ke file JSON
def save_model_result(result, path, n_classes=7):
    validate_model_result(result, n_classes=n_classes)
    save_json(result, path)


# Muat hasil model dari file JSON lalu validasi konsistensinya
def load_model_result(path, n_classes=7):
    result = load_json(path)
    validate_model_result(result, n_classes=n_classes)
    return result


# Susun kamus hasil kalibrasi waktu sesuai skema bersama
def build_calibration_result(model, owner, env, size_runs, corner_runs):
    return {
        "schema_version": SCHEMA_VERSION,
        "model": model,
        "owner": owner,
        "env": env,
        "size_runs": size_runs,
        "corner_runs": corner_runs,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# Simpan hasil kalibrasi ke file JSON
def save_calibration_result(result, path):
    save_json(result, path)


# Muat hasil kalibrasi dari file JSON
def load_calibration_result(path):
    return load_json(path)
