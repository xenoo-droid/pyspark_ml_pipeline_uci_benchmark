# Utilitas tuning CrossValidator per kandidat dengan log JSONL dan pagar waktu

import json
import time
from datetime import datetime, timezone
from pathlib import Path


# Muat seluruh catatan kandidat dari file log JSONL
def load_jsonl(path):
    p = Path(path)
    if not p.exists():
        return []
    records = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# Tambahkan satu catatan hasil kandidat ke file log JSONL
def append_jsonl(record, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


# Terapkan kamus hyperparameter ke salinan stage estimator PySpark
def apply_stage_params(stage, params):
    param_map = {stage.getParam(name): val for name, val in params.items()}
    return stage.copy(param_map)


# Jalankan CrossValidator satu kandidat per iterasi dengan checkpoint dan batas waktu
def run_cv_with_budget(
    pipeline,
    model_stage,
    train_sub,
    candidates,
    evaluator,
    log_path,
    k,
    subsample_frac,
    fold_col="fold",
    parallelism=2,
    seed=42,
    budget_seconds=None,
    safety_factor=1.5,
):
    from pyspark.ml.tuning import CrossValidator

    records = load_jsonl(log_path)
    done_by_key = {r["key"]: r for r in records}
    start_ts = time.monotonic()
    max_elapsed = max((r["fit_seconds"] for r in records), default=0.0)
    stopped_early = False
    for spec in candidates:
        key = json.dumps(spec, sort_keys=True)
        if key in done_by_key:
            continue
        if budget_seconds is not None and max_elapsed > 0:
            remaining = budget_seconds - (time.monotonic() - start_ts)
            if remaining < safety_factor * max_elapsed:
                stopped_early = True
                break
        param_map = {model_stage.getParam(name): val for name, val in spec.items()}
        t0 = time.monotonic()
        cv = CrossValidator(
            estimator=pipeline,
            estimatorParamMaps=[param_map],
            evaluator=evaluator,
            numFolds=k,
            foldCol=fold_col,
            parallelism=parallelism,
            seed=seed,
        )
        cv_model = cv.fit(train_sub)
        fit_seconds = round(time.monotonic() - t0, 3)
        std_list = getattr(cv_model, "avgMetricsStd", None)
        record = {
            "key": key,
            "params": spec,
            "cv_score": float(cv_model.avgMetrics[0]),
            "cv_std": float(std_list[0]) if std_list else None,
            "fit_seconds": float(fit_seconds),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        append_jsonl(record, log_path)
        records.append(record)
        done_by_key[key] = record
        if fit_seconds > max_elapsed:
            max_elapsed = fit_seconds
    if not records:
        raise RuntimeError("tidak ada kandidat yang selesai dijalankan")
    best = max(records, key=lambda r: r["cv_score"])
    return {
        "metric": evaluator.getMetricName() if hasattr(evaluator, "getMetricName") else "macro_f1",
        "k": int(k),
        "subsample_frac": float(subsample_frac),
        "fold_col": fold_col,
        "n_candidates": len(candidates),
        "n_completed": len(records),
        "stopped_early": stopped_early,
        "best_params": best["params"],
        "best_cv_score": float(best["cv_score"]),
        "candidates": [
            {
                "params": r["params"],
                "cv_score": float(r["cv_score"]),
                "cv_std": r.get("cv_std"),
                "fit_seconds": float(r["fit_seconds"]),
            }
            for r in records
        ],
    }
