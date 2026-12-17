# Utilitas confusion matrix, perhitungan metrik terpusat, dan evaluator macro F1


# Agregasi prediksi Spark menjadi confusion matrix 2D ukuran n_classes x n_classes
def confusion_matrix_from_df(pred_df, label_col="label", prediction_col="prediction", n_classes=7):
    cm = [[0 for _ in range(n_classes)] for _ in range(n_classes)]
    rows = pred_df.groupBy(label_col, prediction_col).count().collect()
    for row in rows:
        t = int(row[label_col])
        p = int(row[prediction_col])
        if 0 <= t < n_classes and 0 <= p < n_classes:
            cm[t][p] += int(row["count"])
    return cm


# Hitung metrik klasifikasi multikelas dari confusion matrix mentah
def compute_metrics_from_cm(cm, class_names=None):
    n_classes = len(cm)
    total = sum(sum(row) for row in cm)
    correct = sum(cm[i][i] for i in range(n_classes))
    per_class = []
    for i in range(n_classes):
        tp = cm[i][i]
        fn = sum(cm[i][j] for j in range(n_classes) if j != i)
        fp = sum(cm[j][i] for j in range(n_classes) if j != i)
        support = tp + fn
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / support if support > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        per_class.append(
            {
                "class_id": i,
                "class_name": class_names[i] if class_names and i < len(class_names) else str(i),
                "support": int(support),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
            }
        )
    accuracy = correct / total if total > 0 else 0.0
    macro_f1 = sum(item["f1"] for item in per_class) / n_classes if n_classes > 0 else 0.0
    weighted_f1 = sum(item["f1"] * item["support"] for item in per_class) / total if total > 0 else 0.0
    balanced_accuracy = sum(item["recall"] for item in per_class) / n_classes if n_classes > 0 else 0.0
    return {
        "total": int(total),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "balanced_accuracy": float(balanced_accuracy),
        "per_class": per_class,
    }


# Bangun instance evaluator macro F1 custom yang kompatibel dengan CrossValidator
def make_macro_f1_evaluator(label_col="label", prediction_col="prediction", n_classes=7):
    from pyspark.ml.evaluation import Evaluator
    from pyspark.ml.param.shared import HasLabelCol, HasPredictionCol

    # Evaluator custom PySpark untuk metrik macro F1 multikelas
    class MacroF1Evaluator(Evaluator, HasLabelCol, HasPredictionCol):
        # Inisialisasi kolom label, kolom prediksi, dan jumlah kelas
        def __init__(self, labelCol="label", predictionCol="prediction", nClasses=7):
            super(MacroF1Evaluator, self).__init__()
            self._n_classes = int(nClasses)
            self._set(labelCol=labelCol, predictionCol=predictionCol)

        # Hitung skor macro F1 dari DataFrame prediksi
        def _evaluate(self, dataset):
            cm = confusion_matrix_from_df(
                dataset,
                label_col=self.getLabelCol(),
                prediction_col=self.getPredictionCol(),
                n_classes=self._n_classes,
            )
            return compute_metrics_from_cm(cm)["macro_f1"]

        # Nyatakan bahwa nilai macro F1 yang lebih besar lebih baik
        def isLargerBetter(self):
            return True

        # Kembalikan nama metrik evaluator
        def getMetricName(self):
            return "macro_f1"

        # Gandakan evaluator beserta parameter untuk CrossValidator
        def copy(self, extra=None):
            if extra is None:
                extra = {}
            new_eval = MacroF1Evaluator(
                labelCol=self.getLabelCol(),
                predictionCol=self.getPredictionCol(),
                nClasses=self._n_classes,
            )
            return self._copyValues(new_eval, extra)

    return MacroF1Evaluator(labelCol=label_col, predictionCol=prediction_col, nClasses=n_classes)
