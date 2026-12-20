# Automated contract tests for shared schema, metrics, results, notebooks, and privacy

import copy
import re
import sys
import unittest
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.metrics import compute_metrics_from_cm
from common.results_io import load_model_result, validate_model_result
from common.schema import BINARY_COLS, CLASS_NAMES, N_CLASSES, N_FEATURES, NUMERIC_COLS, parse_line
from common.spark_env import load_json
from tools.build_notebooks import HELPERS, helper_cell, parse_source


# Verify schema invariants, metric calculations, saved Kaggle results, notebooks, and privacy
class PipelineContractTests(unittest.TestCase):
    # Check dataset schema constants and CSV row parser behavior
    def test_schema_constants_and_csv_parser(self):
        self.assertEqual(N_FEATURES, 54)
        self.assertEqual(len(NUMERIC_COLS), 10)
        self.assertEqual(len(BINARY_COLS), 44)
        self.assertEqual(N_CLASSES, 7)
        self.assertEqual(len(CLASS_NAMES), 7)
        sample_line = ",".join(str(i) for i in range(55))
        parsed = parse_line(sample_line)
        self.assertIsInstance(parsed, tuple)
        self.assertEqual(len(parsed), 55)
        self.assertEqual(parsed[0], 0)
        self.assertEqual(parsed[-1], 54)

    # Check centralized confusion matrix metrics and zero-division guards
    def test_metrics_computation_and_zero_division_guard(self):
        cm = [
            [8, 2, 0],
            [1, 5, 0],
            [2, 2, 0],
        ]
        metrics = compute_metrics_from_cm(cm, class_names=["A", "B", "C"])
        self.assertEqual(metrics["total"], 20)
        self.assertAlmostEqual(metrics["accuracy"], 13 / 20, places=9)
        pc = metrics["per_class"]
        self.assertEqual(pc[2]["precision"], 0.0)
        self.assertEqual(pc[2]["recall"], 0.0)
        self.assertEqual(pc[2]["f1"], 0.0)
        expected_f1_a = 2 * (8 / 11) * (8 / 10) / ((8 / 11) + (8 / 10))
        expected_f1_b = 2 * (5 / 9) * (5 / 6) / ((5 / 9) + (5 / 6))
        expected_macro = (expected_f1_a + expected_f1_b) / 3
        expected_weighted = (expected_f1_a * 10 + expected_f1_b * 6) / 20
        expected_bal_acc = ((8 / 10) + (5 / 6) + 0.0) / 3
        self.assertAlmostEqual(metrics["macro_f1"], expected_macro, places=9)
        self.assertAlmostEqual(metrics["weighted_f1"], expected_weighted, places=9)
        self.assertAlmostEqual(metrics["balanced_accuracy"], expected_bal_acc, places=9)

    # Ensure tampered stored metrics fail confusion matrix cross-validation
    def test_tamper_evident_model_result_validation(self):
        original = load_json(ROOT / "results" / "01_LR" / "lr_baseline.json")
        tampered = copy.deepcopy(original)
        tampered["metrics"]["test"]["macro_f1"] += 1e-4
        with self.assertRaises(ValueError):
            validate_model_result(tampered, n_classes=N_CLASSES)

    # Validate all six Kaggle model JSON artifacts share identical splits and runtime
    def test_all_six_kaggle_model_jsons_and_split_parity(self):
        shared_meta = load_json(ROOT / "results" / "00_shared" / "shared_meta.json")
        expected_train = [int(shared_meta["class_counts_train"][str(i)]) for i in range(N_CLASSES)]
        expected_test = [int(shared_meta["class_counts_test"][str(i)]) for i in range(N_CLASSES)]
        self.assertEqual(sum(expected_train), 464815)
        self.assertEqual(sum(expected_test), 116197)

        model_paths = [
            "results/01_LR/lr_baseline.json",
            "results/01_LR/lr_imbalance.json",
            "results/02_RF/rf_baseline.json",
            "results/02_RF/rf_imbalance.json",
            "results/03_MLP/mlp_baseline.json",
            "results/03_MLP/mlp_imbalance.json",
        ]
        for rel_path in model_paths:
            res = load_model_result(ROOT / rel_path, n_classes=N_CLASSES)
            train_sums = [sum(row) for row in res["confusion"]["train"]]
            test_sums = [sum(row) for row in res["confusion"]["test"]]
            self.assertEqual(train_sums, expected_train, rel_path)
            self.assertEqual(test_sums, expected_test, rel_path)
            self.assertEqual(res["env"].get("platform"), "kaggle", rel_path)
            self.assertEqual(res["env"].get("spark_version"), "4.0.4", rel_path)

    # Confirm built notebooks stay synchronized with sources and contain zero error outputs
    def test_notebooks_match_sources_and_have_zero_errors(self):
        for name in ("00_shared", "01_LR", "02_RF", "03_MLP", "04_comparison"):
            src_text = (ROOT / "notebooks_src" / f"{name}.py").read_text(encoding="utf-8")
            src_code = [body for kind, body in parse_source(src_text) if kind == "code"]
            nb = nbformat.read(ROOT / "notebooks" / f"{name}.ipynb", as_version=4)
            nb_code = [cell.source for cell in nb.cells if cell.cell_type == "code"]
            self.assertGreater(len(nb_code), 1, name)
            self.assertEqual(nb_code[0], helper_cell(HELPERS[name]), f"helper mismatch in {name}")
            self.assertEqual(nb_code[1:], src_code, f"body mismatch in {name}")
            errors = [
                out
                for cell in nb.cells
                if cell.cell_type == "code"
                for out in cell.get("outputs", [])
                if out.get("output_type") == "error"
            ]
            self.assertEqual(errors, [], f"error outputs found in {name}")

    # Confirm zero student ID patterns leak into public repository files
    def test_zero_student_id_leakage_in_repo(self):
        pattern = re.compile(r"\b1081025\d{5}\b")
        allowed_suffixes = {".md", ".py", ".ipynb", ".json", ".jsonl", ".csv", ".yml", ".yaml", ".txt"}
        skipped_dirs = {".git", "__pycache__", "shared"}
        hits = []
        for path in ROOT.rglob("*"):
            if any(part in skipped_dirs for part in path.parts):
                continue
            if path.is_file() and path.suffix.lower() in allowed_suffixes:
                text = path.read_text(encoding="utf-8", errors="ignore")
                for match in pattern.finditer(text):
                    hits.append(f"{path.relative_to(ROOT)}:{match.group(0)}")
        self.assertEqual(hits, [], f"student ID leak detected: {hits}")


if __name__ == "__main__":
    unittest.main()
