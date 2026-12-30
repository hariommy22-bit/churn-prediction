import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from churn.cli import main
from churn.data import generate_rows, read_csv, write_csv
from churn.features import FEATURE_NAMES, build_dataset, encode
from churn.model import ChurnModel, evaluate, roc_auc, train_test_split


class DataTest(unittest.TestCase):
    def test_generate_is_deterministic_and_labelled(self):
        rows = generate_rows(200, seed=3)
        self.assertEqual(rows, generate_rows(200, seed=3))
        self.assertEqual(len(rows), 200)
        self.assertEqual(set(rows[0]), {"customer_id", "tenure_months", "monthly_charges", "support_calls",
                                        "late_payments", "has_online_security", "contract_type", "churn"})
        self.assertTrue(all(row["churn"] in (0, 1) for row in rows))

    def test_csv_roundtrip_and_encoding(self):
        rows = generate_rows(50, seed=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.csv"
            write_csv(rows, path)
            loaded = read_csv(path)
        self.assertEqual(loaded, rows)
        encoded = encode(rows[0])
        self.assertEqual(len(encoded), len(FEATURE_NAMES))
        self.assertEqual(sum(encoded[-3:]), 1.0)


class MetricTest(unittest.TestCase):
    def test_roc_auc(self):
        self.assertEqual(roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertEqual(roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]), 0.0)
        self.assertAlmostEqual(roc_auc([0, 1], [0.5, 0.5]), 0.5)

    def test_evaluate(self):
        metrics = evaluate([1, 1, 0, 0, 1], [0.9, 0.4, 0.2, 0.6, 0.8], threshold=0.5)
        self.assertAlmostEqual(metrics["accuracy"], 0.6)
        self.assertAlmostEqual(metrics["precision"], 2 / 3)
        self.assertAlmostEqual(metrics["recall"], 2 / 3)
        self.assertEqual(metrics["confusion"], {"tn": 1, "fp": 1, "fn": 1, "tp": 2})


class ModelTest(unittest.TestCase):
    def test_learns_signal(self):
        rows = generate_rows(900, seed=7)
        X, y = build_dataset(rows)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, seed=1)
        model = ChurnModel(epochs=400).fit(X_train, y_train)
        metrics = evaluate(y_test, model.predict_proba(X_test))
        self.assertGreater(metrics["roc_auc"], 0.72)
        self.assertGreater(metrics["accuracy"], 0.62)

    def test_save_and_load_keeps_predictions(self):
        rows = generate_rows(300, seed=5)
        X, y = build_dataset(rows)
        model = ChurnModel(epochs=100).fit(X, y)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            model.save(path)
            loaded = ChurnModel.load(path)
        self.assertEqual(model.predict_proba(X[:10]), loaded.predict_proba(X[:10]))
        importance = model.feature_importance()
        self.assertEqual(len(importance), len(FEATURE_NAMES))


class CliTest(unittest.TestCase):
    def test_generate_train_predict(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = tmp / "customers.csv"
            model_path = tmp / "model.json"
            report = tmp / "metrics.md"
            output = tmp / "predictions.csv"
            self.assertEqual(main(["generate", "--rows", "400", "--out", str(data)]), 0)
            self.assertEqual(main(["train", "--data", str(data), "--model", str(model_path),
                                   "--report", str(report), "--epochs", "150"]), 0)
            self.assertTrue(model_path.exists())
            self.assertIn("roc_auc", report.read_text(encoding="utf-8"))
            self.assertEqual(main(["predict", "--model", str(model_path), "--input", str(data),
                                   "--output", str(output)]), 0)
            scored = read_csv(output)
            self.assertEqual(len(scored), 400)
            self.assertIn("churn_probability", scored[0])
            self.assertTrue(all(int(row["churn_prediction"]) in (0, 1) for row in scored))

    def test_missing_model_file(self):
        self.assertEqual(main(["predict", "--model", "nope.json", "--input", "nope.csv"]), 2)


if __name__ == "__main__":
    unittest.main()
