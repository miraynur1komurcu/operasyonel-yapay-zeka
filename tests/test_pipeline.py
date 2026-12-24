"""Veri doğrulama ve eğitim hattı için birim testleri."""

import unittest

from src.data_loader import load_dataset
from src.evaluate import evaluate_classification, evaluate_regression
from src.train import build_models


class TestOperasyonelPipeline(unittest.TestCase):
    def test_datasets_load_without_missing_values(self):
        expected_shapes = {
            "restaurant_tip": [244, 7],
            "firm_investment": [220, 3],
            "school_achievement": [303, 9],
        }
        for name, shape in expected_shapes.items():
            X, y, meta = load_dataset(name)
            self.assertEqual(meta["shape"], shape)
            self.assertEqual(meta["missing_values"], 0)
            self.assertEqual(len(X), len(y))

    def test_restaurant_tip_scores(self):
        X, y, _ = load_dataset("restaurant_tip")
        df, artifacts = evaluate_classification(build_models()["restaurant_tip"], X, y)
        self.assertEqual(len(df), 3)
        self.assertGreaterEqual(float(df["Accuracy"].max()), 0.55)
        self.assertEqual(artifacts["confusion_matrix"].shape, (2, 2))

    def test_firm_investment_scores(self):
        X, y, _ = load_dataset("firm_investment")
        df, _ = evaluate_regression(build_models()["firm_investment"], X, y)
        self.assertEqual(len(df), 3)
        self.assertGreater(float(df["R2"].max()), 0.90)

    def test_school_achievement_scores(self):
        X, y, _ = load_dataset("school_achievement")
        df, _ = evaluate_classification(build_models()["school_achievement"], X, y)
        self.assertEqual(len(df), 3)
        self.assertGreaterEqual(float(df["Accuracy"].max()), 0.85)


if __name__ == "__main__":
    unittest.main()
