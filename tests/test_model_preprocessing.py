import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.model_preprocessing import (
    identify_model_columns,
    prepare_model_data,
    save_model_data,
)


def make_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customerID": [f"id-{index}" for index in range(100)],
            "gender": ["Female", "Male"] * 50,
            "SeniorCitizen": [0, 1] * 50,
            "tenure": np.arange(100),
            "MonthlyCharges": np.linspace(20, 100, 100),
            "TotalCharges": [np.nan if index == 0 else float(index * 20) for index in range(100)],
            "Contract": ["Month-to-month", "One year", "Two year"] * 33 + ["Month-to-month"],
            "Churn": ["No"] * 73 + ["Yes"] * 27,
        }
    )


class ModelPreprocessingTests(unittest.TestCase):
    def test_target_positive_class_and_feature_exclusions(self):
        frame = make_frame()
        feature_columns, numerical, categorical = identify_model_columns(frame)

        self.assertNotIn("Churn", feature_columns)
        self.assertNotIn("customerID", feature_columns)
        self.assertIn("tenure", numerical)
        self.assertIn("Contract", categorical)
        self.assertIn("SeniorCitizen", categorical)

    def test_split_is_stratified_reproducible_and_leakage_safe(self):
        frame = make_frame()
        first = prepare_model_data(frame)
        second = prepare_model_data(frame)

        self.assertEqual(len(first.X_train), 80)
        self.assertEqual(len(first.X_test), 20)
        self.assertEqual(first.positive_class, "1 = Yes")
        self.assertEqual(set(first.y_train.unique()), {0, 1})
        self.assertEqual(set(first.y_test.unique()), {0, 1})
        self.assertEqual(first.train_counts["1=Yes"], 22)
        self.assertEqual(first.test_counts["1=Yes"], 5)
        self.assertNotIn("Churn", first.X_train.columns)
        self.assertNotIn("customerID", first.X_train.columns)
        self.assertTrue(first.X_train.equals(second.X_train))
        self.assertTrue(first.X_test.equals(second.X_test))
        self.assertTrue(np.isfinite(first.X_train.to_numpy()).all())
        self.assertTrue(np.isfinite(first.X_test.to_numpy()).all())
        self.assertTrue(first.recommend_class_weight)

    def test_split_and_transformer_are_saved(self):
        result = prepare_model_data(make_frame())

        with tempfile.TemporaryDirectory() as directory:
            output = save_model_data(result, directory)
            self.assertTrue((output / "X_train.csv").is_file())
            self.assertTrue((output / "X_test.csv").is_file())
            self.assertTrue((output / "y_train.csv").is_file())
            self.assertTrue((output / "y_test.csv").is_file())
            self.assertTrue((output / "preprocessing_pipeline.joblib").is_file())

            X_train = pd.read_csv(output / "X_train.csv")
            y_train = pd.read_csv(output / "y_train.csv")
            self.assertEqual(len(X_train), len(y_train))
            self.assertNotIn("Churn", X_train.columns)
            self.assertNotIn("customerID", X_train.columns)

    def test_missing_target_is_rejected(self):
        frame = make_frame()
        frame.loc[0, "Churn"] = np.nan
        with self.assertRaisesRegex(ValueError, "Target has missing"):
            prepare_model_data(frame)


if __name__ == "__main__":
    unittest.main()
