import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.model_preparation import (
    load_cleaned_dataset,
    prepare_train_test_split,
    save_prepared_split,
)


def make_frame() -> pd.DataFrame:
    rows = 30
    return pd.DataFrame(
        {
            "customerID": [f"id-{index}" for index in range(rows)],
            "gender": ["Female", "Male"] * (rows // 2),
            "SeniorCitizen": [0, 1, 0] * (rows // 3),
            "tenure": np.arange(rows),
            "TotalCharges": [float(index) if index % 4 else np.nan for index in range(rows)],
            "Churn": ["No", "Yes"] * (rows // 2),
        }
    )


class ModelPreparationTests(unittest.TestCase):
    def test_split_is_deterministic_stratified_and_leakage_safe(self):
        frame = make_frame()

        first = prepare_train_test_split(frame, test_size=0.2, random_state=17)
        second = prepare_train_test_split(frame, test_size=0.2, random_state=17)

        self.assertEqual(len(first.X_train), 24)
        self.assertEqual(len(first.X_test), 6)
        self.assertEqual(first.summary.train_target_counts, {"No": 12, "Yes": 12})
        self.assertEqual(first.summary.test_target_counts, {"No": 3, "Yes": 3})
        self.assertNotIn("Churn", first.X_train.columns)
        self.assertNotIn("customerID", first.X_train.columns)
        self.assertEqual(first.y_train.tolist(), second.y_train.tolist())
        self.assertTrue(first.X_train.equals(second.X_train))
        self.assertTrue(np.isfinite(first.X_train.to_numpy()).all())
        self.assertTrue(np.isfinite(first.X_test.to_numpy()).all())
        self.assertEqual(first.summary.missing_train_before_imputation, {"TotalCharges": 7})
        self.assertEqual(first.summary.missing_test_before_imputation, {"TotalCharges": 1})

        train_id_set = set(first.train_customer_ids)
        raw_train = frame[frame["customerID"].isin(train_id_set)]
        expected_train_median = raw_train["TotalCharges"].median()
        numeric_imputer = first.preprocessor.named_transformers_["numeric"].named_steps[
            "imputer"
        ]
        self.assertEqual(
            first.summary.numeric_imputation_values["TotalCharges"],
            expected_train_median,
        )
        self.assertEqual(
            numeric_imputer.statistics_[
                first.summary.numeric_features.index("TotalCharges")
            ],
            expected_train_median,
        )

    def test_saves_separate_targets_ids_and_preprocessor(self):
        prepared = prepare_train_test_split(make_frame())

        with tempfile.TemporaryDirectory() as directory:
            output_dir = save_prepared_split(prepared, directory)

            expected_files = {
                "X_train.csv",
                "X_test.csv",
                "y_train.csv",
                "y_test.csv",
                "train_customer_ids.csv",
                "test_customer_ids.csv",
                "preprocessor.joblib",
                "preparation_summary.json",
            }
            self.assertEqual(
                {path.name for path in Path(output_dir).iterdir()},
                expected_files,
            )
            X_train = pd.read_csv(Path(output_dir) / "X_train.csv")
            y_train = pd.read_csv(Path(output_dir) / "y_train.csv")
            self.assertNotIn("Churn", X_train.columns)
            self.assertNotIn("customerID", X_train.columns)
            self.assertEqual(len(X_train), len(y_train))

    def test_rejects_missing_target_or_missing_labels(self):
        with self.assertRaisesRegex(ValueError, "Target column.*missing"):
            prepare_train_test_split(pd.DataFrame({"feature": [1, 2]}))

        frame = make_frame()
        frame.loc[0, "Churn"] = pd.NA
        with self.assertRaisesRegex(ValueError, "contains missing labels"):
            prepare_train_test_split(frame)

    def test_loader_reports_missing_input(self):
        with self.assertRaises(FileNotFoundError):
            load_cleaned_dataset("no-such-cleaned-file.csv")


if __name__ == "__main__":
    unittest.main()
