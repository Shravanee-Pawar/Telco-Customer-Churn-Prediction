import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data_validation import (
    EXPECTED_COLUMNS,
    inspect_dataset,
    load_dataset,
)


def make_frame(total_charges: list[str]) -> pd.DataFrame:
    row_count = len(total_charges)
    values = {
        "customerID": [f"customer-{index}" for index in range(row_count)],
        "gender": ["Female"] * row_count,
        "SeniorCitizen": [0] * row_count,
        "Partner": ["No"] * row_count,
        "Dependents": ["No"] * row_count,
        "tenure": [0] * row_count,
        "PhoneService": ["Yes"] * row_count,
        "MultipleLines": ["No"] * row_count,
        "InternetService": ["DSL"] * row_count,
        "OnlineSecurity": ["No"] * row_count,
        "OnlineBackup": ["No"] * row_count,
        "DeviceProtection": ["No"] * row_count,
        "TechSupport": ["No"] * row_count,
        "StreamingTV": ["No"] * row_count,
        "StreamingMovies": ["No"] * row_count,
        "Contract": ["Month-to-month"] * row_count,
        "PaperlessBilling": ["Yes"] * row_count,
        "PaymentMethod": ["Electronic check"] * row_count,
        "MonthlyCharges": [30.0] * row_count,
        "TotalCharges": total_charges,
        "Churn": ["No"] * row_count,
    }
    return pd.DataFrame(values, columns=EXPECTED_COLUMNS)


class DatasetValidationTests(unittest.TestCase):
    def test_inspection_reports_blanks_and_bad_numbers_without_mutating_frame(self):
        frame = make_frame([" ", "not-a-number", "30"])
        original = frame.copy(deep=True)

        report = inspect_dataset(frame)

        self.assertEqual(frame.to_dict(), original.to_dict())
        self.assertEqual(report.rows, 3)
        self.assertEqual(report.blank_strings, {"TotalCharges": 1})
        self.assertEqual(
            report.invalid_value_counts["TotalCharges nonnumeric (excluding blanks)"],
            1,
        )
        self.assertEqual(report.missing_values["TotalCharges"], 0)

    def test_inspection_flags_unexpected_categories_and_duplicate_rows(self):
        frame = make_frame(["30", "30"])
        frame.loc[1] = frame.loc[0]
        frame.loc[1, "gender"] = "Unknown"
        frame.loc[1, "customerID"] = frame.loc[0, "customerID"]

        report = inspect_dataset(frame)

        self.assertEqual(report.duplicate_rows, 0)
        self.assertEqual(report.unexpected_categories["gender"], ("Unknown",))

        frame.loc[1] = frame.loc[0]
        report = inspect_dataset(frame)
        self.assertEqual(report.duplicate_rows, 1)

    def test_loader_preserves_blank_cell_and_rejects_schema_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "dataset.csv"
            make_frame([""]).to_csv(csv_path, index=False)

            frame = load_dataset(csv_path)

            self.assertEqual(frame.loc[0, "TotalCharges"], "")

            bad_csv_path = Path(directory) / "bad.csv"
            pd.DataFrame({"wrong": [1]}).to_csv(bad_csv_path, index=False)
            with self.assertRaisesRegex(ValueError, "schema mismatch"):
                load_dataset(bad_csv_path)


if __name__ == "__main__":
    unittest.main()
