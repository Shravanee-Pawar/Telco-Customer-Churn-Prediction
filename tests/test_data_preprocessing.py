import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data_preprocessing import (
    clean_dataframe,
    clean_dataset_file,
)


class DataPreprocessingTests(unittest.TestCase):
    def test_numeric_blanks_and_known_labels_are_cleaned_without_losing_target(self):
        frame = pd.DataFrame(
            {
                "customerID": ["a", "b", "b"],
                "gender": ["Female", " Male ", "Unknown"],
                "tenure": ["0", "2", "3"],
                "MonthlyCharges": ["30.0", "45.0", "50.0"],
                "TotalCharges": [" ", "12.5", "20.0"],
                "Churn": ["No", "Yes", " No "],
            }
        )
        original = frame.copy(deep=True)

        result = clean_dataframe(frame)

        self.assertEqual(len(result.data), 3)
        self.assertEqual(result.data["TotalCharges"].isna().sum(), 1)
        self.assertEqual(result.data["gender"].tolist(), ["Female", "Male", "Unknown"])
        self.assertEqual(result.data["Churn"].tolist(), ["No", "Yes", " No "])
        self.assertEqual(result.summary.duplicate_identifiers_before, 1)
        self.assertEqual(result.summary.blank_strings_before, {"TotalCharges": 1})
        self.assertEqual(result.summary.blank_values_converted_to_missing, {"TotalCharges": 1})
        self.assertEqual(result.summary.categorical_whitespace_normalized, {"gender": 1})
        self.assertEqual(
            result.summary.unexpected_categories,
            {"Churn": (" No ",), "gender": ("Unknown",)},
        )
        self.assertEqual(frame.to_dict(), original.to_dict())

    def test_non_numeric_value_in_known_numeric_column_fails_clearly(self):
        frame = pd.DataFrame({"TotalCharges": ["12.5", "unknown"]})

        with self.assertRaisesRegex(ValueError, "TotalCharges.*nonnumeric"):
            clean_dataframe(frame)

    def test_optional_identifier_and_total_charges_columns(self):
        frame = pd.DataFrame({"tenure": ["1"], "numeric_feature": ["3.5"]})

        result = clean_dataframe(frame)

        self.assertIsNone(result.summary.identifier_column)
        self.assertIsNone(result.summary.duplicate_identifiers_before)
        self.assertFalse(result.summary.target_preserved)
        self.assertEqual(result.data.loc[0, "tenure"], 1)
        self.assertEqual(result.data.loc[0, "numeric_feature"], 3.5)

    def test_file_processing_preserves_source_and_writes_csv_and_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "raw.csv"
            output = root / "processed" / "cleaned_telco.csv"
            report = root / "reports" / "data_cleaning.md"
            pd.DataFrame(
                {
                    "customerID": ["a"],
                    "TotalCharges": [" "],
                    "Churn": ["No"],
                }
            ).to_csv(source, index=False)
            original_bytes = source.read_bytes()

            summary = clean_dataset_file(source, output, report)

            self.assertEqual(source.read_bytes(), original_bytes)
            self.assertTrue(output.is_file())
            self.assertTrue(report.is_file())
            self.assertEqual(summary.rows_before, summary.rows_after)
            self.assertIn("Churn", pd.read_csv(output).columns)
            self.assertIn("not imputed", report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
