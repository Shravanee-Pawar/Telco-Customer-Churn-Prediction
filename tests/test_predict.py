import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import joblib

from src.predict import (
    PredictionInputError,
    predict_churn,
    predict_churn_dict,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURE_COLUMNS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]


def held_out_records(count: int = 5):
    frame = pd.read_csv(
        PROJECT_ROOT / "data" / "processed" / "cleaned_telco.csv"
    )
    y = frame["Churn"].map({"No": 0, "Yes": 1})
    from sklearn.model_selection import train_test_split

    _, test_frame = train_test_split(
        frame,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )
    return test_frame.head(count)


class PredictionTests(unittest.TestCase):
    def test_prediction_with_three_held_out_records(self):
        test_frame = held_out_records(3)

        for _, row in test_frame.iterrows():
            record = {column: row[column] for column in FEATURE_COLUMNS}
            result = predict_churn(record)

            self.assertGreaterEqual(result.churn_probability, 0.0)
            self.assertLessEqual(result.churn_probability, 1.0)
            self.assertIn(result.predicted_class, {"No", "Yes"})
            self.assertIn(result.risk_label, {"Low", "Medium", "High"})

    def test_custom_risk_labels_and_override_threshold(self):
        row = held_out_records(1).iloc[0]
        record = {column: row[column] for column in FEATURE_COLUMNS}
        result = predict_churn_dict(
            record,
            low_risk_label="minimal",
            medium_risk_label="monitor",
            high_risk_label="urgent",
            threshold=0.5,
        )

        self.assertIn(
            result["risk_label"],
            {"minimal", "monitor", "urgent"},
        )
        self.assertEqual(result["threshold"], 0.5)

    def test_missing_and_invalid_fields_are_rejected(self):
        row = held_out_records(1).iloc[0]
        record = {column: row[column] for column in FEATURE_COLUMNS}
        record.pop("tenure")
        with self.assertRaises(PredictionInputError):
            predict_churn(record)

        record["tenure"] = -1
        record["gender"] = "Unknown"
        with self.assertRaises(PredictionInputError):
            predict_churn(record)

        row = held_out_records(1).iloc[0]
        record = {column: row[column] for column in FEATURE_COLUMNS}
        record["tenure"] = float("inf")
        with self.assertRaises(PredictionInputError):
            predict_churn(record)

        record["tenure"] = 12
        record["SeniorCitizen"] = True
        with self.assertRaises(PredictionInputError):
            predict_churn(record)

    def test_saved_pipeline_loads_in_fresh_python_process(self):
        code = (
            "import joblib, pandas as pd; "
            "from pathlib import Path; "
            "p=Path(r'models/churn_pipeline.joblib'); "
            "m=joblib.load(p); "
            "assert hasattr(m, 'predict_proba'); "
            "print(type(m).__name__)"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("Pipeline", completed.stdout)


if __name__ == "__main__":
    unittest.main()
