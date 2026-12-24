"""Reusable, validated inference for the fitted Telco churn pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Mapping

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PIPELINE_PATH = PROJECT_ROOT / "models" / "churn_pipeline.joblib"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"


NUMERIC_FEATURES = ("tenure", "MonthlyCharges", "TotalCharges")
CATEGORICAL_FEATURES = (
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
)
FEATURE_NAMES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

ALLOWED_CATEGORIES = {
    "gender": {"Female", "Male"},
    "SeniorCitizen": {0, 1, "0", "1"},
    "Partner": {"No", "Yes"},
    "Dependents": {"No", "Yes"},
    "PhoneService": {"No", "Yes"},
    "MultipleLines": {"No", "Yes", "No phone service"},
    "InternetService": {"DSL", "Fiber optic", "No"},
    "OnlineSecurity": {"No", "Yes", "No internet service"},
    "OnlineBackup": {"No", "Yes", "No internet service"},
    "DeviceProtection": {"No", "Yes", "No internet service"},
    "TechSupport": {"No", "Yes", "No internet service"},
    "StreamingTV": {"No", "Yes", "No internet service"},
    "StreamingMovies": {"No", "Yes", "No internet service"},
    "Contract": {"Month-to-month", "One year", "Two year"},
    "PaperlessBilling": {"No", "Yes"},
    "PaymentMethod": {
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    },
}


@dataclass(frozen=True)
class PredictionResult:
    churn_probability: float
    predicted_class: str
    risk_label: str
    threshold: float


class PredictionInputError(ValueError):
    """Raised when an inference record is missing or has invalid values."""


def load_pipeline(
    pipeline_path: str | Path = DEFAULT_PIPELINE_PATH,
):
    path = Path(pipeline_path)
    if not path.is_file():
        raise FileNotFoundError(f"Saved pipeline not found: {path}")
    return joblib.load(path)


def load_metadata(
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
) -> dict:
    path = Path(metadata_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model metadata not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _validate_numeric(
    name: str,
    value,
) -> float:
    if isinstance(value, bool):
        raise PredictionInputError(f"{name} must be numeric, not boolean.")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as error:
        raise PredictionInputError(f"{name} must be numeric.") from error
    if pd.isna(numeric) or not math.isfinite(numeric):
        raise PredictionInputError(f"{name} cannot be missing.")
    if numeric < 0:
        raise PredictionInputError(f"{name} cannot be negative.")
    return numeric


def validate_record(record: Mapping[str, object]) -> dict:
    if not isinstance(record, Mapping):
        raise PredictionInputError("record must be a mapping of field names to values.")

    missing = [name for name in FEATURE_NAMES if name not in record]
    if missing:
        raise PredictionInputError(
            f"Missing required fields: {', '.join(missing)}"
        )

    cleaned = {}
    cleaned["tenure"] = _validate_numeric("tenure", record["tenure"])
    cleaned["MonthlyCharges"] = _validate_numeric(
        "MonthlyCharges", record["MonthlyCharges"]
    )
    cleaned["TotalCharges"] = _validate_numeric(
        "TotalCharges", record["TotalCharges"]
    )

    for name in CATEGORICAL_FEATURES:
        value = record[name]
        if name == "SeniorCitizen":
            if isinstance(value, bool):
                raise PredictionInputError("SeniorCitizen must be 0 or 1.")
            try:
                value = int(value)
            except (TypeError, ValueError) as error:
                raise PredictionInputError(
                    "SeniorCitizen must be 0 or 1."
                ) from error
            if value not in (0, 1):
                raise PredictionInputError("SeniorCitizen must be 0 or 1.")
        elif value not in ALLOWED_CATEGORIES[name]:
            raise PredictionInputError(
                f"{name} contains unsupported category {value!r}. "
                f"Allowed: {sorted(ALLOWED_CATEGORIES[name])}"
            )
        cleaned[name] = value

    return {name: cleaned[name] for name in FEATURE_NAMES}


def predict_churn(
    record: Mapping[str, object],
    *,
    threshold: float | None = None,
    low_risk_label: str = "Low",
    medium_risk_label: str = "Medium",
    high_risk_label: str = "High",
    pipeline_path: str | Path = DEFAULT_PIPELINE_PATH,
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
) -> PredictionResult:
    """Predict one customer without exposing the customer identifier."""
    if threshold is not None and not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1.")

    metadata = load_metadata(metadata_path)
    selected_threshold = (
        float(metadata["selected_threshold"]) if threshold is None else float(threshold)
    )
    if not 0.0 <= selected_threshold <= 1.0:
        raise ValueError("selected threshold must be between 0 and 1.")

    validated = validate_record(record)
    frame = pd.DataFrame([validated], columns=FEATURE_NAMES)
    pipeline = load_pipeline(pipeline_path)
    probability = float(pipeline.predict_proba(frame)[0, 1])
    predicted_class = (
        metadata["target_mapping"]["positive_class"]
        if probability >= selected_threshold
        else metadata["target_mapping"]["negative_class"]
    )

    low_cutoff = float(metadata["risk_bands"]["low_upper_bound"])
    high_cutoff = float(metadata["risk_bands"]["high_lower_bound"])
    if low_cutoff < 0 or low_cutoff > 1:
        raise ValueError("low_upper_bound must be between 0 and 1.")
    if high_cutoff < low_cutoff or high_cutoff > 1:
        raise ValueError("high_lower_bound must be >= low_upper_bound and <= 1.")
    if probability < low_cutoff:
        risk_label = low_risk_label
    elif probability < high_cutoff:
        risk_label = medium_risk_label
    else:
        risk_label = high_risk_label

    return PredictionResult(
        churn_probability=probability,
        predicted_class=predicted_class,
        risk_label=risk_label,
        threshold=selected_threshold,
    )


def predict_churn_dict(record: Mapping[str, object], **kwargs) -> dict:
    """Convenience wrapper for callers that prefer a JSON/dict response."""
    return asdict(predict_churn(record, **kwargs))
