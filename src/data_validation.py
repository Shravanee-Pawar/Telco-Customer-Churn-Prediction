"""Read-only loading and inspection for the IBM Telco churn dataset."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED_COLUMNS = (
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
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
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
)

DEFAULT_DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "raw"
    / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

EXPECTED_CATEGORIES = {
    "gender": frozenset({"Female", "Male"}),
    "Partner": frozenset({"No", "Yes"}),
    "Dependents": frozenset({"No", "Yes"}),
    "PhoneService": frozenset({"No", "Yes"}),
    "MultipleLines": frozenset({"No", "Yes", "No phone service"}),
    "InternetService": frozenset({"DSL", "Fiber optic", "No"}),
    "OnlineSecurity": frozenset({"No", "Yes", "No internet service"}),
    "OnlineBackup": frozenset({"No", "Yes", "No internet service"}),
    "DeviceProtection": frozenset({"No", "Yes", "No internet service"}),
    "TechSupport": frozenset({"No", "Yes", "No internet service"}),
    "StreamingTV": frozenset({"No", "Yes", "No internet service"}),
    "StreamingMovies": frozenset({"No", "Yes", "No internet service"}),
    "Contract": frozenset({"Month-to-month", "One year", "Two year"}),
    "PaperlessBilling": frozenset({"No", "Yes"}),
    "PaymentMethod": frozenset(
        {
            "Bank transfer (automatic)",
            "Credit card (automatic)",
            "Electronic check",
            "Mailed check",
        }
    ),
    "Churn": frozenset({"No", "Yes"}),
}


@dataclass(frozen=True)
class DatasetReport:
    rows: int
    columns: int
    dtypes: dict[str, str]
    missing_values: dict[str, int]
    blank_strings: dict[str, int]
    duplicate_rows: int
    numerical_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    unexpected_categories: dict[str, tuple[str, ...]]
    invalid_value_counts: dict[str, int]
    target_counts: dict[str, int]


def _validate_columns(columns: pd.Index) -> None:
    actual = set(columns)
    expected = set(EXPECTED_COLUMNS)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        raise ValueError(
            f"Dataset schema mismatch. Missing columns: {missing}; "
            f"unexpected columns: {unexpected}"
        )


def load_dataset(csv_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load CSV values without editing the source or normalizing blank cells."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    frame = pd.read_csv(path, keep_default_na=False)
    _validate_columns(frame.columns)
    return frame


def inspect_dataset(frame: pd.DataFrame) -> DatasetReport:
    """Summarize schema and common quality issues without changing ``frame``."""
    _validate_columns(frame.columns)

    text_columns = frame.select_dtypes(
        include=["object", "string", "category"]
    ).columns
    blank_strings: dict[str, int] = {}
    for column in text_columns:
        blank_count = int(
            frame[column]
            .dropna()
            .map(lambda value: isinstance(value, str) and not value.strip())
            .sum()
        )
        if blank_count:
            blank_strings[column] = blank_count

    total_charges_text = frame["TotalCharges"].astype("string")
    total_charges_blank = total_charges_text.str.strip().eq("").fillna(False)
    parsed_total_charges = pd.to_numeric(
        total_charges_text.mask(total_charges_blank), errors="coerce"
    )
    invalid_total_charges = (
        total_charges_text.notna()
        & ~total_charges_blank
        & parsed_total_charges.isna()
    )

    unexpected_categories: dict[str, tuple[str, ...]] = {}
    for column, expected_values in EXPECTED_CATEGORIES.items():
        observed_values = set(frame[column].dropna().astype(str))
        unexpected = sorted(observed_values - expected_values)
        if unexpected:
            unexpected_categories[column] = tuple(unexpected)

    monthly_charges = pd.to_numeric(frame["MonthlyCharges"], errors="coerce")
    invalid_value_counts = {
        "SeniorCitizen outside {0, 1}": int(
            (~frame["SeniorCitizen"].isin([0, 1])).sum()
        ),
        "tenure below 0": int(
            (pd.to_numeric(frame["tenure"], errors="coerce") < 0).sum()
        ),
        "MonthlyCharges non-positive or non-finite": int(
            ((monthly_charges <= 0) | ~np.isfinite(monthly_charges)).sum()
        ),
        "TotalCharges nonnumeric (excluding blanks)": int(
            invalid_total_charges.sum()
        ),
    }

    target_counts = {
        str(value): int(count)
        for value, count in frame["Churn"].value_counts(dropna=False).items()
    }

    return DatasetReport(
        rows=len(frame),
        columns=len(frame.columns),
        dtypes={column: str(dtype) for column, dtype in frame.dtypes.items()},
        missing_values={
            column: int(count)
            for column, count in frame.isna().sum().items()
        },
        blank_strings=blank_strings,
        duplicate_rows=int(frame.duplicated().sum()),
        numerical_columns=tuple(
            frame.select_dtypes(include="number").columns
        ),
        categorical_columns=tuple(text_columns),
        unexpected_categories=unexpected_categories,
        invalid_value_counts=invalid_value_counts,
        target_counts=target_counts,
    )


def main() -> None:
    frame = load_dataset()
    report = inspect_dataset(frame)
    print(json.dumps(asdict(report), indent=2))


if __name__ == "__main__":
    main()
