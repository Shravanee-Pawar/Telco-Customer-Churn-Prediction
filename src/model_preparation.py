"""Create a leakage-safe, model-ready train/test split without training a model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_telco.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "model_ready"
TARGET_COLUMN = "Churn"
IDENTIFIER_COLUMN = "customerID"
RANDOM_STATE = 42
TEST_SIZE = 0.2


@dataclass(frozen=True)
class PreparationSummary:
    rows_total: int
    train_rows: int
    test_rows: int
    test_fraction: float
    random_state: int
    target_column: str
    identifier_column: str | None
    feature_columns: tuple[str, ...]
    numeric_features: tuple[str, ...]
    categorical_features: tuple[str, ...]
    transformed_feature_count: int
    train_target_counts: dict[str, int]
    test_target_counts: dict[str, int]
    missing_train_before_imputation: dict[str, int]
    missing_test_before_imputation: dict[str, int]
    numeric_imputation_values: dict[str, float]


@dataclass(frozen=True)
class PreparedSplit:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    train_customer_ids: pd.Series | None
    test_customer_ids: pd.Series | None
    preprocessor: ColumnTransformer
    summary: PreparationSummary


def load_cleaned_dataset(csv_path: str | Path = DEFAULT_INPUT_PATH) -> pd.DataFrame:
    """Load the Stage 1 cleaned CSV and validate its target and records."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Cleaned dataset file not found: {path}")

    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"Cleaned dataset contains no records: {path}")
    if not frame.columns.is_unique:
        raise ValueError(f"Cleaned dataset has duplicate column names: {path}")
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"Cleaned dataset must contain {TARGET_COLUMN!r}.")
    if frame[TARGET_COLUMN].isna().any():
        raise ValueError(f"{TARGET_COLUMN} contains missing labels; no rows were dropped.")
    observed_labels = set(frame[TARGET_COLUMN].astype(str).unique())
    if not observed_labels or not observed_labels.issubset({"No", "Yes"}):
        raise ValueError(
            f"{TARGET_COLUMN} must contain only 'No' and 'Yes'; "
            f"observed: {sorted(observed_labels)}"
        )
    return frame


def _target_counts(values: pd.Series) -> dict[str, int]:
    return {
        str(label): int(count)
        for label, count in values.value_counts().sort_index().items()
    }


def prepare_train_test_split(
    frame: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    target_column: str = TARGET_COLUMN,
    identifier_column: str = IDENTIFIER_COLUMN,
) -> PreparedSplit:
    """Split, impute, scale, and encode using training data only."""
    if frame.empty:
        raise ValueError("Cannot prepare a split from an empty dataset.")
    if not frame.columns.is_unique:
        raise ValueError("Dataset has duplicate column names.")
    if target_column not in frame.columns:
        raise ValueError(f"Target column {target_column!r} is missing.")
    if frame[target_column].isna().any():
        raise ValueError(
            f"Target column {target_column!r} contains missing labels; "
            "no records were dropped."
        )
    if not 0 < test_size < 1:
        raise ValueError("test_size must be greater than 0 and less than 1.")

    target = frame[target_column].copy()
    if target.nunique() < 2:
        raise ValueError("Stratified splitting requires at least two target classes.")
    if target.value_counts().min() < 2:
        raise ValueError("Each target class needs at least two records to stratify.")

    actual_identifier = (
        identifier_column if identifier_column in frame.columns else None
    )
    excluded = {target_column}
    if actual_identifier is not None:
        excluded.add(actual_identifier)
    feature_columns = tuple(column for column in frame.columns if column not in excluded)
    if not feature_columns:
        raise ValueError("No input features remain after excluding target and identifier.")

    features = frame.loc[:, feature_columns]
    categorical_features = tuple(
        column
        for column in feature_columns
        if (
            not is_numeric_dtype(features[column].dtype)
            or is_bool_dtype(features[column].dtype)
            or column == "SeniorCitizen"
        )
    )
    numeric_features = tuple(
        column for column in feature_columns if column not in categorical_features
    )
    unsupported_features = set(feature_columns) - set(numeric_features) - set(
        categorical_features
    )
    if unsupported_features:
        raise ValueError(f"Could not classify features: {sorted(unsupported_features)}")

    row_positions = np.arange(len(frame))
    train_positions, test_positions = train_test_split(
        row_positions,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )
    X_train_raw = features.iloc[train_positions].copy()
    X_test_raw = features.iloc[test_positions].copy()
    y_train = target.iloc[train_positions].reset_index(drop=True)
    y_test = target.iloc[test_positions].reset_index(drop=True)

    train_customer_ids = (
        frame[actual_identifier].iloc[train_positions].reset_index(drop=True)
        if actual_identifier is not None
        else None
    )
    test_customer_ids = (
        frame[actual_identifier].iloc[test_positions].reset_index(drop=True)
        if actual_identifier is not None
        else None
    )

    transformers = []
    if numeric_features:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, list(numeric_features)))
    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(
            ("categorical", categorical_pipeline, list(categorical_features))
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    train_values = preprocessor.fit_transform(X_train_raw)
    test_values = preprocessor.transform(X_test_raw)
    feature_names = preprocessor.get_feature_names_out()

    X_train = pd.DataFrame(train_values, columns=feature_names)
    X_test = pd.DataFrame(test_values, columns=feature_names)
    if not np.isfinite(X_train.to_numpy(dtype=float)).all():
        raise ValueError("Training feature matrix contains non-finite values.")
    if not np.isfinite(X_test.to_numpy(dtype=float)).all():
        raise ValueError("Test feature matrix contains non-finite values.")
    if target_column in X_train.columns or actual_identifier in X_train.columns:
        raise RuntimeError("Target or identifier leaked into the feature matrix.")

    missing_train = {
        column: int(count)
        for column, count in X_train_raw.isna().sum().items()
        if count
    }
    missing_test = {
        column: int(count)
        for column, count in X_test_raw.isna().sum().items()
        if count
    }
    imputation_values: dict[str, float] = {}
    if numeric_features:
        numeric_imputer = preprocessor.named_transformers_["numeric"].named_steps[
            "imputer"
        ]
        imputation_values = {
            column: float(value)
            for column, value in zip(numeric_features, numeric_imputer.statistics_)
        }

    summary = PreparationSummary(
        rows_total=len(frame),
        train_rows=len(train_positions),
        test_rows=len(test_positions),
        test_fraction=test_size,
        random_state=random_state,
        target_column=target_column,
        identifier_column=actual_identifier,
        feature_columns=feature_columns,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        transformed_feature_count=len(feature_names),
        train_target_counts=_target_counts(y_train),
        test_target_counts=_target_counts(y_test),
        missing_train_before_imputation=missing_train,
        missing_test_before_imputation=missing_test,
        numeric_imputation_values=imputation_values,
    )
    return PreparedSplit(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        train_customer_ids=train_customer_ids,
        test_customer_ids=test_customer_ids,
        preprocessor=preprocessor,
        summary=summary,
    )


def save_prepared_split(
    prepared: PreparedSplit,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Write separated features, labels, IDs, and the fitted preprocessor."""
    destination = Path(output_dir)
    raw_directory = (PROJECT_ROOT / "data" / "raw").resolve()
    if destination.resolve().is_relative_to(raw_directory):
        raise ValueError("Prepared outputs must not be written under data/raw/.")

    destination.mkdir(parents=True, exist_ok=True)
    prepared.X_train.to_csv(destination / "X_train.csv", index=False)
    prepared.X_test.to_csv(destination / "X_test.csv", index=False)
    prepared.y_train.rename(prepared.summary.target_column).to_csv(
        destination / "y_train.csv", index=False
    )
    prepared.y_test.rename(prepared.summary.target_column).to_csv(
        destination / "y_test.csv", index=False
    )
    if prepared.train_customer_ids is not None:
        prepared.train_customer_ids.rename(prepared.summary.identifier_column).to_csv(
            destination / "train_customer_ids.csv", index=False
        )
        prepared.test_customer_ids.rename(prepared.summary.identifier_column).to_csv(
            destination / "test_customer_ids.csv", index=False
        )
    joblib.dump(prepared.preprocessor, destination / "preprocessor.joblib")
    (destination / "preparation_summary.json").write_text(
        json.dumps(asdict(prepared.summary), indent=2),
        encoding="utf-8",
    )
    return destination


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    frame = load_cleaned_dataset()
    prepared = prepare_train_test_split(frame)
    output_dir = save_prepared_split(prepared)
    logging.info(
        "Created a stratified %.0f/%.0f train/test split: %s train rows, %s test rows.",
        (1 - prepared.summary.test_fraction) * 100,
        prepared.summary.test_fraction * 100,
        prepared.summary.train_rows,
        prepared.summary.test_rows,
    )
    logging.info(
        "Target counts - train: %s; test: %s",
        prepared.summary.train_target_counts,
        prepared.summary.test_target_counts,
    )
    logging.info(
        "Model-ready features: %s; target and customerID excluded from X.",
        prepared.summary.transformed_feature_count,
    )
    logging.info(
        "Missing values imputed using training-only statistics - train: %s; test: %s.",
        prepared.summary.missing_train_before_imputation,
        prepared.summary.missing_test_before_imputation,
    )
    logging.info("Wrote split artifacts to %s; no model was trained.", output_dir)


if __name__ == "__main__":
    main()
