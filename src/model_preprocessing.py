"""Prepare a leak-free Telco churn model dataset without training a model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_telco.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "model_preparation"
TARGET_COLUMN = "Churn"
POSITIVE_LABEL = "Yes"
NEGATIVE_LABEL = "No"
IDENTIFIER_COLUMNS = ("customerID",)
RANDOM_STATE = 42
TEST_SIZE = 0.20


@dataclass(frozen=True)
class ModelPreparationResult:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    pipeline: Pipeline
    numerical_features: tuple[str, ...]
    categorical_features: tuple[str, ...]
    feature_columns: tuple[str, ...]
    target_counts: dict[str, int]
    train_counts: dict[str, int]
    test_counts: dict[str, int]
    positive_class: str
    imbalance_ratio: float
    recommend_class_weight: bool
    imputation_medians: dict[str, float]
    imputation_modes: dict[str, str]


def load_cleaned_data(csv_path: str | Path = DEFAULT_INPUT_PATH) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Cleaned dataset not found: {path}")
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError("The cleaned dataset has no records.")
    if not frame.columns.is_unique:
        raise ValueError("The cleaned dataset has duplicate column names.")
    return frame


def identify_model_columns(
    frame: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    if target_column not in frame.columns:
        raise ValueError(
            f"Target column {target_column!r} was not found. "
            f"Available columns: {frame.columns.tolist()}"
        )

    expected_target_labels = {NEGATIVE_LABEL, POSITIVE_LABEL}
    observed_labels = set(frame[target_column].dropna().astype(str).unique())
    if frame[target_column].isna().any():
        raise ValueError("Target has missing values; no records were dropped.")
    if observed_labels != expected_target_labels:
        raise ValueError(
            f"Unexpected {target_column} labels: {sorted(observed_labels)}"
        )

    excluded = {target_column, *IDENTIFIER_COLUMNS}
    feature_columns = tuple(
        column for column in frame.columns if column not in excluded
    )
    numerical_features = tuple(
        column
        for column in feature_columns
        if pd.api.types.is_numeric_dtype(frame[column].dtype)
        and column != "SeniorCitizen"
    )
    categorical_features = tuple(
        column
        for column in feature_columns
        if column not in numerical_features
    )
    if not feature_columns:
        raise ValueError("No predictive features remain after exclusions.")
    return feature_columns, numerical_features, categorical_features


def prepare_model_data(
    frame: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> ModelPreparationResult:
    feature_columns, numerical_features, categorical_features = (
        identify_model_columns(frame)
    )

    y_full = frame[TARGET_COLUMN].map(
        {NEGATIVE_LABEL: 0, POSITIVE_LABEL: 1}
    )
    X_full = frame.loc[:, feature_columns].copy()

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_full,
        y_full,
        test_size=test_size,
        random_state=random_state,
        stratify=y_full,
    )
    X_train_raw = X_train_raw.reset_index(drop=True)
    X_test_raw = X_test_raw.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessing = ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, list(numerical_features)),
            ("categorical", categorical_pipeline, list(categorical_features)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
        ]
    )

    X_train_array = pipeline.fit_transform(X_train_raw)
    X_test_array = pipeline.transform(X_test_raw)
    transformed_names = pipeline.named_steps["preprocessing"].get_feature_names_out()

    X_train = pd.DataFrame(X_train_array, columns=transformed_names)
    X_test = pd.DataFrame(X_test_array, columns=transformed_names)
    if not np.isfinite(X_train.to_numpy(dtype=float)).all():
        raise ValueError("The training matrix contains non-finite values.")
    if not np.isfinite(X_test.to_numpy(dtype=float)).all():
        raise ValueError("The test matrix contains non-finite values.")
    if TARGET_COLUMN in X_train.columns:
        raise RuntimeError("The target column leaked into the feature matrix.")
    if any(identifier in X_train.columns for identifier in IDENTIFIER_COLUMNS):
        raise RuntimeError("A customer identifier leaked into the feature matrix.")

    numeric_transformer = preprocessing.named_transformers_["numerical"]
    numeric_imputer = numeric_transformer.named_steps["imputer"]
    imputation_medians = {
        column: float(value)
        for column, value in zip(numerical_features, numeric_imputer.statistics_)
    }

    categorical_transformer = preprocessing.named_transformers_["categorical"]
    categorical_imputer = categorical_transformer.named_steps["imputer"]
    imputation_modes = {
        column: str(value)
        for column, value in zip(categorical_features, categorical_imputer.statistics_)
    }

    total = int(y_full.value_counts().sum())
    counts = y_full.value_counts().sort_index().to_dict()
    negative_count = int(counts.get(0, 0))
    positive_count = int(counts.get(1, 0))
    imbalance_ratio = (
        negative_count / positive_count if positive_count else float("inf")
    )
    recommend_class_weight = (
        positive_count < negative_count * 0.67
    )

    return ModelPreparationResult(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        pipeline=pipeline,
        numerical_features=numerical_features,
        categorical_features=categorical_features,
        feature_columns=feature_columns,
        target_counts={
            NEGATIVE_LABEL: negative_count,
            POSITIVE_LABEL: positive_count,
        },
        train_counts={
            "0=No": int((y_train == 0).sum()),
            "1=Yes": int((y_train == 1).sum()),
        },
        test_counts={
            "0=No": int((y_test == 0).sum()),
            "1=Yes": int((y_test == 1).sum()),
        },
        positive_class=f"1 = {POSITIVE_LABEL}",
        imbalance_ratio=imbalance_ratio,
        recommend_class_weight=recommend_class_weight,
        imputation_medians=imputation_medians,
        imputation_modes=imputation_modes,
    )


def save_model_data(
    result: ModelPreparationResult,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    result.X_train.to_csv(destination / "X_train.csv", index=False)
    result.X_test.to_csv(destination / "X_test.csv", index=False)
    result.y_train.to_csv(destination / "y_train.csv", index=False, header=["Churn"])
    result.y_test.to_csv(destination / "y_test.csv", index=False, header=["Churn"])
    joblib.dump(result.pipeline, destination / "preprocessing_pipeline.joblib")

    summary = {
        "target_column": TARGET_COLUMN,
        "positive_class": result.positive_class,
        "negative_class": f"0 = {NEGATIVE_LABEL}",
        "train_rows": len(result.X_train),
        "test_rows": len(result.X_test),
        "test_fraction": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "feature_columns": list(result.feature_columns),
        "numerical_features": list(result.numerical_features),
        "categorical_features": list(result.categorical_features),
        "transformed_feature_count": len(result.X_train.columns),
        "target_counts": result.target_counts,
        "train_counts": result.train_counts,
        "test_counts": result.test_counts,
        "imbalance_ratio": result.imbalance_ratio,
        "recommend_class_weight": result.recommend_class_weight,
        "recommendation": (
            "Use class_weight='balanced' in a compatible classifier and compare "
            "it with the unweighted version; do not apply SMOTE automatically."
            if result.recommend_class_weight
            else "Do not require resampling or class weighting based on class counts alone."
        ),
        "imputation_medians": result.imputation_medians,
        "imputation_modes": result.imputation_modes,
    }
    (destination / "model_preparation_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return destination


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    frame = load_cleaned_data()
    result = prepare_model_data(frame)
    output_dir = save_model_data(result)
    logging.info(
        "Prepared %s train rows and %s test rows.",
        len(result.X_train),
        len(result.X_test),
    )
    logging.info(
        "Positive class: %s; target counts: %s",
        result.positive_class,
        result.target_counts,
    )
    logging.info(
        "Features: %s numerical, %s categorical, %s transformed.",
        len(result.numerical_features),
        len(result.categorical_features),
        len(result.X_train.columns),
    )
    logging.info(
        "Class weighting justified: %s",
        result.recommend_class_weight,
    )
    logging.info("Wrote model-preparation artifacts to %s", output_dir)


if __name__ == "__main__":
    main()
