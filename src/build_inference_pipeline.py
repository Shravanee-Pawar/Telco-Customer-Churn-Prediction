"""Build and persist the complete fitted churn preprocessing-plus-model pipeline."""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEANED_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_telco.csv"
FINAL_METRICS_PATH = (
    PROJECT_ROOT / "reports" / "model_evaluation" / "final_tuned_evaluation.json"
)
MODEL_DIR = PROJECT_ROOT / "models"
PIPELINE_PATH = MODEL_DIR / "churn_pipeline.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET_COLUMN = "Churn"
IDENTIFIER_COLUMN = "customerID"
POSITIVE_LABEL = "Yes"
NEGATIVE_LABEL = "No"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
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
FEATURE_NAMES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_and_split() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    frame = pd.read_csv(CLEANED_PATH)
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"Missing target column: {TARGET_COLUMN}")
    y = frame[TARGET_COLUMN].map(
        {NEGATIVE_LABEL: 0, POSITIVE_LABEL: 1}
    )
    if y.isna().any():
        raise ValueError("Target contains unexpected or missing labels.")
    X = frame[FEATURE_NAMES].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    return X_train, X_test, y_train.to_numpy(), y_test.to_numpy()


def build_complete_pipeline() -> Pipeline:
    numerical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", numerical, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    classifier = LogisticRegression(
        alpha=3.0,
        l1_ratio=1.0,
        class_weight="balanced",
        solver="saga",
        max_iter=3000,
        random_state=RANDOM_STATE,
    )
    return Pipeline(
        steps=[
            ("preprocessing", preprocessor),
            ("classifier", classifier),
        ]
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    X_train, X_test, y_train, y_test = load_and_split()
    pipeline = build_complete_pipeline()
    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_test)[:, 1]
    with FINAL_METRICS_PATH.open("r", encoding="utf-8") as handle:
        previous_evaluation = json.load(handle)
    threshold = float(previous_evaluation["threshold"])
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
        "test_rows": len(y_test),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, PIPELINE_PATH)

    metadata = {
        "model_name": "Telco churn tuned Logistic Regression",
        "model_version": "1.0.0",
        "model_date": date.today().isoformat(),
        "framework": "scikit-learn",
        "target_column": TARGET_COLUMN,
        "target_mapping": {
            "negative_class": NEGATIVE_LABEL,
            "positive_class": POSITIVE_LABEL,
            "negative_value": 0,
            "positive_value": 1,
        },
        "excluded_features": [IDENTIFIER_COLUMN, TARGET_COLUMN],
        "feature_names": FEATURE_NAMES,
        "numerical_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "split": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "test_fraction": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratified": True,
        },
        "selected_threshold": threshold,
        "risk_bands": {
            "low_upper_bound": 0.35,
            "high_lower_bound": 0.54,
            "rule": "Low: probability < 0.35; Medium: 0.35 <= probability < 0.54; High: probability >= 0.54.",
        },
        "classifier_parameters": {
            "alpha": 3.0,
            "l1_ratio": 1.0,
            "class_weight": "balanced",
            "solver": "saga",
            "max_iter": 3000,
            "random_state": RANDOM_STATE,
        },
        "measured_evaluation": metrics,
        "previous_saved_evaluation": previous_evaluation,
        "test_used_only_after_training": True,
        "smote_used": False,
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    logging.info("Saved complete pipeline to %s", PIPELINE_PATH)
    logging.info("Saved metadata to %s", METADATA_PATH)
    logging.info("Complete-pipeline held-out metrics: %s", metrics)


if __name__ == "__main__":
    main()
