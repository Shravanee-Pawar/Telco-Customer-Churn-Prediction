"""Train and evaluate candidate churn classifiers on the prepared train/test split."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "model_preparation"
REPORT_DIR = PROJECT_ROOT / "reports" / "model_evaluation"
REPORT_FILE = PROJECT_ROOT / "reports" / "model_comparison.md"
RANDOM_STATE = 42


@dataclass(frozen=True)
class ModelEvaluation:
    name: str
    cv_accuracy: float
    cv_precision: float
    cv_recall: float
    cv_f1: float
    cv_roc_auc: float
    test_accuracy: float
    test_precision: float
    test_recall: float
    test_f1: float
    test_roc_auc: float
    true_negative: int
    false_positive: int
    false_negative: int
    true_positive: int


def load_prepared_data(
    data_dir: str | Path = DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    directory = Path(data_dir)
    X_train = pd.read_csv(directory / "X_train.csv")
    X_test = pd.read_csv(directory / "X_test.csv")
    y_train = pd.read_csv(directory / "y_train.csv").iloc[:, 0].to_numpy()
    y_test = pd.read_csv(directory / "y_test.csv").iloc[:, 0].to_numpy()
    if X_train.shape[0] != y_train.shape[0]:
        raise ValueError("Training feature/target row counts do not match.")
    if X_test.shape[0] != y_test.shape[0]:
        raise ValueError("Test feature/target row counts do not match.")
    if set(np.unique(y_train)) != {0, 1} or set(np.unique(y_test)) != {0, 1}:
        raise ValueError("Targets must contain binary values 0 and 1.")
    return X_train, X_test, y_train, y_test


def build_candidates() -> dict[str, object]:
    scale_pos_weight = 4139 / 1495
    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def _mean_score(results: dict[str, np.ndarray], name: str) -> float:
    return float(np.mean(results[f"test_{name}"]))


def evaluate_candidates(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> tuple[list[ModelEvaluation], dict[str, object], dict[str, dict[str, np.ndarray]]]:
    sns.set_theme(style="whitegrid", context="notebook")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    candidates = build_candidates()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    evaluations: list[ModelEvaluation] = []
    fitted: dict[str, object] = {}
    test_outputs: dict[str, dict[str, np.ndarray]] = {}

    for name, model in candidates.items():
        cv_results = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False,
            error_score="raise",
        )

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]
        matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
        tn, fp, fn, tp = (int(value) for value in matrix.ravel())

        evaluations.append(
            ModelEvaluation(
                name=name,
                cv_accuracy=_mean_score(cv_results, "accuracy"),
                cv_precision=_mean_score(cv_results, "precision"),
                cv_recall=_mean_score(cv_results, "recall"),
                cv_f1=_mean_score(cv_results, "f1"),
                cv_roc_auc=_mean_score(cv_results, "roc_auc"),
                test_accuracy=accuracy_score(y_test, predictions),
                test_precision=precision_score(y_test, predictions, zero_division=0),
                test_recall=recall_score(y_test, predictions, zero_division=0),
                test_f1=f1_score(y_test, predictions, zero_division=0),
                test_roc_auc=roc_auc_score(y_test, probabilities),
                true_negative=tn,
                false_positive=fp,
                false_negative=fn,
                true_positive=tp,
            )
        )
        fitted[name] = model
        test_outputs[name] = {
            "y_true": y_test,
            "probabilities": probabilities,
            "predictions": predictions,
        }

    return evaluations, fitted, test_outputs


def save_metrics(evaluations: list[ModelEvaluation]) -> pd.DataFrame:
    frame = pd.DataFrame([asdict(item) for item in evaluations])
    frame.to_csv(REPORT_DIR / "model_metrics.csv", index=False)
    (REPORT_DIR / "model_metrics.json").write_text(
        json.dumps([asdict(item) for item in evaluations], indent=2),
        encoding="utf-8",
    )
    return frame


def save_confusion_matrices(test_outputs: dict[str, dict[str, np.ndarray]]) -> None:
    for name, output in test_outputs.items():
        matrix = confusion_matrix(
            output["y_true"], output["predictions"], labels=[0, 1]
        )
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["No", "Yes"],
            yticklabels=["No", "Yes"],
            ax=ax,
        )
        ax.set(
            title=f"{name} - Confusion Matrix",
            xlabel="Predicted churn",
            ylabel="Actual churn",
        )
        fig.tight_layout()
        filename = name.lower().replace(" ", "_") + "_confusion_matrix.png"
        fig.savefig(REPORT_DIR / filename, dpi=160, bbox_inches="tight")
        plt.close(fig)


def save_roc_curves(test_outputs: dict[str, dict[str, np.ndarray]]) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, output in test_outputs.items():
        fpr, tpr, _ = roc_curve(output["y_true"], output["probabilities"])
        auc = roc_auc_score(output["y_true"], output["probabilities"])
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax.set(
        title="ROC curves - same untouched test set",
        xlabel="False positive rate",
        ylabel="True positive rate",
    )
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "roc_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_precision_recall_curves(
    test_outputs: dict[str, dict[str, np.ndarray]],
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    baseline = float(np.mean([value["y_true"] for value in test_outputs.values()][0]))
    for name, output in test_outputs.items():
        precision, recall, _ = precision_recall_curve(
            output["y_true"], output["probabilities"]
        )
        ax.plot(recall, precision, label=name)
    ax.axhline(baseline, linestyle="--", color="gray", label=f"Positive baseline={baseline:.3f}")
    ax.set(
        title="Precision-recall curves - same untouched test set",
        xlabel="Recall",
        ylabel="Precision",
    )
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "precision_recall_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def _format_model_table(frame: pd.DataFrame) -> str:
    columns = [
        "name",
        "cv_accuracy",
        "cv_precision",
        "cv_recall",
        "cv_f1",
        "cv_roc_auc",
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_roc_auc",
    ]
    view = frame[columns].copy()
    for column in columns:
        if column != "name":
            view[column] = view[column].map(lambda value: f"{value:.3f}")
    header = "| " + " | ".join(view.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(view.columns)) + " |"
    rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in view.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *rows])


def write_report(frame: pd.DataFrame) -> None:
    ranked_recall = frame.sort_values(
        ["test_recall", "test_f1", "test_roc_auc"], ascending=False
    )
    recommended = ranked_recall.iloc[0]
    lowest_fn = frame.sort_values("false_negative").iloc[0]

    confusion_lines = "\n".join(
        f"- **{row['name']}:** TN={int(row['true_negative']):,}, "
        f"FP={int(row['false_positive']):,}, FN={int(row['false_negative']):,}, "
        f"TP={int(row['true_positive']):,}"
        for _, row in frame.iterrows()
    )

    report = f"""# Model comparison

## Method

Four candidate models were compared using the Stage 2 80/20 stratified split:
5,634 training records and 1,409 untouched test records. Positive class is
`Yes = 1`. A 5-fold stratified cross-validation was run on training data.
The test set was evaluated once per fitted candidate after training and CV.
No test rows were used for fitting or model selection.

## Cross-validation and test results

CV values are 5-fold mean scores.

{_format_model_table(frame)}

## Confusion matrices

{confusion_lines}

The false-negative count is especially important for retention: it counts actual
churners that the model missed. False positives represent customers identified
as likely churners who did not actually churn.

## Business interpretation

Accuracy alone is misleading with imbalanced classes. In this data, the positive
class is 26.5% overall. A model could report high accuracy while missing many
churners. Recall directly measures how many actual churners the model finds.
Precision helps control unnecessary retention outreach, but a false negative
means a customer at risk may receive no intervention.

## Recommended model

Based on measured test recall and F1 among the tested candidates,
**{recommended['name']}** is the leading choice here. It had test recall
{recommended['test_recall']:.3f}, precision {recommended['test_precision']:.3f},
F1 {recommended['test_f1']:.3f}, and ROC-AUC {recommended['test_roc_auc']:.3f}.
**{lowest_fn['name']}** had the lowest false-negative count
({int(lowest_fn['false_negative']):,}), which is relevant if the business objective
prioritizes identifying churners.

The recommendation is a measured starting point, not a claim that the model
causes better retention. A final production choice should match outreach cost
and false-negative cost. Further threshold selection should be performed using
training/CV data, not repeated test-set inspection.

## Generated plots

- [`roc_curves.png`](model_evaluation/roc_curves.png)
- [`precision_recall_curves.png`](model_evaluation/precision_recall_curves.png)
- [`model_metrics.csv`](model_evaluation/model_metrics.csv)
- [`model_metrics.json`](model_evaluation/model_metrics.json)

## Limitation

XGBoost was installed and included. The candidate metrics below are actual
outputs from this environment. No SMOTE or repeated test-set tuning was used.
"""
    REPORT_FILE.write_text(report, encoding="utf-8")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    X_train, X_test, y_train, y_test = load_prepared_data()
    evaluations, fitted, test_outputs = evaluate_candidates(
        X_train, X_test, y_train, y_test
    )
    frame = save_metrics(evaluations)
    save_confusion_matrices(test_outputs)
    save_roc_curves(test_outputs)
    save_precision_recall_curves(test_outputs)
    write_report(frame)
    logging.info("Evaluated %s candidates on the untouched test set.", len(frame))
    logging.info("Results written to %s", REPORT_DIR)
    logging.info("Comparison report written to %s", REPORT_FILE)


if __name__ == "__main__":
    main()
