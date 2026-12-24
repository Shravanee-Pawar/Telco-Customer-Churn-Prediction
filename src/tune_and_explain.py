"""Tune, evaluate once, threshold, and explain a Logistic Regression churn model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.linear_model import LogisticRegression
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
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "model_preparation"
EVAL_DIR = PROJECT_ROOT / "reports" / "model_evaluation"
FEATURE_DIR = PROJECT_ROOT / "reports" / "feature_importance"
INTERPRETATION_REPORT = PROJECT_ROOT / "reports" / "model_interpretation.md"
FEATURE_REPORT = PROJECT_ROOT / "reports" / "feature_importance.md"
RANDOM_STATE = 42
MIN_VALIDATION_RECALL = 0.75


@dataclass(frozen=True)
class FinalEvaluation:
    threshold: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    true_negative: int
    false_positive: int
    false_negative: int
    true_positive: int


def load_data(
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    X_test = pd.read_csv(DATA_DIR / "X_test.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv").iloc[:, 0].to_numpy()
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").iloc[:, 0].to_numpy()
    if len(X_train) != len(y_train) or len(X_test) != len(y_test):
        raise ValueError("Prepared feature and target row counts do not match.")
    if set(np.unique(y_train)) != {0, 1} or set(np.unique(y_test)) != {0, 1}:
        raise ValueError("Prepared targets must contain both binary classes.")
    return X_train, X_test, y_train, y_test


def tune_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
) -> tuple[LogisticRegression, pd.DataFrame]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(
        estimator=LogisticRegression(
            class_weight="balanced",
            max_iter=3000,
            random_state=RANDOM_STATE,
            solver="saga",
        ),
        param_grid={
            "alpha": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
            "l1_ratio": [0.0, 0.25, 0.5, 0.75, 1.0],
        },
        scoring={
            "recall": "recall",
            "precision": "precision",
            "f1": "f1",
            "roc_auc": "roc_auc",
        },
        refit="recall",
        cv=cv,
        n_jobs=-1,
        return_train_score=False,
        error_score="raise",
    )
    grid.fit(X_train, y_train)

    results = pd.DataFrame(grid.cv_results_)
    summary = results[
        [
            "param_alpha",
            "param_l1_ratio",
            "mean_test_recall",
            "std_test_recall",
            "mean_test_precision",
            "mean_test_f1",
            "mean_test_roc_auc",
        ]
    ].sort_values(
        ["mean_test_recall", "mean_test_f1", "mean_test_roc_auc"],
        ascending=False,
    )
    return grid.best_estimator_, summary


def investigate_threshold(
    model: LogisticRegression,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
) -> tuple[float, pd.DataFrame]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    probabilities = cross_val_predict(
        model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    thresholds = np.unique(
        np.concatenate(
            [
                np.arange(0.05, 0.951, 0.01),
                np.quantile(probabilities, np.linspace(0.05, 0.95, 19)),
            ]
        )
    )
    rows = []
    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)
        rows.append(
            {
                "threshold": float(threshold),
                "precision": precision_score(y_train, predictions, zero_division=0),
                "recall": recall_score(y_train, predictions, zero_division=0),
                "f1": f1_score(y_train, predictions, zero_division=0),
                "accuracy": accuracy_score(y_train, predictions),
                "false_negative": int(confusion_matrix(y_train, predictions)[1, 0]),
                "false_positive": int(confusion_matrix(y_train, predictions)[0, 1]),
            }
        )
    table = pd.DataFrame(rows)
    eligible = table[table["recall"] >= MIN_VALIDATION_RECALL]
    if eligible.empty:
        selected = table.sort_values(
            ["recall", "f1"], ascending=False
        ).iloc[0]
    else:
        selected = eligible.sort_values(
            ["f1", "recall", "precision"], ascending=False
        ).iloc[0]
    return float(selected["threshold"]), table


def evaluate_test(
    model: LogisticRegression,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    threshold: float,
) -> FinalEvaluation:
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    return FinalEvaluation(
        threshold=threshold,
        accuracy=accuracy_score(y_test, predictions),
        precision=precision_score(y_test, predictions, zero_division=0),
        recall=recall_score(y_test, predictions, zero_division=0),
        f1=f1_score(y_test, predictions, zero_division=0),
        roc_auc=roc_auc_score(y_test, probabilities),
        true_negative=tn,
        false_positive=fp,
        false_negative=fn,
        true_positive=tp,
    )


def save_threshold_plot(
    threshold_table: pd.DataFrame,
    selected_threshold: float,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        threshold_table["threshold"],
        threshold_table["precision"],
        label="Validation precision",
    )
    ax.plot(
        threshold_table["threshold"],
        threshold_table["recall"],
        label="Validation recall",
    )
    ax.plot(
        threshold_table["threshold"],
        threshold_table["f1"],
        label="Validation F1",
    )
    ax.axvline(
        selected_threshold,
        linestyle="--",
        color="#555555",
        label=f"Selected threshold={selected_threshold:.3f}",
    )
    ax.axhline(MIN_VALIDATION_RECALL, linestyle=":", color="#cc0000", label="Recall target=0.75")
    ax.set(
        title="Validation threshold trade-off",
        xlabel="Positive-class threshold",
        ylabel="Score",
    )
    ax.set_xlim(0.05, 0.95)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(EVAL_DIR / "selected_threshold_validation.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_final_test_plots(
    model: LogisticRegression,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    final: FinalEvaluation,
) -> None:
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= final.threshold).astype(int)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])

    sns.set_theme(style="whitegrid", context="notebook")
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
        title=f"Tuned logistic confusion matrix (threshold={final.threshold:.3f})",
        xlabel="Predicted churn",
        ylabel="Actual churn",
    )
    fig.tight_layout()
    fig.savefig(
        EVAL_DIR / "tuned_logistic_final_confusion_matrix.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_test, probabilities)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, label=f"Tuned Logistic (AUC={final.roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax.set(
        title="Tuned Logistic ROC curve - untouched test set",
        xlabel="False positive rate",
        ylabel="True positive rate",
    )
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(EVAL_DIR / "tuned_logistic_roc_curve.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    precision, recall, _ = precision_recall_curve(y_test, probabilities)
    baseline = float(np.mean(y_test))
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, label="Tuned Logistic")
    ax.axhline(
        baseline,
        linestyle="--",
        color="gray",
        label=f"Positive baseline={baseline:.3f}",
    )
    ax.set(
        title="Tuned Logistic precision-recall curve - untouched test set",
        xlabel="Recall",
        ylabel="Precision",
    )
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(
        EVAL_DIR / "tuned_logistic_precision_recall_curve.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)


def save_feature_plots(
    model: LogisticRegression,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> dict[str, str]:
    coefficients = pd.DataFrame(
        {
            "feature": X_train.columns,
            "coefficient": model.coef_[0],
            "absolute_coefficient": np.abs(model.coef_[0]),
        }
    ).sort_values("absolute_coefficient", ascending=False)

    fig, ax = plt.subplots(figsize=(9, 8))
    top = coefficients.head(20).sort_values("coefficient")
    colors = ["#E45756" if value < 0 else "#4C78A8" for value in top["coefficient"]]
    ax.barh(top["feature"], top["coefficient"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(
        title="Top 20 logistic-regression coefficients",
        xlabel="Coefficient effect on log-odds of churn",
        ylabel="Prepared feature",
    )
    fig.tight_layout()
    coefficient_plot = FEATURE_DIR / "logistic_coefficients.png"
    fig.savefig(coefficient_plot, dpi=160, bbox_inches="tight")
    plt.close(fig)

    explainer = shap.LinearExplainer(model, X_train, feature_perturbation="interventional")
    shap_values = explainer.shap_values(X_test)
    shap_values = np.asarray(shap_values)

    fig, ax = plt.subplots(figsize=(9, 8))
    shap.summary_plot(
        shap_values,
        X_test,
        feature_names=X_train.columns,
        plot_type="dot",
        show=False,
        max_display=20,
    )
    ax.set_title("SHAP summary for test customers")
    fig.tight_layout()
    shap_summary = FEATURE_DIR / "shap_summary_beeswarm.png"
    fig.savefig(shap_summary, dpi=160, bbox_inches="tight")
    plt.close(fig)

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_importance = pd.DataFrame(
        {"feature": X_train.columns, "mean_absolute_shap": mean_abs_shap}
    ).sort_values("mean_absolute_shap", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 8))
    top_shap = shap_importance.head(20).sort_values("mean_absolute_shap")
    ax.barh(top_shap["feature"], top_shap["mean_absolute_shap"], color="#72B7B2")
    ax.set(
        title="Top 20 features by mean absolute SHAP",
        xlabel="Mean absolute SHAP value",
        ylabel="Prepared feature",
    )
    fig.tight_layout()
    shap_bar = FEATURE_DIR / "shap_global_bar.png"
    fig.savefig(shap_bar, dpi=160, bbox_inches="tight")
    plt.close(fig)

    probabilities = model.predict_proba(X_test)[:, 1]
    sample_indices = {
        "highest_predicted_churn": int(np.argmax(probabilities)),
        "lowest_predicted_churn": int(np.argmin(probabilities)),
    }
    actual_positive = np.flatnonzero(y_test == 1)
    if len(actual_positive):
        sample_indices["one_actual_churn"] = int(actual_positive[np.argmax(probabilities[actual_positive])])

    individual_paths = []
    for label, index in sample_indices.items():
        explanation = shap.Explanation(
            values=shap_values[index],
            base_values=float(explainer.expected_value),
            data=X_test.iloc[index].to_numpy(),
            feature_names=X_train.columns.tolist(),
        )
        fig = plt.figure(figsize=(10, 5))
        shap.plots.waterfall(explanation, max_display=15, show=False)
        ax = plt.gca()
        ax.set_title(f"{label}: test row {index}")
        fig.tight_layout()
        path = FEATURE_DIR / f"shap_{label}.png"
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        individual_paths.append(str(path))

    coefficients.to_csv(FEATURE_DIR / "logistic_coefficients.csv", index=False)
    shap_importance.to_csv(FEATURE_DIR / "shap_feature_importance.csv", index=False)
    return {
        "coefficient_plot": str(coefficient_plot),
        "shap_summary": str(shap_summary),
        "shap_bar": str(shap_bar),
        "individual_plots": individual_paths,
    }


def write_reports(
    grid_summary: pd.DataFrame,
    threshold_table: pd.DataFrame,
    threshold: float,
    final: FinalEvaluation,
    coefficients: pd.DataFrame,
    shap_importance: pd.DataFrame,
) -> None:
    best = grid_summary.iloc[0]
    coefficients_text = "\n".join(
        f"- `{row.feature}`: coefficient {row.coefficient:+.4f}; "
        f"absolute coefficient {row.absolute_coefficient:.4f}"
        for row in coefficients.head(15).itertuples(index=False)
    )
    shap_text = "\n".join(
        f"- `{row.feature}`: mean |SHAP| {row.mean_absolute_shap:.4f}"
        for row in shap_importance.head(15).itertuples(index=False)
    )
    interpretation = f"""# Model interpretation

## Model selection

The tuned Logistic Regression was selected from the training/CV candidate
stage because the original comparison showed its CV recall was highest
(0.801) while F1 remained close to XGBoost (0.629 versus 0.630). This choice
prioritizes identifying actual churners before considering outreach precision.
The test set was not used to select hyperparameters or threshold.

## Hyperparameter tuning

The training-only 5-fold grid search tested regularization strength alpha
values of 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, and 10.0 plus L1 ratios of
0.0, 0.25, 0.5, 0.75, and 1.0. The search refitted on recall.
The measured best validation row had alpha `{best.param_alpha}` and L1 ratio
`{best.param_l1_ratio}` with mean CV recall {best.mean_test_recall:.4f}, precision
{best.mean_test_precision:.4f}, F1 {best.mean_test_f1:.4f}, and ROC-AUC
{best.mean_test_roc_auc:.4f}.

## Threshold selection

The threshold was investigated using out-of-fold predictions from the tuned
model on training data only. The rule required validation recall of at least
{MIN_VALIDATION_RECALL:.2f} and then selected the threshold with the highest
validation F1. The selected threshold was **{threshold:.3f}**.

This is the precision-recall trade-off: lowering the threshold tends to flag
more customers and recover more actual churners, but can increase false
positives and unnecessary outreach. Raising it can reduce false positives but
miss more actual churners.

## Final untouched-test evaluation

- Accuracy: {final.accuracy:.4f}
- Precision: {final.precision:.4f}
- Recall: {final.recall:.4f}
- F1: {final.f1:.4f}
- ROC-AUC: {final.roc_auc:.4f}
- Confusion matrix: TN={final.true_negative}, FP={final.false_positive},
  FN={final.false_negative}, TP={final.true_positive}

The threshold changed the class decisions; ROC-AUC was evaluated from the
probability ranking and is threshold-independent.

## Interpretation

The model's coefficients and SHAP values are explanations of patterns learned
from this dataset. They do not prove that changing a feature will cause churn.
Global importance ranks features overall; individual SHAP waterfall plots show
how features moved one specific prediction above or below the expected baseline.

The tuned model, selected threshold, and explanation artifacts are saved for
reproducible review.
"""
    INTERPRETATION_REPORT.write_text(interpretation, encoding="utf-8")

    feature_report = f"""# Feature importance

## Global logistic coefficients

Coefficients are on the standardized feature scale. Positive coefficients increase
the model's log-odds for `Yes=1`; negative coefficients decrease it. Their size
does not by itself equal business causation or a percentage probability change.

{coefficients_text}

The coefficient plot is in
[`logistic_coefficients.png`](feature_importance/logistic_coefficients.png).

## Global SHAP

SHAP shows how much each prepared feature contributed to predictions compared
with the linear-model baseline. Mean absolute SHAP ranks overall contribution
magnitude; it does not imply direction or causation. The summary beeswarm
shows both the direction of each contribution and the range across customers.

{shap_text}

Plots:

- [`shap_summary_beeswarm.png`](feature_importance/shap_summary_beeswarm.png)
- [`shap_global_bar.png`](feature_importance/shap_global_bar.png)
- [`logistic_coefficients.png`](feature_importance/logistic_coefficients.png)

Individual prediction waterfall plots are saved with names beginning
`shap_` in the feature-importance directory.

## Limits

Both coefficient and SHAP explanations are based on model associations in the
observed dataset. Correlated features can split or share importance, categorical
one-hot columns reflect the encoded model, and a SHAP contribution is not a
claim that changing the feature would cause the predicted outcome. Unobserved
variables and data shift can also change interpretation.
"""
    FEATURE_REPORT.write_text(feature_report, encoding="utf-8")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = load_data()
    model, grid_summary = tune_model(X_train, y_train)
    threshold, threshold_table = investigate_threshold(model, X_train, y_train)
    final = evaluate_test(model, X_test, y_test, threshold)

    grid_summary.to_csv(EVAL_DIR / "tuned_logistic_cv_results.csv", index=False)
    threshold_table.to_csv(EVAL_DIR / "threshold_validation_results.csv", index=False)
    (EVAL_DIR / "final_tuned_evaluation.json").write_text(
        json.dumps(asdict(final), indent=2),
        encoding="utf-8",
    )
    joblib.dump(model, EVAL_DIR / "tuned_logistic_model.joblib")

    save_threshold_plot(threshold_table, threshold)
    save_final_test_plots(model, X_test, y_test, final)
    coefficients = pd.read_csv(FEATURE_DIR / "logistic_coefficients.csv") if (
        FEATURE_DIR / "logistic_coefficients.csv"
    ).exists() else pd.DataFrame()
    shap_importance = pd.read_csv(FEATURE_DIR / "shap_feature_importance.csv") if (
        FEATURE_DIR / "shap_feature_importance.csv"
    ).exists() else pd.DataFrame()

    plot_paths = save_feature_plots(model, X_train, X_test, y_test)
    coefficients = pd.read_csv(FEATURE_DIR / "logistic_coefficients.csv")
    shap_importance = pd.read_csv(FEATURE_DIR / "shap_feature_importance.csv")
    write_reports(
        grid_summary,
        threshold_table,
        threshold,
        final,
        coefficients,
        shap_importance,
    )

    print(json.dumps(asdict(final), indent=2))
    print("Feature plots:", json.dumps(plot_paths, indent=2))


if __name__ == "__main__":
    main()
