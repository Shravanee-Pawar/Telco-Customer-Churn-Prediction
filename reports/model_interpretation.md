# Model interpretation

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
The measured best validation row had alpha `3.0` and L1 ratio
`1.0` with mean CV recall 0.8020, precision
0.5187, F1 0.6298, and ROC-AUC
0.8458.

## Threshold selection

The threshold was investigated using out-of-fold predictions from the tuned
model on training data only. The rule required validation recall of at least
0.75 and then selected the threshold with the highest
validation F1. The selected threshold was **0.540**.

This is the precision-recall trade-off: lowering the threshold tends to flag
more customers and recover more actual churners, but can increase false
positives and unnecessary outreach. Raising it can reduce false positives but
miss more actual churners.

## Final untouched-test evaluation

- Accuracy: 0.7502
- Precision: 0.5201
- Recall: 0.7594
- F1: 0.6174
- ROC-AUC: 0.8411
- Confusion matrix: TN=773, FP=262,
  FN=90, TP=284

The threshold changed the class decisions; ROC-AUC was evaluated from the
probability ranking and is threshold-independent.

## Interpretation

The model's coefficients and SHAP values are explanations of patterns learned
from this dataset. They do not prove that changing a feature will cause churn.
Global importance ranks features overall; individual SHAP waterfall plots show
how features moved one specific prediction above or below the expected baseline.

The tuned model, selected threshold, and explanation artifacts are saved for
reproducible review.
