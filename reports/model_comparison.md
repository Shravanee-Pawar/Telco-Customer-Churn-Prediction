# Model comparison

## Method

Four candidate models were compared using the Stage 2 80/20 stratified split:
5,634 training records and 1,409 untouched test records. Positive class is
`Yes = 1`. A 5-fold stratified cross-validation was run on training data.
The test set was evaluated once per fitted candidate after training and CV.
No test rows were used for fitting or model selection.

## Cross-validation and test results

CV values are 5-fold mean scores.

| name | cv_accuracy | cv_precision | cv_recall | cv_f1 | cv_roc_auc | test_accuracy | test_precision | test_recall | test_f1 | test_roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.749 | 0.518 | 0.801 | 0.629 | 0.846 | 0.737 | 0.503 | 0.783 | 0.613 | 0.841 |
| Decision Tree | 0.744 | 0.518 | 0.502 | 0.510 | 0.667 | 0.731 | 0.493 | 0.484 | 0.489 | 0.652 |
| Random Forest | 0.774 | 0.564 | 0.646 | 0.602 | 0.822 | 0.769 | 0.556 | 0.636 | 0.594 | 0.822 |
| XGBoost | 0.760 | 0.534 | 0.771 | 0.630 | 0.844 | 0.753 | 0.523 | 0.775 | 0.625 | 0.838 |

## Confusion matrices

- **Logistic Regression:** TN=746, FP=289, FN=81, TP=293
- **Decision Tree:** TN=849, FP=186, FN=193, TP=181
- **Random Forest:** TN=845, FP=190, FN=136, TP=238
- **XGBoost:** TN=771, FP=264, FN=84, TP=290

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
**Logistic Regression** is the leading choice here. It had test recall
0.783, precision 0.503,
F1 0.613, and ROC-AUC 0.841.
**Logistic Regression** had the lowest false-negative count
(81), which is relevant if the business objective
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
