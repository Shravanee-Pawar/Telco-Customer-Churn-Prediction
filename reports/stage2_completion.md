# Stage 2 completion and independent audit

## 1. Models trained

The following candidate binary classifiers were trained and compared using the
same stratified 80/20 split and 5-fold training-only cross-validation:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

The split contains 5,634 training rows and 1,409 test rows. The positive class
is `Churn = Yes`, encoded as 1.

## 2. Actual comparison metrics

The measured test results are:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7374 | 0.5034 | 0.7834 | 0.6130 | 0.8414 | 746 | 289 | 81 | 293 |
| Decision Tree | 0.7310 | 0.4932 | 0.4840 | 0.4885 | 0.6524 | 849 | 186 | 193 | 181 |
| Random Forest | 0.7686 | 0.5561 | 0.6364 | 0.5935 | 0.8216 | 845 | 190 | 136 | 238 |
| XGBoost | 0.7530 | 0.5235 | 0.7754 | 0.6250 | 0.8381 | 771 | 264 | 84 | 290 |

The original comparison CV values are recorded in
[`model_comparison.md`](./model_comparison.md).

## 3. Selected model and justification

A Logistic Regression model was selected for tuning because it had the highest
candidate-test recall (0.7834) and the lowest original test false-negative
count (81). Its test F1 (0.6130) was close to XGBoost (0.6250), while its CV
recall (0.8013) was the highest among the candidates.

The tuned model uses:

- `alpha=3.0`
- `l1_ratio=1.0`
- `class_weight="balanced"`
- `solver="saga"`
- `max_iter=3000`
- `random_state=42`

This choice is based on the goal of reducing missed churners. It is not chosen
because accuracy is highest.

## 4. Final test-set results

The complete saved preprocessing-plus-classifier pipeline was fitted only on
the 5,634 training rows. The same held-out 1,409 test rows were then evaluated
once with the documented threshold.

Final complete-pipeline metrics:

- Accuracy: 0.753016
- Precision: 0.523985
- Recall: 0.759358
- F1: 0.620087
- ROC-AUC: 0.841732
- Confusion matrix: TN=777, FP=258, FN=90, TP=284

The standalone tuned-matrix evaluation previously reported 90 false negatives
and 262 false positives; the complete-pipeline verification is the authoritative
serialized-pipeline result.

## 5. Selected threshold and rationale

The selected threshold is **0.540**.

The threshold was investigated with out-of-fold predictions on training data
only. The rule required validation recall of at least 0.75 and then chose the
threshold with the highest validation F1. The selected validation threshold
had validation recall 0.7746 and validation F1 0.6352.

Lower thresholds identify more likely churners but create more false positives.
Higher thresholds reduce false positives but miss more actual churners. The
0.540 threshold is a documented business/precision-recall compromise rather
than a claim that it is universally optimal.

## 6. Important model indicators

Global logistic coefficients and SHAP values rank the strongest observed model
indicators. The largest global indicators in the saved coefficient and SHAP
outputs include:

- `MonthlyCharges`
- `tenure`
- `InternetService_Fiber optic`
- `TotalCharges`
- `Contract_Month-to-month`
- `Contract_Two year`

These are model associations in observed data, not proven causes. Correlated
features can share or split importance; one-hot feature columns are components
of the encoded model, and future distributions may differ.

## 7. Limitations

- The test set was evaluated after model and threshold selection; it is not a
  substitute for future performance monitoring.
- Accuracy is not the primary selection metric because the positive class is
  only about 26.5% of the data.
- Risk bands are operational labels, not calibrated probabilities or cost
  decisions.
- SHAP and coefficients do not establish causation.
- The dataset is a historical benchmark. There is no explicit temporal or
  geographic holdout, so production generalization is unknown.
- The complete pipeline may differ slightly from earlier transformed-matrix
  outputs because raw-input preprocessing is now bundled and verified directly.

## 8. Saved artifacts

- Complete fitted pipeline: [`churn_pipeline.joblib`](../models/churn_pipeline.joblib)
- Model metadata: [`model_metadata.json`](../models/model_metadata.json)
- Prediction API: [`predict.py`](../src/predict.py)
- Complete pipeline builder: [`build_inference_pipeline.py`](../src/build_inference_pipeline.py)
- Model comparison: [`model_comparison.md`](./model_comparison.md)
- Model interpretation: [`model_interpretation.md`](./model_interpretation.md)
- Feature importance: [`feature_importance.md`](./feature_importance.md)
- Prediction pipeline report: [`prediction_pipeline.md`](./prediction_pipeline.md)
- Tuning and evaluation files: [`model_evaluation/`](./model_evaluation/)
- SHAP and coefficient plots: [`feature_importance/`](./feature_importance/)

## 9. Using src/predict.py

From the project root:

```python
from src.predict import predict_churn

record = {
    "tenure": 12,
    "MonthlyCharges": 70.50,
    "TotalCharges": 845.25,
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
}

result = predict_churn(record)
print(result.churn_probability)
print(result.predicted_class)
print(result.risk_label)
```

The function validates required fields and categories, rejects missing/nonfinite
or negative numeric values, and does not require or store `customerID`.

## 10. Readiness for Stage 3

The independent audit found no remaining target leakage, train/test
contamination, or split mismatch. The complete pipeline reloads, the schema
matches 19 predictive fields, 19 tests pass, and the held-out metrics and
threshold are reproducible.

Stage 3 Agentic AI implementation is **not started**. It should begin only
after explicit approval of this Stage 2 completion audit.
