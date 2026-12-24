# Churn prediction pipeline

The complete saved inference pipeline combines the training-fitted preprocessing
and the tuned binary Logistic Regression classifier. It is not a notebook-only
model and can be loaded independently.

## Saved artifacts

- Pipeline: [`churn_pipeline.joblib`](../models/churn_pipeline.joblib)
- Metadata: [`model_metadata.json`](../models/model_metadata.json)
- Prediction function: [`predict.py`](../src/predict.py)

## Prediction API

`src/predict.py` provides `predict_churn(record, **options)` and a dict-oriented
`predict_churn_dict(record, **options)` convenience function.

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

The response is a `PredictionResult` dataclass. `predict_churn_dict` returns the
same fields as a dictionary.

## Input validation

The function requires all 19 original predictive fields. It:

- rejects missing fields,
- rejects negative numeric values,
- rejects nonnumeric tenure or charge values,
- validates `SeniorCitizen` as 0 or 1,
- validates each categorical field against its observed labels,
- excludes `customerID` and never requests or stores it in the response.

Extra fields such as `customerID` are not required and are not used by the
predictive feature frame.

## Threshold and risk bands

The positive class is `Yes`. The selected decision threshold is **0.540**.
The default risk bands are documented in model metadata:

- Low: probability below 0.35
- Medium: probability from 0.35 to below 0.54
- High: probability from 0.54 through 1.0

Risk labels and the numeric threshold are configurable in `predict_churn`.

## Complete held-out verification

The complete pipeline was fitted only on the 5,634 training records. The
untouched 1,409 test records were used only to verify the saved pipeline.
At threshold 0.540, the complete-pipeline held-out metrics were:

- Accuracy: 0.7530
- Precision: 0.5240
- Recall: 0.7594
- F1: 0.6201
- ROC-AUC: 0.8417
- TN=777, FP=258, FN=90, TP=284

The slight difference from the earlier standalone transformed-matrix evaluation
is only the verification of a newly assembled complete pipeline under its exact
raw-input preprocessing. No test row was used to fit the pipeline.

## Reuse

Another Python file can import `predict_churn` from `src.predict`, validate a
dictionary, and load the saved pipeline/metadata each call. For high-throughput
use, callers can load the pipeline once, but the returned interface currently
keeps loading explicit and safe.
