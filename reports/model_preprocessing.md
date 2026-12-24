# Model preprocessing design

The positive churn class is `Yes`, encoded as `1`; `No` is encoded as `0`.
The target and `customerID` are excluded from the predictive feature matrix.
The remaining 19 source features were classified as 3 numerical features
(`tenure`, `MonthlyCharges`, `TotalCharges`) and 16 categorical features.

The 7,043 rows are split 80/20 with a fixed random seed of 42 and
stratification. This produces 5,634 training rows and 1,409 test rows.
The training split has 1,495 positive and 4,139 negative records; the test
split has 374 positive and 1,035 negative records.

Numerical features use training-only median imputation, followed by
standard scaling. Categorical features use training-only most-frequent
imputation, followed by one-hot encoding with unknown-category support.
The `ColumnTransformer` contains both branches and is fitted only on training
features. The resulting matrices have 46 columns.

The observed majority/minority ratio is about 2.77, so class weighting is
justified as an option to evaluate later. The project should not apply SMOTE
automatically. A compatible later classifier can compare
`class_weight="balanced"` against an unweighted version using validation data.

The test split is not used to fit the scaler, imputers, or encoder. It is also
not used for model selection or tuning. No model was trained in this stage.
