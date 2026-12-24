# Feature importance

## Global logistic coefficients

Coefficients are on the standardized feature scale. Positive coefficients increase
the model's log-odds for `Yes=1`; negative coefficients decrease it. Their size
does not by itself equal business causation or a percentage probability change.

- `MonthlyCharges`: coefficient -1.4885; absolute coefficient 1.4885
- `tenure`: coefficient -1.1634; absolute coefficient 1.1634
- `InternetService_Fiber optic`: coefficient +1.1244; absolute coefficient 1.1244
- `InternetService_DSL`: coefficient -0.8786; absolute coefficient 0.8786
- `Contract_Two year`: coefficient -0.7788; absolute coefficient 0.7788
- `Contract_Month-to-month`: coefficient +0.6696; absolute coefficient 0.6696
- `TotalCharges`: coefficient +0.4984; absolute coefficient 0.4984
- `StreamingMovies_Yes`: coefficient +0.4903; absolute coefficient 0.4903
- `StreamingTV_Yes`: coefficient +0.4770; absolute coefficient 0.4770
- `OnlineSecurity_No internet service`: coefficient -0.4165; absolute coefficient 0.4165
- `InternetService_No`: coefficient -0.4165; absolute coefficient 0.4165
- `StreamingTV_No internet service`: coefficient -0.4165; absolute coefficient 0.4165
- `TechSupport_No internet service`: coefficient -0.4165; absolute coefficient 0.4165
- `DeviceProtection_No internet service`: coefficient -0.4165; absolute coefficient 0.4165
- `OnlineBackup_No internet service`: coefficient -0.4165; absolute coefficient 0.4165

The coefficient plot is in
[`logistic_coefficients.png`](feature_importance/logistic_coefficients.png).

## Global SHAP

SHAP shows how much each prepared feature contributed to predictions compared
with the linear-model baseline. Mean absolute SHAP ranks overall contribution
magnitude; it does not imply direction or causation. The summary beeswarm
shows both the direction of each contribution and the range across customers.

- `MonthlyCharges`: mean |SHAP| 1.2731
- `tenure`: mean |SHAP| 1.0406
- `InternetService_Fiber optic`: mean |SHAP| 0.5622
- `TotalCharges`: mean |SHAP| 0.4090
- `InternetService_DSL`: mean |SHAP| 0.3651
- `Contract_Month-to-month`: mean |SHAP| 0.3335
- `Contract_Two year`: mean |SHAP| 0.2631
- `StreamingMovies_Yes`: mean |SHAP| 0.2378
- `StreamingTV_Yes`: mean |SHAP| 0.2191
- `OnlineSecurity_No internet service`: mean |SHAP| 0.1549
- `InternetService_No`: mean |SHAP| 0.1549
- `StreamingTV_No internet service`: mean |SHAP| 0.1549
- `TechSupport_No internet service`: mean |SHAP| 0.1549
- `DeviceProtection_No internet service`: mean |SHAP| 0.1549
- `OnlineBackup_No internet service`: mean |SHAP| 0.1549

Plots:

- [`shap_summary_beeswarm.png`](feature_importance/shap_summary_beeswarm.png)
- [`shap_global_bar.png`](feature_importance/shap_global_bar.png)
- [`logistic_coefficients.png`](feature_importance/logistic_coefficients.png)

Individual prediction waterfall plots are saved with names beginning
`shap_` in the feature-importance directory.

- [`shap_highest_predicted_churn.png`](feature_importance/shap_highest_predicted_churn.png)
- [`shap_lowest_predicted_churn.png`](feature_importance/shap_lowest_predicted_churn.png)
- [`shap_one_actual_churn.png`](feature_importance/shap_one_actual_churn.png)

## Limits

Both coefficient and SHAP explanations are based on model associations in the
observed dataset. Correlated features can split or share importance, categorical
one-hot columns reflect the encoded model, and a SHAP contribution is not a
claim that changing the feature would cause the predicted outcome. Unobserved
variables and data shift can also change interpretation.
