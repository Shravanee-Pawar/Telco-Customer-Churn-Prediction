# Telco Customer Churn: EDA insights

## Scope and data

This report describes the cleaned dataset at `data/processed/cleaned_telco.csv`. It is exploratory only: no model was trained, and observed associations do not prove causation.

- **Customers:** 7,043
- **Churned:** 1,869 (26.5%)
- **Retained:** 5,174 (73.5%)
- **Missing `TotalCharges`:** 11; the other 7,032 values were used where relevant. Missing values were not imputed.

The class distribution is uneven: retained customers are the larger class. Business comparisons should therefore use churn rates as well as raw counts, since counts also reflect segment size.

## Main observations

- **Contract:** Observed churn was highest for Month-to-month (42.7%, n=3,875) and lowest for Two year (2.8%, n=1,695). Contract type is a useful descriptive dimension for deciding where to review retention experiences; the difference does not show that contract terms cause churn.
- **Tenure:** Median tenure was 10 months among churned customers and 38 months among retained customers. Shorter tenure among churned customers may make early-customer experience worth examining, but the data does not explain why customers leave.
- **Gender:** The observed churn rates were 26.9% for Female and 26.2% for Male; the difference is descriptive and does not establish a cause. The small gap suggests gender alone provides little separation in this dataset and is not, by itself, a strong basis for prioritization.
- **SeniorCitizen:** churn was 41.7% for Senior (1) (n=1,142) versus 23.6% for Non-senior (0) (n=5,901). This describes a difference by the recorded senior-citizen flag; it does not establish an age-related cause.
- **Partner:** churn was 33.0% for No (n=3,641) versus 19.7% for Yes (n=3,402). This can help describe household-status segments, but does not show that partner status causes churn.
- **Dependents:** churn was 31.3% for No (n=4,933) versus 15.5% for Yes (n=2,110). This can help describe household-status segments, but does not show that dependent status causes churn.
- **InternetService:** churn was 41.9% for Fiber optic (n=3,096) versus 7.4% for No (n=1,526). This can help identify service groups for further descriptive review, not a causal service effect.
- **PaymentMethod:** churn was 45.3% for Electronic check (n=2,365) versus 15.2% for Credit card (automatic) (n=1,522). This can help identify payment groups for further descriptive review, not a causal payment effect.
- **TechSupport:** churn was 41.6% for No (n=3,473) versus 15.2% for Yes (n=2,044). This can help describe support-service groups, but does not prove support changes churn. The separate 'No internet service' category is not applicable and is not part of this Yes/No comparison.
- **OnlineSecurity:** churn was 41.8% for No (n=3,498) versus 14.6% for Yes (n=2,019). This can help describe security-service groups, but does not prove security changes churn. The separate 'No internet service' category is not applicable and is not part of this Yes/No comparison.
- **Charges:** Median monthly charges were 79.65 for churned customers and 64.43 for retained customers. Median cumulative TotalCharges were 703.55 for churned customers and 1683.60 for retained customers. These charge differences matter for understanding customer value, but TotalCharges should be interpreted alongside tenure because it accumulates over time. The distributions are skewed, so medians are included alongside the box plots. The 11 missing `TotalCharges` values were not filled.
- **Tenure bands:** Churn was 47.4% in the 0-12 months segment and 9.5% in the 49-72 months segment. This makes customer tenure a useful lifecycle lens for descriptive retention planning, not a causal explanation.
- **Monthly-charge bands:** Churn ranged from 11.2% in the lowest monthly-charge quartile; it peaked at 37.5% in (70.35, 89.85] and was 32.9% in the highest quartile. The pattern is not a simple increase at every price level, so charge bands are useful for descriptive review but do not show that price causes churn.

## Numerical medians by churn label

| measure | No | Yes |
| --- | --- | --- |
| tenure | 38.00 | 10.00 |
| MonthlyCharges | 64.43 | 79.65 |
| TotalCharges | 1683.60 | 703.55 |

## Segment churn rates

Rates are `churned / customers * 100`. Segment sizes are included to provide context; small groups can have less stable-looking percentages.

For `TechSupport` and `OnlineSecurity`, `No internet service` is a separate not-applicable category, not another form of a Yes/No add-on comparison.

### gender

| segment | customers | churned | churn_rate_pct |
| --- | --- | --- | --- |
| Female | 3488 | 939 | 26.90 |
| Male | 3555 | 930 | 26.20 |
### SeniorCitizen

| segment | customers | churned | churn_rate_pct |
| --- | --- | --- | --- |
| Non-senior (0) | 5901 | 1393 | 23.60 |
| Senior (1) | 1142 | 476 | 41.70 |
### Partner

| segment | customers | churned | churn_rate_pct |
| --- | --- | --- | --- |
| No | 3641 | 1200 | 33.00 |
| Yes | 3402 | 669 | 19.70 |
### Dependents

| segment | customers | churned | churn_rate_pct |
| --- | --- | --- | --- |
| No | 4933 | 1543 | 31.30 |
| Yes | 2110 | 326 | 15.50 |
### Contract

| segment | customers | churned | churn_rate_pct |
| --- | --- | --- | --- |
| Month-to-month | 3875 | 1655 | 42.70 |
| One year | 1473 | 166 | 11.30 |
| Two year | 1695 | 48 | 2.80 |
### InternetService

| segment | customers | churned | churn_rate_pct |
| --- | --- | --- | --- |
| DSL | 2421 | 459 | 19.00 |
| Fiber optic | 3096 | 1297 | 41.90 |
| No | 1526 | 113 | 7.40 |
### PaymentMethod

| segment | customers | churned | churn_rate_pct |
| --- | --- | --- | --- |
| Bank transfer (automatic) | 1544 | 258 | 16.70 |
| Credit card (automatic) | 1522 | 232 | 15.20 |
| Electronic check | 2365 | 1071 | 45.30 |
| Mailed check | 1612 | 308 | 19.10 |
### TechSupport

| segment | customers | churned | churn_rate_pct |
| --- | --- | --- | --- |
| No | 3473 | 1446 | 41.60 |
| No internet service | 1526 | 113 | 7.40 |
| Yes | 2044 | 310 | 15.20 |
### OnlineSecurity

| segment | customers | churned | churn_rate_pct |
| --- | --- | --- | --- |
| No | 3498 | 1461 | 41.80 |
| No internet service | 1526 | 113 | 7.40 |
| Yes | 2019 | 295 | 14.60 |

## Numeric bands

### Tenure Band

| band | customers | churned | churn_rate_pct |
| --- | --- | --- | --- |
| 0-12 months | 2186 | 1037 | 47.40 |
| 13-24 months | 1024 | 294 | 28.70 |
| 25-48 months | 1594 | 325 | 20.40 |
| 49-72 months | 2239 | 213 | 9.50 |
### Monthly Charge Quartile

| band | customers | churned | churn_rate_pct |
| --- | --- | --- | --- |
| (18.249, 35.5] | 1762 | 198 | 11.20 |
| (35.5, 70.35] | 1766 | 434 | 24.60 |
| (70.35, 89.85] | 1757 | 659 | 37.50 |
| (89.85, 118.75] | 1758 | 578 | 32.90 |

## Numeric relationship

Tenure and TotalCharges have a positive Pearson correlation (r=0.83) in records with both values. This is expected to be relevant because TotalCharges is cumulative; correlation does not establish causation.

## Charts

- [01_churn_class_distribution.png](eda_charts/01_churn_class_distribution.png)
- [02_categorical_churn_rates.png](eda_charts/02_categorical_churn_rates.png)
- [03_numeric_distributions.png](eda_charts/03_numeric_distributions.png)
- [04_numeric_boxplots_by_churn.png](eda_charts/04_numeric_boxplots_by_churn.png)
- [05_tenure_monthly_charges_relationship.png](eda_charts/05_tenure_monthly_charges_relationship.png)
- [06_numeric_correlation_heatmap.png](eda_charts/06_numeric_correlation_heatmap.png)
- [07_churn_by_tenure_and_charge_bands.png](eda_charts/07_churn_by_tenure_and_charge_bands.png)

The histograms and box plots summarize numeric distributions; the scatter plot and heatmap summarize numeric relationships. The heatmap includes numerical predictors only, excludes `Churn` and `customerID`, and uses pairwise available values for `TotalCharges`.
