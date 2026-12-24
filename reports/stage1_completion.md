# Stage 1 completion and audit

## 1. Work completed

- Inspected and schema-checked the IBM Telco churn CSV.
- Added read-only loading and inspection in [`data_validation.py`](../src/data_validation.py).
- Added conservative, reusable cleaning in [`data_preprocessing.py`](../src/data_preprocessing.py).
- Preserved the raw CSV, retained the target column, and generated a separate processed CSV.
- Created and executed the descriptive EDA notebook. No model was trained.

## 2. Dataset dimensions

The raw dataset and cleaned output each contain **7,043 rows and 21 columns**. The target is `Churn`, with 1,869 `Yes` labels and 5,174 `No` labels.

## 3. Cleaning decisions and impact

- Pandas found **0 null values** in the raw CSV; inspection separately found **11 whitespace-only `TotalCharges` cells**.
- All 11 blank `TotalCharges` entries occur on records with `tenure = 0`. The other 7,032 charge values converted to numeric.
- In the cleaned CSV, `TotalCharges` is numeric and the 11 blank values remain missing. They were not imputed, and **no rows were removed**.
- There were **0 exact duplicate rows** and **0 duplicate `customerID` values**.
- No unexpected categories or checked invalid numeric/domain values were found. No categorical labels needed trimming.
- `Churn` remains in the output unchanged and is excluded from feature transformations.
- The raw file's SHA-256 remained `88BE4B93FBE0CC83421AF1C503794C97C342ECA914C1576DB7C276E61D61358A` after the cleaning run.

## 4. Key EDA findings

- **Overall churn:** 1,869 / 7,043 customers, or **26.5%**. The remaining 73.5% are labeled `No`.
- **Contract:** observed churn was **42.7%** for month-to-month customers and **2.8%** for two-year customers.
- **Tenure:** churn was **47.4%** in the 0–12 month band and **9.5%** in the 49–72 month band. Median tenure was 10 months for churned customers and 38 months for retained customers.
- **Services and payment:** churn was 41.6% for customers without tech support versus 15.2% with it; for online security the corresponding rates were 41.8% and 14.6%. `No internet service` is a separate not-applicable category, not part of those Yes/No comparisons. Electronic-check customers had a 45.3% churn rate versus 15.2% for credit-card customers.
- **Charges:** median monthly charges were 79.65 for churned customers and 64.43 for retained customers. Median `TotalCharges` were 703.55 and 1,683.60, respectively; interpret cumulative charges alongside tenure and the 11 missing values.
- **Numerical relationship:** tenure and `TotalCharges` had a Pearson correlation of **0.83** among records with both values. Correlation does not establish causation.

These are descriptive rates and associations from this dataset; they do not establish why a customer churned or that any listed factor caused churn.

## 5. Generated files

- Cleaned dataset: [`cleaned_telco.csv`](../data/processed/cleaned_telco.csv)
- EDA notebook: [`01_data_analysis.ipynb`](../notebooks/01_data_analysis.ipynb)
- EDA findings: [`eda_insights.md`](./eda_insights.md)
- Cleaning summary: [`data_cleaning.md`](./data_cleaning.md)
- Data dictionary: [`data_dictionary.md`](./data_dictionary.md)
- Charts: [`eda_charts/`](./eda_charts/)
  - `01_churn_class_distribution.png`
  - `02_categorical_churn_rates.png`
  - `03_numeric_distributions.png`
  - `04_numeric_boxplots_by_churn.png`
  - `05_tenure_monthly_charges_relationship.png`
  - `06_numeric_correlation_heatmap.png`
  - `07_churn_by_tenure_and_charge_bands.png`
- Focused tests: [`test_data_validation.py`](../tests/test_data_validation.py) and [`test_data_preprocessing.py`](../tests/test_data_preprocessing.py)

## 6. Known limitations

- The 11 missing `TotalCharges` values remain missing; this stage intentionally chose not to impute them.
- Segment rates are unadjusted descriptive comparisons. No uncertainty intervals, hypothesis tests, causal analysis, or model evaluation were performed.
- `SeniorCitizen` is a 0/1 indicator; the dataset does not provide exact age.
- This EDA covers the provided benchmark dataset only. It does not establish that the same patterns hold for current customers or future periods.

## 7. Verification

- `data_preprocessing.py` ran successfully and regenerated the processed CSV and cleaning summary.
- `data_validation.py` ran successfully against the raw CSV and reported 7,043 rows, 21 columns, 11 blank `TotalCharges` strings, no duplicate rows, and no unexpected categories.
- The processed CSV was verified to have 7,043 rows and 21 columns; its customer IDs and `Churn` values match the raw data, and reloading it reads `TotalCharges` as numeric with 11 missing values.
- **All 7 unit tests passed.**
- The notebook was executed from beginning to end after the processed CSV was regenerated: **7 code cells executed, 0 cell errors, and 7 chart images embedded**. The 7 PNG chart files were also verified in `reports/eda_charts/`.
- The original CSV hash was unchanged.

Stage 1 was complete before the separately approved model-data preparation work began. That later step prepared a train/test split only; no model was trained.
