# Data cleaning summary

## Input and output

- Input: `D:\Telco-Customer-Churn-Prediction\data\raw\WA_Fn-UseC_-Telco-Customer-Churn.csv`
- Output: `D:\Telco-Customer-Churn-Prediction\data\processed\cleaned_telco.csv`
- Rows: 7043 before, 7043 after
- Columns: 21 before, 21 after
- Rows or columns deleted: 0
- Target: `Churn`; preserved unchanged and not transformed as a feature

## Initial quality checks

- Null/missing values: None (0)
- Blank/whitespace-only strings: `TotalCharges`: 11
- Exact duplicate rows: 0
- Duplicate `customerID` values: 0
- Unexpected categorical values:
- None found.

## Cleaning decisions and counts

- Numeric conversion: `SeniorCitizen`: 7043, `tenure`: 7043, `MonthlyCharges`: 7043, `TotalCharges`: 7032 nonblank values converted/validated per column.
- Blank numeric values represented as missing: `TotalCharges`: 11.
- Known categorical values trimmed: None.
- Exact duplicate rows after cleaning: 0; duplicate rows and identifiers are reported, never dropped.
- Missing values in the cleaned data: `TotalCharges`: 11
- Domain-check counts (reported, not silently corrected):
- SeniorCitizen outside {0, 1}: 0
- tenure below 0: 0
- MonthlyCharges below 0: 0

`TotalCharges` blanks are represented as missing numeric values (`<NA>` in
memory and blank cells in CSV). They are not imputed, and their records remain
in the output. Known category labels are trimmed only when the trimmed text
matches a recognized label. Unknown labels are retained and listed for review.
Nonblank invalid or non-finite values in numeric candidate columns cause a
clear error instead of being silently coerced to missing.

The original CSV is read-only. This step does not encode categories, scale
features, select model inputs, or train a model.
