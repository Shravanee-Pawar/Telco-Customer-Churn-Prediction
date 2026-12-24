# Telco Customer Churn data dictionary

Source: `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`

The original CSV is treated as read-only. Its target for a future churn
prediction task is `Churn`. In the inspected file, `Churn` contains `No` and
`Yes`.

| Column | Original CSV type | Likely business meaning |
|---|---|---|
| `customerID` | text | Unique identifier for a customer |
| `gender` | text | Customer's recorded gender |
| `SeniorCitizen` | integer (0/1) | Senior-citizen indicator; a binary category |
| `Partner` | text | Whether the customer has a partner |
| `Dependents` | text | Whether the customer has dependents |
| `tenure` | integer | Number of months the customer has been with the company |
| `PhoneService` | text | Whether phone service is subscribed to |
| `MultipleLines` | text | Whether the customer has multiple phone lines; `No phone service` means this does not apply |
| `InternetService` | text | Internet service type: DSL, fiber optic, or none |
| `OnlineSecurity` | text | Whether the online security add-on is included |
| `OnlineBackup` | text | Whether the online backup add-on is included |
| `DeviceProtection` | text | Whether the device protection add-on is included |
| `TechSupport` | text | Whether the technical support add-on is included |
| `StreamingTV` | text | Whether the streaming TV add-on is included |
| `StreamingMovies` | text | Whether the streaming movies add-on is included |
| `Contract` | text | Contract term |
| `PaperlessBilling` | text | Whether billing is paperless |
| `PaymentMethod` | text | Customer's payment method |
| `MonthlyCharges` | decimal number | Current recurring monthly charge |
| `TotalCharges` | text in the source | Cumulative charges; intended to be numeric, but the inspected file has 11 whitespace-only values |
| `Churn` | text | Whether the customer left the service; likely prediction target |

## Initial validation notes

- The inspected CSV has 7,043 rows and 21 columns.
- It has no duplicate rows and no Pandas null values as originally loaded.
- There are 11 whitespace-only `TotalCharges` cells. All 11 correspond to
  records with `tenure = 0`. The other nonblank `TotalCharges` values can be
  converted to numbers.
- Keep those records. Whether the blank charges should later be treated as
  missing or assigned a value is a separate preprocessing decision; this
  validation step does not modify or impute them.
