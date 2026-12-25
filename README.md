# Intelligent Telecom Customer Churn Prediction and Retention System

An end-to-end project that cleans an IBM Telco customer-churn dataset,
compares machine-learning classifiers, explains model output, and provides a
human-controlled Agentic AI retention assistant in a Streamlit application.

The saved ML pipeline is the source of churn probabilities and predicted
classes. An optional LLM only summarizes or formats structured results; it
cannot create or change a prediction.

## Business problem and motivation

Customer churn is the loss of a customer to another provider or cancellation.
A telecom provider needs to identify customers who may leave early enough to
offer authorized follow-up or review options. Outreach can be costly, so the
project reports recall and false negatives as well as accuracy and precision.

This project demonstrates a conservative decision-support workflow:

- missed churners may result in lost retention opportunities;
- false positives may cause unnecessary outreach;
- no automated action sends an offer, changes an account, or contacts a customer.

## Project objectives

- Preserve the original dataset and document cleaning decisions.
- Explore customer segments and descriptive churn patterns.
- Create a leakage-safe, reproducible train/test workflow.
- Compare binary classifiers using training cross-validation and an untouched test set.
- Explain predictions with coefficients and SHAP while documenting limits.
- Serialize the complete preprocessing-plus-model pipeline.
- Provide Pydantic tools and LangGraph orchestration with human approval.
- Present validated model output and simulated recommendations in Streamlit.

## Dataset

- **Dataset:** IBM Telco Customer Churn
- **Kaggle source:** [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Raw file:** `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Dimensions:** 7,043 rows and 21 columns
- **Target:** `Churn`
- **Positive class:** `Yes`
- **Distribution:** 1,869 `Yes` / 5,174 `No`
- **Predictive fields:** 19 fields after excluding `customerID` and `Churn`

The dataset contains tenure, service subscriptions, contract, payment,
billing, and demographic indicator fields. `customerID` is an identifier and
is not used as a feature.

### Attribution and licence

The IBM sample dataset was obtained from the BlastChar Kaggle dataset page.
Kaggle identifies the license as **"Data files © Original Authors"** rather
than a named open-data license. This repository provides attribution and
project code for learning and portfolio use; it does not claim to grant
redistribution rights.

Before redistribution or non-portfolio use, review Kaggle's current dataset
terms and the original authors' terms. Do not interpret an anonymized benchmark
as evidence of causation or as validation for a future real-world population.

## Technology stack

- Python 3.13
- Pandas and NumPy
- Scikit-learn
- XGBoost
- SHAP
- Matplotlib and Seaborn
- Pydantic
- LangGraph and LangChain Core
- OpenAI SDK
- Streamlit and Plotly
- Joblib
- unittest

## System architecture

```text
Raw CSV
  -> conservative cleaning -> cleaned CSV
  -> EDA and notebooks
  -> stratified 80/20 split
  -> fitted preprocessing + candidate comparison
  -> tuned Logistic Regression + 0.540 threshold
  -> complete Joblib pipeline
  -> src/predict.py
       -> deterministic agent tools
       -> LangGraph workflow
       -> optional LLM formatting
       -> human approval / simulated action
       -> Streamlit application
```

The implementation separates:

1. **ML facts:** saved pipeline, probability, class and threshold.
2. **Business rules:** explicit retention options and risk-band rules.
3. **LLM wording:** optional, explicitly labelled fallback or provider text.
4. **Human decision:** approval is required before a simulated action.

## Stage 1: cleaning and EDA

The cleaning stage preserved 7,043 rows and 21 columns:

- 11 blank `TotalCharges` strings, all on records with `tenure = 0`;
- no exact duplicate rows;
- no duplicate `customerID` values;
- no unexpected categories in the checked categorical fields.

The 11 `TotalCharges` blanks remain missing values; no replacement values or
records are invented or silently removed. `Churn` remains in the cleaned
dataset and is excluded from ML features.

Verified descriptive findings:

- Overall churn: **26.5%** (1,869 of 7,043).
- Month-to-month churn: **42.7%** versus **2.8%** for two-year contracts.
- Churn for 0–12 months tenure: **47.4%** versus **9.5%** for 49–72 months.
- Median monthly charges: **79.65** for churned customers and **64.43** for retained.
- Electronic-check churn: **45.3%** versus **15.2%** for credit-card (automatic).
- Churn without tech support: **41.6%** versus **15.2%** with support.

These are associations in the historical sample, not causal findings.

## Stage 2: model development

The data was split 80/20 with `random_state=42` and stratification:

- 5,634 training records
- 1,409 test records
- positive class: `Yes = 1`
- excluded: `customerID` and `Churn`
- SMOTE: not used
- test set: untouched until final evaluation

Training-only preprocessing applies median imputation and scaling to numeric
features, plus mode imputation and one-hot encoding to categorical features.

### Candidate comparison

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7374 | 0.5034 | 0.7834 | 0.6130 | 0.8414 |
| Decision Tree | 0.7310 | 0.4932 | 0.4840 | 0.4885 | 0.6524 |
| Random Forest | 0.7686 | 0.5561 | 0.6364 | 0.5935 | 0.8216 |
| XGBoost | 0.7530 | 0.5235 | 0.7754 | 0.6250 | 0.8381 |

Tuned Logistic Regression was selected for its high recall and lowest
candidate false-negative count among the comparison candidates. Tuning used
training cross-validation only.

- alpha: `3.0`
- L1 ratio: `1.0`
- class weight: `balanced`
- solver: `saga`
- maximum iterations: `3000`
- random state: `42`

### Final held-out result

Complete saved-pipeline metrics at threshold `0.540`:

| Accuracy | Precision | Recall | F1 | ROC-AUC |
|---:|---:|---:|---:|---:|
| 0.7530 | 0.5240 | 0.7594 | 0.6201 | 0.8417 |

|  | Predicted No | Predicted Yes |
|---|---:|---:|
| Actual No | TN 777 | FP 258 |
| Actual Yes | FN 90 | TP 284 |

Accuracy is not the primary metric because 26.5% of the data is the positive
class. Risk bands are:

- Low: probability below `0.35`
- Medium: probability from `0.35` to below `0.54`
- High: probability from `0.54` through `1.0`

The threshold was selected from training out-of-fold predictions using a
validation recall floor of 0.75 followed by highest validation F1.

## Explainability and limitations

The project includes Logistic Regression coefficients, global SHAP importance,
SHAP beeswarm plots, and selected individual prediction plots. These methods
describe model associations only. Correlated features can split importance,
one-hot columns reflect encoded categories, and neither coefficients nor SHAP
proves a causal relationship or the effect of changing a feature.

## Stage 3: Agentic AI workflow

LangGraph provides typed state and conditional routing:

1. Receive a customer record.
2. Validate 19 required fields.
3. Call `src/predict.py`.
4. Preserve actual probability, class, threshold and risk label.
5. Decide whether additional explanation/investigation is useful.
6. Read available explanation output.
7. Apply explicit retention strategy rules.
8. Format a structured recommendation.
9. Pause with approval state `pending`.
10. Resume for approved/rejected status.
11. Record a simulated action or rejection and sanitized audit events.

Deterministic tools:

- `validate_customer_tool`
- `churn_prediction_tool`
- `explainability_tool`
- `customer_investigation_tool`
- `retention_strategy_tool`

The LangGraph checkpointer is in-memory and resumable in-process. It is not a
durable production checkpoint store. No real account, email, SMS or discount
action is implemented.

## Streamlit application

The application contains:

- Executive dashboard
- Customer churn prediction
- Agentic AI investigation
- Human approval
- Model information

It reuses the cleaned dataset, saved pipeline, metadata, reports and agent
modules. It does not execute real customer changes.

## Installation

### Windows PowerShell

```powershell
py -3.13 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If script execution is blocked:

```powershell
.\venv\Scripts\activate.bat
```

### VS Code setup

1. Open the project root in VS Code.
2. Run **Python: Select Interpreter**.
3. Select `.\\venv\\Scripts\\python.exe`.
4. Open a new PowerShell terminal in the project root.
5. Run the commands below.

## Environment variables

Copy the placeholder example:

```powershell
Copy-Item .env.example .env
```

The example contains:

```text
AGENT_LLM_ENABLED=false
AGENT_LLM_PROVIDER=openai
AGENT_LLM_MODEL=gpt-4o-mini
OPENAI_API_KEY=replace-with-your-key
AGENT_LLM_TIMEOUT_SECONDS=20
AGENT_LLM_MAX_RETRIES=2
AGENT_LLM_TEMPERATURE=0
```

Set `AGENT_LLM_ENABLED=true` and provide a real key locally only for live
provider formatting. Never commit `.env` or print a key. Missing credentials,
timeouts and provider failures produce an explicitly labelled rule-based
fallback. Retries are bounded and cannot change ML results.

## Running the project

### Clean the dataset

```powershell
python -m src.data_preprocessing
```

### Prepare and train

```powershell
python -m src.model_preprocessing
python -m src.train_model
python -m src.tune_and_explain
python -m src.build_inference_pipeline
```

Run these commands from the repository root.

### Run tests

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

The verified full suite contains 50 tests. Provider tests use mocked responses
and do not make external API calls.

### Run notebooks

```powershell
python -m jupyter lab
```

Open `notebooks/01_data_analysis.ipynb`,
`notebooks/02_model_preparation.ipynb`,
`notebooks/03_model_training.ipynb`, and
`notebooks/04_model_interpretability.ipynb`.

### Run Streamlit

```powershell
python -m streamlit run app.py
```

Or:

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

Open the URL printed in the terminal, usually `http://localhost:8501`.

## Project folder structure

```text
.
|-- app.py
|-- README.md
|-- requirements.txt
|-- .env.example
|-- data/
|   |-- raw/
|   `-- processed/
|-- models/
|   |-- churn_pipeline.joblib
|   `-- model_metadata.json
|-- notebooks/
|-- src/
|   |-- data_validation.py
|   |-- data_preprocessing.py
|   |-- model_preprocessing.py
|   |-- train_model.py
|   |-- tune_and_explain.py
|   |-- build_inference_pipeline.py
|   |-- predict.py
|   |-- ui_components.py
|   `-- agent/
|-- tests/
`-- reports/
    |-- stage1_completion.md
    |-- stage2_completion.md
    |-- stage3_completion.md
    |-- eda_charts/
    |-- model_evaluation/
    `-- feature_importance/
```

## Screenshots

Add completed screenshots here when available:

### Executive dashboard

![Executive dashboard screenshot](docs/screenshots/executive-dashboard.png)

### Churn prediction

![Churn prediction screenshot](docs/screenshots/churn-prediction.png)

### Agent investigation and approval

![Agent approval screenshot](docs/screenshots/agent-approval.png)

These are placeholders until application screenshots are added.

## Limitations

- The benchmark is historical and may not represent current customers.
- No temporal, geographic or prospectively collected holdout is available.
- The 11 missing `TotalCharges` values remain missing.
- Coefficients and SHAP describe associations, not causation.
- The threshold is an operating choice, not a universally optimal threshold.
- The model can produce false positives and false negatives.
- Risk bands are not calibrated clinical or financial probabilities.
- Agent checkpoints are in-memory and are not durable across restart.
- Approval state is application-level, not production authentication.
- Live LLM availability and cost require a real provider account.
- The dataset lacks real-time service events and customer-support history.

## Ethical considerations

- Use predictions as decision support, not automatic judgments about people.
- Do not deny or degrade service solely from an ML score.
- Use retention offers only with authorized, explicit business rules.
- Minimize collection and logging of customer data.
- Never store API keys in source control, notebooks or audit logs.
- Review model and outreach performance for differences across demographic
  groups before real deployment.
- Keep a human accountable for approval and customer-facing decisions.
- Do not claim SHAP or coefficients prove causal effects or guaranteed outcomes.

## Future improvements

- Add durable LangGraph checkpoint storage.
- Add authenticated approval roles and authorization logging.
- Add probability calibration and cost-sensitive threshold analysis.
- Add temporal validation and drift monitoring.
- Add fairness, calibration and subgroup-performance reports.
- Add live CRM integration only behind controlled authorization.
- Add provider-agnostic structured LLM configuration.
- Add Docker deployment and environment-specific configuration.
- Add authenticated API endpoints if Streamlit is not the final interface.

## Dataset acknowledgement

This project uses the IBM Telco Customer Churn sample dataset distributed
through Kaggle by BlastChar. IBM and Kaggle remain the original/dataset
distribution sources for attribution; Kaggle does not grant this repository
an additional license beyond the dataset page terms.
