# Final Independent Project Review

## Review scope

This review covers repository data handling, preprocessing, EDA, machine
learning, explainability, Agentic AI, Streamlit, tests, secrets, dependencies,
and reproducibility. It is based on the actual source files and executed test
results; it does not assume an unverified live provider, deployment, or future
dataset population.

## Readiness assessment

| Component | Status | Assessment |
|---|---|---|
| Raw-data preservation | Complete | The cleaning code prevents direct source/output path overlap and writes a separate cleaned CSV. |
| Data cleaning | Complete | Missing `TotalCharges` values remain missing; no rows or target values are silently dropped. |
| EDA | Complete | Executed notebook, charts and descriptive findings are present. Findings are descriptive and avoid causation claims. |
| Feature selection | Complete | `Churn` and `customerID` are excluded from predictive features. |
| Train/test isolation | Complete | The common 80/20 stratified split uses seed 42, and preprocessing fits on training data. |
| Model comparison | Complete | Four candidate models were trained and evaluated against the same test set. |
| Threshold selection | Complete | Threshold 0.540 was investigated using training out-of-fold predictions. |
| Explainability | Complete for available artifacts | Global coefficients/SHAP are available; individual arbitrary-customer SHAP is honestly marked unavailable. |
| Deterministic agent tools | Complete | Pydantic schemas, typed outputs and safe failures are implemented and tested. |
| LangGraph workflow | Complete | Conditional routing, typed state, memory checkpointing and approval interrupt/resume are implemented and tested. |
| LLM formatting | Partially complete | Mocked structured formatting/tool-call parsing is verified. Live provider behavior is not verified. |
| Human approval | Complete for local use | No simulated action occurs before approval. It is not production authentication or authorization. |
| Streamlit application | Complete for local use | Dashboard, prediction, agent, approval and model sections passed AppTest and server health checks. |
| Tests | Complete | The current full suite contains 50 passing tests. |
| Secrets | Complete for repository rules | `.env` is ignored and `.env.example` contains placeholders only. |
| GitHub readiness | Partially complete | Documentation is ready, but generated/raw/model artifacts are intentionally excluded or require local regeneration. |

## Verified capabilities

- The raw Telco CSV remains separate from the cleaned CSV.
- Cleaning preserves all 7,043 rows and 21 columns.
- `TotalCharges` blanks remain missing; 11 blank strings were recorded.
- No exact duplicate rows or duplicate `customerID` values were found.
- The target is `Churn`; positive class is `Yes`.
- The 80/20 split contains 5,634 training rows and 1,409 test rows.
- Preprocessing uses median/mode imputation and one-hot/scale transformations
  fitted only on training data.
- Candidate comparison uses one fair held-out test set.
- The final pipeline is a complete fitted preprocessing-plus-classifier object.
- `src/predict.py` validates 19 feature fields and loads saved pipeline metadata.
- Agent tools reject unsupported categories and missing fields.
- Integer and fractional monthly/total charge values are accepted by the agent
  Pydantic schema.
- Invalid LLM configuration now falls back to visible rule-based output.
- Human approval requires `status` and `approved_by`, with `approved`,
  `rejected`, and `pending` state handling.
- A simulated approved action has `executed=False`; no real external action
  tool exists.
- Audit events contain sanitized node/tool outcomes rather than raw customer
  values or credentials.
- Streamlit local health was HTTP 200 on port 8503 after the final changes.

## Genuine issues found and fixed

### Agent numeric schema

The Pydantic customer schema originally accepted only strict floats for monthly
and total charges. Integer JSON or API values were unnecessarily rejected.
The schema now accepts strict integers or strict floats while continuing to
reject booleans and unsupported types.

Verified by a focused unit test.

### Invalid LLM configuration at graph construction

Invalid timeout, retry or temperature configuration could raise while building
the formatting node instead of continuing safely. Graph construction now
converts provider-configuration failures into the explicit rule-based fallback.

Verified by `test_invalid_llm_configuration_uses_rule_based_fallback`.

## Actual model metrics

### Candidate test metrics

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7374 | 0.5034 | 0.7834 | 0.6130 | 0.8414 |
| Decision Tree | 0.7310 | 0.4932 | 0.4840 | 0.4885 | 0.6524 |
| Random Forest | 0.7686 | 0.5561 | 0.6364 | 0.5935 | 0.8216 |
| XGBoost | 0.7530 | 0.5235 | 0.7754 | 0.6250 | 0.8381 |

### Authoritative serialized-pipeline result

Selected model: tuned Logistic Regression.

- Threshold: `0.540`
- Accuracy: `0.7530163236337828`
- Precision: `0.5239852398523985`
- Recall: `0.7593582887700535`
- F1: `0.6200873362445415`
- ROC-AUC: `0.8417318969748637`
- True negatives: 777
- False positives: 258
- False negatives: 90
- True positives: 284

The threshold and risk bands were investigated from training data only.
Accuracy is not the primary metric because the positive class is roughly 26.5%.

## Actual test results

Command:

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

Result:

- **50 tests executed**
- **50 passed**
- **0 failed**

Coverage includes data validation and cleaning, split isolation, prediction,
pipeline reload, agent tools, LangGraph routes, provider fallback, approval,
checkpoint resume, audit privacy and Streamlit AppTest navigation.

Provider tests use mocked OpenAI response objects. They verify response parsing
and tool-name parsing but do not prove live account availability, network
behavior or a provider model's current live output.

Streamlit:

- AppTest dashboard test passed.
- AppTest navigation test passed.
- Local server health endpoint returned `HTTP 200: ok`.

## Architecture summary

```text
Raw CSV
  -> cleaning validation
  -> cleaned CSV
  -> stratified train/test split
  -> training-fitted preprocessing
  -> candidate training and tuning
  -> complete joblib pipeline
  -> src/predict.py
  -> Pydantic agent tools
  -> LangGraph routing and approval interrupt
  -> optional LLM formatting
  -> Streamlit application
```

The ML pipeline owns probability and class decisions. The agent may summarize
or format those facts, but it does not execute an ML replacement calculation.
Business-rule tools create suggestions, and the human approval node is the
only gate before a simulated action.

## Known limitations and unresolved issues

1. **Live LLM tool calling is not end-to-end tested.**
   `plan_tool_calls` is implemented and unit-tested with a mock, but the
   LangGraph workflow does not currently call that method to select or execute
   tools. The graph uses deterministic conditional routing instead.

2. **No production checkpoint store.**
   MemorySaver is appropriate for local validation but loses state after a
   process restart and is not a distributed or authenticated solution.

3. **No production approval authorization.**
   The UI uses a fixed text identifier for approval. Real deployment requires
   authenticated identity, roles, authorization and durable decision storage.

4. **Raw data and model artifacts are excluded.**
   `.gitignore` excludes `data/raw/*.csv` and `models/*.joblib`. A fresh clone
   will require obtaining the dataset and rebuilding artifacts, or explicitly
   exporting approved artifacts. This is also a privacy and size safeguard.

5. **Explainability is global and precomputed.**
   Arbitrary-customer individual SHAP is not implemented. Individual plots are
   named examples and must not be presented as explanations of a new customer's
   current record.

6. **No temporal validation.**
   The benchmark does not provide a prospectively separated time period.
   Future performance may differ.

7. **No missingness uncertainty or sensitivity analysis.**
   The 11 `TotalCharges` missing values remain imputed by the preprocessing
   median for the model. Cleaning does not invent a replacement, but the
   complete pipeline should be retrained and monitored if missingness patterns
   change.

8. **No fairness audit.**
   The project does not include subgroup calibration, false-positive/negative
   comparisons or demographic impact analysis.

9. **EDA and model features are descriptive associations.**
   Coefficients, SHAP and segment rates do not prove causal impact.

10. **Streamlit secrets are not used for production auth.**
    The optional provider key belongs in environment variables. Streamlit
    secrets or a deployed secret manager should be used for hosted deployment.

11. **No cost-sensitive policy.**
    The 0.540 threshold is a documented recall/F1 compromise, but outreach and
    missed-churn costs are not calibrated against the business.

12. **Python support is narrow.**
    The verified environment uses Python 3.13 and pinned packages. Older
    interpreters or unpinned future versions may differ.

## README and GitHub readiness

The README includes architecture, setup, environment variables, commands,
folder structure, metrics, limitations and screenshot placeholders. It now
contains the final test count and the joblib dependency.

Before a public GitHub push:

- keep `.env` and virtual environments untracked;
- do not commit downloaded raw data unless licence and repository policy permit;
- decide whether to commit generated model joblib files or provide a reproducible
  build script;
- add screenshots only if they contain no private customer data;
- ensure `git status` contains only intentional deliverables;
- run dependency and secret checks again.

## Exact setup commands

### Create environment

```powershell
py -3.13 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For VS Code, select `.\\venv\\Scripts\\python.exe` as the interpreter.

### Configure optional LLM

```powershell
Copy-Item .env.example .env
```

Keep `AGENT_LLM_ENABLED=false` for fully deterministic local formatting.

When enabled, set:

```text
AGENT_LLM_ENABLED=true
AGENT_LLM_PROVIDER=openai
AGENT_LLM_MODEL=gpt-4o-mini
OPENAI_API_KEY=<your-local-key>
AGENT_LLM_TIMEOUT_SECONDS=20
AGENT_LLM_MAX_RETRIES=2
AGENT_LLM_TEMPERATURE=0
```

Never commit `.env` or print a real key.

### Rebuild project artifacts

Place the licensed Kaggle CSV at
`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`, then run:

```powershell
python -m src.data_preprocessing
python -m src.model_preprocessing
python -m src.train_model
python -m src.tune_and_explain
python -m src.build_inference_pipeline
```

Run all commands from the project root.

### Run tests

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Run notebooks

```powershell
python -m jupyter lab
```

### Run Streamlit

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

Open `http://localhost:8501` unless another port is printed.

## Suggested interview demonstration flow

1. Explain the 7,043-row historical dataset and the 26.5% positive-class rate.
2. Show the cleaning decision for the 11 missing `TotalCharges` values.
3. Demonstrate the 80/20 stratified split and 19 predictive fields.
4. Explain why recall and false negatives matter for retention.
5. Compare the candidate metrics rather than presenting accuracy alone.
6. Explain tuned Logistic Regression and threshold 0.540.
7. Show the final confusion matrix and complete-pipeline result.
8. Demonstrate coefficients/SHAP as associations, not causation.
9. Submit a valid customer in Streamlit and show the saved-pipeline output.
10. Use LangGraph to show model facts, evidence, rule IDs and pending approval.
11. Approve or reject and show that only a simulated action can occur.
12. Show audit events and the fallback behavior when the LLM is unavailable.
13. State the known limitations and next production changes.

## Potential interview questions and talking points

### How did you prevent data leakage?

The split happened before preprocessing. Only training rows were used to fit
imputers, scaling, one-hot encoding and the classifier. `Churn` and
`customerID` were excluded.

### Why Logistic Regression?

It had high measured test recall and the lowest original test false-negative
count among candidates. The tuned model was chosen for churn detection, not
because it had the highest raw accuracy.

### What is 0.540 threshold?

It is a documented decision threshold selected from training out-of-fold
predictions. It required validation recall at least 0.75 and then maximized
validation F1.

### How do you explain the model?

Coefficients show log-odds association in the encoded model; SHAP shows
contributions relative to a model baseline. Neither proves causation.

### How does the agent avoid inventing predictions?

The LangGraph prediction node calls `src/predict.py`, which loads the complete
joblib pipeline and metadata. The LLM receives only structured model facts and
cannot return or alter probability and class fields.

### What happens if the LLM fails?

The workflow records provider failure and generates a labelled rule-based
fallback from the real prediction and explicit rule IDs. The fallback cannot
modify approval or ML outputs.

### Why is human approval mandatory?

The agent recommends but does not execute external actions. The interrupt
requires an explicit approval or rejection, and approval generates a non-executing
simulated action only.

### What are the largest production gaps?

Durable checkpoint storage, authentication and authorization, live provider
validation, temporal monitoring, cost-sensitive thresholding, fairness audits,
and dataset/model version governance.
