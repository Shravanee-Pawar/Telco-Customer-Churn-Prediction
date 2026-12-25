# Streamlit UI/UX Redesign Report

## Initial repository audit

- Branch: `feature/ui-change`
- The repository used a functional single-file Streamlit interface.
- Existing work was preserved; no reset or checkout was performed.
- The baseline suite contained **50 tests**, and all 50 passed.
- The application used `app.py`, `src/ui_components.py`, `src/predict.py`,
  LangGraph workflow modules, saved model artifacts and Streamlit AppTest.
- There was no existing `.streamlit/config.toml`.
- The current UI exposed Stage 3 development text in the sidebar.
- Investigation and approval screens exposed structured dictionaries and raw
  workflow/audit fields directly.
- The existing candidate metrics, saved-pipeline metrics and 19-field model
  schema were identified from source and metadata.

## Existing UI problems identified

- Developer-oriented technical labels and payload rendering.
- A generic navigation radio without a complete enterprise application feel.
- Repeated vertical/raw JSON presentation.
- Basic KPI and chart styling.
- Prediction factors were shown in a less readable format.
- Agent workflow events did not have a clear human-readable timeline.
- Human approval and audit history could be difficult for a business user.
- No centralized presentation adapters for labels, status, timestamps or
  retained/escaped text.

## Design decisions

- Retained native Streamlit components and the existing sidebar radio navigation.
- Added a restrained light theme using the requested navy, teal and semantic
  status colors.
- Added reusable cards, page headers, status labels, audit summaries,
  workflow timeline helpers and chart helpers in `src/ui_components.py`.
- Kept model, agent and approval backend calls unchanged.
- Kept the 19 feature names and category values unchanged.
- Kept raw technical payloads only in collapsed technical details.
- Used HTML only for centralized, escaped presentation cards and CSS.

## Files changed

### Added

- `.streamlit/config.toml`
- `reports/ui_ux_redesign_report.md`

### Updated

- `app.py`
- `src/ui_components.py`
- `tests/test_streamlit_app.py`
- `README.md`

No data, model pipeline, model metadata, preprocessing, Agentic AI business
rules or threshold files were modified.

## Improvements by page

### Executive Dashboard

- Added four aligned KPI cards.
- Added an actual-data donut chart for customer distribution.
- Added contract, tenure and payment churn charts.
- Added concise insight cards with actual dataset statistics and limitations.
- Kept all values calculated from the cleaned dataset.

### Churn Prediction

- Organized all 19 model fields into Customer Profile, Account and Billing,
  Connectivity and Additional Services sections.
- Added friendly labels while preserving exact backend field names and values.
- Added a prominent Predict Churn Risk action.
- Added loading, outdated-input, success and missing-artifact states.
- Added probability, predicted outcome, risk, threshold and global factor
  context.
- Added an action to prepare the same validated record for Agent Investigation.

### Agent Investigation

- Replaced raw primary-screen JSON with a structured summary and customer
  snapshot.
- Added a human-readable workflow timeline.
- Added readable observation, model-risk and model-context sections.
- Added recommendation cards mapped from actual rule IDs.
- Added the recommendation formatting source distinction.
- Moved technical payloads and tool traces to collapsed technical details.
- Preserved LangGraph routing and fallback behavior.

### Human Approval

- Added a clear Pending Review, Approved or Rejected status.
- Added structured proposed-action cards.
- Preserved the existing approve/reject commands and checkpoint thread.
- Prevented repeated decisions after the session is marked approved/rejected.
- Added a visible simulation-only safety notice.
- Replaced the raw audit dataframe with a readable activity timeline/table.
- Moved complete audit payloads into collapsed technical details.

### Model Information

- Added model name, version and threshold cards.
- Added five saved-pipeline performance cards.
- Added percentage formatting and a concise metric guide.
- Added the candidate test comparison table and chart.
- Retained confusion-matrix and global SHAP evidence when artifacts exist.
- Added limitations and collapsed technical metadata.

## Tagline removal

The user-facing text **"Stage 3 decision-support application"** was removed
from the sidebar. No equivalent Stage 3 development tagline remains in normal
application navigation. Stage references remain in historical reports only.

## Backend components preserved

The redesign does not retrain or modify:

- `Churn`
- `customerID`
- the 19 predictive fields
- the 0.540 selected threshold
- Low/Medium/High risk band boundaries
- the saved preprocessing-plus-model pipeline
- LangGraph nodes, edges or conditional routes
- business rule IDs or options
- human approval and rejection mechanics
- audit event creation
- optional LLM configuration or rule-based fallback

## Prediction regression

Representative baseline and final predictions use the saved pipeline directly.

| Profile | Baseline probability | Baseline class | Baseline risk |
|---|---:|---|---|
| Low | 0.0087897859 | No | Low |
| Medium | 0.5297045664 | No | Medium |
| High | 0.8563968836 | Yes | High |

The medium profile used `tenure=18`, `MonthlyCharges=65.00`,
`TotalCharges=1170.00`, `DSL`, `Month-to-month`, and
`Mailed check`.

The UI does not reproduce or change these values; it formats the actual
`PredictionResult` returned by `src/predict.py`.

## Tests

### Baseline

- Original redesign baseline: **50 tests passed**, 0 failed.
- Mandatory cleanup baseline: **53 tests passed**, 0 failed.

### Final after UI and cleanup verification

- Command: `.\\venv\\Scripts\\python.exe -m unittest discover -s tests -v`
- Result: **54 tests passed**, 0 failed.
- Added Streamlit tests verify:
  - the dashboard and all five navigation states;
  - no development-stage tagline;
  - no raw `st.json` rendering;
  - all 19 prediction fields;
  - valid prediction submission;
  - no AppTest runtime exceptions.

Additional verification:

- Python syntax compilation passed.
- `pip check` reported no broken requirements.
- Streamlit local health endpoint returned `HTTP 200: ok` on port 8501.
- Pytest was not run because it is not installed and the repository has no
  pytest configuration. The repository-supported test runner is unittest.

## Mandatory cleanup and visual verification

The live application was launched on `http://localhost:8501` with browser
automation. It loaded successfully and the browser title showed
`Retention Intelligence`.

Removed user-facing branding and controls:

- sidebar description "Churn risk and retention decision support";
- sidebar simulation badge;
- repeated Agent Investigation simulation banner;
- repeated Human Approval simulation banner;
- user-facing phrase "simulated action" in approval feedback;
- development-stage and testing-style labels found in application source;
- Plotly chart mode bars are hidden;
- Streamlit toolbar and decoration styling is minimized through `.streamlit/config.toml`.

Operational safety remains visible as:

```text
No external customer action is performed.
```

Human approval/rejection, audit logging, deterministic tools and LangGraph
routing remain unchanged.

Visual and functional browser verification:

- Executive Dashboard rendered 7,043 customers, 5,174 retained, 1,869 churned,
  and a 26.5% churn rate.
- Churn Prediction showed all 19 input fields in compact sections.
- Agent Investigation showed the live 73.7% high-risk example and human-readable
  workflow, evidence and recommendations.
- Human Approval showed Pending Review and live approval produced an Approved
  state with no executed external action.
- A live low-risk investigation produced 0.9% probability and rejection changed
  the approval state to Rejected with no external action.
- Model Information showed version 1.0.0, threshold 0.540, saved-pipeline
  metrics and candidate comparison data.
- Browser widths 1280 px, 768 px and 390 px reported body widths equal to the
  viewport, with no horizontal page overflow.
- Session screenshots were captured through the browser for dashboard,
  prediction, pending approval, model information and mobile model information.
  Screenshot files were not persisted into the repository.

## Remaining limitations

- The existing LangGraph checkpointer is in-memory.
- Application approval is not production authentication or authorization.
- Live provider calls were not tested with real credentials.
- No arbitrary-customer individual SHAP waterfall is displayed.
- No screenshots or browser-layout measurements are available.
- Production deployment should add authenticated sessions and durable
  checkpoint storage.

## Launch command

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

Open `http://localhost:8501` unless another port is printed.

## Suggested commit message

```text
Redesign Streamlit retention dashboard with accessible UI and preserved backend workflows
```
