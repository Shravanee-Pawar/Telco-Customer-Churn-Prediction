# Agentic AI Customer Retention Assistant - architecture proposal

## Purpose and scope

The proposed assistant supports employee review of a Telco customer record.
It does not replace the statistical model or make customer-facing changes.
The saved `src/predict.py` and `churn_pipeline.joblib` remain the source of
churn probabilities and predicted classes.

The implementation will be:

- Informational: summarize the customer's risk and relevant model signals.
- Rule-based: recommend retention actions only from explicit business rules.
- Human-controlled: require approval before a simulated action is recorded.
- Non-destructive: never change an account, send a message, or issue a discount.

The first implementation should use an API or console entry point rather than
connecting directly to a live customer system.

## Repository findings

Stage 1 and Stage 2 reports confirm:

- The cleaned dataset has 7,043 rows and 21 columns.
- `Churn` is the target, positive class `Yes = 1`, negative class `No = 0`.
- `customerID` and `Churn` are excluded from predictive features.
- The test split contains 1,409 records and was kept separate from training.
- The selected threshold is 0.540.
- The complete pipeline is saved in `models/churn_pipeline.joblib`.
- Metadata is saved in `models/model_metadata.json`.
- `src/predict.py` validates 19 feature fields and returns:
  - `churn_probability`
  - `predicted_class`
  - `risk_label`
  - `threshold`
- The complete-pipeline held-out metrics are accuracy 0.7530, precision
  0.5240, recall 0.7594, F1 0.6201, and ROC-AUC 0.8417.

The current environment does not have LangGraph or a common LLM provider
SDK installed. This is a design phase, so no package or credential setup has
been changed.

## Proposed architecture

The workflow is a LangGraph directed state machine with deterministic tools and
one optional LLM reasoning node.

```text
START
  |
  v
Validate Customer Input
  |-- invalid --> Format Validation Error --> END
  v
Predict Churn
  |-- tool error --> Format Tool Error --> END
  v
Investigate Customer
  |
  v
Explain Prediction
  |
  v
Choose Retention Strategy
  |
  v
Present Proposal
  |
  v
Human Approval
  |-- reject/modify --> Record Rejection --> END
  |-- approve --> Simulate Approved Action --> END
```

Human approval is a state interruption, not an autonomous step. The graph pauses
and resumes only after an explicit approve, reject, or modify request.

## Typed state

A Pydantic-based state model is recommended, with no free-text prediction fields
overlapping validated model outputs.

```python
class AgentState(BaseModel):
    request_id: str
    customer: CustomerInput
    prediction: PredictionOutput | None = None
    investigation: InvestigationResult | None = None
    explanation: ExplanationResult | None = None
    proposed_strategy: RetentionProposal | None = None
    approval_status: Literal["pending", "approved", "rejected", "modified"] = "pending"
    audit_events: list[AuditEvent] = []
    errors: list[WorkflowError] = []
```

Because LangGraph state updates may merge dictionaries, use a graph reducer for
audit events and errors or append immutable event objects explicitly.

## Tool schemas

### 1. Customer input validation

Python/Pydantic validates all 19 model fields before any tool call:

- 3 numeric fields: `tenure`, `MonthlyCharges`, `TotalCharges`
- 16 categorical fields
- `SeniorCitizen` is a binary 0/1 integer
- no `customerID` is needed or stored as a model input

Invalid values return a typed `ToolError` with a field name and safe message.

### 2. Churn prediction tool

The tool calls `predict_churn(record)` from `src/predict.py`.

It must return and preserve:

- churn probability
- predicted class
- risk label
- selected threshold

It must never accept a precomputed probability or LLM-generated prediction.

### 3. Explainability tool

The explainability tool uses:

- precomputed SHAP/global importance artifacts, or
- saved coefficient and SHAP data

For this stage, it should:

- identify the top named prepared features,
- explain only model association,
- avoid product-cause or counterfactual claims,
- support individual explanations only for one of the synthetic examples or
  a user-provided record when a compatible explanation can be computed.

SHAP is not needed for action authorization. It is diagnostic context.

### 4. Customer investigation tool

To avoid inventing CRM access, this deterministic tool summarizes fields already
present in the customer input:

- tenure band
- contract type
- internet, support, and security fields
- monthly and total charges
- partner/dependents indicators
- payment method

It can produce no account history or service quality data that was not supplied.

### 5. Retention strategy tool

This tool applies explicit business rules, not LLM judgment alone.

Example rules:

- high risk + month-to-month + tenure less than 12:
  propose contract review and onboarding/support review.
- high risk + no tech support:
  propose a support review, not a guarantee of service.
- high risk + electronic check:
  propose payment guidance and a reminder, not a forced payment change.
- low risk:
  propose monitoring rather than a discount.
- medium risk:
  propose a low-friction informational follow-up.

Discount eligibility should remain a separate approved policy decision.
The tool returns a proposal and rule IDs for traceability.

## LangGraph nodes

| Node | Responsibility | Deterministic/LLM |
|---|---|---|
| `validate_customer` | Schema and domain validation | Deterministic |
| `predict_churn` | Call `src/predict.py` | Deterministic |
| `investigate_customer` | Summarize supplied attributes | Deterministic |
| `explain_prediction` | Return coefficient/SHAP context | Deterministic plus optional formatting |
| `plan_retention` | Apply business rules | Deterministic |
| `reason_and_format` | Translate structured results for the employee | LLM optional |
| `request_approval` | Interrupt and present proposed action | Human checkpoint |
| `record_decision` | Append approval/rejection/audit event | Deterministic |
| `format_error` | Return safe typed error | Deterministic |

The LLM may summarize and phrase, but cannot alter probabilities, class,
threshold, proposed actions, or approval state.

## Conditional transitions

- Invalid input -> `format_error` -> END.
- Prediction tool failure -> `format_error` -> END.
- Prediction below selected threshold -> investigation -> monitoring proposal.
- Prediction at or above threshold -> investigation -> explain -> retention planning.
- Proposal generated -> `request_approval`.
- Approval rejected -> `record_decision` -> END.
- Approval approved -> `record_decision` -> simulated action result -> END.

A human modification creates a new state and requires approval again.

## Human approval

The graph should use LangGraph interrupts/checkpoints:

1. Suspend before any action simulation.
2. Display the probability, class, risk label, explanation, and proposed rules.
3. Require approve/reject/modify.
4. Store the decision and original proposal.
5. Resume and write an immutable audit event.

No external side-effect tool is proposed in this stage.

## Audit logging

Each audit event should contain:

- UTC timestamp
- request ID
- workflow and node name
- tool name and sanitized input/output
- model version and threshold
- probability/class when produced
- approval status and decision
- duration and error code

Do not log raw customer IDs or unnecessary personal fields. For a real interface,
use request identifiers and an access-controlled system of record.

## LLM and structured output

Recommended provider abstraction:

- OpenAI-compatible or Azure OpenAI for structured JSON/tool calling, or
- Anthropic only if tool/result schemas and structured output are supported.

The provider should support:

- tool calling
- JSON/schema structured output
- deterministic/low-temperature response settings
- environment-based credentials

Suggested environment variables:

- `LLM_PROVIDER`
- `LLM_MODEL`
- `LLM_API_KEY`
- `LLM_BASE_URL` if needed
- `AGENT_MAX_RETRIES`
- `AGENT_REQUEST_TIMEOUT_SECONDS`
- `AGENT_LOG_LEVEL`

No API key should be stored in code, notebooks, state, prompts, or logs.
Provider initialization belongs in a configurable adapter.

## Proposed dependencies

Core:

- `langgraph`
- `langchain-core`
- `pydantic`
- `pydantic-settings`
- provider SDK appropriate to the selected provider
- existing `joblib`, `pandas`, `numpy`, `scikit-learn`

Application and testing:

- FastAPI and Uvicorn for an HTTP API
- pytest or unittest
- HTTPX for API tests
- LangGraph checkpoint store appropriate to deployment
- optional OpenTelemetry-compatible logging

Do not add provider dependencies until the provider is selected.

## Proposed file layout

```text
src/
  agent/
    state.py
    schemas.py
    tools.py
    graph.py
    prompts.py
    audit.py
    llm.py
tests/
  test_agent_tools.py
  test_agent_graph.py
  test_agent_api.py
reports/
  agentic_ai_architecture.md
```

The existing `src/predict.py` remains the ML boundary. No agent module should
call the saved joblib directly unless it is the prediction tool itself.

## Integration risks

1. **LLM prediction invention**
   - The LLM is prohibited from assigning a probability or class.
   - Prediction is only accepted from the Python prediction tool.

2. **Schema drift**
   - Tool schemas must stay synchronized with model metadata.
   - Feature names, category values, threshold, and model version should be read
     from metadata or shared constants.

3. **Prompt injection from customer text**
   - Customer fields are structured data, not instructions.
   - Retention prompts must ignore attempts to change rules or approval.

4. **Unsupported SHAP claims**
   - Individual/waterfall plots explain model contributions, not causal effects.
   - The LLM must not convert associations into recommendations based on causality.

5. **Human approval bypass**
   - Workflow state must separate proposed from approved actions.
   - No tool should execute an action node without an approval state.

6. **Stale model or threshold**
   - Include model version and threshold in every proposal and audit event.
   - Reload metadata safely and reject unknown versions.

7. **Credential leakage**
   - Keep provider credentials in environment variables or a secrets manager.
   - Never include credentials in state, audit logs, or source control.

8. **LLM availability and malformed output**
   - Use typed structured output and retries.
   - Fall back to deterministic, rule-based formatting on provider failure.

9. **Latency and cost**
   - Cache static explanations and metadata.
   - Call the LLM only for approved summarization, not per deterministic rule.

10. **Scope creep**
    - A real CRM, email/SMS, or discount tool must be separately authorized,
      reviewed, and logged. It is outside the first design.

## Verification strategy

Before implementation approval, the project should agree on tests for:

- valid and invalid customer schemas
- target and feature exclusion
- probability/class consistency with `predict_churn`
- immutable threshold/model metadata
- conditional routing
- interrupt/resume approval
- audit events
- no external side effects
- provider failure and retry behavior

## Recommended implementation sequence

1. Add typed schemas and deterministic tools.
2. Add LangGraph state transitions and audit events.
3. Add human approval interrupt.
4. Add provider adapter and structured formatting.
5. Add an API/console entry point.
6. Add tests and adversarial checks.

No implementation has started in this design phase.
