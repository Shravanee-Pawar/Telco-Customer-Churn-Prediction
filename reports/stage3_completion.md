# Stage 3 completion and QA report

## Implementation completed

Stage 3 contains deterministic agent tools, a LangGraph workflow, human
approval, optional OpenAI formatting, and an explicit rule-based fallback.

Implemented components include:

- Pydantic customer and tool output schemas
- Customer validation
- Saved-ML prediction tool
- Global explainability tool
- Customer investigation tool
- Documented retention-rule strategy
- Typed LangGraph state
- Conditional routing
- LangGraph interrupt/checkpoint approval
- Simulated-only action execution
- Sanitized audit events
- OpenAI environment-credential adapter
- Structured fallback and provider error handling

## Actual test results

The final complete project suite ran **46 tests** and all passed.

Test coverage includes:

- 14 dedicated Agentic QA scenarios
- 3 provider tests
- 5 workflow tests
- 5 deterministic tool tests
- 29 existing project tests

The workflow compiled in a fresh Python process as `CompiledStateGraph`.

## Critical verification

- `src/predict.py` and `churn_pipeline.joblib` remain the source of probability
  and class.
- LLM summary text cannot change the prediction result.
- `Churn` and `customerID` are not predictive features.
- Invalid and missing input stops safely.
- Missing ML model and unavailable SHAP data stop or continue safely.
- Missing credentials produce a fallback that is explicitly not LLM-generated.
- Human approval is mandatory before any simulated action.
- Rejection records no action.
- Checkpoint resume preserves the prediction and state.
- Audit events do not include secrets or raw customer values.
- No external real-world action tool is implemented or called.

## Fixed issues

QA found and the implementation resolved:

- Pydantic checkpoint objects needed to be recognized by the JSON-plus
  checkpoint serializer and handled as both objects and dictionaries after
  resume.
- Provider unavailable state is now explicitly marked `rule_based_fallback`.
- Low-risk workflow still pauses for approval because all suggested actions
  remain human-controlled.
- Numeric and categorical input validation remains separate from the LLM.

## Delivered Agentic files

- [`src/agent/schemas.py`](../src/agent/schemas.py)
- [`src/agent/tools.py`](../src/agent/tools.py)
- [`src/agent/state.py`](../src/agent/state.py)
- [`src/agent/workflow.py`](../src/agent/workflow.py)
- [`src/agent/prompts.py`](../src/agent/prompts.py)
- [`src/agent/approval.py`](../src/agent/approval.py)
- [`src/agent/llm.py`](../src/agent/llm.py)
- [`tests/test_agent.py`](../tests/test_agent.py)
- [`tests/test_agent_tools.py`](../tests/test_agent_tools.py)
- [`tests/test_agent_workflow.py`](../tests/test_agent_workflow.py)
- [`tests/test_agent_llm.py`](../tests/test_agent_llm.py)
- [`reports/agentic_ai_testing.md`](./agentic_ai_testing.md)
- [`reports/llm_integration.md`](./llm_integration.md)

## UI readiness

The independent QA confirms that the workflow works independently for the
tested scenarios. UI integration is not started.

Before UI integration, a durable external checkpoint store and authentication
for human approval should be added, and live provider credentials should be
test-reviewed in a controlled environment.
