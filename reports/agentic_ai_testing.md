# Agentic AI testing report

## Test scope

The QA suite covers deterministic tools, LangGraph routing, human approval,
checkpoint resume, provider fallback, and the boundary between ML output and
LLM wording.

No test sends email, changes an account, issues a discount, or calls an external
retention system.

## Automated tests run

### Dedicated Agentic AI QA

The dedicated `tests/test_agent.py` module ran 14 tests:

- Valid high-risk customer
- Valid medium-risk customer
- Valid low-risk customer
- Invalid category
- Missing required field
- Saved model unavailable
- Explainability unavailable
- Credentials unavailable
- LLM tool-call failure
- Human approval
- Human rejection
- Checkpoint resume
- Probability/class immutability
- Audit privacy

All 14 passed.

### Focused Agentic and provider tests

The focused tool/provider/workflow suites also ran successfully:

- 3 LLM provider tests
- 5 workflow tests
- 5 deterministic tool tests

The provider tests used fake OpenAI response objects and did not make external
API calls.

### Full project suite

The complete discovery run executed **46 tests** and all passed.

Command:

```powershell
.\\venv\\Scripts\\python.exe -m unittest discover -s tests -v
```

## Scenario results

| Scenario | Result |
|---|---|
| High-risk customer | Predicts, investigates, explains, proposes rules, then pauses for approval. |
| Medium-risk customer | Routes through additional explainability/investigation. |
| Low-risk customer | Uses investigation, applies monitoring rule, then pauses for approval. |
| Invalid category | Returns `invalid_input`; no prediction or action occurs. |
| Missing field | Returns `invalid_input`; no prediction or action occurs. |
| Model unavailable | Returns `prediction_failed`; no proposal or action is produced. |
| Explainability unavailable | Keeps global explanation status unavailable and continues without fabrication. |
| Credentials unavailable | Produces an explicitly labelled rule-based fallback. |
| LLM tool-call failure | Provider tool-call failure is handled separately and does not change ML output. |
| Human approval | Creates a simulated, non-executing action only. |
| Human rejection | Records rejection and leaves `simulated_action` unset. |
| Checkpoint resume | Preserves probability, class and audit state across approval resume. |

## Safety and isolation checks

- The saved ML pipeline is called by `src/predict.py`.
- `Churn` and `customerID` are not workflow input features.
- Probability and predicted class remain in the prediction tool output.
- A fake LLM summary could not change probability or class.
- The workflow never calls an external account, messaging or discount API.
- Audit details contain no raw customer values, credentials or personal fields.
- The approval payload contains an approver name field in test input, while
  audit details store only whether an approver name was present.
- Human approval is required even for low-risk recommendations.

## Known limitations

- The memory checkpointer is resumable in-process but is not a production
  durable store.
- The LLM provider tests mock provider responses; they do not verify a live
  account or live provider availability.
- Individual arbitrary-customer SHAP is not fabricated.
- Retention options are simulated rule-based suggestions, not executed offers.
