# LangGraph customer retention workflow

The workflow uses the deterministic tools in `src/agent/tools.py`. It does not
call an LLM or perform a real customer action.

## Nodes

| Node | Purpose |
|---|---|
| `validate_customer` | Validates all 19 model fields. |
| `predict` | Calls `src/predict.py` and preserves actual probability, class, risk and threshold. |
| `decide_additional_analysis` | Routes Medium/High risk to explanation; Low risk to investigation only. |
| `explain` | Reads saved coefficient/SHAP artifacts. |
| `investigate` | Combines customer attributes, prediction and available explanation. |
| `strategy` | Applies explicit retention rules and creates no discount or action. |
| `human_approval` | Interrupts and accepts an approved/rejected structured decision. |
| `simulate_action` | Records a non-executing simulation after approval. |
| `record_rejection` | Records rejection and no simulated action. |
| `format_error` | Returns a traceable safe error result. |

## Transitions

```text
START
  -> validate_customer
  -> predict
  -> decide_additional_analysis
       -> explain -> investigate -> strategy
       -> investigate -> strategy
  -> human_approval
       -> approve -> simulate_action -> END
       -> reject -> record_rejection -> END
  invalid/tool error -> format_error -> END
```

Human approval is a LangGraph interrupt. The graph pauses until it receives:

```python
{
    "status": "approved",
    "approved_by": "reviewer-name",
    "note": "optional text",
}
```

or:

```python
{
    "status": "rejected",
    "approved_by": "reviewer-name",
    "note": "optional text",
}
```

The approved-by name is not written into audit details. Audit events contain
request IDs, node/tool names, outcomes and sanitized measurement or rule details.

## Tool trace

Every successful or failed tool call appends a tool-trace entry and audit event.
The prediction node stores the actual returned probability rather than allowing
LLM wording or other code to replace it.

## Test scenarios

The workflow tests cover:

- invalid customer data and safe error routing
- low-risk customer routing with no explainability call
- high-risk approval with a non-executing simulated action
- high-risk rejection with no simulated action

No LLM provider is called. The prompt module defines optional future formatting
rules only. If an LLM is added later, it may phrase the structured facts but
cannot change probabilities, thresholds, rule IDs or approval state.
