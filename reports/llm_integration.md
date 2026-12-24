# LLM provider integration

## Provider and model

The configured provider is OpenAI and the default model is `gpt-4o-mini`.
The model is used only to format an already-completed structured recommendation.
It is not used to calculate churn probability or predicted class.

The adapter supports:

- Chat Completions structured JSON schema output
- optional function/tool-call planning
- bounded retries
- timeout and provider-error handling
- deterministic rule-based fallback

Tool calls do not change probabilities, threshold, approval state or retention
rules. The workflow executes only deterministic Python tools.

## Environment variables

Set these variables in the shell or in a local `.env` file:

| Variable | Required | Default | Purpose |
|---|---:|---|---|
| `AGENT_LLM_ENABLED` | No | `false` | Enables provider calls. |
| `AGENT_LLM_PROVIDER` | No | `openai` | Provider name. Only `openai` is implemented. |
| `AGENT_LLM_MODEL` | No | `gpt-4o-mini` | Provider model name. |
| `OPENAI_API_KEY` | When enabled | None | Provider credential. |
| `AGENT_LLM_TIMEOUT_SECONDS` | No | `20` | Provider request timeout. |
| `AGENT_LLM_MAX_RETRIES` | No | `2` | Retries after retryable provider failures. |
| `AGENT_LLM_TEMPERATURE` | No | `0` | Structured formatting temperature. |

The repository contains `.env.example` with placeholder names only. `.env` is
ignored by Git. Never commit a real key or print it in logs or notebooks.

## Local setup

From the project root:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set a real key only on the machine that runs the application:

```text
AGENT_LLM_ENABLED=true
AGENT_LLM_PROVIDER=openai
AGENT_LLM_MODEL=gpt-4o-mini
OPENAI_API_KEY=your-real-key
```

Install dependencies:

```powershell
.\\venv\\Scripts\\python.exe -m pip install -r requirements.txt
```

To remain fully local and deterministic, leave `AGENT_LLM_ENABLED=false`.

## Cost considerations

Each enabled recommendation formatting call sends only structured facts and
requests a short summary. It does not send `customerID` or a full personal
record in the current workflow. The provider charges according to provider
usage and model pricing, and retries may add calls.

Cost control:

- default to `AGENT_LLM_ENABLED=false` for local tests
- use the smallest suitable model
- keep temperature at zero
- cap retries at two or fewer
- cache static explanations instead of generating them repeatedly
- use provider dashboards and spend limits

## Failure and fallback behavior

The adapter handles:

- missing or unsupported provider configuration
- missing or invalid credentials
- rate limits
- request timeouts
- connection/provider outages
- bounded 400/401/403 credential rejection
- empty structured responses

Retryable 408/429/500/502/503/504 failures and connection/timeout failures
receive at most `AGENT_LLM_MAX_RETRIES + 1` attempts. Credential, configuration,
and unsupported-provider failures do not retry.

If the provider is disabled or fails, the workflow adds a
`LLMFormattedRecommendation` with source `rule_based_fallback`. The summary is
labelled `RULE-BASED FALLBACK (not LLM-generated)` and is assembled only from
the actual ML prediction, risk, rule IDs and options.

The fallback does not alter approval state or model results.

## Known provider limitations

- Provider availability and pricing can change.
- Structured output or tool-call behavior depends on model/provider support.
- Provider responses may vary without a pinned model version.
- The workflow does not currently use provider web access or external APIs.
- Network calls add latency and may fail; fallback avoids an unavailable
  provider blocking the deterministic workflow.
- The provider can phrase a summary incorrectly; model facts remain separate
  in typed state and are never replaced by LLM text.
- User/customer text must not be sent as instructions. Structured data should
  remain the source of workflow facts.

## Test coverage

Tests cover:

- missing-key fallback
- structured OpenAI response parsing
- tool-call name parsing
- rule-based fallback in the LangGraph workflow
- approved/rejected/resumed workflow behavior

No real account, message or discount action is available to the provider or
workflow.
