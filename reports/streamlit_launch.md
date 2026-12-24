# Streamlit application launch guide

The application integrates the existing data, prediction, agent workflow,
approval, and model metadata modules. It does not execute real customer
changes.

## VS Code launch

1. Open the project in VS Code.
2. Open a terminal in the project root.
3. Activate the virtual environment if it is not already active:

```powershell
.\\venv\\Scripts\\Activate.ps1
```

4. Install or verify dependencies:

```powershell
python -m pip install -r requirements.txt
```

5. Start the app:

```powershell
python -m streamlit run app.py
```

6. Open the URL printed in the terminal, usually `http://localhost:8501`.

Without activation, use:

```powershell
.\\venv\\Scripts\\python.exe -m streamlit run app.py
```

## Sections

- **Executive dashboard:** actual cleaned-dataset totals and churn charts.
- **Churn prediction:** validated form backed by `src/predict.py`.
- **Agent investigation:** LangGraph tools and a structured recommendation.
- **Human approval:** approve/reject controls and a non-executing simulated action.
- **Model information:** actual candidate metrics, final metrics and feature importance.

## Optional LLM setup

LLM formatting is optional. Copy `.env.example` to `.env`, set
`AGENT_LLM_ENABLED=true`, and provide `OPENAI_API_KEY` only locally.
If the provider is unavailable or disabled, the workflow uses a clearly
labelled rule-based fallback.

## Troubleshooting

- If model metadata or the pipeline is missing, the prediction section shows a
  clear unavailable-model message.
- If Streamlit reports a port conflict, use `--server.port 8502`.
- If LangGraph checkpoint state is lost during a page refresh, start a new
  investigation; the current memory checkpointer is resumable in-process but
  not a durable production store.
