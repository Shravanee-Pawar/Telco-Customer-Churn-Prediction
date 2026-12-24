"""Streamlit application for the Telco churn and retention system."""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st
from langgraph.types import Command

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.tools import explainability_tool
from src.agent.workflow import build_workflow
from src.predict import PredictionInputError, predict_churn
from src.ui_components import (
    churn_distribution_chart,
    load_cleaned_data,
    metric_cards,
    probability_gauge,
)


st.set_page_config(
    page_title="Telco Retention Intelligence",
    page_icon=":bar_chart:",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem;}
    [data-testid="stMetric"] {
        background: #F7F9FC;
        border: 1px solid #E6EAF0;
        border-radius: 10px;
        padding: 14px;
    }
    .source-card {
        border-left: 4px solid #2A6F97;
        background: #F7F9FC;
        border-radius: 8px;
        padding: 12px 14px;
        margin-bottom: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_metadata():
    path = PROJECT_ROOT / "models" / "model_metadata.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_model_metrics():
    path = PROJECT_ROOT / "reports" / "model_evaluation" / "model_metrics.csv"
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path)


def sidebar_navigation():
    st.sidebar.title("Retention Intelligence")
    st.sidebar.caption("Stage 3 decision-support application")
    return st.sidebar.radio(
        "Navigate",
        [
            "Executive dashboard",
            "Churn prediction",
            "Agent investigation",
            "Human approval",
            "Model information",
        ],
    )


def executive_dashboard(frame):
    st.title("Executive dashboard")
    st.caption("Observed churn in the cleaned Telco customer dataset")
    if frame.empty:
        st.error("The cleaned dataset is unavailable.")
        return

    total, churned, rate = metric_cards(frame)
    col1, col2, col3 = st.columns(3)
    col1.metric("Total customers", f"{total:,}")
    col2.metric("Churned customers", f"{churned:,}")
    col3.metric("Churn rate", f"{rate:.1f}%")

    left, right = st.columns(2)
    with left:
        st.plotly_chart(churn_distribution_chart(frame), width="stretch")
    with right:
        contract = (
            frame.groupby("Contract", observed=True)["Churn"]
            .agg(
                customers="size",
                churned=lambda values: values.eq("Yes").sum(),
            )
            .reset_index()
        )
        contract["churn_rate_pct"] = contract["churned"] / contract["customers"] * 100
        st.bar_chart(contract.set_index("Contract")["churn_rate_pct"])
        st.caption("Contract churn rate (%)")

    st.subheader("Important observed findings")
    findings = [
        ("Contract", "Month-to-month churn was 42.7%; two-year churn was 2.8%."),
        ("Tenure", "Median tenure was 10 months for churned customers and 38 months for retained customers."),
        ("Fiber optic", "The fiber-optic segment had a 41.9% churn rate."),
        ("Electronic check", "The electronic-check segment had a 45.3% churn rate."),
    ]
    for label, text in findings:
        st.markdown(
            f'<div class="source-card"><strong>{label}</strong><br>{text}</div>',
            unsafe_allow_html=True,
        )


def prediction_form():
    st.title("Customer churn prediction")
    st.caption("Values are validated against the saved model schema")
    if load_metadata() is None:
        st.error("Model metadata is unavailable.")
        return

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            tenure = st.number_input("Tenure (months)", 0, 72, 12)
            gender = st.selectbox("Gender", ["Female", "Male"])
            partner = st.selectbox("Partner", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            phone = st.selectbox("Phone service", ["No", "Yes"])
        with col2:
            monthly = st.number_input("Monthly charges", 0.0, 500.0, 70.5, 1.0)
            total = st.number_input("Total charges", 0.0, 100000.0, 845.25, 10.0)
            senior = st.selectbox(
                "Senior citizen",
                [0, 1],
                format_func=lambda value: "Yes" if value == 1 else "No",
            )
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless billing", ["No", "Yes"])
        with col3:
            multiple = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
            internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
            security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
            backup = st.selectbox("Online backup", ["No", "Yes", "No internet service"])
            protection = st.selectbox("Device protection", ["No", "Yes", "No internet service"])
            tech = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
            tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            movies = st.selectbox("Streaming movies", ["No", "Yes", "No internet service"])
            payment = st.selectbox(
                "Payment method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
        submitted = st.form_submit_button("Predict churn", type="primary")

    if not submitted:
        return

    record = {
        "tenure": tenure,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": tech,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
    }
    try:
        result = predict_churn(record)
    except (PredictionInputError, FileNotFoundError, ValueError, RuntimeError) as error:
        st.error(f"Prediction could not be completed: {error}")
        return

    left, right = st.columns([1, 1])
    with left:
        st.plotly_chart(
            probability_gauge(result.churn_probability, result.threshold),
            width="stretch",
        )
    with right:
        st.metric("Predicted class", result.predicted_class)
        st.metric("Risk category", result.risk_label)
        st.metric("Decision threshold", f"{result.threshold:.3f}")

    st.subheader("Available factor context")
    try:
        explanation = explainability_tool(top_n=8)
        if explanation.status == "available":
            names = [item.feature for item in explanation.global_features]
            values = [
                item.mean_absolute_shap
                if item.mean_absolute_shap is not None
                else item.absolute_coefficient
                for item in explanation.global_features
            ]
            chart = pd.DataFrame({"feature": names, "importance": values})
            st.bar_chart(chart.set_index("feature"))
            st.caption("Global model importance; associations only, not proof of causation.")
        else:
            st.info(explanation.limitation)
    except Exception as error:
        st.warning(f"Explanation unavailable: {error}")


def agent_investigation():
    st.title("Agentic AI investigation")
    st.caption("Deterministic tools preserve ML results and rule-based actions")
    st.warning("No real email, account change or discount will occur.")

    record = {
        "tenure": st.number_input("Tenure (months)", 0, 72, 12, key="agent_tenure"),
        "MonthlyCharges": st.number_input("Monthly charges", 0.0, 500.0, 70.5, key="agent_monthly"),
        "TotalCharges": st.number_input("Total charges", 0.0, 100000.0, 845.25, key="agent_total"),
        "gender": st.selectbox("Gender", ["Female", "Male"], key="agent_gender"),
        "SeniorCitizen": st.selectbox("Senior citizen", [0, 1], key="agent_senior"),
        "Partner": st.selectbox("Partner", ["No", "Yes"], key="agent_partner"),
        "Dependents": st.selectbox("Dependents", ["No", "Yes"], key="agent_dependents"),
        "PhoneService": st.selectbox("Phone service", ["No", "Yes"], key="agent_phone"),
        "MultipleLines": st.selectbox("Multiple lines", ["No", "Yes", "No phone service"], key="agent_lines"),
        "InternetService": st.selectbox("Internet service", ["DSL", "Fiber optic", "No"], key="agent_internet"),
        "OnlineSecurity": st.selectbox("Online security", ["No", "Yes", "No internet service"], key="agent_security"),
        "OnlineBackup": st.selectbox("Online backup", ["No", "Yes", "No internet service"], key="agent_backup"),
        "DeviceProtection": st.selectbox("Device protection", ["No", "Yes", "No internet service"], key="agent_protection"),
        "TechSupport": st.selectbox("Tech support", ["No", "Yes", "No internet service"], key="agent_support"),
        "StreamingTV": st.selectbox("Streaming TV", ["No", "Yes", "No internet service"], key="agent_tv"),
        "StreamingMovies": st.selectbox("Streaming movies", ["No", "Yes", "No internet service"], key="agent_movies"),
        "Contract": st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], key="agent_contract"),
        "PaperlessBilling": st.selectbox("Paperless billing", ["No", "Yes"], key="agent_paperless"),
        "PaymentMethod": st.selectbox(
            "Payment method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            key="agent_payment",
        ),
    }

    if st.button("Submit investigation", type="primary"):
        request_id = str(uuid.uuid4())
        workflow = build_workflow()
        config = {"configurable": {"thread_id": request_id}}
        try:
            result = workflow.invoke(
                {"request_id": request_id, "raw_customer": record},
                config=config,
            )
        except Exception as error:
            st.error(f"Workflow could not run: {error}")
            return
        st.session_state["agent_request_id"] = request_id
        st.session_state["agent_workflow"] = workflow
        st.session_state["agent_result"] = result
        st.session_state["agent_config"] = config
        st.session_state["agent_approval_status"] = None

    result = st.session_state.get("agent_result")
    if not result:
        return
    if result.get("errors"):
        st.error(result["errors"][0].message)
        return
    if "prediction" not in result:
        st.warning("The investigation stopped before prediction.")
        return

    prediction = result["prediction"]
    col1, col2, col3 = st.columns(3)
    col1.metric("Churn probability", f"{prediction.churn_probability:.1%}")
    col2.metric("Predicted class", prediction.predicted_class)
    col3.metric("Risk category", prediction.risk_label)

    st.subheader("Tools executed")
    for trace in result.get("tool_trace", []):
        st.write(f"- {trace['node']}: **{trace['tool']}** ({trace['outcome']})")

    if "investigation" in result:
        st.subheader("Investigation evidence")
        st.write(result["investigation"].model_dump())

    if "recommendation" in result:
        st.subheader("Recommendation")
        st.write(result["recommendation"].model_dump())

    formatted = result.get("llm_formatting")
    if formatted:
        label = "LLM-generated text" if formatted.source == "llm" else "Rule-based fallback"
        st.subheader(label)
        st.write(formatted.summary)


def human_approval():
    st.title("Human approval")
    result = st.session_state.get("agent_result")
    if not result:
        st.info("Submit a customer investigation before approval.")
        return
    if "recommendation" not in result:
        st.info("No pending recommendation is available.")
        return

    st.subheader("Recommendation")
    st.write(result["recommendation"].model_dump())

    status = st.session_state.get("agent_approval_status")
    if status:
        st.success(f"Decision: {status}")
    else:
        col1, col2 = st.columns(2)
        approve = col1.button("Approve simulated action", type="primary")
        reject = col2.button("Reject")
        if approve or reject:
            workflow = st.session_state.get("agent_workflow")
            config = st.session_state.get("agent_config")
            if workflow is None or config is None:
                st.error("The workflow session is no longer available.")
                return
            decision_status = "approved" if approve else "rejected"
            resumed = workflow.invoke(
                Command(
                    resume={
                        "status": decision_status,
                        "approved_by": "streamlit-user",
                        "note": "",
                    }
                ),
                config=config,
            )
            st.session_state["agent_result"] = resumed
            st.session_state["agent_approval_status"] = decision_status
            st.rerun()

    result = st.session_state.get("agent_result")
    if result.get("simulated_action"):
        st.subheader("Simulated action")
        st.write(result["simulated_action"])
    if result.get("audit_events"):
        st.subheader("Audit history")
        st.dataframe(
            pd.DataFrame([event.model_dump() for event in result["audit_events"]],
                         columns=["timestamp_utc", "request_id", "node", "tool", "outcome", "details"]),
            width="stretch",
        )


def model_information():
    st.title("Model information")
    metadata = load_metadata()
    if metadata is None:
        st.error("Model metadata is unavailable.")
        return

    st.subheader("Selected model")
    st.write(metadata["model_name"])
    st.write("Version:", metadata["model_version"])
    st.write("Threshold:", f"{metadata['selected_threshold']:.3f}")

    metrics = load_model_metrics()
    if not metrics.empty:
        st.subheader("Candidate test metrics")
        st.dataframe(
            metrics[
                ["name", "test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc"]
            ].round(4),
            width="stretch",
        )

    evaluation = metadata["measured_evaluation"]
    st.subheader("Saved complete-pipeline metrics")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Accuracy", f"{evaluation['accuracy']:.4f}")
    col2.metric("Precision", f"{evaluation['precision']:.4f}")
    col3.metric("Recall", f"{evaluation['recall']:.4f}")
    col4.metric("F1", f"{evaluation['f1']:.4f}")
    col5.metric("ROC-AUC", f"{evaluation['roc_auc']:.4f}")

    st.subheader("Top global indicators")
    path = PROJECT_ROOT / "reports" / "feature_importance" / "shap_feature_importance.csv"
    if path.is_file():
        importance = pd.read_csv(path).head(10)
        st.bar_chart(importance.set_index("feature")["mean_absolute_shap"])
        st.caption("SHAP mean absolute contribution; association only.")
    else:
        st.info("Feature importance output is unavailable.")

    st.subheader("Limitations")
    st.write("- Historical benchmark data; production drift is possible.")
    st.write("- Accuracy is not the only retention metric.")
    st.write("- SHAP and coefficients do not prove causation.")
    st.write("- No real account action or discount is authorized.")


def main():
    page = sidebar_navigation()
    frame = load_cleaned_data()
    if page == "Executive dashboard":
        executive_dashboard(frame)
    elif page == "Churn prediction":
        prediction_form()
    elif page == "Agent investigation":
        agent_investigation()
    elif page == "Human approval":
        human_approval()
    else:
        model_information()


if __name__ == "__main__":
    main()
