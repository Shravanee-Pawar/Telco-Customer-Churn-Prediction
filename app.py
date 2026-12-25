"""Streamlit application for Retention Intelligence."""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from langgraph.types import Command

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.tools import explainability_tool
from src.agent.workflow import build_workflow
from src.predict import PredictionInputError, predict_churn
from src.ui_components import (
    APP_CSS,
    approval_status_label,
    audit_event_summary,
    churn_segment_chart,
    escape_text,
    format_percentage,
    friendly_feature_label,
    kpi_card,
    metric_cards,
    page_header,
    probability_gauge,
    retention_distribution_chart,
    retention_rule_title,
    risk_label_class,
    safe_model_dump,
    tenure_band_chart,
    workflow_timeline,
)


st.set_page_config(
    page_title="Retention Intelligence",
    page_icon=":bar_chart:",
    layout="wide",
)
st.markdown(APP_CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_metadata() -> dict | None:
    path = PROJECT_ROOT / "models" / "model_metadata.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_model_metrics() -> pd.DataFrame:
    path = PROJECT_ROOT / "reports" / "model_evaluation" / "model_metrics.csv"
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_cleaned_data() -> pd.DataFrame:
    path = PROJECT_ROOT / "data" / "processed" / "cleaned_telco.csv"
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path)


def sidebar_navigation() -> str:
    st.sidebar.markdown("## Retention Intelligence")
    return st.sidebar.radio(
        "Navigation",
        [
            "Executive Dashboard",
            "Churn Prediction",
            "Agent Investigation",
            "Human Approval",
            "Model Information",
        ],
    )


def executive_dashboard(frame: pd.DataFrame) -> None:
    page_header(
        "Executive Dashboard",
        "Understand customer churn patterns and identify retention opportunities.",
    )
    if frame.empty:
        st.error("The cleaned dataset is unavailable. Rebuild the Stage 1 processed data.")
        return

    total, churned, retained = metric_cards(frame)
    retained = total - churned
    rate = churned / total * 100 if total else 0.0
    columns = st.columns(4)
    with columns[0]:
        kpi_card("Total Customers", f"{total:,}")
    with columns[1]:
        kpi_card("Retained Customers", f"{retained:,}")
    with columns[2]:
        kpi_card("Churned Customers", f"{churned:,}")
    with columns[3]:
        kpi_card("Overall Churn Rate", f"{rate:.1f}%")

    left, right = st.columns(2)
    with left:
        st.plotly_chart(retention_distribution_chart(frame), width="stretch")
    with right:
        st.plotly_chart(
            churn_segment_chart(frame, "Contract", "Churn Rate by Contract Type"),
            width="stretch",
        )

    left, right = st.columns(2)
    with left:
        st.plotly_chart(tenure_band_chart(frame), width="stretch")
    with right:
        st.plotly_chart(
            churn_segment_chart(
                frame,
                "PaymentMethod",
                "Churn Rate by Payment Method",
                long_labels=True,
            ),
            width="stretch",
        )

    st.subheader("Key observed insights")
    insights = []
    contract = frame.groupby("Contract", observed=True)["Churn"].agg(
        lambda values: values.eq("Yes").mean() * 100
    )
    month = float(contract.get("Month-to-month", 0.0))
    two_year = float(contract.get("Two year", 0.0))
    tenure_median = frame.groupby("Churn", observed=True)["tenure"].median()
    fiber = frame.loc[frame["InternetService"].eq("Fiber optic"), "Churn"]
    fiber_rate = fiber.eq("Yes").mean() * 100 if not fiber.empty else 0.0
    electronic = frame.loc[frame["PaymentMethod"].eq("Electronic check"), "Churn"]
    electronic_rate = electronic.eq("Yes").mean() * 100 if not electronic.empty else 0.0
    tech = frame.loc[frame["TechSupport"].isin(["Yes", "No"]), "Churn"]
    tech_support_rate = (
        frame.loc[frame["TechSupport"].eq("Yes"), "Churn"].eq("Yes").mean() * 100
        if "TechSupport" in frame
        else None
    )
    no_support_rate = (
        frame.loc[frame["TechSupport"].eq("No"), "Churn"].eq("Yes").mean() * 100
        if "TechSupport" in frame
        else None
    )

    insights.extend([
        ("Contract commitment", f"{month:.1f}% for month-to-month versus {two_year:.1f}% for two-year contracts.",
         "Shorter commitments appear more strongly associated with churn. This is a historical segment comparison, not a causal effect."),
        ("Early tenure", f"Median tenure was {tenure_median.get('Yes', float('nan')):.0f} months for churned customers and {tenure_median.get('No', float('nan')):.0f} months for retained customers.",
         "Early-customer experience may merit closer review, while tenure remains one observed model indicator."),
        ("Fiber optic", f"{fiber_rate:.1f}% churn in the fiber-optic segment.",
         "The segment is associated with higher churn in this benchmark; it does not prove fiber service caused churn."),
        ("Electronic check", f"{electronic_rate:.1f}% churn among electronic-check customers.",
         "Payment behavior is worth investigating alongside billing, contract and service experience."),
    ])
    if tech_support_rate is not None and no_support_rate is not None:
        insights.append((
            "Technical support",
            f"{no_support_rate:.1f}% without tech support versus {tech_support_rate:.1f}% with tech support.",
            "The comparison excludes the separate 'No internet service' category.",
        ))

    for title, statistic, interpretation in insights:
        st.markdown(
            f'<div class="app-card"><h3>{escape_text(title)}</h3>'
            f'<strong>{escape_text(statistic)}</strong>'
            f'<div class="small-muted">{escape_text(interpretation)}</div></div>',
            unsafe_allow_html=True,
        )


def prediction_form() -> None:
    page_header(
        "Churn Prediction",
        "Assess a customer using the 19 fields validated by the saved ML pipeline.",
    )
    metadata = load_metadata()
    if metadata is None:
        st.error("Model metadata is unavailable. Rebuild the saved pipeline and metadata.")
        return

    with st.form("customer_assessment", clear_on_submit=False):
        st.subheader("Customer Profile")
        profile = st.columns(4)
        with profile[0]:
            gender = st.selectbox("Gender", ["Female", "Male"], key="pred_gender")
        with profile[1]:
            senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda v: "Yes" if v == 1 else "No", key="pred_senior")
        with profile[2]:
            partner = st.selectbox("Partner", ["No", "Yes"], key="pred_partner")
        with profile[3]:
            dependents = st.selectbox("Dependents", ["No", "Yes"], key="pred_dependents")

        st.subheader("Account and Billing")
        account = st.columns(3)
        with account[0]:
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12, step=1, key="pred_tenure")
            contract = st.selectbox("Contract type", ["Month-to-month", "One year", "Two year"], key="pred_contract")
        with account[1]:
            monthly = st.number_input("Monthly charges", min_value=0.0, max_value=500.0, value=70.5, step=1.0, key="pred_monthly")
            paperless = st.selectbox("Paperless billing", ["No", "Yes"], key="pred_paperless")
        with account[2]:
            total = st.number_input("Total charges", min_value=0.0, max_value=100000.0, value=845.25, step=10.0, key="pred_total")
            payment = st.selectbox(
                "Payment method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                key="pred_payment",
            )

        st.subheader("Connectivity")
        connectivity = st.columns(3)
        with connectivity[0]:
            phone = st.selectbox("Phone service", ["No", "Yes"], key="pred_phone")
        with connectivity[1]:
            multiple = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"], key="pred_multiple")
        with connectivity[2]:
            internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"], key="pred_internet")

        st.subheader("Additional Services")
        services = st.columns(3)
        no_internet_options = ["No", "Yes", "No internet service"]
        with services[0]:
            security = st.selectbox("Online security", no_internet_options, key="pred_security")
            backup = st.selectbox("Online backup", no_internet_options, key="pred_backup")
        with services[1]:
            protection = st.selectbox("Device protection", no_internet_options, key="pred_protection")
            tech = st.selectbox("Technical support", no_internet_options, key="pred_tech")
        with services[2]:
            tv = st.selectbox("Streaming TV", no_internet_options, key="pred_tv")
            movies = st.selectbox("Streaming movies", no_internet_options, key="pred_movies")

        submitted = st.form_submit_button("Predict Churn Risk", type="primary")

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

    previous_record = st.session_state.get("prediction_record")
    previous_result = st.session_state.get("prediction_result")
    if previous_record is not None and previous_result is not None and record != previous_record:
        st.warning("The previous prediction is outdated because customer inputs changed.")
        st.session_state["prediction_result"] = None
        previous_result = None

    if submitted:
        with st.spinner("Calculating churn risk..."):
            try:
                result = predict_churn(record)
            except (PredictionInputError, FileNotFoundError, ValueError, RuntimeError) as error:
                st.error(f"Prediction could not be completed: {escape_text(error)}")
                return
        st.session_state["prediction_record"] = record
        st.session_state["prediction_result"] = result
        previous_result = result

    if previous_result is None:
        st.info("Complete the customer assessment and select Predict Churn Risk.")
        return

    result = previous_result
    class_label = "Likely to Churn" if result.predicted_class == "Yes" else "Not Predicted to Churn"
    st.subheader("Assessment result")
    left, right = st.columns([1.25, 1])
    with left:
        st.plotly_chart(probability_gauge(result.churn_probability, result.threshold), width="stretch")
    with right:
        risk_class = risk_label_class(result.risk_label)
        st.markdown(
            f'<div class="app-card"><div class="small-muted">Churn probability</div>'
            f'<h2>{result.churn_probability:.1%}</h2>'
            f'<strong>{escape_text(class_label)}</strong><br>'
            f'<span class="{risk_class}">{escape_text(result.risk_label)} Risk</span><br>'
            f'<span class="small-muted">Decision threshold: {result.threshold:.3f}</span></div>',
            unsafe_allow_html=True,
        )
        st.caption("This is a model-estimated risk, not a guaranteed outcome.")

    st.subheader("Available Model Factor Context")
    try:
        explanation = explainability_tool(top_n=10)
        if explanation.status == "available":
            rows = []
            for item in explanation.global_features:
                value = item.mean_absolute_shap
                if value is None:
                    value = item.absolute_coefficient
                if value is not None:
                    rows.append({
                        "Factor": friendly_feature_label(item.feature),
                        "Importance": float(value),
                    })
            if rows:
                chart = pd.DataFrame(rows).sort_values("Importance", ascending=True)
                fig = px.bar(
                    chart,
                    x="Importance",
                    y="Factor",
                    orientation="h",
                    title="Global Model Indicators",
                    hover_data={"Importance": ":.4f"},
                )
                fig.update_layout(height=390, title_x=0.02, xaxis_title="Available importance measure")
                st.plotly_chart(fig, width="stretch")
                st.caption("Global model associations only. This is not a customer-specific SHAP explanation.")
            else:
                st.info("Factor values are unavailable for this result.")
        else:
            st.info(explanation.limitation)
    except Exception as error:
        st.warning("Available factor context could not be loaded.")

    if st.button("Investigate Customer", type="primary", key="investigate_from_prediction"):
        st.session_state["agent_record"] = record
        st.session_state["agent_use_prefill"] = True
        st.session_state["agent_request_id"] = None
        st.session_state["agent_result"] = None
        st.session_state["agent_approval_status"] = None
        st.session_state["agent_input_record"] = record
        st.info("Customer details are ready. Open Agent Investigation from the sidebar.")


def agent_investigation() -> None:
    page_header(
        "Agent Investigation",
        "Review a model risk assessment, available evidence and rule-based retention options.",
    )
    prefill = st.session_state.get("agent_record") or {}
    st.subheader("Customer Profile")
    profile = st.columns(4)
    with profile[0]:
        gender = st.selectbox("Gender", ["Female", "Male"], index=["Female", "Male"].index(prefill.get("gender", "Male")), key="agent_gender")
    with profile[1]:
        senior = st.selectbox("Senior citizen", [0, 1], index=[0, 1].index(int(prefill.get("SeniorCitizen", 0))), key="agent_senior")
    with profile[2]:
        partner = st.selectbox("Partner", ["No", "Yes"], index=["No", "Yes"].index(prefill.get("Partner", "Yes")), key="agent_partner")
    with profile[3]:
        dependents = st.selectbox("Dependents", ["No", "Yes"], index=["No", "Yes"].index(prefill.get("Dependents", "Yes")), key="agent_dependents")

    st.subheader("Account and Billing")
    account = st.columns(3)
    with account[0]:
        tenure = st.number_input("Tenure (months)", 0, 72, int(prefill.get("tenure", 12)), key="agent_tenure")
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], index=["Month-to-month", "One year", "Two year"].index(prefill.get("Contract", "Two year")), key="agent_contract")
    with account[1]:
        monthly = st.number_input("Monthly charges", 0.0, 500.0, float(prefill.get("MonthlyCharges", 70.5)), 1.0, key="agent_monthly")
        paperless = st.selectbox("Paperless billing", ["No", "Yes"], index=["No", "Yes"].index(prefill.get("PaperlessBilling", "No")), key="agent_paperless")
    with account[2]:
        total = st.number_input("Total charges", 0.0, 100000.0, float(prefill.get("TotalCharges", 845.25)), 10.0, key="agent_total")
        payment = st.selectbox("Payment method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], index=["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"].index(prefill.get("PaymentMethod", "Credit card (automatic)")), key="agent_payment")

    st.subheader("Connectivity")
    connectivity = st.columns(3)
    with connectivity[0]:
        phone = st.selectbox("Phone service", ["No", "Yes"], index=["No", "Yes"].index(prefill.get("PhoneService", "Yes")), key="agent_phone")
    with connectivity[1]:
        multiple = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"], index=["No", "Yes", "No phone service"].index(prefill.get("MultipleLines", "Yes")), key="agent_lines")
    with connectivity[2]:
        internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"], index=["DSL", "Fiber optic", "No"].index(prefill.get("InternetService", "No")), key="agent_internet")

    st.subheader("Additional Services")
    services = st.columns(3)
    no_internet_options = ["No", "Yes", "No internet service"]
    with services[0]:
        security = st.selectbox("Online security", no_internet_options, index=no_internet_options.index(prefill.get("OnlineSecurity", "No internet service")), key="agent_security")
        backup = st.selectbox("Online backup", no_internet_options, index=no_internet_options.index(prefill.get("OnlineBackup", "No internet service")), key="agent_backup")
    with services[1]:
        protection = st.selectbox("Device protection", no_internet_options, index=no_internet_options.index(prefill.get("DeviceProtection", "No internet service")), key="agent_protection")
        tech = st.selectbox("Technical support", no_internet_options, index=no_internet_options.index(prefill.get("TechSupport", "No internet service")), key="agent_support")
    with services[2]:
        tv = st.selectbox("Streaming TV", no_internet_options, index=no_internet_options.index(prefill.get("StreamingTV", "No internet service")), key="agent_tv")
        movies = st.selectbox("Streaming movies", no_internet_options, index=no_internet_options.index(prefill.get("StreamingMovies", "No internet service")), key="agent_movies")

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

    previous_record = st.session_state.get("agent_input_record")
    if previous_record is not None and record != previous_record:
        if st.session_state.get("agent_result"):
            st.warning("Customer inputs changed. Submit the investigation again to refresh the result.")

    if st.button("Submit Investigation", type="primary"):
        request_id = str(uuid.uuid4())
        workflow = build_workflow()
        config = {"configurable": {"thread_id": request_id}}
        with st.spinner("Running validated investigation tools..."):
            try:
                result = workflow.invoke(
                    {"request_id": request_id, "raw_customer": record},
                    config=config,
                )
            except Exception as error:
                st.error("The investigation workflow could not complete safely.")
                return
        st.session_state["agent_request_id"] = request_id
        st.session_state["agent_workflow"] = workflow
        st.session_state["agent_result"] = result
        st.session_state["agent_config"] = config
        st.session_state["agent_approval_status"] = None
        st.session_state["agent_input_record"] = record

    result = st.session_state.get("agent_result")
    if not result:
        st.info("Submit a customer record to begin the investigation.")
        return
    if result.get("errors"):
        st.error(result["errors"][0].message)
        return
    if "prediction" not in result:
        st.warning("The investigation stopped before prediction.")
        return

    prediction = result["prediction"]
    st.subheader("Investigation Summary")
    summary = st.columns(4)
    summary[0].metric("Churn Probability", f"{prediction.churn_probability:.1%}")
    summary[1].metric("Predicted Outcome", "Likely to Churn" if prediction.predicted_class == "Yes" else "Not Predicted to Churn")
    summary[2].metric("Risk Category", prediction.risk_label)
    formatted = result.get("llm_formatting")
    formatting_source = (
        "LLM-assisted formatting"
        if formatted and formatted.source == "llm"
        else "Rule-based formatting"
    )
    summary[3].metric("Recommendation Source", formatting_source)

    st.subheader("Customer Snapshot")
    snapshot = st.columns(3)
    snapshot[0].markdown(
        f'<div class="app-card"><h3>Account</h3>'
        f'<strong>{escape_text(result["investigation"].tenure_band)}</strong><br>'
        f'{escape_text(result["investigation"].contract_summary)}</div>',
        unsafe_allow_html=True,
    )
    snapshot[1].markdown(
        f'<div class="app-card"><h3>Connectivity</h3>{escape_text(result["investigation"].service_summary)}</div>',
        unsafe_allow_html=True,
    )
    snapshot[2].markdown(
        f'<div class="app-card"><h3>Billing</h3>{escape_text(result["investigation"].billing_summary)}</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Workflow Timeline")
    timeline = workflow_timeline(result.get("tool_trace", []), result.get("approval_status"))
    for step in timeline:
        status = step["status"]
        css_class = "failed" if status == "Failed" else ("pending" if status == "Pending" else "")
        st.markdown(
            f'<div class="timeline-step {css_class}"><strong>{escape_text(step["label"])}</strong>'
            f'<br><span class="small-muted">{escape_text(status)}</span></div>',
            unsafe_allow_html=True,
        )

    st.subheader("Investigation Findings")
    if "investigation" in result:
        st.markdown(
            f'<div class="app-card"><strong>Customer evidence</strong><br>'
            f'{escape_text(result["investigation"].household_summary)}<br>'
            f'{escape_text(result["investigation"].prediction_summary)}</div>',
            unsafe_allow_html=True,
        )
    if "explainability" in result:
        explanation = result["explainability"]
        if explanation.status == "available" and explanation.global_features:
            top = explanation.global_features[0]
            st.markdown(
                f'<div class="app-card"><strong>Available model indicator</strong><br>'
                f'{escape_text(friendly_feature_label(top.feature))}: global model association '
                f'(not customer-specific evidence or proof of causation).</div>',
                unsafe_allow_html=True,
            )

    st.subheader("Retention Recommendations")
    proposal = result.get("proposal")
    if proposal:
        for index, option in enumerate(proposal.options, start=1):
            rule_ids = proposal.rule_ids
            rule_title = retention_rule_title(rule_ids[index - 1]) if index <= len(rule_ids) else "Retention Follow-up"
            st.markdown(
                f'<div class="app-card"><h3>{escape_text(rule_title)}</h3>'
                f'<strong>{escape_text(option)}</strong>'
                f'<div class="small-muted">Human review required. '
                f'No discount or account change is authorized automatically.</div></div>',
                unsafe_allow_html=True,
            )
    st.markdown(
        '<div class="safe-note"><strong>Safeguards</strong><br>'
        'The model provides an association-based risk estimate. Retention options are decision support, '
        'global artifacts are not necessarily individual explanations, and human review is required.</div>',
        unsafe_allow_html=True,
    )

    if formatted:
        st.caption("LLM or fallback wording is separate from the model facts and business-rule IDs shown above.")

    with st.expander("Technical Details — Workflow and Raw Output", expanded=False):
        trace = result.get("tool_trace", [])
        st.write({"request_id": st.session_state.get("agent_request_id"), "tool_trace": trace})
        st.write("Raw investigation payload")
        st.write(
            {
                "prediction": safe_model_dump(result.get("prediction")),
                "investigation": safe_model_dump(result.get("investigation")),
                "proposal": safe_model_dump(result.get("proposal")),
                "recommendation": safe_model_dump(result.get("recommendation")),
                "formatted": safe_model_dump(result.get("llm_formatting")),
            }
        )

    if "recommendation" in result:
        if st.button("Proceed to Human Approval", type="primary"):
            st.info("Use Human Approval in the sidebar to review this pending recommendation.")


def human_approval() -> None:
    page_header(
        "Human Approval",
        "Review the structured recommendation and record an approval or rejection.",
    )
    st.markdown(
        '<div class="safe-note"><strong>No external customer action is performed.</strong></div>',
        unsafe_allow_html=True,
    )
    result = st.session_state.get("agent_result")
    if not result:
        st.info("Submit a customer investigation before approval.")
        return
    if "recommendation" not in result:
        st.info("No pending recommendation is available.")
        return

    status = st.session_state.get("agent_approval_status") or result.get("approval_status", "pending")
    status_text, status_class = approval_status_label(status)
    st.markdown(
        f'<div class="app-card"><span class="small-muted">Approval state</span><br>'
        f'<h2 class="status-{status_class}">{escape_text(status_text)}</h2></div>',
        unsafe_allow_html=True,
    )

    prediction = result.get("prediction")
    if prediction:
        cols = st.columns(3)
        cols[0].metric("Churn Probability", f"{prediction.churn_probability:.1%}")
        cols[1].metric("Predicted Outcome", "Likely to Churn" if prediction.predicted_class == "Yes" else "Not Predicted to Churn")
        cols[2].metric("Risk Category", prediction.risk_label)

    st.subheader("Recommendation Review")
    proposal = result.get("proposal")
    if proposal:
        for index, option in enumerate(proposal.options, start=1):
            rule_id = proposal.rule_ids[index - 1] if index <= len(proposal.rule_ids) else "RETENTION_FOLLOWUP"
            st.markdown(
                f'<div class="app-card"><h3>{escape_text(retention_rule_title(rule_id))}</h3>'
                f'{escape_text(option)}</div>',
                unsafe_allow_html=True,
            )

    if status == "pending":
        approve, reject = st.columns(2)
        approved = approve.button("Approve Recommendation", type="primary")
        rejected = reject.button("Reject Recommendation")
        if approved or rejected:
            workflow = st.session_state.get("agent_workflow")
            config = st.session_state.get("agent_config")
            if workflow is None or config is None:
                st.error("The workflow session is no longer available. Submit a new investigation.")
            else:
                decision_status = "approved" if approved else "rejected"
                try:
                    resumed = workflow.invoke(
                        Command(resume={
                            "status": decision_status,
                            "approved_by": "streamlit-user",
                            "note": "",
                        }),
                        config=config,
                    )
                except Exception:
                    st.error("The decision could not be resumed safely.")
                else:
                    st.session_state["agent_result"] = resumed
                    st.session_state["agent_approval_status"] = decision_status
                    st.success(
                        "Decision recorded. No external customer action was performed."
                        if decision_status == "approved"
                        else "Recommendation rejected. No external customer action was performed."
                    )
                    st.rerun()
    else:
        st.success(f"Decision recorded: {status_text}")

    result = st.session_state.get("agent_result", result)
    if result.get("simulated_action"):
        st.subheader("Recorded Decision")
        action = result["simulated_action"]
        st.info(action.get("message", "No real-world customer action was performed."))

    audit_events = result.get("audit_events", [])
    if audit_events:
        st.subheader("Audit History")
        rows = [audit_event_summary(event) for event in audit_events]
        table = pd.DataFrame(rows)
        if not table.empty:
            st.dataframe(
                table[["timestamp", "activity", "status", "request_id", "tool"]],
                width="stretch",
                hide_index=True,
            )
        with st.expander("Technical Details — Audit and Request Data", expanded=False):
            st.write({
                "request_id": st.session_state.get("agent_request_id"),
                "audit_events": [safe_model_dump(event) for event in audit_events],
            })


def model_information() -> None:
    page_header(
        "Model Information",
        "Review the selected model, test performance, indicators and limitations.",
    )
    metadata = load_metadata()
    if metadata is None:
        st.error("Model metadata is unavailable.")
        return

    st.subheader("Selected Model")
    selected = st.columns(3)
    selected[0].metric("Model", metadata.get("model_name", "Not available"))
    selected[1].metric("Version", metadata.get("model_version", "Not available"))
    selected[2].metric("Classification Threshold", f"{float(metadata.get('selected_threshold', 0)):.3f}")
    st.caption("Selected based on measured recall/F1 trade-offs; a full cost analysis is not included.")

    evaluation = metadata.get("measured_evaluation", {})
    st.subheader("Final Saved-Pipeline Performance")
    metrics = st.columns(5)
    metrics[0].metric("Accuracy", f"{float(evaluation.get('accuracy', 0)):.1%}")
    metrics[1].metric("Precision", f"{float(evaluation.get('precision', 0)):.1%}")
    metrics[2].metric("Recall", f"{float(evaluation.get('recall', 0)):.1%}")
    metrics[3].metric("F1 Score", f"{float(evaluation.get('f1', 0)):.1%}")
    metrics[4].metric("ROC-AUC", f"{float(evaluation.get('roc_auc', 0)):.4f}")

    st.subheader("Metric Guide")
    st.markdown(
        '<div class="app-card">'
        '<strong>Accuracy:</strong> proportion correct &nbsp; <strong>Precision:</strong> predicted churners who actually churned &nbsp; '
        '<strong>Recall:</strong> actual churners identified &nbsp; <strong>F1:</strong> precision-recall balance &nbsp; '
        '<strong>ROC-AUC:</strong> discrimination across thresholds</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Candidate Comparison")
    candidates = load_model_metrics()
    if not candidates.empty:
        table = candidates.rename(columns={
            "name": "Model",
            "test_accuracy": "Accuracy",
            "test_precision": "Precision",
            "test_recall": "Recall",
            "test_f1": "F1 Score",
            "test_roc_auc": "ROC-AUC",
        })
        columns = ["Model", "Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
        available = [column for column in columns if column in table.columns]
        display = table[available].copy()
        for column in ["Accuracy", "Precision", "Recall", "F1 Score"]:
            if column in display:
                display[column] = display[column].map(lambda value: f"{float(value):.1%}")
        if "ROC-AUC" in display:
            display["ROC-AUC"] = display["ROC-AUC"].map(lambda value: f"{float(value):.4f}")
        st.dataframe(display, hide_index=True, width="stretch")
        chart = candidates.copy()
        chart["Model"] = chart["name"]
        fig = px.bar(
            chart,
            x="Model",
            y=["test_recall", "test_f1"],
            barmode="group",
            title="Candidate Recall and F1",
            labels={"value": "Score", "variable": "Metric"},
        )
        fig.update_layout(height=340, title_x=0.02, yaxis=dict(range=[0, 1]))
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("Candidate comparison metrics are unavailable.")

    st.subheader("Model Evidence")
    evidence = st.columns(2)
    with evidence[0]:
        confusion_path = PROJECT_ROOT / "reports" / "model_evaluation" / "tuned_logistic_final_confusion_matrix.png"
        if confusion_path.is_file():
            st.image(str(confusion_path), caption="Tuned Logistic Regression confusion matrix")
        else:
            st.info("Confusion matrix image is unavailable.")
    with evidence[1]:
        importance_path = PROJECT_ROOT / "reports" / "feature_importance" / "shap_global_bar.png"
        if importance_path.is_file():
            st.image(str(importance_path), caption="Global SHAP feature importance")
        else:
            st.info("Global feature-importance image is unavailable.")

    st.subheader("Limitations")
    st.markdown(
        '<div class="app-card">'
        '<ul>'
        '<li>The historical benchmark may not represent future or new customers.</li>'
        '<li>The threshold trade-off prioritizes recall but creates false positives.</li>'
        '<li>Coefficients and SHAP describe associations, not causation.</li>'
        '<li>No real-time service history or prospective holdout is included.</li>'
        '</ul></div>',
        unsafe_allow_html=True,
    )
    with st.expander("Technical Details — Saved Metadata", expanded=False):
        st.write({
            "feature_names": metadata.get("feature_names"),
            "excluded_features": metadata.get("excluded_features"),
            "split": metadata.get("split"),
            "risk_bands": metadata.get("risk_bands"),
            "measured_evaluation": metadata.get("measured_evaluation"),
        })


def main() -> None:
    page = sidebar_navigation()
    frame = load_cleaned_data()
    if page == "Executive Dashboard":
        executive_dashboard(frame)
    elif page == "Churn Prediction":
        prediction_form()
    elif page == "Agent Investigation":
        agent_investigation()
    elif page == "Human Approval":
        human_approval()
    else:
        model_information()


if __name__ == "__main__":
    main()
