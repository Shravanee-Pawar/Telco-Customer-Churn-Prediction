"""Reusable presentation and JSON-to-human-readable helpers for Streamlit."""

from __future__ import annotations

from pathlib import Path

import html
import json
from datetime import datetime
from typing import Any, Iterable, Mapping

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_telco.csv"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
MODEL_METRICS_PATH = (
    PROJECT_ROOT / "reports" / "model_evaluation" / "model_metrics.csv"
)
FEATURE_IMPORTANCE_PATH = (
    PROJECT_ROOT / "reports" / "feature_importance" / "shap_feature_importance.csv"
)


@st.cache_data(show_spinner=False)
def load_cleaned_data() -> pd.DataFrame:
    if not CLEANED_DATA_PATH.is_file():
        return pd.DataFrame()
    return pd.read_csv(CLEANED_DATA_PATH)


def metric_cards(frame: pd.DataFrame) -> tuple[int, int, float]:
    total = len(frame)
    churned = int(frame["Churn"].eq("Yes").sum()) if "Churn" in frame else 0
    rate = churned / total * 100 if total else 0.0
    return total, churned, rate


def churn_distribution_chart(frame: pd.DataFrame):
    counts = (
        frame["Churn"]
        .value_counts()
        .rename_axis("Churn")
        .reset_index(name="Customers")
    )
    fig = px.bar(
        counts,
        x="Churn",
        y="Customers",
        color="Churn",
        text="Customers",
        title="Customer churn distribution",
        color_discrete_map={"No": "#2A6F97", "Yes": "#E07A5F"},
    )
    fig.update_layout(showlegend=False, title_x=0.02)
    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    return fig


def segment_chart(frame: pd.DataFrame, column: str, title: str):
    table = (
        frame.groupby(column, observed=True)["Churn"]
        .agg(
            customers="size",
            churned=lambda values: values.eq("Yes").sum(),
        )
        .reset_index()
    )
    table["churn_rate_pct"] = table["churned"] / table["customers"] * 100
    fig = px.bar(
        table,
        x=column,
        y="churn_rate_pct",
        color="churn_rate_pct",
        text="churn_rate_pct",
        title=title,
        labels={
            column: column,
            "churn_rate_pct": "Churn rate (%)",
        },
        color_continuous_scale="Oranges",
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(title_x=0.02, coloraxis_showscale=False)
    return fig


def probability_gauge(probability: float, threshold: float):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%"},
            title={"text": "Churn probability"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#E07A5F" if probability >= threshold else "#2A6F97"},
                "steps": [
                    {"range": [0, 35], "color": "#DDECF2"},
                    {"range": [35, threshold * 100], "color": "#F4D35E"},
                    {"range": [threshold * 100, 100], "color": "#F2B5A4"},
                ],
                "threshold": {
                    "line": {"color": "#6B2737", "width": 3},
                    "thickness": 0.75,
                    "value": threshold * 100,
                },
            },
        )
    )
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=20))
    return fig


APP_CSS = """
<style>
:root {
  --navy: #14243B;
  --teal: #0D9488;
  --page: #F1F5F9;
  --card: #FFFFFF;
  --text: #0F172A;
  --muted: #64748B;
  --border: #E2E8F0;
  --success: #15803D;
  --warning: #D97706;
  --danger: #DC2626;
}
.stApp { background: var(--page); }
.block-container { max-width: 1380px; padding-top: 1.25rem; padding-bottom: 3rem; }
h1 { color: var(--navy); font-size: 30px !important; margin-bottom: 0.25rem !important; }
h2 { color: var(--navy); font-size: 21px !important; }
h3 { color: var(--text); font-size: 17px !important; }
[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid var(--border); }
[data-testid="stToolbar"] { visibility: hidden; }
[data-testid="stHeader"] [data-testid="stDecoration"] { display: none; }
[data-testid="stPlotlyChart"] .modebar { display: none !important; }
[data-testid="stMetric"] {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 16px;
  box-shadow: 0 2px 10px rgba(15,23,42,0.03);
}
div[data-testid="stMetricLabel"] { color: var(--muted); font-weight: 600; }
div[data-testid="stMetricValue"] { color: var(--text); }
.app-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 16px 18px;
  margin-bottom: 12px;
  box-shadow: 0 2px 10px rgba(15,23,42,0.025);
}
.app-card h3, .app-card h4 { margin-top: 0; color: var(--navy); }
.page-description { color: var(--muted); font-size: 15px; margin-bottom: 1rem; }
.status-low { color: var(--success); font-weight: 700; }
.status-medium { color: var(--warning); font-weight: 700; }
.status-high { color: var(--danger); font-weight: 700; }
.small-muted { color: var(--muted); font-size: 13px; }
.safe-note {
  border-left: 4px solid var(--teal);
  background: #F0FDFA;
  border-radius: 10px;
  padding: 12px 14px;
  color: #134E4A;
}
.danger-note {
  border-left: 4px solid var(--danger);
  background: #FEF2F2;
  border-radius: 10px;
  padding: 12px 14px;
  color: #7F1D1D;
}
.timeline-step {
  border-left: 3px solid var(--teal);
  padding: 2px 0 10px 14px;
  margin-left: 5px;
}
.timeline-step.pending { border-left-color: var(--warning); }
.timeline-step.failed { border-left-color: var(--danger); }
</style>
"""


FEATURE_LABELS = {
    "tenure": "Tenure",
    "MonthlyCharges": "Monthly charges",
    "TotalCharges": "Total charges",
    "gender": "Gender",
    "SeniorCitizen": "Senior citizen",
    "Partner": "Partner",
    "Dependents": "Dependents",
    "PhoneService": "Phone service",
    "MultipleLines": "Multiple lines",
    "InternetService": "Internet service",
    "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection",
    "TechSupport": "Technical support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
    "Contract": "Contract",
    "PaperlessBilling": "Paperless billing",
    "PaymentMethod": "Payment method",
}

RULE_LABELS = {
    "LOW_RISK_MONITOR": "Account Monitoring",
    "EARLY_TENURE_SUPPORT": "Early Customer Support",
    "MONTH_TO_MONTH_CONTRACT_DISCUSSION": "Contract Options Review",
    "TECH_SUPPORT_REVIEW": "Technical Support Review",
    "ONLINE_SECURITY_REVIEW": "Online Security Review",
    "PAYMENT_GUIDANCE": "Billing and Payment Guidance",
    "GENERAL_MEDIUM_RISK_FOLLOWUP": "General Service Follow-up",
}

WORKFLOW_LABELS = {
    "validate_customer": ("Customer Details Validated", "Completed"),
    "predict": ("Churn Risk Assessed", "Completed"),
    "decide_additional_analysis": ("Investigation Path Selected", "Completed"),
    "explain": ("Model Factors Reviewed", "Completed"),
    "investigate": ("Customer Profile Investigated", "Completed"),
    "strategy": ("Retention Options Identified", "Completed"),
    "format_recommendation": ("Recommendation Prepared", "Completed"),
    "human_approval": ("Human Review", "Pending"),
    "simulate_action": ("Decision Recorded", "Completed"),
    "record_rejection": ("Recommendation Rejected", "Completed"),
    "format_error": ("Workflow Stopped", "Failed"),
}


def escape_text(value: Any) -> str:
    return html.escape("" if value is None else str(value))


def page_header(title: str, description: str) -> None:
    st.title(title)
    st.markdown(
        f'<div class="page-description">{escape_text(description)}</div>',
        unsafe_allow_html=True,
    )


def kpi_card(label: str, value: str, help_text: str | None = None) -> None:
    st.metric(label, value, help=help_text)


def format_percentage(value: float, decimals: int = 1) -> str:
    if value is None:
        return "Not available"
    return f"{float(value) * 100:.{decimals}f}%"


def format_timestamp(value: str) -> str:
    if not value:
        return "Not available"
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is not None:
            return parsed.strftime("%Y-%m-%d %H:%M:%S UTC%z")
        return parsed.strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError):
        return str(value)


def approval_status_label(status: str | None) -> tuple[str, str]:
    labels = {
        "pending": ("Pending Review", "medium"),
        "approved": ("Approved", "low"),
        "rejected": ("Rejected", "high"),
    }
    return labels.get(status or "pending", ("Not available", "medium"))


def risk_label_class(risk_label: str | None) -> str:
    normalized = (risk_label or "").lower()
    if normalized in {"low", "medium", "high"}:
        return f"status-{normalized}"
    return "small-muted"


def safe_model_dump(value: Any) -> dict:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def friendly_feature_label(feature: str) -> str:
    label = FEATURE_LABELS.get(feature)
    if label:
        return label
    return (
        feature.replace("_", " ")
        .replace(".", " ")
        .strip()
        .title()
        if feature
        else "Unknown feature"
    )


def retention_rule_title(rule_id: str) -> str:
    return RULE_LABELS.get(rule_id, rule_id.replace("_", " ").title())


def audit_event_summary(event: Any) -> dict:
    payload = safe_model_dump(event)
    if not payload:
        return {"summary": "Audit event unavailable", "status": "Not available"}

    node = str(payload.get("node", ""))
    tool = payload.get("tool")
    outcome = str(payload.get("outcome", ""))
    mappings = {
        "validate_customer": "Customer details validated",
        "predict": "Churn risk calculated",
        "decide_additional_analysis": "Additional investigation selected",
        "explain": "Model factor context generated",
        "investigate": "Customer profile investigated",
        "strategy": "Retention options generated",
        "format_recommendation": "Recommendation prepared",
        "human_approval": "Human review decision recorded",
        "simulate_action": "Decision recorded",
        "record_rejection": "Recommendation rejected",
        "format_error": "Workflow stopped with a safe error",
    }
    summary = mappings.get(node, node.replace("_", " ").title() or "Workflow activity")
    if outcome == "rejected":
        status = "Rejected"
    elif outcome == "error":
        status = "Failed"
    elif outcome == "pending":
        status = "Pending"
    else:
        status = "Completed"
    return {
        "timestamp": format_timestamp(payload.get("timestamp_utc")),
        "request_id": payload.get("request_id", ""),
        "activity": summary,
        "status": status,
        "tool": tool or "—",
        "details": payload.get("details") if isinstance(payload.get("details"), dict) else {},
    }


def workflow_timeline(trace: Iterable[Mapping[str, Any]], approval_status: str | None = None) -> list[dict]:
    trace_by_node: dict[str, str] = {}
    for item in trace:
        if isinstance(item, Mapping) and item.get("node"):
            trace_by_node[str(item["node"])] = str(item.get("outcome", ""))

    order = [
        "validate_customer",
        "predict",
        "decide_additional_analysis",
        "explain",
        "investigate",
        "strategy",
        "format_recommendation",
        "human_approval",
    ]
    timeline = []
    for node in order:
        label, default_status = WORKFLOW_LABELS[node]
        outcome = trace_by_node.get(node)
        if outcome is None:
            if node in {"explain"} and "investigate" in trace_by_node:
                status = "Skipped"
            elif node in {"human_approval"} and approval_status:
                if approval_status == "approved":
                    status = "Approved"
                elif approval_status == "rejected":
                    status = "Rejected"
                else:
                    status = "Pending"
            elif node in {"human_approval"}:
                status = "Pending"
            else:
                continue
        elif outcome in {"error", "failed", "unexpected_error"}:
            status = "Failed"
        elif outcome in {"investigate_only", "skipped"}:
            status = "Skipped"
        elif outcome == "rule_based_fallback":
            status = "Completed Using Rule-Based Fallback"
        elif outcome == "llm":
            status = "Completed Using LLM"
        else:
            status = default_status
        timeline.append({"label": label, "status": status})
    return timeline


def retention_distribution_chart(frame: pd.DataFrame):
    counts = frame["Churn"].value_counts().rename_axis("Status").reset_index(name="Customers")
    counts["Status"] = counts["Status"].map({"No": "Retained", "Yes": "Churned"})
    fig = px.pie(
        counts,
        names="Status",
        values="Customers",
        hole=0.68,
        color="Status",
        color_discrete_map={"Retained": "#0D9488", "Churned": "#DC2626"},
        title="Customer Retention Distribution",
    )
    fig.update_traces(textinfo="percent+label", hovertemplate="%{label}: %{value:,}<extra></extra>")
    fig.update_layout(height=320, title_x=0.02, legend_title_text="")
    return fig


def churn_segment_chart(frame: pd.DataFrame, column: str, title: str, long_labels: bool = False):
    table = (
        frame.groupby(column, observed=True)["Churn"]
        .agg(customers="size", churned=lambda values: values.eq("Yes").sum())
        .reset_index()
    )
    table["Churn rate (%)"] = table["churned"] / table["customers"] * 100
    fig = px.bar(
        table,
        y=column if long_labels else "Churn rate (%)",
        x="Churn rate (%)" if long_labels else column,
        orientation="h" if long_labels else "v",
        text="Churn rate (%)",
        color="Churn rate (%)",
        color_continuous_scale=["#99D5CF", "#DC2626"],
        title=title,
    )
    fig.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside",
        hovertemplate="%{y}: %{x:.1f}%<extra></extra>" if long_labels else "%{x}: %{y:.1f}%<extra></extra>",
    )
    fig.update_layout(
        height=330,
        title_x=0.02,
        coloraxis_showscale=False,
        yaxis_title="" if long_labels else "Churn rate (%)",
        xaxis_title="Churn rate (%)" if long_labels else column,
        xaxis=dict(range=[0, max(50, float(table["Churn rate (%)"].max()) + 10)]),
    )
    return fig


def tenure_band_chart(frame: pd.DataFrame):
    bands = pd.cut(
        frame["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0–12 months", "13–24 months", "25–48 months", "49–72 months"],
    )
    table = frame.assign(TenureBand=bands).groupby("TenureBand", observed=True)["Churn"].agg(
        customers="size",
        churned=lambda values: values.eq("Yes").sum(),
    )
    table = table.reset_index()
    table["Churn rate (%)"] = table["churned"] / table["customers"] * 100
    fig = px.bar(
        table,
        x="TenureBand",
        y="Churn rate (%)",
        text="Churn rate (%)",
        title="Churn Rate by Tenure",
        color="Churn rate (%)",
        color_continuous_scale=["#99D5CF", "#DC2626"],
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(
        height=330,
        title_x=0.02,
        coloraxis_showscale=False,
        xaxis_title="Tenure band",
        yaxis=dict(title="Churn rate (%)", range=[0, max(50, float(table["Churn rate (%)"].max()) + 10)]),
    )
    return fig

