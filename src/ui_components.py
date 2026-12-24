"""Reusable presentation helpers for the Streamlit application."""

from __future__ import annotations

from pathlib import Path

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

