"""Pydantic contracts for deterministic Agentic AI tools."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt


Gender = Literal["Female", "Male"]
YesNo = Literal["No", "Yes"]
InternetService = Literal["DSL", "Fiber optic", "No"]
NoInternetCategory = Literal["No", "Yes", "No internet service"]
Contract = Literal["Month-to-month", "One year", "Two year"]
PaymentMethod = Literal[
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)",
]
RiskLabel = Literal["Low", "Medium", "High"]
PredictedClass = Literal["No", "Yes"]


class CustomerInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    tenure: StrictInt = Field(ge=0, le=72)
    MonthlyCharges: StrictInt | StrictFloat = Field(ge=0)
    TotalCharges: StrictInt | StrictFloat = Field(ge=0)
    gender: Gender
    SeniorCitizen: StrictInt = Field(ge=0, le=1)
    Partner: YesNo
    Dependents: YesNo
    PhoneService: YesNo
    MultipleLines: Literal["No", "Yes", "No phone service"]
    InternetService: InternetService
    OnlineSecurity: NoInternetCategory
    OnlineBackup: NoInternetCategory
    DeviceProtection: NoInternetCategory
    TechSupport: NoInternetCategory
    StreamingTV: NoInternetCategory
    StreamingMovies: NoInternetCategory
    Contract: Contract
    PaperlessBilling: YesNo
    PaymentMethod: PaymentMethod


class PredictionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    churn_probability: float = Field(ge=0, le=1)
    predicted_class: PredictedClass
    risk_label: RiskLabel
    threshold: float = Field(ge=0, le=1)


class ExplanationFeature(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature: str
    coefficient: float | None = None
    absolute_coefficient: float | None = None
    mean_absolute_shap: float | None = None


class ExplainabilityOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["available", "unavailable"]
    scope: Literal["global", "individual", "global_and_individual"]
    model_association_only: Literal[True] = True
    global_features: list[ExplanationFeature]
    individual_status: Literal["not_requested", "unavailable", "available"]
    individual_explanation: str | None = None
    limitation: str


class InvestigationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenure_band: str
    contract_summary: str
    service_summary: str
    billing_summary: str
    household_summary: str
    prediction_summary: str
    explanation_summary: str


class RetentionProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    options: list[str]
    rule_ids: list[str]
    discount_suggested: Literal[False] = False
    no_action_due_to_low_risk: bool
    requires_human_approval: Literal[True] = True
    caution: str


class ToolError(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool: str
    code: Literal[
        "invalid_input",
        "prediction_failed",
        "explanation_unavailable",
        "strategy_failed",
        "unexpected_error",
    ]
    message: str


class RetentionRecommendation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_facts: list[str]
    business_rules: list[str]
    limitations: list[str]
    options: list[str]
    rule_ids: list[str]
    approval_status: Literal["pending", "approved", "rejected"]


class AuditEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp_utc: str
    request_id: str
    node: str
    tool: str | None = None
    outcome: Literal["success", "rejected", "error", "pending"]
    details: dict = Field(default_factory=dict)


class LLMFormattedRecommendation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=1, max_length=3000)
    source: Literal["llm", "rule_based_fallback"]
