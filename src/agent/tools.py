"""Deterministic tools for the customer retention agent."""

from __future__ import annotations

import logging
import math
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from src.agent.schemas import (
    CustomerInput,
    ExplainabilityOutput,
    ExplanationFeature,
    InvestigationOutput,
    PredictionOutput,
    RetentionProposal,
    ToolError,
)
from src.predict import PredictionInputError, predict_churn


logger = logging.getLogger("retention_agent.tools")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURE_DIR = PROJECT_ROOT / "reports" / "feature_importance"
COEFFICIENT_PATH = FEATURE_DIR / "logistic_coefficients.csv"
SHAP_PATH = FEATURE_DIR / "shap_feature_importance.csv"


def validate_customer_tool(record: dict) -> CustomerInput:
    """Validate and normalize a customer record against the model schema."""
    try:
        return CustomerInput.model_validate(record)
    except ValidationError as error:
        logger.warning(
            "Customer validation failed; no customer values are logged.",
            extra={"tool": "validate_customer"},
        )
        raise ToolExecutionError(
            ToolError(
                tool="validate_customer",
                code="invalid_input",
                message="Required fields are missing or contain unsupported values.",
            )
        ) from error


class ToolExecutionError(RuntimeError):
    """Typed deterministic tool failure."""

    def __init__(self, error: ToolError) -> None:
        super().__init__(error.message)
        self.error = error


def churn_prediction_tool(customer: CustomerInput) -> PredictionOutput:
    """Call the existing ML prediction module; never invent a result."""
    try:
        result = predict_churn(customer.model_dump())
        return PredictionOutput(
            churn_probability=result.churn_probability,
            predicted_class=result.predicted_class,
            risk_label=result.risk_label,
            threshold=result.threshold,
        )
    except (PredictionInputError, FileNotFoundError, ValueError, RuntimeError) as error:
        logger.exception(
            "Churn prediction failed.",
            extra={"tool": "churn_prediction"},
        )
        raise ToolExecutionError(
            ToolError(
                tool="churn_prediction",
                code="prediction_failed",
                message="The churn prediction tool could not produce a result.",
            )
        ) from error


def explainability_tool(
    top_n: int = 10,
    *,
    individual: bool = False,
) -> ExplainabilityOutput:
    """Return global actual coefficient/SHAP results; individual is not fabricated."""
    if top_n < 1 or top_n > 30:
        raise ToolExecutionError(
            ToolError(
                tool="explainability",
                code="invalid_input",
                message="top_n must be between 1 and 30.",
            )
        )

    try:
        coefficient_frame = (
            pd.read_csv(COEFFICIENT_PATH) if COEFFICIENT_PATH.is_file() else None
        )
        shap_frame = pd.read_csv(SHAP_PATH) if SHAP_PATH.is_file() else None
    except (OSError, pd.errors.ParserError) as error:
        logger.exception(
            "Explainability artifacts could not be read.",
            extra={"tool": "explainability"},
        )
        raise ToolExecutionError(
            ToolError(
                tool="explainability",
                code="explanation_unavailable",
                message="Saved explanation artifacts are unavailable.",
            )
        ) from error

    if shap_frame is None and coefficient_frame is None:
        return ExplainabilityOutput(
            status="unavailable",
            scope="individual" if individual else "global",
            global_features=[],
            individual_status="unavailable" if individual else "not_requested",
            individual_explanation=(
                "Individual SHAP values are unavailable for an arbitrary customer."
                if individual
                else None
            ),
            limitation=(
                "No saved coefficient or SHAP artifacts are available."
            ),
        )

    global_features: list[ExplanationFeature] = []
    if shap_frame is not None and "mean_absolute_shap" in shap_frame.columns:
        shap_frame = shap_frame.sort_values(
            "mean_absolute_shap", ascending=False
        ).head(top_n)
        coefficient_lookup = {}
        if coefficient_frame is not None:
            coefficient_lookup = {
                row.feature: row
                for row in coefficient_frame.itertuples(index=False)
            }
        for row in shap_frame.itertuples(index=False):
            coefficient_row = coefficient_lookup.get(row.feature)
            global_features.append(
                ExplanationFeature(
                    feature=row.feature,
                    coefficient=(
                        float(coefficient_row.coefficient)
                        if coefficient_row is not None
                        else None
                    ),
                    absolute_coefficient=(
                        float(coefficient_row.absolute_coefficient)
                        if coefficient_row is not None
                        else None
                    ),
                    mean_absolute_shap=float(row.mean_absolute_shap),
                )
            )
    elif coefficient_frame is not None:
        coefficient_frame = coefficient_frame.sort_values(
            "absolute_coefficient", ascending=False
        ).head(top_n)
        for row in coefficient_frame.itertuples(index=False):
            global_features.append(
                ExplanationFeature(
                    feature=row.feature,
                    coefficient=float(row.coefficient),
                    absolute_coefficient=float(row.absolute_coefficient),
                    mean_absolute_shap=None,
                )
            )

    return ExplainabilityOutput(
        status="available" if global_features else "unavailable",
        scope="global",
        global_features=global_features,
        individual_status="unavailable" if individual else "not_requested",
        individual_explanation=(
            "Individual SHAP values are unavailable for arbitrary customer "
            "inputs; only precomputed aggregate artifacts are available."
            if individual
            else None
        ),
        limitation=(
            "Global coefficients and SHAP values describe observed model "
            "associations, not proven causes."
        ),
    )


def customer_investigation_tool(
    customer: CustomerInput,
    prediction: PredictionOutput,
    explanation: ExplainabilityOutput,
) -> InvestigationOutput:
    """Combine supplied customer attributes with deterministic model outputs."""
    if customer.tenure <= 12:
        tenure_band = "0-12 months"
    elif customer.tenure <= 24:
        tenure_band = "13-24 months"
    elif customer.tenure <= 48:
        tenure_band = "25-48 months"
    else:
        tenure_band = "49-72 months"

    top_explanation = (
        explanation.global_features[0].feature
        if explanation.global_features
        else "No explanation artifact available"
    )

    return InvestigationOutput(
        tenure_band=tenure_band,
        contract_summary=(
            f"{customer.Contract} contract with {customer.tenure} months tenure"
        ),
        service_summary=(
            f"{customer.InternetService} internet; tech support "
            f"{customer.TechSupport.lower()}; online security "
            f"{customer.OnlineSecurity.lower()}"
        ),
        billing_summary=(
            f"Monthly charges {customer.MonthlyCharges:.2f}; "
            f"total charges {customer.TotalCharges:.2f}; "
            f"payment method {customer.PaymentMethod}"
        ),
        household_summary=(
            f"Partner: {customer.Partner}; dependents: {customer.Dependents}"
        ),
        prediction_summary=(
            f"Churn probability {prediction.churn_probability:.4f}; "
            f"predicted class {prediction.predicted_class}; "
            f"risk {prediction.risk_label}"
        ),
        explanation_summary=(
            f"Top available global model indicator: {top_explanation}. "
            "This is an association, not a proven cause."
        ),
    )


def retention_strategy_tool(
    customer: CustomerInput,
    prediction: PredictionOutput,
    investigation: InvestigationOutput,
) -> RetentionProposal:
    """Apply explicit retention rules; never execute customer actions or discounts."""
    options: list[str] = []
    rule_ids: list[str] = []

    if prediction.risk_label == "Low":
        rule_ids.append("LOW_RISK_MONITOR")
        options.append(
            "No immediate outreach; monitor the account and review during the next regular check-in."
        )
    else:
        if customer.tenure <= 12:
            rule_ids.append("EARLY_TENURE_SUPPORT")
            options.append(
                "Offer an onboarding and support follow-up to review current service experience."
            )
        if customer.Contract == "Month-to-month":
            rule_ids.append("MONTH_TO_MONTH_CONTRACT_DISCUSSION")
            options.append(
                "Offer a neutral contract-option discussion; do not promise or assign any discount."
            )
        if customer.TechSupport == "No":
            rule_ids.append("TECH_SUPPORT_REVIEW")
            options.append(
                "Offer a technical-support and service-setup review."
            )
        if customer.OnlineSecurity == "No":
            rule_ids.append("ONLINE_SECURITY_REVIEW")
            options.append(
                "Offer an informational online-security service review."
            )
        if customer.PaymentMethod == "Electronic check":
            rule_ids.append("PAYMENT_GUIDANCE")
            options.append(
                "Offer non-binding payment-guidance information and billing-review support."
            )
        if not options:
            rule_ids.append("GENERAL_MEDIUM_RISK_FOLLOWUP")
            options.append(
                "Offer a general service and satisfaction follow-up."
            )

    return RetentionProposal(
        options=options,
        rule_ids=rule_ids,
        discount_suggested=False,
        no_action_due_to_low_risk=prediction.risk_label == "Low",
        caution=(
            "These are simulated suggestions only. No account change, message, "
            "discount, or external action is authorized."
        ),
    )
