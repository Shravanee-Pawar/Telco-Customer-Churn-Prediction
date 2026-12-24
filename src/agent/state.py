"""Typed LangGraph state for the retention assistant."""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from src.agent.schemas import (
    AuditEvent,
    CustomerInput,
    ExplainabilityOutput,
    InvestigationOutput,
    PredictionOutput,
    RetentionProposal,
    RetentionRecommendation,
    ToolError,
    LLMFormattedRecommendation,
)


class AgentState(TypedDict, total=False):
    request_id: str
    raw_customer: dict
    customer: CustomerInput
    prediction: PredictionOutput
    explainability: ExplainabilityOutput
    investigation: InvestigationOutput
    proposal: RetentionProposal
    recommendation: RetentionRecommendation
    approval_status: Literal["pending", "approved", "rejected"]
    approval_decision: str
    llm_formatting: LLMFormattedRecommendation
    simulated_action: dict | None
    audit_events: Annotated[list[AuditEvent], operator.add]
    tool_trace: Annotated[list[dict], operator.add]
    errors: Annotated[list[ToolError], operator.add]
