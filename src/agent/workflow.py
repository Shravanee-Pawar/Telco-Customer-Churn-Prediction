"""LangGraph workflow for deterministic customer retention analysis."""

from __future__ import annotations

import logging
import operator
from datetime import datetime, timezone
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from src.agent.approval import ApprovalDecision, validate_approval_decision
from src.agent.llm import (
    DisabledProvider,
    LLMProvider,
    LLMProviderError,
    build_llm_provider_from_env,
)
from src.agent.schemas import (
    AuditEvent,
    CustomerInput,
    ExplainabilityOutput,
    LLMFormattedRecommendation,
    RetentionRecommendation,
    ToolError,
)
from src.agent.state import AgentState
from src.agent.tools import (
    ToolExecutionError,
    churn_prediction_tool,
    customer_investigation_tool,
    explainability_tool,
    retention_strategy_tool,
    validate_customer_tool,
)


logger = logging.getLogger("retention_agent.workflow")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _audit(state: AgentState, node: str, outcome: str, details: dict, tool: str | None = None) -> AuditEvent:
    return AuditEvent(
        timestamp_utc=utc_now(),
        request_id=state["request_id"],
        node=node,
        tool=tool,
        outcome=outcome,
        details=details,
    )


def validate_customer_node(state: AgentState) -> dict:
    try:
        customer = validate_customer_tool(state["raw_customer"])
        event = _audit(
            state,
            "validate_customer",
            "success",
            {"fields_validated": len(customer.model_dump())},
            "validate_customer",
        )
        return {
            "customer": customer,
            "approval_status": "pending",
            "audit_events": [event],
            "tool_trace": [{
                "node": "validate_customer",
                "tool": "validate_customer",
                "outcome": "success",
            }],
            "errors": [],
        }
    except ToolExecutionError as error:
        event = _audit(
            state,
            "validate_customer",
            "error",
            {"code": error.error.code},
            "validate_customer",
        )
        return {
            "approval_status": "pending",
            "audit_events": [event],
            "tool_trace": [{
                "node": "validate_customer",
                "tool": "validate_customer",
                "outcome": "error",
            }],
            "errors": [error.error],
        }


def route_after_validation(state: AgentState) -> Literal["predict", "format_error"]:
    return "format_error" if state.get("errors") else "predict"


def predict_node(state: AgentState) -> dict:
    try:
        prediction = churn_prediction_tool(state["customer"])
        event = _audit(
            state,
            "predict",
            "success",
            {
                "probability": round(prediction.churn_probability, 6),
                "predicted_class": prediction.predicted_class,
                "risk_label": prediction.risk_label,
                "threshold": prediction.threshold,
            },
            "churn_prediction",
        )
        return {
            "prediction": prediction,
            "audit_events": [event],
            "tool_trace": [{
                "node": "predict",
                "tool": "churn_prediction",
                "outcome": "success",
            }],
        }
    except ToolExecutionError as error:
        event = _audit(
            state,
            "predict",
            "error",
            {"code": error.error.code},
            "churn_prediction",
        )
        return {
            "audit_events": [event],
            "tool_trace": [{
                "node": "predict",
                "tool": "churn_prediction",
                "outcome": "error",
            }],
            "errors": [error.error],
        }


def route_after_prediction(state: AgentState) -> Literal["additional_analysis", "format_error"]:
    return "format_error" if state.get("errors") else "additional_analysis"


def decide_additional_analysis(state: AgentState) -> Literal[
    "explain_and_investigate",
    "investigate_only",
]:
    """Use deterministic risk rules to decide whether extra analysis is useful."""
    prediction = state["prediction"]
    if prediction.risk_label in {"Medium", "High"}:
        return "explain_and_investigate"
    return "investigate_only"


def decide_additional_analysis_node(state: AgentState) -> dict:
    """No-op routing node used to document the additional-analysis decision."""
    decision = decide_additional_analysis(state)
    event = _audit(
        state,
        "decide_additional_analysis",
        "success",
        {"decision": decision},
        None,
    )
    return {
        "audit_events": [event],
        "tool_trace": [{
            "node": "decide_additional_analysis",
            "tool": "routing",
            "outcome": decision,
        }],
    }


def explain_node(state: AgentState) -> dict:
    try:
        explanation = explainability_tool(top_n=10, individual=False)
        event = _audit(
            state,
            "explain",
            "success",
            {"feature_count": len(explanation.global_features)},
            "explainability",
        )
        return {
            "explainability": explanation,
            "audit_events": [event],
            "tool_trace": [{
                "node": "explain",
                "tool": "explainability",
                "outcome": "success",
            }],
        }
    except ToolExecutionError as error:
        event = _audit(
            state,
            "explain",
            "error",
            {"code": error.error.code},
            "explainability",
        )
        return {
            "audit_events": [event],
            "tool_trace": [{
                "node": "explain",
                "tool": "explainability",
                "outcome": "error",
            }],
            "errors": [error.error],
        }


def investigate_node(state: AgentState) -> dict:
    explanation = state.get("explainability")
    if explanation is None:
        explanation = ExplainabilityOutput(
            status="unavailable",
            scope="global",
            global_features=[],
            individual_status="not_requested",
            individual_explanation=None,
            limitation=(
                "Additional global explanation was not requested for this "
                "low-risk route."
            ),
        )
    try:
        investigation = customer_investigation_tool(
            state["customer"],
            state["prediction"],
            explanation,
        )
        event = _audit(
            state,
            "investigate",
            "success",
            {"risk_label": state["prediction"].risk_label},
            "customer_investigation",
        )
        return {
            "investigation": investigation,
            "audit_events": [event],
            "tool_trace": [{
                "node": "investigate",
                "tool": "customer_investigation",
                "outcome": "success",
            }],
        }
    except Exception as error:
        tool_error = ToolError(
            tool="customer_investigation",
            code="unexpected_error",
            message="Customer investigation could not be completed.",
        )
        event = _audit(
            state,
            "investigate",
            "error",
            {"code": tool_error.code},
            "customer_investigation",
        )
        return {
            "audit_events": [event],
            "tool_trace": [{
                "node": "investigate",
                "tool": "customer_investigation",
                "outcome": "error",
            }],
            "errors": [tool_error],
        }


def strategy_node(state: AgentState) -> dict:
    try:
        proposal = retention_strategy_tool(
            state["customer"],
            state["prediction"],
            state["investigation"],
        )
        event = _audit(
            state,
            "strategy",
            "success",
            {"rule_ids": proposal.rule_ids},
            "retention_strategy",
        )
        model_facts = [
            f"Churn probability: {state['prediction'].churn_probability:.4f}",
            f"Predicted class: {state['prediction'].predicted_class}",
            f"Risk label: {state['prediction'].risk_label}",
            f"Decision threshold: {state['prediction'].threshold:.3f}",
        ]
        business_rules = [
            f"Applied rule: {rule_id}" for rule_id in proposal.rule_ids
        ]
        limitations = [
            "The model result is an association-based risk estimate.",
            "No discount or real-world action is authorized.",
            "Saved explainability artifacts describe global model patterns.",
        ]
        recommendation = RetentionRecommendation(
            model_facts=model_facts,
            business_rules=business_rules,
            limitations=limitations,
            options=proposal.options,
            rule_ids=proposal.rule_ids,
            approval_status="pending",
        )
        return {
            "proposal": proposal,
            "recommendation": recommendation,
            "approval_status": "pending",
            "audit_events": [event],
            "tool_trace": [{
                "node": "strategy",
                "tool": "retention_strategy",
                "outcome": "success",
            }],
        }
    except Exception as error:
        tool_error = ToolError(
            tool="retention_strategy",
            code="strategy_failed",
            message="Retention strategy could not be completed.",
        )
        event = _audit(
            state,
            "strategy",
            "error",
            {"code": tool_error.code},
            "retention_strategy",
        )
        return {
            "audit_events": [event],
            "tool_trace": [{
                "node": "strategy",
                "tool": "retention_strategy",
                "outcome": "error",
            }],
            "errors": [tool_error],
        }


def format_error_node(state: AgentState) -> dict:
    if not state.get("errors"):
        return {}
    event = _audit(
        state,
        "format_error",
        "error",
        {"errors": [error.message for error in state["errors"]]},
        None,
    )
    return {"audit_events": [event]}


def _rule_based_fallback(state: AgentState) -> LLMFormattedRecommendation:
    prediction = state["prediction"]
    proposal = state["proposal"]
    rule_ids = ", ".join(proposal.rule_ids)
    summary = (
        "RULE-BASED FALLBACK (not LLM-generated): "
        f"{prediction.predicted_class} churn risk is {prediction.risk_label} "
        f"with probability {prediction.churn_probability:.4f}. "
        f"Applied business rules: {rule_ids}. "
        f"Suggested options: {' '.join(proposal.options)} "
        "No discount or external action is authorized."
    )
    return LLMFormattedRecommendation(
        summary=summary,
        source="rule_based_fallback",
    )


def build_formatting_node(llm_provider: LLMProvider | None):
    provider = llm_provider
    if provider is None:
        try:
            provider = build_llm_provider_from_env()
        except LLMProviderError as error:
            provider = DisabledProvider(reason=f"{error.code}: {error.message}")

    def llm_format_node(state: AgentState) -> dict:
        try:
            formatted = provider.format_recommendation(state["recommendation"])
            event = _audit(
                state,
                "format_recommendation",
                "success",
                {"source": "llm", "provider": "openai"},
                "llm_formatting",
            )
        except LLMProviderError as error:
            formatted = _rule_based_fallback(state)
            event = _audit(
                state,
                "format_recommendation",
                "success",
                {"source": "rule_based_fallback", "code": error.code},
                "llm_formatting",
            )
        except Exception:
            formatted = _rule_based_fallback(state)
            event = _audit(
                state,
                "format_recommendation",
                "success",
                {"source": "rule_based_fallback", "code": "unexpected_provider_error"},
                "llm_formatting",
            )

        return {
            "llm_formatting": formatted,
            "audit_events": [event],
            "tool_trace": [{
                "node": "format_recommendation",
                "tool": "llm_formatting",
                "outcome": formatted.source,
            }],
        }

    return llm_format_node


def human_approval_node(state: AgentState) -> dict:
    """Pause and resume with a validated approval/rejection decision."""
    llm_formatting = state.get("llm_formatting")
    if hasattr(llm_formatting, "model_dump"):
        formatted_recommendation = llm_formatting.model_dump()
    elif isinstance(llm_formatting, dict):
        formatted_recommendation = llm_formatting
    else:
        formatted_recommendation = None

    recommendation = state["recommendation"]
    if hasattr(recommendation, "model_dump"):
        recommendation_payload = recommendation.model_dump()
    else:
        recommendation_payload = recommendation

    payload = {
        "approval_status": "pending",
        "recommendation": recommendation_payload,
        "formatted_recommendation": formatted_recommendation,
        "message": "Review the recommendation. Approve or reject it.",
    }
    resumed = interrupt(payload)
    if not isinstance(resumed, dict):
        raise ValueError("Approval response must be a structured object.")
    try:
        decision = validate_approval_decision(resumed)
    except Exception as error:
        raise ValueError("Approval response must contain status and approved_by.") from error

    event = _audit(
        state,
        "human_approval",
        "success" if decision.status == "approved" else "rejected",
        {
            "status": decision.status,
            "approved_by_present": bool(decision.approved_by),
            "note_present": bool(decision.note),
        },
        None,
    )
    recommendation = state["recommendation"]
    if hasattr(recommendation, "model_copy"):
        updated_recommendation = recommendation.model_copy(
            update={"approval_status": decision.status}
        )
    elif isinstance(recommendation, dict):
        updated_recommendation = dict(recommendation)
        updated_recommendation["approval_status"] = decision.status
    else:
        updated_recommendation = recommendation

    return {
        "approval_status": decision.status,
        "approval_decision": decision.note,
        "recommendation": updated_recommendation,
        "audit_events": [event],
        "tool_trace": [{
            "node": "human_approval",
            "tool": "human_approval",
            "outcome": decision.status,
        }],
    }


def route_after_approval(state: AgentState) -> Literal["simulate_action", "record_rejection"]:
    return "simulate_action" if state["approval_status"] == "approved" else "record_rejection"


def simulate_action_node(state: AgentState) -> dict:
    """Record a simulated action only after explicit approval."""
    rule_ids = state["proposal"].rule_ids
    action = {
        "executed": False,
        "type": "simulated_retention_review",
        "options": state["proposal"].options,
        "rule_ids": rule_ids,
        "approval_status": "approved",
        "message": "No real-world customer action was performed.",
    }
    event = _audit(
        state,
        "simulate_action",
        "success",
        {"executed": False, "rule_ids": rule_ids},
        "simulated_action",
    )
    return {
        "simulated_action": action,
        "audit_events": [event],
        "tool_trace": [{
            "node": "simulate_action",
            "tool": "simulated_action",
            "outcome": "success",
        }],
    }


def record_rejection_node(state: AgentState) -> dict:
    event = _audit(
        state,
        "record_rejection",
        "rejected",
        {"approval_status": "rejected"},
        "human_approval",
    )
    return {
        "simulated_action": None,
        "audit_events": [event],
        "tool_trace": [{
            "node": "record_rejection",
            "tool": "human_approval",
            "outcome": "rejected",
        }],
    }


def build_workflow(checkpointer=None, llm_provider: LLMProvider | None = None):
    graph = StateGraph(AgentState)
    graph.add_node("validate_customer", validate_customer_node)
    graph.add_node("predict", predict_node)
    graph.add_node("decide_additional_analysis", decide_additional_analysis_node)
    graph.add_node("explain", explain_node)
    graph.add_node("investigate", investigate_node)
    graph.add_node("strategy", strategy_node)
    graph.add_node(
        "format_recommendation",
        build_formatting_node(llm_provider),
    )
    graph.add_node("human_approval", human_approval_node)
    graph.add_node("simulate_action", simulate_action_node)
    graph.add_node("record_rejection", record_rejection_node)
    graph.add_node("format_error", format_error_node)

    graph.add_edge(START, "validate_customer")
    graph.add_conditional_edges(
        "validate_customer",
        route_after_validation,
        {"predict": "predict", "format_error": "format_error"},
    )
    graph.add_conditional_edges(
        "predict",
        route_after_prediction,
        {"additional_analysis": "decide_additional_analysis", "format_error": "format_error"},
    )
    graph.add_conditional_edges(
        "decide_additional_analysis",
        decide_additional_analysis,
        {
            "explain_and_investigate": "explain",
            "investigate_only": "investigate",
        },
    )
    graph.add_edge("explain", "investigate")
    graph.add_edge("investigate", "strategy")
    graph.add_edge("strategy", "format_recommendation")
    graph.add_edge("format_recommendation", "human_approval")
    graph.add_conditional_edges(
        "human_approval",
        route_after_approval,
        {"simulate_action": "simulate_action", "record_rejection": "record_rejection"},
    )
    graph.add_edge("simulate_action", END)
    graph.add_edge("record_rejection", END)
    graph.add_edge("format_error", END)

    saver = checkpointer or MemorySaver(
        serde=JsonPlusSerializer(
            allowed_msgpack_modules=[
                ("src.agent.schemas", "CustomerInput"),
                ("src.agent.schemas", "AuditEvent"),
                ("src.agent.schemas", "PredictionOutput"),
                ("src.agent.schemas", "ExplainabilityOutput"),
                ("src.agent.schemas", "InvestigationOutput"),
                ("src.agent.schemas", "RetentionProposal"),
                ("src.agent.schemas", "RetentionRecommendation"),
                ("src.agent.schemas", "ToolError"),
                ("src.agent.schemas", "LLMFormattedRecommendation"),
            ]
        )
    )
    return graph.compile(checkpointer=saver)
