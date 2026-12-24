"""Prompt text for optional, non-authoritative LLM formatting."""

from __future__ import annotations


RETENTION_FORMATTING_PROMPT = """You may format an already-completed structured
customer-retention recommendation for an employee.

Use only these facts:
- prediction and risk from the prediction tool
- explanations from saved model artifacts
- investigation summaries
- retention options and rule IDs

You must not:
- change probability, class, threshold or risk
- invent customer history
- invent a discount or external action
- describe associations as proven cause
- mark anything approved

The output must clearly separate model facts, business rules and limitations.
"""


NO_LLM_REQUIRED = (
    "This workflow is deterministic. No LLM provider is used in its current "
    "tool-selection and recommendation nodes."
)
