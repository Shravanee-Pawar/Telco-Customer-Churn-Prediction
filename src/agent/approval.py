"""Human approval helpers for the deterministic agent workflow."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


ApprovalStatus = Literal["approved", "rejected"]


class ApprovalDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: ApprovalStatus
    approved_by: str = Field(min_length=1)
    note: str = ""


def validate_approval_decision(value: dict) -> ApprovalDecision:
    """Validate approval input before state or simulated-action updates."""
    return ApprovalDecision.model_validate(value)
