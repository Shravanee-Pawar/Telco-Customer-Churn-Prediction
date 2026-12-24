"""Configurable LLM provider adapter for optional recommendation formatting."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Iterable, Protocol

from dotenv import load_dotenv

from src.agent.schemas import LLMFormattedRecommendation, RetentionRecommendation


load_dotenv()


class LLMProviderError(RuntimeError):
    """Safe, categorized provider failure."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class LLMProvider(Protocol):
    def format_recommendation(
        self,
        recommendation: RetentionRecommendation,
    ) -> LLMFormattedRecommendation:
        ...

    def plan_tool_calls(
        self,
        prompt: str,
        tools: Iterable[dict],
    ) -> list[str]:
        ...


@dataclass(frozen=True)
class OpenAIProviderConfig:
    api_key: str
    model: str
    timeout_seconds: float
    max_retries: int
    temperature: float


class OpenAIProvider:
    """OpenAI Chat Completions adapter with bounded retries and structured output."""

    def __init__(self, config: OpenAIProviderConfig) -> None:
        try:
            from openai import OpenAI
        except ImportError as error:
            raise LLMProviderError(
                "provider_not_installed",
                "The OpenAI provider package is not installed.",
            ) from error

        self.config = config
        self.client = OpenAI(
            api_key=config.api_key,
            timeout=config.timeout_seconds,
            max_retries=0,
        )

    def _with_retries(self, operation):
        last_error: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                return operation()
            except Exception as error:
                last_error = error
                status_code = getattr(error, "status_code", None)
                error_name = error.__class__.__name__

                if status_code in {400, 401, 403}:
                    raise LLMProviderError(
                        "invalid_credentials",
                        "The provider rejected the configured credentials.",
                    ) from error

                retryable = (
                    status_code == 429
                    or status_code in {408, 500, 502, 503, 504}
                    or error_name in {
                        "APITimeoutError",
                        "APIConnectionError",
                        "InternalServerError",
                        "RateLimitError",
                    }
                )
                if not retryable or attempt >= self.config.max_retries:
                    code = "rate_limited" if status_code == 429 else "provider_unavailable"
                    if error_name in {
                        "APITimeoutError",
                        "APIConnectionError",
                    }:
                        code = "timeout_or_outage"
                    raise LLMProviderError(
                        code,
                        "The LLM provider could not complete the request.",
                    ) from error

                time.sleep(0.25 * (2**attempt))

        raise LLMProviderError(
            "provider_unavailable",
            "The LLM provider could not complete the request.",
        )

    def format_recommendation(
        self,
        recommendation: RetentionRecommendation,
    ) -> LLMFormattedRecommendation:
        payload = recommendation.model_dump()

        schema = LLMFormattedRecommendation.model_json_schema()
        function = {
            "type": "json_schema",
            "json_schema": {
                "name": "retention_recommendation_format",
                "strict": True,
                "schema": schema,
            },
        }

        def operation():
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Format the provided structured facts. Do not alter "
                            "model facts, risk, threshold, or rule IDs. Do not "
                            "invent discounts or external actions."
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps(payload),
                    },
                ],
                response_format=function,
                temperature=self.config.temperature,
            )
            content = response.choices[0].message.content
            if not content:
                raise LLMProviderError(
                    "empty_response",
                    "The provider returned no structured summary.",
                )
            data = json.loads(content)
            data["source"] = "llm"
            return LLMFormattedRecommendation.model_validate(data)

        return self._with_retries(operation)

    def plan_tool_calls(
        self,
        prompt: str,
        tools: Iterable[dict],
    ) -> list[str]:
        tool_definitions = list(tools)

        def operation():
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Choose zero or more deterministic tools. "
                            "Never call a tool to create a churn probability "
                            "or alter model results."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                tools=tool_definitions,
                tool_choice="auto",
                temperature=self.config.temperature,
            )
            message = response.choices[0].message
            tool_calls = getattr(message, "tool_calls", None) or []
            names = []
            for tool_call in tool_calls:
                name = getattr(tool_call.function, "name", None)
                if name:
                    names.append(name)
            return names

        return self._with_retries(operation)


def build_llm_provider_from_env() -> LLMProvider:
    enabled = os.getenv("AGENT_LLM_ENABLED", "false").lower() == "true"
    if not enabled:
        return DisabledProvider()

    provider_name = os.getenv("AGENT_LLM_PROVIDER", "openai").lower()
    if provider_name != "openai":
        return DisabledProvider(
            reason=f"Unsupported provider {provider_name}; rule-based fallback enabled."
        )

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return DisabledProvider(
            reason="OPENAI_API_KEY is missing; rule-based fallback enabled."
        )

    try:
        timeout = float(os.getenv("AGENT_LLM_TIMEOUT_SECONDS", "20"))
        max_retries = int(os.getenv("AGENT_LLM_MAX_RETRIES", "2"))
        temperature = float(os.getenv("AGENT_LLM_TEMPERATURE", "0"))
    except ValueError as error:
        raise LLMProviderError(
            "invalid_configuration",
            "LLM timeout, retry or temperature configuration is invalid.",
        ) from error

    if timeout <= 0:
        raise LLMProviderError(
            "invalid_configuration",
            "LLM timeout must be positive.",
        )
    if max_retries < 0 or max_retries > 5:
        raise LLMProviderError(
            "invalid_configuration",
            "LLM max retries must be between 0 and 5.",
        )
    if not 0 <= temperature <= 2:
        raise LLMProviderError(
            "invalid_configuration",
            "LLM temperature must be between 0 and 2.",
        )

    return OpenAIProvider(
        OpenAIProviderConfig(
            api_key=api_key,
            model=os.getenv("AGENT_LLM_MODEL", "gpt-4o-mini"),
            timeout_seconds=timeout,
            max_retries=max_retries,
            temperature=temperature,
        )
    )


class DisabledProvider:
    """Explicit provider fallback for disabled or misconfigured environments."""

    def __init__(self, reason: str = "LLM disabled; rule-based fallback enabled.") -> None:
        self.reason = reason

    def format_recommendation(
        self,
        recommendation: RetentionRecommendation,
    ) -> LLMFormattedRecommendation:
        raise LLMProviderError("provider_disabled", self.reason)

    def plan_tool_calls(
        self,
        prompt: str,
        tools: Iterable[dict],
    ) -> list[str]:
        raise LLMProviderError("provider_disabled", self.reason)
