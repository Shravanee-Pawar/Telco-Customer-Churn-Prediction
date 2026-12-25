import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.agent.llm import (
    DisabledProvider,
    LLMProviderError,
    OpenAIProvider,
    OpenAIProviderConfig,
    build_llm_provider_from_env,
)
from src.agent.schemas import RetentionRecommendation


class AgentLLMTests(unittest.TestCase):
    def test_missing_key_uses_disabled_provider(self):
        with patch.dict(os.environ, {}, clear=True):
            provider = build_llm_provider_from_env()
        self.assertIsInstance(provider, DisabledProvider)

    def test_invalid_timeout_configuration_is_rejected(self):
        with patch.dict(
            os.environ,
            {
                "AGENT_LLM_ENABLED": "true",
                "AGENT_LLM_PROVIDER": "openai",
                "OPENAI_API_KEY": "test-key",
                "AGENT_LLM_TIMEOUT_SECONDS": "not-a-number",
            },
            clear=True,
        ):
            with self.assertRaises(LLMProviderError) as context:
                build_llm_provider_from_env()
        self.assertEqual(context.exception.code, "invalid_configuration")

    def test_openai_structured_formatting_normalizes_source(self):
        provider = OpenAIProvider(
            OpenAIProviderConfig(
                api_key="test-key",
                model="gpt-4o-mini",
                timeout_seconds=1,
                max_retries=0,
                temperature=0,
            )
        )

        class FakeCompletions:
            def create(self, **kwargs):
                assert kwargs["response_format"]["type"] == "json_schema"
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content='{"summary":"Formatted employee summary.","source":"llm"}'
                            )
                        )
                    ]
                )

        provider.client.chat.completions = FakeCompletions()
        recommendation = RetentionRecommendation(
            model_facts=["Churn probability: 0.8564"],
            business_rules=["Applied rule: TECH_SUPPORT_REVIEW"],
            limitations=["Association only."],
            options=["Offer a support follow-up."],
            rule_ids=["TECH_SUPPORT_REVIEW"],
            approval_status="pending",
        )

        formatted = provider.format_recommendation(recommendation)
        self.assertEqual(formatted.source, "llm")
        self.assertIn("Formatted employee summary", formatted.summary)

    def test_openai_tool_call_names_are_parsed(self):
        provider = OpenAIProvider(
            OpenAIProviderConfig(
                api_key="test-key",
                model="gpt-4o-mini",
                timeout_seconds=1,
                max_retries=0,
                temperature=0,
            )
        )

        class FakeCompletions:
            def create(self, **kwargs):
                assert kwargs["tool_choice"] == "auto"
                tool_call = SimpleNamespace(
                    function=SimpleNamespace(name="explainability")
                )
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(tool_calls=[tool_call])
                        )
                    ]
                )

        provider.client.chat.completions = FakeCompletions()
        names = provider.plan_tool_calls(
            "Plan additional analysis.",
            [
                {
                    "type": "function",
                    "function": {
                        "name": "explainability",
                        "description": "Read saved model explanations.",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
        )

        self.assertEqual(names, ["explainability"])


if __name__ == "__main__":
    unittest.main()
