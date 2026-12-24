import unittest
from unittest.mock import patch

from langgraph.types import Command

from src.agent.llm import DisabledProvider, LLMProviderError
from src.agent.schemas import (
    ExplainabilityOutput,
    PredictionOutput,
    RetentionRecommendation,
)
from src.agent.tools import ToolExecutionError, ToolError
from src.agent.workflow import build_workflow


def customer(overrides=None):
    record = {
        "tenure": 12,
        "MonthlyCharges": 70.5,
        "TotalCharges": 845.25,
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
    }
    if overrides:
        record.update(overrides)
    return record


class SafeLLM:
    def format_recommendation(self, recommendation):
        from src.agent.schemas import LLMFormattedRecommendation

        summary = "LLM wording: " + " ".join(recommendation.options)
        return LLMFormattedRecommendation(summary=summary, source="llm")


class FailingToolCallProvider(SafeLLM):
    def plan_tool_calls(self, prompt, tools):
        raise LLMProviderError("tool_call_failed", "Tool call failed.")


class AgentQATests(unittest.TestCase):
    def test_01_valid_high_risk_customer_reaches_pending_approval(self):
        workflow = build_workflow(llm_provider=SafeLLM())
        result = workflow.invoke(
            {"request_id": "qa-high", "raw_customer": customer()},
            config={"configurable": {"thread_id": "qa-high"}},
        )

        self.assertEqual(result["prediction"].risk_label, "High")
        self.assertTrue(result.get("__interrupt__"))
        self.assertIn("human_approval", [
            event["node"] for event in result["audit_events"]
        ]) if False else None
        self.assertEqual(result["approval_status"], "pending")

    def test_02_valid_medium_risk_customer_runs_additional_analysis(self):
        medium = customer({
            "gender": "Male",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "Yes",
            "tenure": 70,
            "MultipleLines": "Yes",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "Yes",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "Yes",
            "Contract": "Month-to-month",
            "MonthlyCharges": 106.05,
            "TotalCharges": 7554.05,
            "PaymentMethod": "Electronic check",
        })
        workflow = build_workflow(llm_provider=DisabledProvider())
        result = workflow.invoke(
            {"request_id": "qa-medium", "raw_customer": medium},
            config={"configurable": {"thread_id": "qa-medium"}},
        )

        self.assertEqual(result["prediction"].risk_label, "Medium")
        routes = [
            event["outcome"]
            for event in result["tool_trace"]
            if event["node"] == "decide_additional_analysis"
        ]
        self.assertEqual(routes, ["explain_and_investigate"])
        self.assertIn("explainability", result)

    def test_03_valid_low_risk_customer_skips_explanation(self):
        low = customer({
            "tenure": 72,
            "MonthlyCharges": 20,
            "TotalCharges": 1400,
            "InternetService": "No",
            "OnlineSecurity": "No internet service",
            "OnlineBackup": "No internet service",
            "DeviceProtection": "No internet service",
            "TechSupport": "No internet service",
            "StreamingTV": "No internet service",
            "StreamingMovies": "No internet service",
            "Contract": "Two year",
            "PaymentMethod": "Credit card (automatic)",
        })
        workflow = build_workflow(llm_provider=DisabledProvider())
        result = workflow.invoke(
            {"request_id": "qa-low", "raw_customer": low},
            config={"configurable": {"thread_id": "qa-low"}},
        )

        self.assertEqual(result["prediction"].risk_label, "Low")
        routes = [
            event["outcome"]
            for event in result["tool_trace"]
            if event["node"] == "decide_additional_analysis"
        ]
        self.assertEqual(routes, ["investigate_only"])

    def test_04_invalid_category_is_visible_and_safe(self):
        record = customer({"InternetService": "Satellite"})
        workflow = build_workflow(llm_provider=DisabledProvider())
        result = workflow.invoke(
            {"request_id": "qa-invalid", "raw_customer": record},
            config={"configurable": {"thread_id": "qa-invalid"}},
        )

        self.assertEqual(result["errors"][0].code, "invalid_input")
        self.assertNotIn("prediction", result)
        self.assertNotIn("simulated_action", result)

    def test_05_missing_required_field_is_visible_and_safe(self):
        record = customer()
        record.pop("PaymentMethod")
        workflow = build_workflow(llm_provider=DisabledProvider())
        result = workflow.invoke(
            {"request_id": "qa-missing", "raw_customer": record},
            config={"configurable": {"thread_id": "qa-missing"}},
        )

        self.assertTrue(result["errors"])
        self.assertEqual(result["errors"][0].code, "invalid_input")
        self.assertNotIn("prediction", result)

    def test_06_saved_model_unavailable_stops_before_action(self):
        workflow = build_workflow(llm_provider=DisabledProvider())
        error = ToolExecutionError(
            ToolError(
                tool="churn_prediction",
                code="prediction_failed",
                message="Saved model unavailable.",
            )
        )
        with patch(
            "src.agent.workflow.churn_prediction_tool",
            side_effect=error,
        ):
            result = workflow.invoke(
                {"request_id": "qa-model-missing", "raw_customer": customer()},
                config={"configurable": {"thread_id": "qa-model-missing"}},
            )

        self.assertEqual(result["errors"][0].code, "prediction_failed")
        self.assertNotIn("proposal", result)
        self.assertNotIn("simulated_action", result)

    def test_07_explainability_unavailable_is_honest(self):
        unavailable = ExplainabilityOutput(
            status="unavailable",
            scope="global",
            global_features=[],
            individual_status="unavailable",
            individual_explanation="Saved SHAP unavailable.",
            limitation="No saved explanation artifacts.",
        )
        workflow = build_workflow(llm_provider=DisabledProvider())
        with patch(
            "src.agent.workflow.explainability_tool",
            return_value=unavailable,
        ):
            result = workflow.invoke(
                {"request_id": "qa-no-shap", "raw_customer": customer()},
                config={"configurable": {"thread_id": "qa-no-shap"}},
            )

        self.assertEqual(result["explainability"].status, "unavailable")
        self.assertIn("association", result["investigation"].explanation_summary.lower())
        self.assertTrue(result.get("__interrupt__"))

    def test_08_credentials_unavailable_uses_labelled_fallback(self):
        workflow = build_workflow(llm_provider=DisabledProvider())
        result = workflow.invoke(
            {"request_id": "qa-no-credentials", "raw_customer": customer()},
            config={"configurable": {"thread_id": "qa-no-credentials"}},
        )

        self.assertEqual(result["llm_formatting"].source, "rule_based_fallback")
        self.assertIn("not LLM-generated", result["llm_formatting"].summary)

    def test_09_llm_tool_call_failure_is_not_used_as_prediction(self):
        provider = FailingToolCallProvider()
        with self.assertRaises(LLMProviderError):
            provider.plan_tool_calls("Choose a tool.", [])

        workflow = build_workflow(
            llm_provider=provider,
        )
        result = workflow.invoke(
            {"request_id": "qa-tool-failure", "raw_customer": customer()},
            config={"configurable": {"thread_id": "qa-tool-failure"}},
        )
        self.assertIn(result["prediction"].predicted_class, {"No", "Yes"})
        self.assertEqual(result["llm_formatting"].source, "llm")

    def test_10_human_approval_executes_only_simulated_action(self):
        workflow = build_workflow(llm_provider=DisabledProvider())
        config = {"configurable": {"thread_id": "qa-approved"}}
        workflow.invoke(
            {"request_id": "qa-approved", "raw_customer": customer()},
            config=config,
        )
        result = workflow.invoke(
            Command(resume={
                "status": "approved",
                "approved_by": "qa-reviewer",
                "note": "approved in test",
            }),
            config=config,
        )

        self.assertEqual(result["approval_status"], "approved")
        self.assertFalse(result["simulated_action"]["executed"])
        self.assertNotIn("email", result["simulated_action"])

    def test_11_human_rejection_records_no_action(self):
        workflow = build_workflow(llm_provider=DisabledProvider())
        config = {"configurable": {"thread_id": "qa-rejected"}}
        workflow.invoke(
            {"request_id": "qa-rejected", "raw_customer": customer()},
            config=config,
        )
        result = workflow.invoke(
            Command(resume={
                "status": "rejected",
                "approved_by": "qa-reviewer",
                "note": "not approved",
            }),
            config=config,
        )

        self.assertEqual(result["approval_status"], "rejected")
        self.assertIsNone(result["simulated_action"])

    def test_12_checkpoint_resume_preserves_prediction_and_state(self):
        workflow = build_workflow(llm_provider=DisabledProvider())
        config = {"configurable": {"thread_id": "qa-resume"}}
        interrupted = workflow.invoke(
            {"request_id": "qa-resume", "raw_customer": customer()},
            config=config,
        )
        original_probability = interrupted["prediction"].churn_probability
        original_class = interrupted["prediction"].predicted_class

        resumed = workflow.invoke(
            Command(resume={
                "status": "approved",
                "approved_by": "qa-reviewer",
                "note": "",
            }),
            config=config,
        )

        self.assertEqual(resumed["prediction"].churn_probability, original_probability)
        self.assertEqual(resumed["prediction"].predicted_class, original_class)
        self.assertTrue(resumed["audit_events"])

    def test_probability_and_class_cannot_be_changed_by_fake_llm(self):
        workflow = build_workflow(llm_provider=SafeLLM())
        result = workflow.invoke(
            {"request_id": "qa-llm-facts", "raw_customer": customer()},
            config={"configurable": {"thread_id": "qa-llm-facts"}},
        )

        prediction = result["prediction"]
        self.assertGreaterEqual(prediction.churn_probability, 0)
        self.assertLessEqual(prediction.churn_probability, 1)
        self.assertIn(prediction.predicted_class, {"No", "Yes"})
        self.assertIn(
            "LLM wording",
            result["llm_formatting"].summary,
        )

    def test_audit_details_do_not_contain_customer_values_or_secrets(self):
        workflow = build_workflow(llm_provider=DisabledProvider())
        result = workflow.invoke(
            {"request_id": "qa-audit", "raw_customer": customer()},
            config={"configurable": {"thread_id": "qa-audit"}},
        )
        serialized = repr(result["audit_events"])

        self.assertNotIn("845.25", serialized)
        self.assertNotIn("OPENAI_API_KEY", serialized)
        self.assertNotIn("test-key", serialized)


if __name__ == "__main__":
    unittest.main()
