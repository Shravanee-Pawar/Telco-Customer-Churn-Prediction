import unittest
import os
from unittest.mock import patch

from langgraph.types import Command

from src.agent.workflow import build_workflow
from src.agent.llm import DisabledProvider


def high_risk_customer() -> dict:
    return {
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


def low_risk_customer() -> dict:
    return {
        "tenure": 72,
        "MonthlyCharges": 20.0,
        "TotalCharges": 1400.0,
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "No",
        "OnlineSecurity": "No internet service",
        "OnlineBackup": "No internet service",
        "DeviceProtection": "No internet service",
        "TechSupport": "No internet service",
        "StreamingTV": "No internet service",
        "StreamingMovies": "No internet service",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Credit card (automatic)",
    }


class AgentWorkflowTests(unittest.TestCase):
    def test_invalid_llm_configuration_uses_rule_based_fallback(self):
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
            workflow = build_workflow()
        result = workflow.invoke(
            {
                "request_id": "invalid-config-test",
                "raw_customer": high_risk_customer(),
            },
            config={"configurable": {"thread_id": "invalid-config-test"}},
        )
        self.assertEqual(
            result["llm_formatting"].source,
            "rule_based_fallback",
        )

    def test_workflow_marks_provider_unavailable_as_rule_based_fallback(self):
        workflow = build_workflow(llm_provider=DisabledProvider())
        record = high_risk_customer()
        result = workflow.invoke(
            {
                "request_id": "fallback-test",
                "raw_customer": record,
            },
            config={"configurable": {"thread_id": "fallback-test"}},
        )

        self.assertEqual(
            result["llm_formatting"].source,
            "rule_based_fallback",
        )
        self.assertIn(
            "RULE-BASED FALLBACK",
            result["llm_formatting"].summary,
        )
    def test_invalid_customer_routes_to_safe_error(self):
        workflow = build_workflow()
        record = high_risk_customer()
        record["InternetService"] = "Satellite"
        result = workflow.invoke(
            {"request_id": "invalid-test", "raw_customer": record},
            config={"configurable": {"thread_id": "invalid-test"}},
        )

        self.assertTrue(result["errors"])
        self.assertEqual(result["errors"][0].code, "invalid_input")
        self.assertNotIn("prediction", result)

    def test_low_risk_routes_investigation_only(self):
        workflow = build_workflow()
        result = workflow.invoke(
            {
                "request_id": "low-risk-test",
                "raw_customer": low_risk_customer(),
            },
            config={"configurable": {"thread_id": "low-risk-test"}},
        )

        self.assertEqual(result["prediction"].risk_label, "Low")
        self.assertTrue(result.get("__interrupt__"))
        self.assertIn(
            "LOW_RISK_MONITOR",
            result["proposal"].rule_ids,
        )
        routes = [
            event["outcome"]
            for event in result["tool_trace"]
            if event["node"] == "decide_additional_analysis"
        ]
        self.assertEqual(routes, ["investigate_only"])

    def test_high_risk_approved_generates_only_simulated_action(self):
        workflow = build_workflow()
        config = {"configurable": {"thread_id": "approved-test"}}
        interrupted = workflow.invoke(
            {
                "request_id": "approved-test",
                "raw_customer": high_risk_customer(),
            },
            config=config,
        )

        self.assertTrue(interrupted.get("__interrupt__"))
        approved = workflow.invoke(
            Command(
                resume={
                    "status": "approved",
                    "approved_by": "test-reviewer",
                    "note": "Proceed with simulation",
                }
            ),
            config=config,
        )

        self.assertEqual(approved["approval_status"], "approved")
        self.assertFalse(approved["simulated_action"]["executed"])
        self.assertEqual(
            approved["recommendation"].approval_status,
            "approved",
        )

    def test_high_risk_rejected_records_no_action(self):
        workflow = build_workflow()
        config = {"configurable": {"thread_id": "rejected-test"}}
        workflow.invoke(
            {
                "request_id": "rejected-test",
                "raw_customer": high_risk_customer(),
            },
            config=config,
        )
        rejected = workflow.invoke(
            Command(
                resume={
                    "status": "rejected",
                    "approved_by": "test-reviewer",
                    "note": "Not appropriate",
                }
            ),
            config=config,
        )

        self.assertEqual(rejected["approval_status"], "rejected")
        self.assertIsNone(rejected["simulated_action"])
        self.assertEqual(
            rejected["recommendation"].approval_status,
            "rejected",
        )


if __name__ == "__main__":
    unittest.main()
