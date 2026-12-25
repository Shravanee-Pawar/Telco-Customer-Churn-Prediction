import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.agent.schemas import CustomerInput
from src.agent.tools import (
    ToolExecutionError,
    churn_prediction_tool,
    customer_investigation_tool,
    explainability_tool,
    retention_strategy_tool,
    validate_customer_tool,
)


def valid_customer() -> dict:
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


class AgentToolTests(unittest.TestCase):
    def test_customer_validation_accepts_schema_and_rejects_bad_values(self):
        customer = validate_customer_tool(valid_customer())
        self.assertIsInstance(customer, CustomerInput)

        integer_charges = valid_customer()
        integer_charges["MonthlyCharges"] = 70
        integer_charges["TotalCharges"] = 845
        self.assertIsInstance(
            validate_customer_tool(integer_charges),
            CustomerInput,
        )

        invalid = valid_customer()
        invalid["InternetService"] = "Satellite"
        with self.assertRaises(ToolExecutionError) as context:
            validate_customer_tool(invalid)
        self.assertEqual(context.exception.error.code, "invalid_input")

    def test_churn_prediction_returns_actual_probability_shape(self):
        customer = validate_customer_tool(valid_customer())
        prediction = churn_prediction_tool(customer)

        self.assertGreaterEqual(prediction.churn_probability, 0)
        self.assertLessEqual(prediction.churn_probability, 1)
        self.assertIn(prediction.predicted_class, {"No", "Yes"})
        self.assertIn(prediction.risk_label, {"Low", "Medium", "High"})
        self.assertEqual(prediction.threshold, 0.5400000000000001)

    def test_explainability_reads_saved_global_artifacts(self):
        explanation = explainability_tool(top_n=5)

        self.assertEqual(explanation.status, "available")
        self.assertEqual(explanation.scope, "global")
        self.assertEqual(len(explanation.global_features), 5)
        self.assertEqual(explanation.individual_status, "not_requested")

        individual = explainability_tool(top_n=5, individual=True)
        self.assertIn("unavailable", individual.individual_status)

    def test_investigation_combines_customer_prediction_and_explanation(self):
        customer = validate_customer_tool(valid_customer())
        prediction = churn_prediction_tool(customer)
        explanation = explainability_tool(top_n=5)

        investigation = customer_investigation_tool(
            customer, prediction, explanation
        )

        self.assertEqual(investigation.tenure_band, "0-12 months")
        self.assertIn(prediction.predicted_class, investigation.prediction_summary)
        self.assertIn("association", investigation.explanation_summary)

    def test_retention_strategy_is_rule_based_and_never_discounts(self):
        customer = validate_customer_tool(valid_customer())
        prediction = churn_prediction_tool(customer)
        explanation = explainability_tool(top_n=5)
        investigation = customer_investigation_tool(
            customer, prediction, explanation
        )

        proposal = retention_strategy_tool(
            customer, prediction, investigation
        )

        self.assertTrue(proposal.requires_human_approval)
        self.assertFalse(proposal.discount_suggested)
        self.assertIn("MONTH_TO_MONTH_CONTRACT_DISCUSSION", proposal.rule_ids)
        self.assertIn("TECH_SUPPORT_REVIEW", proposal.rule_ids)


if __name__ == "__main__":
    unittest.main()
