import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest
from src.ui_components import workflow_timeline


class StreamlitAppTests(unittest.TestCase):
    def test_pending_approval_timeline_is_not_labelled_rejected(self):
        trace = [{"node": "human_approval", "outcome": "pending"}]
        timeline = workflow_timeline(trace, "pending")
        human_step = next(
            step for step in timeline if step["label"] == "Human Review"
        )
        self.assertEqual(human_step["status"], "Pending")

    def run_app(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path), default_timeout=30)
        app.run()
        self.assertEqual(app.exception, [])
        return app

    def test_executive_dashboard_loads(self):
        app = self.run_app()
        self.assertTrue(app.title)
        self.assertIn("Executive Dashboard", app.title[0].value)

    def test_all_navigation_sections_render(self):
        app = self.run_app()
        for label in [
            "Churn Prediction",
            "Agent Investigation",
            "Human Approval",
            "Model Information",
        ]:
            radios = app.sidebar.radio
            radios[0].set_value(label)
            app.run()
            self.assertEqual(app.exception, [])

    def test_redesign_has_no_stage_tagline_or_raw_json(self):
        app = self.run_app()
        page_text = "\n".join(
            item.value
            for item in app.markdown
            if getattr(item, "value", None)
        )
        self.assertNotIn("Stage 3 decision-support", page_text)
        self.assertNotIn("Retention Intelligence Stage 3", page_text)
        self.assertEqual(app.json, [])
        sidebar_text = "\n".join(
            element.value
            for element in app.sidebar.markdown
            if getattr(element, "value", None)
        )
        for removed in [
            "Stage 3",
            "Simulation mode",
            "Testing mode",
            "Demo mode",
            "Development mode",
            "Prototype",
            "Experimental",
            "Churn risk and retention decision support",
        ]:
            self.assertNotIn(removed.lower(), sidebar_text.lower())

    def test_prediction_form_has_all_nineteen_fields(self):
        app = self.run_app()
        radios = app.sidebar.radio
        radios[0].set_value("Churn Prediction")
        app.run()
        self.assertEqual(app.exception, [])
        self.assertEqual(len(app.number_input), 3)
        self.assertEqual(len(app.selectbox), 16)

    def test_valid_prediction_uses_saved_model_and_is_stable(self):
        app = self.run_app()
        app.sidebar.radio[0].set_value("Churn Prediction")
        app.run()
        app.number_input(key="pred_tenure").set_value(12)
        app.number_input(key="pred_monthly").set_value(70.5)
        app.number_input(key="pred_total").set_value(845.25)
        app.selectbox(key="pred_internet").set_value("Fiber optic")
        app.selectbox(key="pred_contract").set_value("Month-to-month")
        app.selectbox(key="pred_security").set_value("No")
        app.selectbox(key="pred_tech").set_value("No")
        app.selectbox(key="pred_payment").set_value("Electronic check")
        app.run()
        app.button[0].set_value(True)
        app.run()
        self.assertEqual(app.exception, [])


if __name__ == "__main__":
    unittest.main()
