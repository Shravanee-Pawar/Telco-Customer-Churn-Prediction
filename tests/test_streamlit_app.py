import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class StreamlitAppTests(unittest.TestCase):
    def run_app(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path), default_timeout=30)
        app.run()
        self.assertEqual(app.exception, [])
        return app

    def test_executive_dashboard_loads(self):
        app = self.run_app()
        self.assertTrue(app.title)
        self.assertIn("Executive dashboard", app.title[0].value)

    def test_all_navigation_sections_render(self):
        app = self.run_app()
        for label in [
            "Churn prediction",
            "Agent investigation",
            "Human approval",
            "Model information",
        ]:
            radios = app.sidebar.radio
            radios[0].set_value(label)
            app.run()
            self.assertEqual(app.exception, [])


if __name__ == "__main__":
    unittest.main()
