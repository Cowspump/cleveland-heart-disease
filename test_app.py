"""Run with python -m unittest test_app."""
import json
import unittest
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest


class DemoTest(unittest.TestCase):
    def test_demo(self):
        app = AppTest.from_file("app.py", default_timeout=120).run()
        self.assertFalse(app.exception)
        app.button[1].click().run()
        self.assertIn("class 0 · 66.1%", app.success[0].value)
        app.slider(key="ca").set_value(1).run()
        self.assertIn("class 1 · 40.2%", app.success[0].value)
        app.selectbox(key="record").set_value(157).run()
        app.button[1].click().run()
        self.assertIn("class 1 · 58.5%", app.success[0].value)
        app.checkbox[0].check().run()
        app.selectbox(key="thal").set_value(-1).run()
        self.assertFalse(app.exception)
        app.button[0].click().run()
        self.assertFalse(app.success)

    def test_all_predictions(self):
        data = json.loads(Path("src/cleveland-model.json").read_text())
        app = AppTest.from_file("app.py", default_timeout=120).run()
        for case, expected in zip(data["cases"], data["models"][0]["probabilities"], strict=True):
            app.selectbox(key="record").set_value(case["id"]).run()
            app.button[1].click().run()
            self.assertFalse(app.exception)
            values = [p.proto.value for p in app.get("progress")]
            self.assertEqual(len(values), 5)
            np.testing.assert_allclose(values, np.array(expected)*100, atol=1)
            self.assertIn(f"class {np.argmax(expected)} ·", app.success[0].value)
