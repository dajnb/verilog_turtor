"""Streamlit keeps its notebook local and can reconnect to the same turn."""

import os
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import httpx


@unittest.skipUnless(find_spec("streamlit"), "requires web extra")
class WebAPITests(unittest.TestCase):
    def setUp(self):
        from streamlit.testing.v1 import AppTest

        self.enterContext(patch.dict(os.environ, TUTOR_API_URL="http://test"))
        self.app = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=10
        ).run()

    def test_resume_after_disconnect(self):
        ids = []

        def listen(url, pending):
            ids.append(pending["body"]["request_id"])
            yield "step", {"number": 1}
            yield "delta", {"text": "module test;"}
            if len(ids) == 1:
                raise httpx.ReadError("offline")
            yield "done", {"answer": "module test; endmodule", "steps": []}

        app = self.app
        with patch("verilog_tutor.web_client.listen", listen):
            app.chat_input[0].set_value("test").run()
            self.assertFalse(app.exception)
            self.assertFalse(app.session_state.lesson.history)
            self.assertTrue(app.warning)
            next(b for b in app.button if b.label == "恢复接收").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(ids), 2)
        self.assertEqual(ids[0], ids[1])
        self.assertEqual(app.session_state.lesson.versions, ["module test; endmodule"])
        self.assertEqual(len(app.session_state.lesson.history), 1)

    def test_failure_preserves_notebook(self):
        events = [
            ("delta", {"text": "partial"}),
            ("error", {"error": "失败", "steps": []}),
        ]
        with patch("verilog_tutor.web_client.listen", return_value=iter(events)):
            self.app.chat_input[0].set_value("test").run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.error[0].value, "失败")
        self.assertFalse(self.app.session_state.lesson.history)
        self.assertEqual(len(self.app.chat_input), 1)
