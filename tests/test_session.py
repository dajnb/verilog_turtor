"""Local recovery, version selection and UI checks. All completions are simulated."""

import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from openai.types.chat import ChatCompletion

from verilog_tutor.agent import TurnError, Tutor
from verilog_tutor.session import Session, SessionError, is_module

FIRST = "module a; endmodule"
SECOND = "module b; endmodule"


def reply(text):
    return ChatCompletion.model_validate(
        {
            "id": "offline",
            "model": "offline",
            "created": 0,
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": text},
                }
            ],
        }
    )


class SessionTests(unittest.TestCase):
    def test_legacy_session_and_run_window(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(Session, "path", Path(tmp) / "lesson.json"),
        ):
            Session.path.write_text(
                json.dumps({"history": [["old", "ok"]], "versions": [], "current": 0})
            )
            session = Session.load("lesson")
            self.assertEqual(session.runs, [None])
            for i in range(7):
                session.remember(
                    str(i), FIRST if i == 0 else SECOND, [{"model": str(i)}]
                )
            restored = Session.load("lesson")
            self.assertEqual(len(restored.runs), 6)
            self.assertEqual(
                [run[0]["model"] for run in restored.runs],
                [q for q, _ in restored.history],
            )
            restored.use(1)
            self.assertEqual(Session.load("lesson").runs, [])

    def test_saved_notebook(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(Session, "path", Path(tmp) / "lesson.json"),
        ):
            s = Session.load("lesson")
            s.remember("0", FIRST)
            s.remember("1", SECOND)
            s.remember("2", SECOND)
            resumed = Session.load("lesson")
            self.assertEqual(resumed.code, SECOND)
            self.assertEqual(len(resumed.history), 3)
            resumed.use(1)
            loaded = Session.load("lesson")
            self.assertEqual(loaded.code, FIRST)
            self.assertFalse(loaded.history)
            self.assertEqual(loaded.versions, [FIRST, SECOND])
            loaded.clear()
            self.assertFalse(Session.load("lesson").versions)

    def test_corrupt_and_invalid_session(self):
        with self.assertRaises(SessionError):
            Session.load("../outside")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.json"
            path.write_text("{}", encoding="utf-8")
            with patch.object(Session, "path", path), self.assertRaises(SessionError):
                Session.load("lesson")
            self.assertEqual(path.read_text(), "{}")

    def test_pin_after_window_and_rollback(self):
        client = MagicMock()
        create = client.chat.completions.create
        create.side_effect = [reply(FIRST), reply(SECOND), reply("OK"), reply("OK")]
        tutor = Tutor(client, "offline")
        tutor.ask("0")
        tutor.ask("1")
        for i in range(7):
            tutor.session.remember(str(i), "OK")
        tutor.ask("2")
        self.assertEqual(len(tutor.session.history), 6)
        self.assertEqual(str(create.call_args.kwargs["messages"]).count(SECOND), 1)
        tutor.session.use(1)
        tutor.ask("3")
        last = str(create.call_args.kwargs["messages"])
        self.assertNotIn(SECOND, last)
        self.assertIn(FIRST, last)

    def test_no_partial_turn_or_code(self):
        self.assertTrue(is_module("// header\n" + FIRST))
        self.assertFalse(is_module("示例\n" + FIRST))
        self.assertFalse(is_module("module a; // endmodule"))
        client = MagicMock()
        tutor = Tutor(client, "offline")
        tutor.session.remember("0", FIRST)
        with self.assertRaises(TurnError):
            tutor.ask("字" * 9000)
        client.chat.completions.create.assert_not_called()
        self.assertEqual(len(tutor.session.history), 1)

    @unittest.skipUnless(find_spec("streamlit"), "requires web extra")
    def test_page(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=10
        ).run()
        app.main.text_input[0].input("NBA").run()
        self.assertTrue(any("非阻塞" in h.value for h in app.subheader))
        client = MagicMock()
        client.chat.completions.create.side_effect = [reply(FIRST), reply(SECOND)]
        with (
            patch("verilog_tutor.__main__.OpenAI", return_value=client),
            patch.dict("os.environ", TUTOR_API_URL="", LLM_API_KEY="offline"),
        ):
            app.chat_input[0].set_value("0").run()
            app.chat_input[0].set_value("1").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state.lesson.code, SECOND)
        app.selectbox[0].select(1).run()
        next(b for b in app.button if b.label == "从此版本继续").click().run()
        self.assertEqual(app.session_state.lesson.code, FIRST)
