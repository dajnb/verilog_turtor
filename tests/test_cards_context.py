"""Exercise cards, cross-tool budgeting and logging without any model requests."""

import json
import os
import unittest
from collections import Counter
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, Mock, patch

from openai.types.chat import ChatCompletion

from verilog_tutor.agent import Tutor
from verilog_tutor.context import (
    RetrievalTurn,
    configured_budget,
    estimate_tokens,
    serialize,
)
from verilog_tutor.tools import dispatch, get_corpus


def response(calls=(), usage=None):
    message = {"role": "assistant", "content": None if calls else "ok"}
    if calls:
        message["tool_calls"] = [
            {
                "id": str(i),
                "type": "function",
                "function": {"name": name, "arguments": '{"query":"reset"}'},
            }
            for i, name in enumerate(calls)
        ]
    return ChatCompletion.model_validate(
        {
            "id": "mock",
            "object": "chat.completion",
            "created": 0,
            "model": "offline",
            "usage": usage,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if calls else "stop",
                }
            ],
        }
    )


@patch.dict(
    os.environ, {"TUTOR_RTL_PATH": "", "TUTOR_RAG_MODE": "sparse", "TUTOR_RAG_LOG": ""}
)
class CardContextTests(unittest.TestCase):
    def test_all_cards(self):
        corpus = get_corpus("knowledge")
        self.assertEqual(
            Counter(r.id.split(".")[0] for r in corpus.refs),
            {
                "syntax": 20,
                "types": 15,
                "ops": 15,
                "assign": 15,
                "comb": 20,
                "seq": 20,
                "fsm": 15,
                "digital": 20,
                "blocks": 20,
                "debug": 25,
                "style": 15,
            },
        )
        self.assertEqual(len({r.title for r in corpus.refs}), 200)
        self.assertEqual(len({r.content for r in corpus.refs}), 200)
        for ref in corpus.refs:
            self.assertEqual(corpus.search(ref.title, "sparse")[0]["id"], ref.id)
        for query, uid in [
            ("非阻塞赋值", "assign.nba"),
            ("FIFO满空判断", "blocks.fifo"),
            (">>>", "ops.right"),
            ("===", "ops.equality"),
        ]:
            self.assertIn(uid, [h["id"] for h in corpus.search(query, "sparse")])

    def test_budget_whole_hits_and_private_log(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            os.environ["TUTOR_RAG_LOG"] = str(path)
            turn = RetrievalTurn(100)
            hits = [
                {"id": "large", "score": 1, "title": "A", "content": "字" * 300},
                {
                    "id": "small",
                    "score": 0.8,
                    "title": "B",
                    "content": "hidden_content",
                },
            ]
            with patch("verilog_tutor.tools.retrieve", return_value=hits):
                args = '{"query":"private_input"}'
                result = dispatch("search_knowledge", args, turn=turn)
                self.assertEqual(
                    result["results"], [{"title": "B", "content": "hidden_content"}]
                )
                self.assertEqual(turn.used, estimate_tokens(serialize(result)))
                self.assertFalse(
                    dispatch("search_knowledge", args, turn=turn)["results"]
                )
                dispatch("bad_tool", "private_input", turn=turn)
            text = path.read_text()
            for secret in ("private_input", "hidden_content", "bad_tool"):
                self.assertNotIn(secret, text)
            events = [json.loads(line) for line in text.splitlines()]
            self.assertEqual(events[0]["hits"][0]["decision"], "budget")
            self.assertEqual(events[1]["hits"][1]["decision"], "duplicate")
            self.assertEqual(events[2]["status"], "invalid_arguments")

    def test_multiple_tools_one_budget_then_new_turn(self):
        client = Mock()
        create = client.chat.completions.create
        create.side_effect = [
            response(["search_knowledge", "search_rtl"]),
            response(),
            response(),
        ]
        expected = {"results": [{"title": "A", "content": "B"}]}
        os.environ["TUTOR_RAG_TOKEN_BUDGET"] = str(estimate_tokens(serialize(expected)))
        trace = []
        tutor = Tutor(client, "offline", trace.append)
        with patch(
            "verilog_tutor.tools.retrieve",
            return_value=[{"id": "one", "title": "A", "content": "B", "score": 1}],
        ) as search:
            self.assertEqual(tutor.ask("0"), "ok")
            self.assertEqual(search.call_count, 1)
            tutor.ask("1")
        second = create.call_args_list[1].kwargs
        self.assertNotIn("tools", second)
        self.assertIn("tools", create.call_args_list[2].kwargs)
        messages = second["messages"][-2:]
        self.assertEqual([m["tool_call_id"] for m in messages], ["0", "1"])
        self.assertEqual(
            [json.loads(m["content"]) for m in messages], [expected, {"results": []}]
        )
        self.assertEqual(json.loads(trace[-1])["remaining"], 0)
        first, second = tutor.session.runs
        self.assertEqual(
            [t["status"] for t in first[0]["tools"]], ["ok", "budget_exhausted"]
        )
        self.assertEqual(second[0]["tools"], [])
        self.assertNotIn("reset", str(create.call_args.kwargs["messages"]))

    @unittest.skipUnless(find_spec("streamlit"), "requires web extra")
    def test_web_run_details(self):
        from streamlit.testing.v1 import AppTest

        client = MagicMock()
        create = client.chat.completions.create
        create.side_effect = [
            response(
                ["search_knowledge", "search_rtl"],
                {"prompt_tokens": 60, "completion_tokens": 10, "total_tokens": 70},
            ),
            response(
                usage={
                    "prompt_tokens": 114,
                    "completion_tokens": 20,
                    "total_tokens": 134,
                }
            ),
            response(),
        ]
        app = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=10
        )
        with (
            patch("verilog_tutor.__main__.OpenAI", return_value=client),
            patch.dict(
                os.environ,
                TUTOR_API_URL="",
                LLM_API_KEY="offline",
                TUTOR_RAG_TOKEN_BUDGET="2000",
            ),
        ):
            app.run()
            app.chat_input[0].set_value("0").run()
            app.chat_input[0].set_value("1").run()
        self.assertFalse(app.exception)
        self.assertEqual(create.call_count, 3)
        self.assertIn("2 次模型请求 · 2 次工具调用 · 204 Token", app.expander[0].label)
        self.assertIn("未调用工具 · Token 未返回", app.expander[1].label)
        self.assertEqual([m.value for m in app.metric], ["174", "30", "204"])
        self.assertTrue(any("检索词 · reset" in t.value for t in app.text))
        self.assertTrue(any("posedge clk" in c.value for c in app.code))

    def test_zero_and_invalid_budget(self):
        os.environ["TUTOR_RAG_TOKEN_BUDGET"] = "0"
        client = Mock()
        client.chat.completions.create.return_value = response()
        Tutor(client, "offline").ask("0")
        self.assertNotIn("tools", client.chat.completions.create.call_args.kwargs)
        os.environ["TUTOR_RAG_TOKEN_BUDGET"] = "-1"
        with self.assertRaises(ValueError):
            configured_budget()
