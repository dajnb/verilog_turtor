"""Use the real AsyncOpenAI SDK with an in-memory streaming transport."""

import asyncio
import json
import os
import unittest
from importlib.util import find_spec
from unittest.mock import patch
from uuid import UUID, uuid4

import httpx
from openai import AsyncOpenAI

if find_spec("fastapi"):
    from verilog_tutor.api import app


def frame(delta=None, finish=None, usage=False):
    data = {
        "id": "test",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "offline",
    }
    if usage:
        data.update(
            choices=[],
            usage={"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
        )
    else:
        data.update(
            choices=[{"index": 0, "delta": delta or {}, "finish_reason": finish}]
        )
    return ("data: " + json.dumps(data) + "\n\n").encode()


def answer():
    return [
        frame({"content": "module a;\n"}),
        frame({"content": "endmodule"}),
        frame(finish="stop"),
        frame(usage=True),
    ]


class Stream(httpx.AsyncByteStream):
    def __init__(self, chunks, gate):
        self.chunks, self.gate = chunks, gate

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
            await self.gate.wait()
        yield b"data: [DONE]\n\n"


@unittest.skipUnless(find_spec("fastapi"), "requires api extra")
class APITests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls, self.chunks = [], []
        self.gate = asyncio.Event()
        self.gate.set()
        self.body = {"request_id": str(uuid4()), "text": "write a module"}
        self.path = "/api/v1/turns"
        self.url = self.path + "/" + self.body["request_id"]

        async def handler(req):
            self.calls.append(json.loads(req.content))
            chunks = self.chunks.pop(0) if self.chunks else answer()
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=Stream(chunks, self.gate),
            )

        self.enterContext(
            patch.dict(
                os.environ,
                TUTOR_MAX_CONCURRENT="2",
                TUTOR_MAX_TASKS="10",
                TUTOR_RESULT_TTL="30",
                TUTOR_TURN_TIMEOUT="5",
                TUTOR_RAG_MODE="sparse",
                TUTOR_RAG_TOKEN_BUDGET="2000",
                TUTOR_RAG_LOG="",
            )
        )
        options = {
            "api_key": "offline",
            "max_retries": 0,
            "http_client": httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        }
        self.enterContext(
            patch("verilog_tutor.api.model_config", return_value=(options, "offline"))
        )
        await self.enterAsyncContext(app.router.lifespan_context(app))
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            )
        )
        self.store = app.state.store
        self.assertIsInstance(self.store.client, AsyncOpenAI)

    async def submit(self, **overrides):
        return await self.client.post(self.path, json=self.body | overrides)

    async def test_duplicate_in_flight_and_replay(self):
        self.gate.clear()
        responses = await asyncio.gather(*(self.submit() for _ in range(8)))
        self.assertEqual(sorted(r.status_code for r in responses), [200] * 7 + [202])
        job = self.store.get(UUID(self.body["request_id"]))
        # Consume the first real model delta, then disconnect before it can finish.
        stream = job.stream(0)
        async with asyncio.timeout(3):
            async for msg in stream:
                if "event: delta" in msg:
                    break
        await stream.aclose()
        self.assertEqual((await self.client.get(self.url)).json()["status"], "running")
        self.assertEqual((await self.submit(text="changed")).status_code, 409)
        self.assertEqual((await self.submit(code="different")).status_code, 409)
        self.gate.set()
        response = await self.client.get(
            self.url + "/events", headers={"Last-Event-ID": "4"}
        )
        self.assertTrue(
            response.headers["content-type"].startswith("text/event-stream")
        )
        self.assertTrue(response.text.startswith("id: 5\n"))
        self.assertIn("event: done", response.text)
        self.assertNotIn("event: step", response.text)
        saved = (await self.submit()).json()
        self.assertEqual(saved["status"], "succeeded")
        self.assertEqual(saved["answer"], "module a;\nendmodule")
        self.assertEqual(saved["steps"][0]["usage"]["total"], 14)
        self.assertEqual(len(self.calls), 1)
        self.assertTrue(self.calls[0]["stream"])
        self.assertTrue(self.calls[0]["stream_options"]["include_usage"])
        self.assertEqual(
            (
                await self.client.get(
                    self.url + "/events", headers={"Last-Event-ID": "100"}
                )
            ).status_code,
            400,
        )

    async def test_concurrency_and_capacity(self):
        self.gate.clear()
        self.store.capacity = 3
        keys = [str(uuid4()) for _ in range(3)]
        for key in keys:
            self.assertEqual((await self.submit(request_id=key)).status_code, 202)
        async with asyncio.timeout(3):
            while len(self.calls) < 2:
                await asyncio.sleep(0.01)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.store.get(UUID(keys[2])).result.status, "queued")
        self.assertEqual((await self.submit()).status_code, 503)
        self.assertEqual((await self.submit(request_id=keys[2])).status_code, 200)
        self.gate.set()
        await asyncio.gather(*list(self.store.tasks))
        self.assertEqual(len(self.calls), 3)
        self.assertTrue(
            all(job.result.status == "succeeded" for job in self.store.jobs.values())
        )

    async def test_tool_fragments_and_context(self):
        fragments = [
            {
                "index": i,
                "id": str(i),
                "type": "function",
                "function": {"name": name, "arguments": '{"query":"'},
            }
            for i, name in enumerate(("search_knowledge", "search_rtl"))
        ]
        self.chunks = [
            [
                frame({"tool_calls": fragments}),
                frame(
                    {
                        "tool_calls": [
                            {"index": 1, "function": {"arguments": '计数器"}'}},
                            {"index": 0, "function": {"arguments": '非阻塞赋值"}'}},
                        ]
                    }
                ),
                frame(finish="tool_calls"),
                frame(usage=True),
            ]
        ]
        await self.submit(
            code="module old; endmodule", history=[["previous", "previous reply"]]
        )
        events = (await self.client.get(self.url + "/events")).text
        self.assertEqual(events.count("event: tool\n"), 2, events[:300])
        self.assertEqual(events.count("event: delta\n"), 2)
        self.assertIn("module old", self.calls[0]["messages"][-1]["content"])
        self.assertEqual(self.calls[0]["messages"][2]["content"], "previous reply")
        self.assertEqual(
            [m["tool_call_id"] for m in self.calls[1]["messages"][-2:]], ["0", "1"]
        )
        steps = (await self.client.get(self.url)).json()["steps"]
        self.assertEqual(sum(step["usage"]["total"] for step in steps), 28)
        self.assertEqual(steps[0]["tools"][0]["query"], "非阻塞赋值")

    async def test_truncation_is_terminal_and_never_rebilled(self):
        self.chunks = [[frame({"content": "partial"}), frame(finish="length")]]
        await self.submit()
        events = (await self.client.get(self.url + "/events")).text
        self.assertIn("event: error", events)
        self.assertNotIn("event: done", events)
        result = (await self.submit()).json()
        self.assertEqual(result["status"], "failed")
        self.assertIsNone(result["answer"])
        self.assertEqual(len(self.calls), 1)

    async def test_timeout_releases_slot_and_cache_expires(self):
        self.store.timeout = 0.08
        self.store.ttl = 0.05
        self.gate.clear()
        await self.submit()
        await self.client.get(self.url + "/events")
        self.assertIn("超时", (await self.client.get(self.url)).json()["error"])
        await asyncio.sleep(0.1)
        self.assertEqual((await self.client.get(self.url)).status_code, 404)
        self.gate.set()
        self.assertEqual((await self.submit()).status_code, 202)
        self.assertIn("event: done", (await self.client.get(self.url + "/events")).text)

    async def test_interrupted_upstream_is_not_a_success(self):
        self.chunks = [[frame({"content": "partial"})]]
        await self.submit()
        events = (await self.client.get(self.url + "/events")).text
        self.assertIn("event: error", events)
        self.assertNotIn("event: done", events)
        self.assertIsNone((await self.client.get(self.url)).json()["answer"])

    async def test_invalid_request(self):
        for invalid in (
            {"text": "  "},
            {"request_id": "x"},
            {"history": [["q", "a"]] * 7},
            {"api_key": "x"},
        ):
            self.assertEqual((await self.submit(**invalid)).status_code, 422)
        self.assertEqual((await self.client.get(self.url)).status_code, 404)
        self.assertFalse(self.calls)
