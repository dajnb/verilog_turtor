"""Single-worker Tutor API. The client owns its notebook, the server owns each turn."""

import asyncio
import hashlib
import logging
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Annotated, Literal

from fastapi import FastAPI, Header, HTTPException, Response
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI, OpenAIError
from pydantic import UUID4, BaseModel, ConfigDict, Field, StringConstraints

from .agent import TurnError, Tutor
from .config import model_config
from .context import serialize
from .session import Session

Text = Annotated[str, StringConstraints(min_length=1, max_length=32000)]
Status = Literal["queued", "running", "succeeded", "failed"]


class TurnInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: UUID4
    text: Annotated[Text, Field(pattern=r"\S")]
    history: list[tuple[Text, Text]] = Field(default_factory=list, max_length=6)
    code: str = Field(default="", max_length=32000)


class TurnStatus(BaseModel):
    request_id: UUID4
    status: Status
    events_url: str
    answer: str | None = None
    error: str | None = None
    steps: list[dict] | None = None


@dataclass
class Job:
    fingerprint: bytes
    result: TurnStatus
    events: list[str] = field(default_factory=list)
    changed: asyncio.Event = field(default_factory=asyncio.Event)

    def emit(self, name, payload):
        self.events.append(
            f"id: {len(self.events) + 1}\nevent: {name}\ndata: {serialize(payload)}\n\n"
        )
        self.changed.set()

    async def stream(self, cursor):
        # Each subscriber has an independent offset into the same immutable log.
        while True:
            while cursor < len(self.events):
                yield self.events[cursor]
                cursor += 1
            if self.result.status in ("succeeded", "failed"):
                return
            self.changed.clear()
            try:
                await asyncio.wait_for(self.changed.wait(), timeout=15)
            except TimeoutError:
                yield ": keep-alive\n\n"


def positive_setting(name, default):
    value = int(os.getenv(name, default))
    if value < 1:
        raise ValueError(f"{name} 必须大于 0")
    return value


class TurnStore:
    def __init__(self, client, model):
        self.client, self.model = client, model
        self.slots = asyncio.Semaphore(positive_setting("TUTOR_MAX_CONCURRENT", 4))
        self.capacity = positive_setting("TUTOR_MAX_TASKS", 256)
        self.ttl = positive_setting("TUTOR_RESULT_TTL", 600)
        self.timeout = positive_setting("TUTOR_TURN_TIMEOUT", 300)
        self.jobs: dict[UUID4, Job] = {}
        self.tasks = set()

    def get(self, key):
        if key not in self.jobs:
            raise HTTPException(404, "任务不存在或已过期")
        return self.jobs[key]

    def submit(self, body):
        # No await between lookup and insertion on the single event loop.
        key = body.request_id
        digest = hashlib.sha256(body.model_dump_json().encode()).digest()
        if job := self.jobs.get(key):
            if job.fingerprint != digest:
                raise HTTPException(409, "请求 ID 已用于其他输入或会话上下文")
            return job, False
        if len(self.jobs) >= self.capacity:
            raise HTTPException(
                503, "任务表已满，请稍后重试", headers={"Retry-After": "5"}
            )
        result = TurnStatus(
            request_id=key, status="queued", events_url=f"/api/v1/turns/{key}/events"
        )
        job = self.jobs[key] = Job(digest, result)
        job.emit("queued", {"request_id": str(key)})
        task = asyncio.create_task(self.run(job, body))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return job, True

    async def run(self, job, body):
        result = job.result
        session = Session(
            history=body.history,
            versions=[body.code] if body.code else [],
            current=int(bool(body.code)),
        )
        tutor = Tutor(self.client, self.model, session=session)
        try:
            async with asyncio.timeout(self.timeout), self.slots:
                result.status = "running"
                job.emit("running", {})
                answer = await tutor.ask_stream(body.text, job.emit)
        except TimeoutError:
            result.error = "任务超时，请稍后重新提问。"
        except TurnError as exc:
            result.error = str(exc)
        except OpenAIError:
            result.error = "模型请求失败，请检查网络、配置或余额。"
        except Exception as exc:  # noqa: BLE001 - every background task needs a terminal event
            # Avoid logging SDK messages that may contain user input or credentials.
            logging.getLogger(__name__).error(
                "Tutor turn failed (%s)", type(exc).__name__
            )
            result.error = "本轮执行异常，请检查服务配置。"
        else:
            result.answer = answer
        result.steps = tutor.steps
        result.status = "failed" if result.error else "succeeded"
        job.emit("error" if result.error else "done", result.model_dump(mode="json"))
        asyncio.get_running_loop().call_later(
            self.ttl, self.jobs.pop, body.request_id, None
        )

    async def shutdown(self):
        tasks = list(self.tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.jobs.clear()


@asynccontextmanager
async def lifespan(app):
    options, model = model_config()
    async with AsyncOpenAI(**options) as client:
        app.state.store = TurnStore(client, model)
        try:
            yield
        finally:
            await app.state.store.shutdown()


app = FastAPI(title="Verilog Tutor", lifespan=lifespan)


@app.post("/api/v1/turns", status_code=202, responses={200: {"model": TurnStatus}})
async def submit(body: TurnInput, response: Response) -> TurnStatus:
    job, created = app.state.store.submit(body)
    response.headers["Cache-Control"] = "no-store"
    if not created:
        response.status_code = 200
    return job.result


@app.get("/api/v1/turns/{request_id}")
async def status(request_id: UUID4, response: Response) -> TurnStatus:
    response.headers["Cache-Control"] = "no-store"
    return app.state.store.get(request_id).result


@app.get("/api/v1/turns/{request_id}/events", response_class=StreamingResponse)
async def events(request_id: UUID4, last_event_id: Annotated[int, Header(ge=0)] = 0):
    job = app.state.store.get(request_id)
    if last_event_id > len(job.events):
        raise HTTPException(400, "事件序号超出范围")
    return StreamingResponse(
        job.stream(last_event_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )
