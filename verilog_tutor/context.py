"""Per-turn retrieval accounting. Never log the query, arguments or reference text."""

import json
import os
import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4


def serialize(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))


def estimate_tokens(text: str) -> int:
    """Offline planning estimate, not the provider's billing tokenizer."""
    return sum(
        (len(part) + 2) // 3
        for part in re.findall(r"[A-Za-z0-9_]+|[^A-Za-z0-9_]", text)
    )


def configured_budget() -> int:
    value = os.getenv("TUTOR_RAG_TOKEN_BUDGET", "2000")
    if not re.fullmatch(r"[0-9]{1,8}", value):
        raise ValueError("TUTOR_RAG_TOKEN_BUDGET 需要 0 到 99999999 之间的整数")
    return int(value)


class RetrievalTurn:
    def __init__(self, budget: int, trace: Callable[[str], None] | None = None):
        self.limit = budget
        self.used = 0
        self.seen = set()
        self.trace = trace or (lambda _: None)
        self.turn_id = uuid4().hex
        self.path = os.getenv("TUTOR_RAG_LOG")
        self.events: list[dict] = []

    @property
    def available(self) -> bool:
        return self.limit - self.used >= estimate_tokens(
            serialize({"results": [{"title": "", "content": ""}]})
        )

    def select(self, hits: list[dict], event: dict) -> list[dict]:
        chosen = []
        cost = 0
        for hit in hits:
            key = (event["tool"], hit["id"])
            reason = "selected"
            if key in self.seen:
                reason = "duplicate"
            else:
                item = {"title": hit["title"], "content": hit["content"]}
                trial = estimate_tokens(serialize({"results": [*chosen, item]}))
                if self.used + trial > self.limit:
                    reason = "budget"
                else:
                    chosen.append(item)
                    self.seen.add(key)
                    cost = trial
            event["hits"].append(
                {
                    "id": hit["id"],
                    "title": hit["title"],
                    "content": hit["content"] if reason == "selected" else None,
                    "score": hit["score"],
                    "decision": reason,
                    "sparse": hit.get("sparse_score"),
                    "dense": hit.get("dense_score"),
                }
            )
        self.used += cost
        event.update(selected=len(chosen), estimated_tokens=cost)
        return chosen

    def record(self, event: dict, start: float) -> None:
        event.update(
            time=datetime.now(UTC).isoformat(),
            turn=self.turn_id,
            call=len(self.events) + 1,
            elapsed_ms=round((time.perf_counter() - start) * 1000, 2),
            returned=len(event["hits"]),
            used=self.used,
            budget=self.limit,
            remaining=self.limit - self.used,
        )
        self.events.append(event)
        # Only the local session gets the query and references. CLI / JSONL
        # diagnostics retain their metadata-only format.
        public = {k: v for k, v in event.items() if k not in ("query", "hits")}
        public["hits"] = [
            {k: hit[k] for k in ("id", "score", "decision", "sparse", "dense")}
            for hit in event["hits"]
        ]
        line = serialize(public)
        self.trace(line)
        if self.path:
            try:
                path = Path(self.path).expanduser().resolve()
                rtl_path = os.getenv("TUTOR_RTL_PATH")
                if (
                    path.suffix != ".jsonl"
                    or path.is_relative_to(Path(__file__).resolve().parent / "cards")
                    or (rtl_path and Path(rtl_path).expanduser().resolve() == path)
                ):
                    raise ValueError
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as stream:
                    stream.write(line + "\n")
            except (OSError, ValueError):
                self.trace("检索日志无法写入，请检查 .jsonl 路径和权限。")
                self.path = None
