"""Streamlit's HTTP client for the optional local Tutor service."""

import json
from uuid import uuid4

import httpx


def submission(session, text):
    # Snapshot the exact request. Reconnecting must never pick up a newer history.
    return {
        "request_id": str(uuid4()),
        "text": text,
        "history": list(session.history),
        "code": session.code,
    }


def listen(url, pending):
    with httpx.Client(base_url=url.rstrip("/"), timeout=35, trust_env=False) as client:
        if "events_url" not in pending:
            reply = client.post("/api/v1/turns", json=pending["body"])
            reply.raise_for_status()
            pending["events_url"] = reply.json()["events_url"]
        # Replay from the beginning to reconstruct the preview, without a new model call.
        with client.stream("GET", pending["events_url"]) as stream:
            stream.raise_for_status()
            event = ""
            for line in stream.iter_lines():
                if line.startswith("event: "):
                    event = line[7:]
                elif line.startswith("data: "):
                    yield event, json.loads(line[6:])
                    if event in ("done", "error"):
                        return
    raise httpx.ReadError("事件流提前结束")
