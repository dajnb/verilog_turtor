"""Read-only local references and the Function Calling boundary."""

import json
import os
import time
from collections.abc import Callable

from .context import RetrievalTurn, configured_budget
from .retrieval import Corpus, Entry, corpus
from .vectors import IndexUnavailable

RTL: list[Entry] = [
    (
        "带使能的寄存器，异步低有效复位",
        ("寄存器", "使能", "复位", "register", "enable", "reset", "dff"),
        """always @(posedge clk or negedge rst_n) begin
    if (!rst_n) q <= {W{1'b0}};
    else if (en) q <= d;
end""",
    ),
    (
        "无符号饱和累加的下一状态，acc 和 delta 均为 W 位",
        ("饱和", "累加", "溢出", "saturating", "saturation", "accumulator", "overflow"),
        """wire [W:0] sum = {1'b0, acc} + {1'b0, delta};
wire [W-1:0] acc_next = sum[W] ? {W{1'b1}} : sum[W-1:0];""",
    ),
    (
        "模 N 计数器，N >= 2，同步高有效复位",
        ("计数", "分频", "counter", "divider", "modulo"),
        """reg [$clog2(N)-1:0] count;
always @(posedge clk) begin
    if (rst) count <= 0;
    else if (en) count <= (count == N-1) ? 0 : count + 1'b1;
end""",
    ),
    (
        "单级 ready/valid 缓冲，寄存器 valid_q 在复位时清零",
        ("握手", "反压", "缓冲", "ready", "valid", "handshake", "buffer"),
        """assign in_ready = !valid_q || out_ready;
assign out_valid = valid_q;
assign out_data = data_q;
always @(posedge clk) begin
    if (rst) valid_q <= 1'b0;
    else if (in_ready) begin
        valid_q <= in_valid;
        if (in_valid) data_q <= in_data;
    end
end""",
    ),
]


def get_corpus(kind: str) -> Corpus:
    return corpus(kind, {"rtl": RTL, "knowledge": []}[kind])


def retrieve(
    kind: str, query: str, mode: str | None = None, *, stats=None
) -> list[dict]:
    return get_corpus(kind).search(
        query, mode or os.getenv("TUTOR_RAG_MODE", "auto"), stats=stats
    )


def _search(kind, query, turn, event):
    hits = retrieve(kind, query, stats=event)
    if turn is None:
        return [{"title": h["title"], "content": h["content"]} for h in hits]
    return turn.select(hits, event)


def search_knowledge(query: str, *, turn=None, event=None) -> list[dict[str, str]]:
    """查找 Verilog 教学卡，包括概念、原理、示例和常见错误。"""
    return _search("knowledge", query, turn, event)


def search_rtl(query: str, *, turn=None, event=None) -> list[dict[str, str]]:
    """查找 RTL 片段，查询中保留用户明确指定的符号、时钟沿和复位条件。"""
    return _search("rtl", query, turn, event)


REGISTRY: dict[str, Callable] = {
    "search_knowledge": search_knowledge,
    "search_rtl": search_rtl,
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": handler.__doc__,
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "简短的主题关键词"}
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    }
    for name, handler in REGISTRY.items()
]


def dispatch(name: str, arguments: str, *, turn: RetrievalTurn | None = None) -> dict:
    turn = turn or RetrievalTurn(configured_budget())
    started = time.perf_counter()
    event = {
        "tool": name if name in REGISTRY else "unknown",
        "hits": [],
        "selected": 0,
        "estimated_tokens": 0,
        "status": "invalid_arguments",
    }
    try:
        return _dispatch(name, arguments, turn, event)
    finally:
        turn.record(event, started)


def _dispatch(name, arguments, turn, event):
    if name not in REGISTRY:
        return {"error": "未知工具，请使用已声明的函数。"}
    if not isinstance(arguments, str) or len(arguments) > 4096:
        return {"error": "参数应为简短的 JSON 对象。"}
    try:
        args = json.loads(arguments)
    except (ValueError, RecursionError):
        return {"error": "参数不是有效的 JSON。"}
    if not isinstance(args, dict) or set(args) != {"query"}:
        return {"error": "仅接受 query 一个参数。"}
    query = args["query"]
    if not isinstance(query, str) or not 1 <= len(query.strip()) <= 200:
        return {"error": "query 应为 1 到 200 个字符的关键词。"}
    event["query"] = query.strip()
    try:
        if not turn.available:
            event["status"] = "budget_exhausted"
            return {"results": []}
        results = REGISTRY[name](query.strip(), turn=turn, event=event)
        event["status"] = "ok" if results else ("omitted" if event["hits"] else "empty")
        return {"results": results}
    except (IndexUnavailable, OSError, ValueError):
        event["status"] = "unavailable"
        return {"error": "本地检索不可用，请根据已有信息回答。"}
