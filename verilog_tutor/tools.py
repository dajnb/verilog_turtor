"""Read-only local references and the Function Calling boundary."""

import json
import os
from collections.abc import Callable

from .retrieval import Corpus, Entry, corpus
from .vectors import IndexUnavailable

KNOWLEDGE: list[Entry] = [
    (
        "阻塞与非阻塞赋值",
        ("阻塞", "非阻塞", "blocking", "nonblocking", "nba"),
        (
            "阻塞赋值在执行时更新左值。非阻塞赋值在执行时计算右值，在 NBA 阶段更新左值。"
            "同一时钟沿触发的寄存器通常用 <=，组合过程通常用 =。"
        ),
    ),
    (
        "组合逻辑与锁存器",
        ("组合逻辑", "锁存", "latch", "combinational", "always @*", "always @(*)"),
        (
            "组合过程的输出应在每条路径上赋值。缺少赋值意味着需要保留旧值，可能推断出锁存器。"
            "可以先给输出默认值，再按条件覆盖。"
        ),
    ),
    (
        "同步与异步复位",
        ("复位", "reset", "rst_n", "negedge", "posedge"),
        (
            "同步复位只在有效时钟沿采样。异步低有效复位把 negedge rst_n 也写入事件列表，"
            "复位拉低时无需等待时钟沿。复位极性和是否同步是两个独立属性。"
        ),
    ),
    (
        "符号与位宽",
        ("符号", "位宽", "扩展", "signed", "unsigned", "width", "截断"),
        (
            "混合有符号和无符号操作数可能导致无符号运算。先明确扩展到目标位宽，再统一符号。"
            "$signed 改变解释方式，本身不增加位宽。拼接结果是无符号的。"
        ),
    ),
    (
        "饱和运算",
        ("饱和", "溢出", "saturation", "saturating", "overflow", "累加"),
        (
            "两个 W 位无符号数相加前各补一位 0。若结果的第 W 位为 1，饱和值为 W 个 1。"
            "有符号加法应先符号扩展，再与有符号上下界比较。"
        ),
    ),
    (
        "有效与就绪握手",
        ("握手", "反压", "valid", "ready", "handshake", "backpressure"),
        "只有在采样沿 valid 和 ready 同时为高才传输。等待 ready 时，发送端保持 valid 和数据稳定。",
    ),
]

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
    return corpus(kind, {"rtl": RTL, "knowledge": KNOWLEDGE}[kind])


def retrieve(kind: str, query: str, mode: str | None = None) -> list[dict]:
    return get_corpus(kind).search(query, mode or os.getenv("TUTOR_RAG_MODE", "auto"))


def _search(kind: str, query: str) -> list[dict[str, str]]:
    return [
        {"title": hit["title"], "content": hit["content"]}
        for hit in retrieve(kind, query)
    ]


def search_knowledge(query: str) -> list[dict[str, str]]:
    """按中英文关键词查找 Verilog 概念、语法和常见错误。"""
    return _search("knowledge", query)


def search_rtl(query: str) -> list[dict[str, str]]:
    """查找 RTL 片段，查询中保留用户明确指定的符号、时钟沿和复位条件。"""
    return _search("rtl", query)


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


def dispatch(name: str, arguments: str) -> dict:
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
    try:
        return {"results": REGISTRY[name](query.strip())}
    except (IndexUnavailable, OSError, ValueError):
        return {"error": "本地检索不可用，请根据已有信息回答。"}
