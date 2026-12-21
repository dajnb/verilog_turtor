"""Shared bilingual retrieval for tutorial cards and local RTL references."""

import json
import os
import re
import warnings
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from rank_bm25 import BM25Plus

from . import vectors

Entry = tuple[str, tuple[str, ...], str]


@dataclass(frozen=True)
class Reference:
    id: str
    title: str
    content: str
    tags: tuple[str, ...]
    behavior: str
    edge: str = ""
    reset_type: str = ""
    active_level: str = ""

    def document(self, kind: str) -> str:
        # Index behavior once. Code and reset implementations stay out of the embedding.
        fields = [self.title, *self.tags]
        if kind == "knowledge":
            fields.append(self.content)
        return " ".join(fields)


def read_cards() -> list[Reference]:
    refs = []
    seen = set()
    for path in sorted(Path(__file__).with_name("cards").glob("*.jsonl")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            try:
                card = json.loads(line)
                uid = card["id"]
                fields = (
                    "title",
                    "category",
                    "source",
                    "concept",
                    "example",
                    "pitfall",
                )
                if not all(
                    isinstance(card[k], str) and card[k].strip() for k in fields
                ):
                    raise ValueError
                if (
                    not isinstance(uid, str)
                    or not uid.startswith(path.stem + ".")
                    or uid in seen
                ):
                    raise ValueError
                if card["level"] not in ("基础", "进阶"):
                    raise ValueError
                tags = card["tags"]
                if (
                    not isinstance(tags, list)
                    or not tags
                    or not all(isinstance(t, str) and t.strip() for t in tags)
                ):
                    raise ValueError
                seen.add(uid)
                content = f"{card['concept']}\n例如，{card['example']}\n注意，{card['pitfall']}"
                refs.append(Reference(uid, card["title"], content, tuple(tags), uid))
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(
                    f"{path.name} 第 {number} 行知识卡格式错误或 ID 重复"
                ) from exc
    if not refs:
        raise ValueError("缺少教学知识卡")
    return refs


def read_rtl(path: Path) -> list[Reference]:
    refs = []
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                fields = (
                    "id",
                    "description",
                    "rtl",
                    "topic",
                    "pattern",
                    "edge",
                    "reset_type",
                    "active_level",
                )
                if not all(isinstance(row[k], str) and row[k].strip() for k in fields):
                    raise ValueError
                tags = row["tags"]
                if not isinstance(tags, list) or not all(
                    isinstance(t, str) for t in tags
                ):
                    raise ValueError
                if row["id"] in seen:
                    raise ValueError
                seen.add(row["id"])
                refs.append(
                    Reference(
                        row["id"],
                        row["description"],
                        row["rtl"],
                        (row["topic"], row["pattern"].replace("_", " "), *tags),
                        f"{row['topic']}.{row['pattern']}",
                        row["edge"],
                        row["reset_type"],
                        row["active_level"],
                    )
                )
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(
                    f"RTL JSONL 第 {line_no} 行格式错误或 ID 重复"
                ) from exc
    if not refs:
        raise ValueError("RTL JSONL 为空")
    return refs


def terms(text: str) -> list[str]:
    tokens = []
    for word in re.findall(
        r"[a-z0-9]+|[一-鿿]+|>>>|<<<|>>|<<|===|!==|<=|>=|==|!=|&&|\|\||=",
        text.casefold(),
    ):
        if "一" <= word[0] <= "鿿":
            tokens.extend(word[i : i + 2] for i in range(len(word) - 1))
        elif word not in {"a", "the", "of", "in", "and", "with", "for", "is"}:
            tokens.append(word)
    return tokens


# Treat reset and clock attributes as filters, not as behavior keywords.
_TIMING = re.compile(
    r"(?:异步|同步)?(?:低|高)?(?:电平)?(?:有效)?复位|(?:低|高)(?:电平)?有效|"
    r"(?:时钟|clk)\s*(?:上升|下降)沿|\b(?:a?sync(?:hronous)?|reset|active[ -](?:low|high)|(?:pos|neg)edge)\b",
    re.IGNORECASE,
)
_TOPICS = {
    "计数器": "counter",
    "寄存器": "register",
    "状态机": "fsm",
    "队列": "fifo",
    "定时器": "timer",
    "存储器": "memory",
    "串口": "serial",
    "中断": "irq",
    "移位寄存器": "shift",
    "移位": "shift",
    "总线": "bus",
}


def constraints(query: str) -> dict | None:
    """Extract only explicit constraints. Avoid interpreting reset edges as clock edges."""
    text = query.casefold()
    if re.search(
        r"无(?:需)?复位|不需要复位|纯组合|组合逻辑|\b(?:no reset|without reset|combinational)\b",
        text,
    ):
        return None
    rules = {
        "reset_type": {
            "asynchronous": r"异步[的高低电平有效 ]*复位|复位[为是 ]*异步|\basync(?:hronous)?\s+(?:active[ -](?:high|low)\s+)?reset",
            "synchronous": r"同步[的高低电平有效 ]*复位|复位[为是 ]*同步|\bsync(?:hronous)?\s+(?:active[ -](?:high|low)\s+)?reset",
        },
        "active_level": {
            "high": r"高(?:电平)?有效(?:的)?复位|复位.{0,6}高(?:电平)?有效|active[ -]high",
            "low": r"低(?:电平)?有效(?:的)?复位|复位.{0,6}低(?:电平)?有效|active[ -]low",
        },
        "edge": {
            "negedge": r"(?:时钟|clk)\s*下降沿|negedge\s+clk|falling clock edge",
            "posedge": r"(?:时钟|clk)\s*上升沿|posedge\s+clk|rising clock edge",
        },
        "sign": {"signed": r"有符号|\bsigned\b", "unsigned": r"无符号|\bunsigned\b"},
    }
    result = {}
    for field, options in rules.items():
        matches = [v for v, pattern in options.items() if re.search(pattern, text)]
        if len(matches) > 1:
            return None
        if matches:
            result[field] = matches[0]
    return result


class Corpus:
    def __init__(self, kind: str, refs: list[Reference]):
        self.kind = kind
        self.refs = refs
        groups = defaultdict(list)
        for i, ref in enumerate(refs):
            groups[ref.behavior].append(i)
        self.groups = list(groups.values())
        self.documents = [refs[g[0]].document(kind) for g in self.groups]
        # BM25Plus delta adds a constant even to non-matching documents. Remove it.
        self.bm25 = BM25Plus([terms(doc) for doc in self.documents], delta=0)

    def eligible(self, query: str) -> dict[int, int]:
        """Map one compatible point ID per behavior to its BM25 document index."""
        required = constraints(query) if self.kind == "rtl" else {}
        if required is None:
            return {}
        sign = required.pop("sign", None)
        selected = {}
        for doc, group in enumerate(self.groups):
            for i in group:
                ref = self.refs[i]
                if sign and ({"signed", "unsigned"} - {sign}).intersection(ref.tags):
                    continue
                if all(getattr(ref, k) == v for k, v in required.items()):
                    selected[i] = doc
                    break
        return selected

    def search(
        self, query: str, mode: str = "auto", *, stats: dict | None = None
    ) -> list[dict]:
        if mode not in {"auto", "sparse", "hybrid"}:
            raise ValueError("TUTOR_RAG_MODE 应为 auto、sparse 或 hybrid")
        stats = stats if stats is not None else {}
        candidates = self.eligible(query)
        stats.update(mode=mode, backend="none", candidates=len(candidates))
        if not candidates or not query.strip():
            return []
        keywords = query
        topics = set()
        if self.kind == "rtl" and self.refs[0].edge:
            keywords = _TIMING.sub(" ", query).strip()
            topics = set(re.findall(r"[a-z0-9]+", keywords.casefold()))
            topics.update(v for k, v in _TOPICS.items() if k in keywords)
            # An exact topic request should prefer that topic over incidental mentions.
            topic = _TOPICS.get(keywords, keywords.casefold())
            exact = {
                i: d for i, d in candidates.items() if self.refs[i].tags[0] == topic
            }
            if exact:
                candidates = exact
                keywords = topic
        scores = self.bm25.get_scores(terms(keywords))
        if self.kind == "knowledge":
            # A keyword in a title or curated tag is stronger than a passing example.
            key = keywords.strip().casefold()
            bonus = max(scores) or 1.0
            for i, ref in enumerate(self.refs):
                if key == ref.title.casefold():
                    scores[i] += 2 * bonus
                elif key in ref.tags or (len(key) >= 2 and key in ref.title.casefold()):
                    scores[i] += bonus
        # Rank explicit topic matches above unrelated matches on a modifier.
        if topics:
            bonus = max(scores)
            for i, doc in candidates.items():
                if self.refs[i].tags[0] in topics:
                    scores[doc] += bonus
        ranked = sorted(candidates, key=lambda i: -scores[candidates[i]])[:10]
        peak = float(scores[candidates[ranked[0]]]) or 1.0
        sparse = {
            i: float(scores[candidates[i]]) / peak
            for i in ranked
            if scores[candidates[i]] > 0
        }

        stats.update(candidates=len(candidates), sparse_hits=len(sparse), dense_hits=0)
        dense = None
        if mode != "sparse":
            try:
                dense = vectors.query(self, query, list(candidates))
            except vectors.IndexUnavailable as exc:
                stats["fallback"] = (
                    "index_unavailable" if os.getenv("TUTOR_BGE_DIR") else "no_encoder"
                )
                if mode == "hybrid":
                    raise
                if os.getenv("TUTOR_BGE_DIR"):
                    warnings.warn(f"{exc}，已回退至 BM25。", RuntimeWarning)
        stats.update(
            backend="sparse" if dense is None else "hybrid", dense_hits=len(dense or {})
        )
        weight = 0.65 if self.kind == "rtl" else 0.4
        hits = []
        for i in candidates:
            lexical = sparse.get(i, 0.0)
            semantic = (dense or {}).get(i, 0.0)
            if not lexical and semantic < 0.50:
                continue
            score = (
                lexical if dense is None else weight * lexical + (1 - weight) * semantic
            )
            ref = self.refs[i]
            hits.append(
                {
                    "id": ref.id,
                    "title": ref.title,
                    "content": ref.content,
                    "backend": "sparse" if dense is None else "hybrid",
                    "score": round(score, 4),
                    "sparse_score": round(lexical, 4),
                    "dense_score": round(semantic, 4)
                    if dense is not None and i in dense
                    else None,
                }
            )
        hits.sort(key=lambda h: -h["score"])
        return hits[: 2 if self.kind == "rtl" else 3]


@lru_cache(maxsize=4)
def _load(kind, entries, path, stamp):
    if kind == "knowledge":
        return Corpus(kind, read_cards())
    if path:
        return Corpus(kind, read_rtl(path))
    refs = []
    for i, (title, tags, content) in enumerate(entries):
        key = f"{kind}.{i}"
        refs.append(Reference(key, title, content, tags, key))
    return Corpus(kind, refs)


def corpus(kind: str, entries: list[Entry]) -> Corpus:
    location = os.getenv("TUTOR_RTL_PATH") if kind == "rtl" else None
    path = Path(location).expanduser().resolve() if location else None
    if path and not path.is_file():
        raise ValueError("找不到 TUTOR_RTL_PATH 指定的 RTL JSONL")
    return _load(kind, tuple(entries), path, path.stat().st_mtime_ns if path else None)
