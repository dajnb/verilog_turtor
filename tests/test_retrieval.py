"""Offline tests. No API keys, external corpus or model weights required."""

import json
import os
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from verilog_tutor import vectors
from verilog_tutor.retrieval import Corpus, Reference, read_rtl, terms
from verilog_tutor.tools import dispatch, get_corpus


def fixture():
    refs = [
        Reference(
            "a",
            "队列",
            "A",
            ("fifo", "unsigned"),
            "fifo.a",
            "posedge",
            "synchronous",
            "high",
        ),
        Reference(
            "b",
            "队列",
            "B",
            ("fifo", "unsigned"),
            "fifo.a",
            "posedge",
            "asynchronous",
            "low",
        ),
        Reference(
            "c",
            "同步器",
            "C",
            ("signal", "同步"),
            "signal.c",
            "posedge",
            "asynchronous",
            "low",
        ),
    ]
    return Corpus("rtl", refs)


class RetrievalTest(unittest.TestCase):
    def test_constraints_and_grouping(self):
        corpus = fixture()
        self.assertEqual(len(corpus.groups), 2)
        self.assertEqual(list(corpus.eligible("fifo")), [0, 2])
        self.assertEqual(list(corpus.eligible("同步高有效复位")), [0])
        self.assertEqual(list(corpus.eligible("signed")), [2])
        for token in ("无复位", "纯组合", "negedge clk", "signed unsigned"):
            self.assertFalse(corpus.eligible(token))
        hits = corpus.search("同步 FIFO 异步低有效复位", "sparse")
        self.assertEqual(hits[0]["id"], "b")

    def test_tools(self):
        with patch.dict(os.environ, {"TUTOR_RTL_PATH": "", "TUTOR_RAG_MODE": "sparse"}):
            for tool, term in (
                ("search_rtl", "accumulator"),
                ("search_knowledge", "nba"),
            ):
                hit = dispatch(tool, json.dumps({"query": term}))["results"][0]
                self.assertEqual(set(hit), {"title", "content"})
            self.assertFalse(get_corpus("knowledge").search("zzzz", "sparse"))
            self.assertIn("<=", terms("q <= d"))

    def test_bad_file(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "refs.jsonl"
            path.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_rtl(path)

    def test_fallback(self):
        with patch.dict(os.environ, {"TUTOR_BGE_DIR": ""}):
            self.assertEqual(fixture().search("fifo")[0]["backend"], "sparse")
            with self.assertRaises(vectors.IndexUnavailable):
                fixture().search("fifo", "hybrid")

    @unittest.skipUnless(find_spec("qdrant_client"), "requires the rag extra")
    def test_local_collection(self):
        corpus = fixture()
        unit = [1.0] + [0.0] * (vectors.DIM - 1)
        with (
            TemporaryDirectory() as tmp,
            patch.object(vectors, "database", return_value=Path(tmp)),
            patch.object(vectors, "model", return_value=(None, None)),
            patch.object(vectors, "model_digest", return_value="test"),
            patch.object(
                vectors, "encode", side_effect=lambda _, docs: [unit] * len(docs)
            ) as encode,
        ):
            self.assertFalse(vectors.initialize(corpus)["reused"])
            self.assertTrue(vectors.initialize(corpus)["reused"])
            encode.assert_called_once_with((None, None), corpus.documents)
            hits = corpus.search("fifo async active-low reset", "hybrid")
            self.assertEqual([h["id"] for h in hits], ["b"])
            self.assertEqual(hits[0]["backend"], "hybrid")
            stale = Corpus("rtl", list(reversed(corpus.refs)))
            with self.assertRaises(vectors.IndexUnavailable):
                stale.search("fifo", "hybrid")
