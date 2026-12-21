"""Local index management. No generation model or API key required."""

import argparse
import json
import os
import sys

from dotenv import load_dotenv

from . import vectors
from .context import RetrievalTurn, configured_budget
from .tools import dispatch, get_corpus, retrieve


def main() -> int:
    parser = argparse.ArgumentParser(description="课堂助手离线知识库")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="建立或复用两套本地索引")
    search = commands.add_parser("search", help="离线检索")
    search.add_argument("kind", choices=["rtl", "knowledge"])
    search.add_argument("query")
    search.add_argument("--mode", choices=["auto", "sparse", "hybrid"])
    search.add_argument(
        "--preview",
        action="store_true",
        help="预览预算筛选后的工具返回值，检索日志输出至标准错误",
    )
    args = parser.parse_args()
    load_dotenv(".env")
    try:
        if args.command == "init":
            for kind in ("rtl", "knowledge"):
                print(
                    json.dumps(
                        vectors.initialize(get_corpus(kind)), ensure_ascii=False
                    ),
                    flush=True,
                )
        elif args.preview:
            if args.mode:
                os.environ["TUTOR_RAG_MODE"] = args.mode
            turn = RetrievalTurn(
                configured_budget(), lambda line: print(line, file=sys.stderr)
            )
            result = dispatch(
                "search_" + args.kind, json.dumps({"query": args.query}), turn=turn
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return int("error" in result)
        else:
            print(
                json.dumps(
                    retrieve(args.kind, args.query, args.mode),
                    ensure_ascii=False,
                    indent=2,
                )
            )
    except (OSError, ValueError, vectors.IndexUnavailable) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
