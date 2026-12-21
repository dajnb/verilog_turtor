"""Terminal front end. Keep diagnostics off stdout for shell redirection."""

import argparse
import math
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from .agent import TurnError, Tutor
from .session import Session, SessionError


def log(message: str) -> None:
    print(message, file=sys.stderr)


def build_tutor(trace: bool, session: Session | None = None) -> Tutor:
    load_dotenv(".env")
    key = os.getenv("LLM_API_KEY", "").strip()
    if not key:
        raise TurnError("请在环境变量或当前目录的 .env 中配置 LLM_API_KEY。")
    try:
        timeout = float(os.getenv("LLM_TIMEOUT", "60"))
    except ValueError:
        timeout = 0
    if not math.isfinite(timeout) or timeout <= 0:
        raise TurnError("LLM_TIMEOUT 应为正数，单位为秒。")
    client = OpenAI(
        api_key=key,
        base_url=os.getenv("LLM_BASE_URL") or "https://api.deepseek.com",
        timeout=timeout,
        max_retries=0,
    )
    model = os.getenv("LLM_MODEL_ID") or "deepseek-flash"
    return Tutor(client, model, log if trace else None, session=session)


def respond(tutor: Tutor, request: str) -> int:
    try:
        print(tutor.ask(request))
    except (TurnError, SessionError) as exc:
        log(str(exc))
        return 1
    except OpenAIError as exc:
        status = getattr(exc, "status_code", None)
        detail = f"HTTP {status}" if status else type(exc).__name__
        log(f"DeepSeek 请求失败（{detail}），请检查网络、模型配置或账户余额。")
        return 1
    return 0


def interactive(tutor: Tutor) -> None:
    session = tutor.session
    log(
        f"Verilog Tutor · {session.name or '临时会话'} · 已有 {len(session.history)} 轮记录"
    )
    log(
        "/paste 多行输入  /versions 版本  /use N 切换  /code 查看源码  /clear 清空  /exit 退出"
    )
    while True:
        log("输入 ›")
        text = input().strip()
        if text == "/exit":
            return
        if text == "/versions":
            log(
                f"共 {len(session.versions)} 版，当前 V{session.current}"
                if session.current
                else "暂无完整模块。"
            )
            continue
        if text == "/code":
            if session.code:
                print(session.code)
            else:
                log("暂无完整模块。")
            continue
        if text.split()[:1] == ["/use"]:
            try:
                session.use(int(text.removeprefix("/use").strip()))
                log(f"已选中 V{session.current}。")
            except (ValueError, SessionError):
                log("请用 /use N 指定已有版本。")
            continue
        if text == "/clear":
            if (
                session.name
                and input("清空本地会话及所有版本？输入 yes 确认 > ") != "yes"
            ):
                continue
            tutor.clear()
            log("已清空对话。")
            continue
        if text == "/paste":
            log("请粘贴需求或代码，单独输入 /end 提交。")
            lines = []
            while (line := input()) != "/end":
                lines.append(line)
            text = "\n".join(lines)
        if text.strip():
            respond(tutor, text)


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="verilog-tutor", description="Verilog 课堂助手"
    )
    parser.add_argument(
        "request", nargs="?", help="单次请求，省略时进入对话或读取标准输入"
    )
    parser.add_argument(
        "--trace", action="store_true", help="向标准错误输出检索日志、预算和模型用量"
    )
    parser.add_argument(
        "--session", metavar="NAME", default="", help="保存或恢复本地命名会话"
    )
    args = parser.parse_args()
    try:
        tutor = build_tutor(args.trace, Session.load(args.session))
        with tutor.client:
            if args.request is not None:
                return respond(tutor, args.request)
            if not sys.stdin.isatty():
                return respond(tutor, sys.stdin.read())
            interactive(tutor)
    except (TurnError, SessionError) as exc:
        log(str(exc))
        return 2
    except EOFError:
        return 0
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
