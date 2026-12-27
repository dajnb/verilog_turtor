"""Optional single-user interface. Run from the project root with Streamlit."""

import os

import httpx
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAIError

from verilog_tutor.__main__ import build_tutor
from verilog_tutor.agent import TurnError
from verilog_tutor.session import Session, SessionError, is_module
from verilog_tutor.tools import retrieve
from verilog_tutor.web_client import listen, submission


def sidebar(session: Session):
    st.header("Verilog Tutor")
    if "pending" in st.session_state:
        st.caption("本轮尚未结束，恢复接收或放弃本轮后可以切换会话。")
        return
    st.caption(f"当前会话 · {session.name or '临时'}")
    with st.form("session"):
        name = st.text_input("本地会话名", placeholder="留空开启临时会话")
        if st.form_submit_button("打开或新建"):
            try:
                st.session_state.lesson = Session.load(name.strip())
                st.rerun()
            except SessionError as exc:
                st.error(str(exc))
    st.caption(
        "命名会话会在本机保存对话和执行流程（含检索词和选用的片段）。切换前请下载需要的临时代码。"
    )
    if session.current:
        st.divider()
        st.subheader(f"当前代码 · V{session.current}")
        selected = st.selectbox(
            "预览版本",
            range(len(session.versions), 0, -1),
            format_func=lambda n: f"V{n}",
            key=f"version:{session.name}:{session.current}:{len(session.versions)}",
            index=len(session.versions) - session.current,
        )
        source = session.versions[selected - 1]
        st.download_button(
            "下载 .v 文件", source, f"module_v{selected}.v", "text/plain"
        )
        with st.expander("查看源码"):
            st.code(source, language="verilog")
        if selected != session.current:
            st.caption("切换会清空近期对话，所有版本仍保留。")
            if st.button("从此版本继续"):
                try:
                    session.use(selected)
                    st.rerun()
                except SessionError as exc:
                    st.error(str(exc))


TOOL_NAMES = {"search_knowledge": "教学知识库", "search_rtl": "RTL 代码库"}
TOOL_STATUS = {
    "ok": "检索完成",
    "empty": "没有匹配结果",
    "omitted": "全部候选已跳过",
    "unavailable": "知识库不可用",
    "budget_exhausted": "检索预算已用完",
    "invalid_arguments": "工具名或参数无效",
}
DECISIONS = {
    "selected": "已发送给模型",
    "duplicate": "重复，已跳过",
    "budget": "超出预算，已跳过",
}


def show_tool(tool):
    name = tool["tool"]
    backend = {"hybrid": "BM25 + 向量", "sparse": "BM25"}.get(tool.get("backend"))
    with st.container(border=True):
        st.markdown(f"**{TOOL_NAMES.get(name, '未知工具')}** · `{name}`")
        if tool.get("query"):
            st.text(f"检索词 · {tool['query']}")
        status = [TOOL_STATUS[tool["status"]]]
        if backend:
            status.append(backend)
        status.extend(
            [
                f"命中 {len(tool['hits'])} 条，选用 {tool['selected']} 条",
                f"{tool['elapsed_ms']:g} ms",
            ]
        )
        st.caption(" · ".join(status))
        for hit in tool["hits"]:
            st.text(hit["title"])
            st.caption(
                f"{hit['id']} · 得分 {hit['score']:.4f} · {DECISIONS[hit['decision']]}"
            )
            if hit["content"]:
                if name == "search_rtl":
                    st.code(hit["content"], language="verilog")
                else:
                    st.text(hit["content"])
        if tool["estimated_tokens"]:
            st.caption(
                f"本次检索结果约 {tool['estimated_tokens']} Token · 本轮检索预算已用 {tool['used']} / {tool['budget']}（估算，不另计入总量）"
            )


def show_run(steps):
    if not steps:
        st.caption("此条历史回答未记录执行流程。")
        return
    calls = sum(len(step["tools"]) for step in steps)
    tools = f"{calls} 次工具调用" if calls else "未调用工具"
    usage = [step["usage"] for step in steps if step["usage"]]
    total = sum(u["total"] for u in usage)
    tokens = f"{total:,} Token" if usage else "Token 未返回"
    if usage and len(usage) < len(steps):
        tokens += "（部分）"
    with st.expander(
        f"Agent 执行流程 · {len(steps)} 次模型请求 · {tools} · {tokens}", expanded=False
    ):
        if usage:
            for col, label, key in zip(
                st.columns(3), ["输入", "输出", "总计"], ["input", "output", "total"]
            ):
                col.metric(f"{label} Token", f"{sum(u[key] for u in usage):,}")
        if len(usage) < len(steps):
            st.caption(
                f"仅 {len(usage)} / {len(steps)} 次请求返回用量，缺失的请求未计入。"
            )
        for i, step in enumerate(steps, 1):
            action = {
                "tool_calls": "请求调用工具",
                "stop": "返回回答",
                "length": "输出被截断",
                "error": "请求失败",
            }.get(step["finish"], "请求中止")
            st.markdown(f"**第 {i} 次请求 · {action}**")
            u = step["usage"]
            counts = (
                f"输入 {u['input']:,} · 输出 {u['output']:,} · 合计 {u['total']:,} Token"
                if u
                else "Token 用量未返回"
            )
            st.caption(
                f"{step['model']} · {step['elapsed_ms'] / 1000:.2f} s · {counts}"
            )
            for tool in step["tools"]:
                show_tool(tool)
        if not calls:
            st.caption("本轮未调用工具，未检索知识库。")


def stream_turn(session, url, pending):
    text = pending["body"]["text"]
    with st.chat_message("user"):
        st.text(text)
    with st.chat_message("assistant"):
        status = st.empty()
        preview = st.empty()
        partial = ""
        try:
            for name, data in listen(url, pending):
                if name == "queued":
                    status.caption("任务已提交，等待执行…")
                elif name == "step":
                    partial = ""
                    preview.empty()
                    status.caption(f"第 {data['number']} 次模型请求 · 正在生成…")
                elif name == "tool":
                    tool = TOOL_NAMES.get(data["tool"], "本地工具")
                    status.caption(
                        f"{tool} · 命中 {len(data['hits'])} 条，选用 {data['selected']} 条"
                    )
                elif name == "delta":
                    partial += data["text"]
                    preview.markdown(partial + " ▌")
                elif name == "done":
                    session.remember(text, data["answer"], data["steps"])
                    del st.session_state.pending
                    st.rerun()
                elif name == "error":
                    del st.session_state.pending
                    st.session_state.turn_failure = (text, data)
                    st.rerun()
        except (httpx.HTTPError, SessionError, ValueError) as exc:
            status.empty()
            if isinstance(exc, httpx.HTTPStatusError):
                message = {
                    404: "任务不存在或已过期",
                    409: "请求 ID 冲突",
                    422: "输入格式或长度不符合要求",
                    503: "服务繁忙，请稍后重试",
                }.get(exc.response.status_code, "服务请求失败")
            elif isinstance(exc, SessionError):
                message = str(exc)
            else:
                message = "接收中断，请检查 Tutor API 服务"
            pending["warning"] = f"{message}。本轮尚未写入会话。"
            st.rerun()


def chat(session: Session):
    st.caption("保留最近 6 轮对话 · 生成代码未经仿真或综合验证")
    if not session.history:
        if session.code:
            st.code(session.code, language="verilog")
        else:
            st.subheader("今天想学什么？")
            st.write("输入设计需求，或粘贴一段 Verilog 代码并说明想了解的部分。")
    for (request, answer), steps in zip(session.history, session.runs, strict=True):
        with st.chat_message("user"):
            st.text(request)
        with st.chat_message("assistant"):
            if is_module(answer):
                st.code(answer, language="verilog")
            else:
                st.markdown(answer)
            try:
                show_run(steps)
            except (KeyError, TypeError, ValueError):
                st.caption("本轮执行记录格式异常，无法展示。")
    url = os.getenv("TUTOR_API_URL", "").strip()
    if failure := st.session_state.pop("turn_failure", None):
        text, data = failure
        st.error(data["error"])
        show_run(data["steps"])
        st.text_area("未完成的输入", text, disabled=True)
    if pending := st.session_state.get("pending"):
        if pending.pop("start", False):
            stream_turn(session, pending["url"], pending)
            return
        if warning := pending.get("warning"):
            st.warning(warning)
        st.caption(f"待恢复任务 · {pending['body']['request_id']}")
        if st.button("放弃接收（后台任务仍可继续）"):
            del st.session_state.pending
            st.rerun()
        if st.button("恢复接收", type="primary"):
            stream_turn(session, pending["url"], pending)
        return
    if text := st.chat_input("输入需求或粘贴代码，Shift + Enter 换行"):
        if url:
            st.session_state.pending = {
                "body": submission(session, text),
                "url": url,
                "start": True,
            }
            st.rerun()
        tutor = None
        try:
            with st.spinner("正在回答…"):
                tutor = build_tutor(False, session)
                with tutor.client:
                    tutor.ask(text)
            st.rerun()
        except (TurnError, SessionError) as exc:
            st.error(str(exc))
        except OpenAIError:
            st.error("模型请求失败，请检查网络、配置或余额。")
        if tutor and tutor.steps:
            show_run(tutor.steps)
        st.text_area("未发送成功的输入，可复制后重试", text, disabled=True)


def main():
    load_dotenv(".env")
    st.set_page_config(page_title="Verilog Tutor", page_icon=":material/memory:")
    if "lesson" not in st.session_state:
        st.session_state.lesson = Session()
    session = st.session_state.lesson
    if not isinstance(session, Session):
        # Upgrade open tabs after Streamlit reloads the application.
        session = st.session_state.lesson = Session(**vars(session))
    with st.sidebar:
        sidebar(session)
    st.title("Verilog 课堂助手")
    discussion, lookup = st.tabs(["课堂对话", "知识卡片"])
    with discussion:
        chat(session)
    with lookup:
        st.caption("200 张教学卡 · 本地关键词检索，无需 API 密钥")
        query = st.text_input("查找知识点", placeholder="关键词或运算符", max_chars=200)
        if query.strip():
            hits = retrieve("knowledge", query.strip(), "sparse")
            if not hits:
                st.info("没有匹配的卡片，请换个关键词。")
            for hit in hits:
                with st.container(border=True):
                    st.subheader(hit["title"])
                    st.text(hit["content"])
                    st.caption(hit["id"])


if __name__ == "__main__":
    main()
