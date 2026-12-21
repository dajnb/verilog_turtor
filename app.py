"""Optional single-user interface. Run from the project root with Streamlit."""

import streamlit as st
from openai import OpenAIError

from verilog_tutor.__main__ import build_tutor
from verilog_tutor.agent import TurnError
from verilog_tutor.session import Session, SessionError, is_module
from verilog_tutor.tools import retrieve


def sidebar(session: Session):
    st.header("Verilog Tutor")
    st.caption(f"当前会话 · {session.name or '临时'}")
    with st.form("session"):
        name = st.text_input("本地会话名", placeholder="留空开启临时会话")
        if st.form_submit_button("打开或新建"):
            try:
                st.session_state.lesson = Session.load(name.strip())
                st.rerun()
            except SessionError as exc:
                st.error(str(exc))
    st.caption("命名会话自动保存在本机。切换前请下载需要的临时代码。")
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


def chat(session: Session):
    st.caption("保留最近 6 轮对话 · 生成代码未经仿真或综合验证")
    if not session.history:
        if session.code:
            st.code(session.code, language="verilog")
        else:
            st.subheader("今天想学什么？")
            st.write("输入设计需求，或粘贴一段 Verilog 代码并说明想了解的部分。")
    for request, answer in session.history:
        with st.chat_message("user"):
            st.text(request)
        with st.chat_message("assistant"):
            if is_module(answer):
                st.code(answer, language="verilog")
            else:
                st.markdown(answer)
    if text := st.chat_input("输入需求或粘贴代码，Shift + Enter 换行"):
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
        st.text_area("未发送成功的输入，可复制后重试", text, disabled=True)


def main():
    st.set_page_config(page_title="Verilog Tutor", page_icon=":material/memory:")
    if "lesson" not in st.session_state:
        st.session_state.lesson = Session()
    session = st.session_state.lesson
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
