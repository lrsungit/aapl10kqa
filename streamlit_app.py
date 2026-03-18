from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from app.qa_engine import QAEngine
from app.schemas import AnswerMode


DEFAULT_DATA_PATH = Path("aapl_10k.json")
DEFAULT_CHUNK_PATH = Path("data/index/narrative_chunks.jsonl")
DEFAULT_EMBEDDING_PATH = Path("data/index/narrative_embeddings.npy")

SAMPLE_QUESTIONS = [
    "2025年净利润是多少？",
    "过去三年苹果的净利润趋势如何？",
    "Apple 主要风险有哪些？",
    "Apple 的核心业务是什么？",
    "管理层如何解释经营变化？",
]


@st.cache_resource(show_spinner=False)
def load_engine(
    data_path: str,
    chunk_path: str | None,
    embedding_path: str | None,
    llm_base_url: str | None,
    llm_model: str | None,
    llm_api_key: str | None,
    llm_timeout: float,
) -> QAEngine:
    return QAEngine.from_data_path(
        data_path=data_path,
        chunk_path=chunk_path,
        embedding_path=embedding_path,
        llm_base_url=llm_base_url,
        llm_model=llm_model,
        llm_api_key=llm_api_key,
        llm_timeout=llm_timeout,
    )


def build_engine(
    llm_base_url: str | None,
    llm_model: str | None,
    llm_api_key: str | None,
    llm_timeout: float,
) -> QAEngine:
    data_path = DEFAULT_DATA_PATH if DEFAULT_DATA_PATH.exists() else Path("aapl_10k.csv")
    chunk_path = DEFAULT_CHUNK_PATH if DEFAULT_CHUNK_PATH.exists() else None
    embedding_path = DEFAULT_EMBEDDING_PATH if DEFAULT_EMBEDDING_PATH.exists() else None
    return load_engine(
        str(data_path),
        str(chunk_path) if chunk_path else None,
        str(embedding_path) if embedding_path else None,
        llm_base_url,
        llm_model,
        llm_api_key,
        llm_timeout,
    )


def render_sidebar() -> tuple[str, bool, str, str, str, float, AnswerMode]:
    st.sidebar.header("运行配置")

    data_path = DEFAULT_DATA_PATH if DEFAULT_DATA_PATH.exists() else Path("aapl_10k.csv")
    st.sidebar.caption(f"数据文件：`{data_path}`")
    st.sidebar.caption(
        f"narrative chunks：`{DEFAULT_CHUNK_PATH}`"
        if DEFAULT_CHUNK_PATH.exists()
        else "narrative chunks：未检测到，将在运行时按需使用文档内容"
    )
    st.sidebar.caption(
        f"narrative embeddings：`{DEFAULT_EMBEDDING_PATH}`"
        if DEFAULT_EMBEDDING_PATH.exists()
        else "narrative embeddings：未检测到，将退化为关键词检索"
    )

    show_debug = st.sidebar.checkbox("显示调试信息", value=False)

    st.sidebar.divider()
    st.sidebar.markdown("### LLM 增强模式")
    llm_url = st.sidebar.text_input(
        "LLM URL（可选）",
        value="",
        placeholder="例如：http://localhost:8000/v1",
    ).strip()
    llm_model = st.sidebar.text_input(
        "模型名（可选）",
        value="",
        placeholder="例如：qwen2.5:7b",
    ).strip()
    llm_api_key = st.sidebar.text_input(
        "API Key（可选）",
        value="",
        type="password",
    ).strip()
    llm_timeout = st.sidebar.number_input(
        "LLM 超时（秒）",
        min_value=1,
        max_value=120,
        value=15,
        step=1,
        help="当 LLM URL 无法访问或响应过慢时，超过该时间将自动回退到纯工程化回答。",
    )
    selected_mode = (
        AnswerMode.LLM_ENHANCED if llm_url else AnswerMode.DETERMINISTIC
    )
    st.sidebar.caption(
        f"当前回答模式：`{selected_mode.value}`"
    )

    st.sidebar.divider()
    st.sidebar.markdown("### 示例问题")
    for question in SAMPLE_QUESTIONS:
        if st.sidebar.button(question, use_container_width=True):
            st.session_state["question_input"] = question

    return (
        str(data_path),
        show_debug,
        llm_url,
        llm_model,
        llm_api_key,
        float(llm_timeout),
        selected_mode,
    )


def render_result(answer_result, show_debug: bool) -> None:
    st.subheader("回答")
    st.caption(f"实际回答模式：`{answer_result.mode.value}`")
    st.write(answer_result.answer)

    st.subheader("引用证据")
    if not answer_result.citations:
        st.info("当前没有可展示的引用证据。")
    else:
        for idx, citation in enumerate(answer_result.citations, start=1):
            title = f"{idx}. {citation['year']} - {citation['section_title']}"
            with st.expander(title, expanded=(idx == 1)):
                meta = {
                    "score": citation.get("score"),
                    "source": citation.get("source"),
                    "subquery_name": citation.get("subquery_name"),
                }
                st.caption(json.dumps(meta, ensure_ascii=False))
                st.write(citation.get("snippet", ""))

    if show_debug:
        st.subheader("调试信息")
        st.json(answer_result.debug_info)


def main() -> None:
    st.set_page_config(
        page_title="AAPL 10-K 智能问答",
        page_icon=":bar_chart:",
        layout="wide",
    )
    st.title("AAPL 10-K 智能问答系统")
    st.caption("默认使用纯工程化回答模式，支持财务数值、趋势、风险、业务与 MD&A 问题。")

    (
        data_path,
        show_debug,
        llm_url,
        llm_model,
        llm_api_key,
        llm_timeout,
        selected_mode,
    ) = render_sidebar()

    try:
        engine = build_engine(
            llm_base_url=llm_url or None,
            llm_model=llm_model or None,
            llm_api_key=llm_api_key or None,
            llm_timeout=llm_timeout,
        )
    except Exception as exc:
        st.error(f"初始化 QAEngine 失败：{exc}")
        st.stop()

    question = st.text_area(
        "请输入问题",
        height=100,
        placeholder="例如：2025年净利润是多少？",
        key="question_input",
    )

    ask_clicked = st.button("开始提问", type="primary", use_container_width=True)

    if ask_clicked:
        cleaned = question.strip()
        if not cleaned:
            st.warning("请输入问题后再开始提问。")
            st.stop()

        with st.spinner("正在检索证据并生成回答..."):
            try:
                result = engine.ask(cleaned, answer_mode=selected_mode)
            except Exception as exc:
                st.error(f"问答执行失败：{exc}")
                st.stop()

        st.success(f"当前数据源：`{data_path}`")
        render_result(result, show_debug=show_debug)


if __name__ == "__main__":
    main()
