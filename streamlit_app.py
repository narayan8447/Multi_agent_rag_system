"""Streamlit entry point for the Multi-Agent RAG application."""

from __future__ import annotations

import datetime as dt
import logging
import os
import re
import sys
from pathlib import Path
from typing import Optional

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from ui_utils import (
    extract_citations_from_response,
    filter_valid_page_numbers,
    get_all_namespaces,
    get_all_pdfs_in_namespace,
    get_pdf_from_response_match,
    get_pdf_path_from_namespace,
    validate_pdf_access,
)

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

load_dotenv()
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Multi-Agent RAG System",
    page_icon=":material/smart_toy:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def init_session_state() -> None:
    defaults = {
        "chat_history": [],
        "selected_namespace": None,
        "current_pdf_path": None,
        "cited_pages": [],
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def get_missing_settings() -> list[str]:
    required = ["GROQ_API_KEY", "PINECONE_API_KEY", "PINECONE_INDEX_NAME"]
    return [name for name in required if not os.getenv(name)]


def render_sidebar() -> None:
    st.sidebar.title("Configuration")

    missing = get_missing_settings()
    if missing:
        st.sidebar.warning(
            "Missing required settings: "
            + ", ".join(missing)
            + ". Add them to .env locally or Streamlit secrets in deployment."
        )
    elif not os.getenv("TAVILY_API_KEY"):
        st.sidebar.info("TAVILY_API_KEY is not set, so web search will be unavailable.")

    namespaces = get_all_namespaces()
    namespace_options = ["Web search only"] + namespaces

    current_index = 0
    if st.session_state.selected_namespace in namespaces:
        current_index = namespaces.index(st.session_state.selected_namespace) + 1

    selected_label = st.sidebar.selectbox(
        "Document namespace",
        namespace_options,
        index=current_index,
        help="Choose a local document folder, or use web search only.",
    )
    selected_namespace = None if selected_label == "Web search only" else selected_label

    if selected_namespace != st.session_state.selected_namespace:
        st.session_state.selected_namespace = selected_namespace
        st.session_state.current_pdf_path = (
            get_pdf_path_from_namespace(selected_namespace) if selected_namespace else None
        )
        st.session_state.cited_pages = []
        st.session_state.chat_history = []
        st.rerun()

    st.sidebar.divider()
    st.sidebar.subheader("Source documents")
    if selected_namespace:
        pdfs = get_all_pdfs_in_namespace(selected_namespace)
        st.sidebar.caption(f"{len(pdfs)} PDF file(s) found locally.")
        with st.sidebar.expander("PDF files", expanded=False):
            for pdf in pdfs:
                st.write(pdf.name)
    else:
        st.sidebar.caption("No local PDF namespace selected.")

    st.sidebar.divider()
    st.sidebar.caption(f"{len(st.session_state.chat_history)} chat message(s)")
    if st.sidebar.button("Clear chat", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.cited_pages = []
        st.rerun()


def clean_agent_response(content: str) -> str:
    content = re.sub(r"\[\d+\s*source\]", "", content)
    content = re.sub(r"【[^】]+】", "", content)
    content = re.sub(r"\*\*([^*]+)\*\*", r"\1", content)
    return content.strip()


def build_agent_query(query: str, namespace: Optional[str]) -> str:
    if namespace:
        company_hint = namespace.replace("_", " ").split()[0]
        return (
            f"{query}\n\n"
            f"[System Note: NAMESPACE SELECTED = '{namespace}'. "
            f"Use document_tool with company_names=['{company_hint}']. "
            f"Do not use web_search_tool.]"
        )

    return (
        f"{query}\n\n"
        "[System Note: NO NAMESPACE SELECTED. Do not use document_tool. "
        "Use web_search_tool or calculator_tool only.]"
    )


def get_agent_response(query: str, namespace: Optional[str]) -> str:
    try:
        from src.genai.mutlagentic.graph import app as agent_app
    except Exception as exc:
        raise RuntimeError(f"Could not load the agent graph: {exc}") from exc

    graph_input = {
        "messages": [HumanMessage(content=build_agent_query(query, namespace))],
        "current_date": dt.datetime.now().strftime("%Y-%m-%d"),
    }

    final_content = ""
    for event in agent_app.stream(graph_input):
        if "agent" in event:
            message = event["agent"]["messages"][-1]
            if getattr(message, "tool_calls", None):
                tool_name = message.tool_calls[0]["name"]
                st.session_state["active_tool"] = tool_name
            else:
                final_content = message.content

    return clean_agent_response(final_content or "No response was returned by the agent.")


def render_chat_history() -> None:
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            cited_pages = message.get("cited_pages", [])
            if cited_pages:
                st.caption("Sources: pages " + ", ".join(map(str, cited_pages)))


def render_pdf_viewer() -> None:
    st.subheader("Source document")
    pdf_path = st.session_state.current_pdf_path

    if not pdf_path:
        st.info("Select a document namespace to view local source PDFs.")
        return

    if not validate_pdf_access(pdf_path):
        st.error(f"Cannot access PDF: {pdf_path}")
        return

    st.write(f"Current PDF: {pdf_path.name}")

    cited_pages = st.session_state.cited_pages
    if cited_pages:
        st.success("Cited pages: " + ", ".join(map(str, cited_pages)))
    else:
        st.info("Ask a document question to see cited pages.")

    with open(pdf_path, "rb") as pdf_file:
        st.download_button(
            "Download PDF",
            data=pdf_file.read(),
            file_name=pdf_path.name,
            mime="application/pdf",
            use_container_width=True,
        )


def process_user_query(prompt: str) -> None:
    st.session_state.chat_history.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.status("Running agent...", expanded=True) as status:
            try:
                response = get_agent_response(prompt, st.session_state.selected_namespace)
                status.update(label="Agent finished", state="complete", expanded=False)
            except Exception as exc:
                logger.exception("Agent execution failed")
                status.update(label="Agent failed", state="error", expanded=True)
                response = f"Error: {exc}"

        cleaned_response, cited_pages = extract_citations_from_response(response)
        if st.session_state.current_pdf_path:
            cited_pages = filter_valid_page_numbers(cited_pages, st.session_state.current_pdf_path)

        st.markdown(cleaned_response)
        if cited_pages:
            st.caption("Sources: pages " + ", ".join(map(str, cited_pages)))

    st.session_state.chat_history.append(
        {"role": "assistant", "content": cleaned_response, "cited_pages": cited_pages}
    )
    st.session_state.cited_pages = cited_pages

    if st.session_state.selected_namespace:
        better_pdf = get_pdf_from_response_match(response, st.session_state.selected_namespace)
        if better_pdf and better_pdf != st.session_state.current_pdf_path:
            st.session_state.current_pdf_path = better_pdf


def main() -> None:
    init_session_state()
    render_sidebar()

    st.title("Multi-Agent RAG System")
    st.caption("Ask questions over annual reports or use web search when no namespace is selected.")

    chat_col, source_col = st.columns([2, 1], gap="large")
    with chat_col:
        render_chat_history()
        prompt = st.chat_input("Ask a question...")
    with source_col:
        render_pdf_viewer()

    if prompt:
        process_user_query(prompt)
        st.rerun()


if __name__ == "__main__":
    main()
