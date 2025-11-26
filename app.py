# app.py
"""
Fully stable Streamlit UI for Multi-Agent RAG with
persistent namespace selection and real-time references.
"""

import sys
import os
import datetime
import streamlit as st
from dotenv import load_dotenv

# Disable TF spam
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Import agent
sys.path.append(os.path.abspath("src"))
from src.genai.mutlagentic.graph import app
from src.genai.retrivel.pince_ret import get_all_namespaces
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()

# ======================================================
# Utility: Extract References
# ======================================================
def extract_references(text):
    if "## References" not in text:
        return text, "## References\n- None"

    content, rest = text.split("## References", 1)
    refs = ["- " + line.strip(" -") for line in rest.split("\n") if line.strip()]
    return content.strip(), "## References\n" + "\n".join(refs)


# ======================================================
# Streamlit Setup
# ======================================================
st.set_page_config(page_title="Multi Agent System", layout="wide")
st.title("Multi Agent System")

# ======================================================
# Session State Initialization
# ======================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "references" not in st.session_state:
    st.session_state.references = "## References\n- None"

if "selected_namespaces" not in st.session_state:
    st.session_state.selected_namespaces = []

if "select_all_state" not in st.session_state:
    st.session_state.select_all_state = False


def clear_chat():
    st.session_state.messages = []
    st.session_state.references = "## References\n- None"
    st.session_state.selected_namespaces = []
    st.session_state.select_all_state = False


# ======================================================
# Layout
# ======================================================
col1, col2, col3 = st.columns([0.22, 0.56, 0.22])

# ======================================================
# LEFT COLUMN — NAMESPACE SELECTOR
# ======================================================
with col1:
    st.header("Namespaces")

    try:
        all_ns = get_all_namespaces()
    except:
        all_ns = []

    # -------------------------------
    # Select-All Toggle
    # -------------------------------
    select_all = st.checkbox(
        "Select All",
        value=st.session_state.select_all_state,
        key="ns_select_all_toggle"
    )

    # -------------------------------
    # HARD SYNC LOGIC (IMPORTANT)
    # -------------------------------
    if select_all:
        # Only update if changed
        if not st.session_state.select_all_state:
            st.session_state.selected_namespaces = all_ns.copy()
        st.session_state.select_all_state = True
    else:
        # Only update the state when user unchecks
        if st.session_state.select_all_state:
            # Do not clear selection here
            pass
        st.session_state.select_all_state = False

    # -------------------------------
    # MULTISELECT (UI VALUE ONLY)
    # -------------------------------
    ui_select = st.multiselect(
        "Select Namespaces:",
        options=all_ns,
        default=st.session_state.selected_namespaces,
        key="ns_multiselect_ui",
    )

    # -------------------------------
    # FINAL HARD-SYNC BACK TO STATE
    # -------------------------------
    if not select_all:  
        # Sync only when select-all is off
        st.session_state.selected_namespaces = ui_select.copy()

    # Enforce UI to match state always
    if set(ui_select) != set(st.session_state.selected_namespaces):
        st.session_state.ns_multiselect_ui = st.session_state.selected_namespaces

    st.info(
        "If namespaces are selected, the agent ONLY searches those.\n"
        "If none selected, agent auto-detects from query."
    )


# ======================================================
# RIGHT COLUMN — REFERENCES
# ======================================================
with col3:
    st.header("References")
    with st.container(height=600):
        st.markdown(st.session_state.references)


# ======================================================
# CENTER COLUMN — CHAT
# ======================================================
with col2:

    # Clear button
    _, btn = st.columns([0.8, 0.2])
    with btn:
        st.button("Clear Chat", on_click=clear_chat)

    # Chat display
    chat_box = st.container(height=600)
    with chat_box:
        for msg in st.session_state.messages:
            if isinstance(msg, HumanMessage):
                with st.chat_message("human"):
                    st.write(msg.content)
            else:
                content, _ = extract_references(msg.content)
                with st.chat_message("ai"):
                    st.markdown(content)

    # Chat input
    user_query = st.chat_input("Type your question...")

    if user_query:
        st.session_state.messages.append(HumanMessage(content=user_query))

        graph_input = {
            "messages": st.session_state.messages,
            "current_date": datetime.datetime.now().strftime("%Y-%m-%d"),
            "loop_count": 0,
            "max_loop_steps": 4,
        }

        # Inject namespaces
        if st.session_state.selected_namespaces:
            modified_query = (
                f"User query: {user_query}\n"
                f"User-selected namespaces: {st.session_state.selected_namespaces}"
            )
            graph_input["messages"][-1] = HumanMessage(content=modified_query)

        # Run agent
        with st.chat_message("ai"):
            with st.spinner("Thinking..."):
                try:
                    out = app.invoke(graph_input)
                    final = out["messages"][-1].content
                except Exception as e:
                    final = f"Agent Error: {e}"

                content, refs = extract_references(final)
                st.markdown(content)

                st.session_state.messages.append(AIMessage(content=final))
                st.session_state.references = refs

        st.rerun()
