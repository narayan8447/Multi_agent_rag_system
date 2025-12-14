# app.py
"""
Robust Streamlit UI for Multi-Agent RAG.
Features:
- Sidebar Namespace Selection
- Persistent Chat History
- Error-Resilient Imports
"""

import sys
import os
import datetime
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage

# ======================================================
# 1. Configuration & Setup
# ======================================================
st.set_page_config(
    page_title="Multi-Agent RAG System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load environment variables
load_dotenv()

# Add src to path if needed
sys.path.append(os.path.abspath("src"))

# ======================================================
# 2. Robust Imports
# ======================================================
# We wrap imports in try-except to prevent the entire app from crashing
# and to give the user helpful feedback on what's missing.

try:
    # Corrected import path based on previous fixes
    from src.genai.retrivel.pince_ret import get_all_namespaces
except ImportError as e:
    st.error(f"❌ Critical Import Error: Could not import `get_all_namespaces`. Details: {e}")
    st.stop()

try:
    from src.genai.mutlagentic.graph import app as agent_app
except ImportError as e:
    st.error(f"❌ Critical Import Error: Could not import agent `app`. Details: {e}")
    st.stop()


# ======================================================
# 3. Session State Management
# ======================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

# Initialize the multiselect widget's key in session state
# This key "ns_picker" is what the multiselect widget will use directly
if "ns_picker" not in st.session_state:
    st.session_state.ns_picker = []

# ======================================================
# 4. Sidebar: Controls & Settings
# ======================================================
with st.sidebar:
    st.title("⚙️ Configuration")
    
    st.subheader("Namespace Selection")
    
    # Fetch namespaces safely
    try:
        all_namespaces = get_all_namespaces()
    except Exception as e:
        st.error(f"Failed to fetch namespaces: {e}")
        all_namespaces = []

    if all_namespaces:
        # ---------- SELECT ALL / CLEAR ALL BUTTONS ----------
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("✅ Select All", use_container_width=True):
                # Directly modify the widget's session state key
                st.session_state.ns_picker = all_namespaces.copy()
                st.rerun()
        
        with col2:
            if st.button("❌ Clear All", use_container_width=True):
                # Directly modify the widget's session state key
                st.session_state.ns_picker = []
                st.rerun()
        
        # ---------- MULTISELECT WIDGET ----------
        # Using ONLY 'key' parameter - Streamlit manages state in st.session_state.ns_picker
        # DO NOT use 'default' with 'key' - they conflict!
        # The widget reads from and writes to st.session_state.ns_picker automatically
        st.multiselect(
            "Choose specific namespaces:",
            options=all_namespaces,
            key="ns_picker"
        )
        
        # Get the current selection from session state (this is what the widget uses)
        selected = st.session_state.ns_picker
        
        # Keep backwards compatibility with selected_namespaces for the agent
        st.session_state.selected_namespaces = list(selected) if selected else []
        
        # ---------- STATUS DISPLAY ----------
        if not selected:
            st.info("ℹ️ No namespaces selected. The agent will attempt to auto-detect them from your query.")
        else:
            st.success(f"✅ {len(selected)} namespaces active.")
            
    else:
        st.warning("⚠️ No namespaces found in the index.")

    st.divider()
    
    # Clear Chat Button
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ======================================================
# 5. Main Chat Interface
# ======================================================
st.title("🤖 Multi-Agent RAG System")

# Display Chat History
for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            # Split content and references if possible
            content = msg.content
            if "## References" in content:
                main_text, refs = content.split("## References", 1)
                st.markdown(main_text)
                with st.expander("📚 References & Sources"):
                    st.markdown(refs)
            else:
                st.markdown(content)

# Chat Input
if prompt := st.chat_input("Ask a question about the documents..."):
    # 1. Display User Message
    st.session_state.messages.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Prepare Agent Input
    graph_input = {
        "messages": st.session_state.messages,
        "current_date": datetime.datetime.now().strftime("%Y-%m-%d"),
    }

    # Inject namespaces if selected
    if st.session_state.selected_namespaces:
        # We append a system-like note to the last user message to guide the agent
        # without altering the visible chat history too much.
        # Alternatively, we can just rely on the agent's internal logic if it checks context.
        # For now, let's append it to the query text sent to the graph, but not the display.
        
        # NOTE: To keep it simple and stateless for the graph, we modify the last message content *in the input payload only*
        # or we can trust the agent tool to look at a separate config if we passed it.
        # Since the graph expects "messages", let's modify the last message in the payload.
        
        last_msg = graph_input["messages"][-1]
        modified_content = (
            f"{last_msg.content}\n\n"
            f"[System Note: The user has explicitly selected the following namespaces: "
            f"{', '.join(st.session_state.selected_namespaces)}. "
            f"Please prioritize searching within these.]"
        )
        # Create a temporary list for execution so we don't mutate the UI state
        execution_messages = list(st.session_state.messages)[:-1] + [HumanMessage(content=modified_content)]
        graph_input["messages"] = execution_messages

    # 3. Run Agent
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = agent_app.invoke(graph_input)
                final_msg = response["messages"][-1]
                final_content = final_msg.content
                
                # Display Result
                if "## References" in final_content:
                    main_text, refs = final_content.split("## References", 1)
                    st.markdown(main_text)
                    with st.expander("📚 References & Sources"):
                        st.markdown(refs)
                else:
                    st.markdown(final_content)
                
                # Save to History
                st.session_state.messages.append(AIMessage(content=final_content))
                
            except Exception as e:
                st.error(f"❌ An error occurred during execution: {e}")
