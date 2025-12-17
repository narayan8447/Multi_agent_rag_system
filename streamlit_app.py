"""
Streamlit UI for Multi-Agentic RAG System
Integrates with LangGraph agent for intelligent query processing with PDF citations.
"""

import streamlit as st
import time
import logging
from typing import Optional, List
from pathlib import Path
import sys
import os

# --- CRITICAL FIX: Add current directory to path ---
# This ensures Python can find 'src' regardless of how you run the command
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
# ---------------------------------------------------

from ui_utils import (
    extract_citations_from_response,
    get_pdf_path_from_namespace,
    get_all_pdfs_in_namespace,
    get_all_namespaces,
    validate_pdf_access,
    filter_valid_page_numbers,
)


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Multi-Agent RAG System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for better layout and animations
st.markdown("""
<style>
    /* Main layout adjustments */
    .main {
        padding-top: 2rem;
    }
    
    /* Chat message styling */
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        display: flex;
        gap: 1rem;
    }
    
    .chat-message.user {
        background-color: #e3f2fd;
        justify-content: flex-end;
    }
    
    .chat-message.assistant {
        background-color: #f5f5f5;
    }
    
    .chat-message-content {
        max-width: 80%;
    }
    
    /* Loading animation */
    .loading-animation {
        display: inline-block;
        animation: pulse 1.5s ease-in-out infinite;
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }
    
    /* PDF viewer styling */
    .pdf-page-container {
        border: 1px solid #ddd;
        border-radius: 0.5rem;
        padding: 1rem;
        margin-bottom: 1rem;
        background-color: #fafafa;
    }
    
    .pdf-page-header {
        font-weight: bold;
        color: #1976d2;
        margin-bottom: 0.5rem;
    }
    
    /* Input area styling */
    .input-area {
        position: fixed;
        bottom: 0;
        left: 0;
        right: 0;
        background-color: white;
        border-top: 1px solid #ddd;
        padding: 1rem;
        z-index: 100;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "selected_namespace" not in st.session_state:
    st.session_state.selected_namespace = None

if "current_pdf_path" not in st.session_state:
    st.session_state.current_pdf_path = None

if "loading_status" not in st.session_state:
    st.session_state.loading_status = None

if "cited_pages" not in st.session_state:
    st.session_state.cited_pages = []


# ============================================================================
# SIDEBAR: NAMESPACE SELECTION
# ============================================================================

def render_sidebar():
    """Render the left sidebar with namespace selection."""
    st.sidebar.title("🗂️ Configuration")
    
    # Get available namespaces
    namespaces = get_all_namespaces()
    
    if not namespaces:
        st.sidebar.warning("⚠️ No namespaces found. Please check your PDF directory structure.")
        return None
    
    # Add "None" option for web-only queries
    namespace_options = ["-- None (Web Search Only) --"] + namespaces
    
    # Determine current index
    if st.session_state.selected_namespace is None:
        current_index = 0
    elif st.session_state.selected_namespace in namespaces:
        current_index = namespaces.index(st.session_state.selected_namespace) + 1
    else:
        current_index = 0
    
    # Namespace selector
    selected_option = st.sidebar.selectbox(
        "Select Namespace",
        options=namespace_options,
        index=current_index,
        help="Choose the knowledge base (organization) to query against, or 'None' for web search only"
    )
    
    # Convert selection to actual namespace (None if first option)
    selected_ns = None if selected_option == "-- None (Web Search Only) --" else selected_option
    
    # Update session state if namespace changed
    if selected_ns != st.session_state.selected_namespace:
        st.session_state.selected_namespace = selected_ns
        st.session_state.current_pdf_path = get_pdf_path_from_namespace(selected_ns) if selected_ns else None
        st.session_state.chat_history = []  # Clear chat history on namespace change
        st.rerun()
    
    # Display namespace info
    st.sidebar.divider()
    st.sidebar.subheader("📊 Namespace Info")
    
    if st.session_state.selected_namespace:
        # Get all PDFs in this namespace
        all_pdfs = get_all_pdfs_in_namespace(st.session_state.selected_namespace)
        st.sidebar.info(f"**PDFs**: {len(all_pdfs)} files")
        
        # Show list of PDFs
        with st.sidebar.expander("📁 View PDF List", expanded=False):
            for pdf in all_pdfs:
                st.caption(f"• {pdf.name}")
        
        # Show page count for current PDF
        if st.session_state.current_pdf_path:
            try:
                import PyPDF2
                with open(st.session_state.current_pdf_path, 'rb') as f:
                    reader = PyPDF2.PdfReader(f)
                    page_count = len(reader.pages)
                    st.sidebar.info(f"**Pages** (first PDF): {page_count}")
            except Exception as e:
                logger.warning(f"Could not read PDF page count: {e}")
    else:
        st.sidebar.info("🌐 **Mode**: Web Search Only")
        st.sidebar.caption("No PDF documents selected. The agent will use web search.")
    
    # Chat history info
    st.sidebar.divider()
    st.sidebar.subheader("💬 Chat History")
    st.sidebar.info(f"**Messages**: {len(st.session_state.chat_history)}")
    
    if st.sidebar.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.cited_pages = []
        st.rerun()
    
    return selected_ns


# ============================================================================
# MAIN CHAT INTERFACE
# ============================================================================

def render_chat_messages():
    """Render the chat message history."""
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Display cited pages if this is an assistant message with citations
            if message["role"] == "assistant" and "cited_pages" in message:
                if message["cited_pages"]:
                    st.divider()
                    st.caption(f"📄 **Sources**: Pages {', '.join(map(str, message['cited_pages']))}")


def get_loading_animation_text(step: int) -> str:
    """Generate animated loading text based on step."""
    animations = [
        "🤔 Thinking...",
        "🔍 Searching knowledge base...",
        "📊 Analyzing data...",
        "🌐 Searching the web...",
        "⚙️ Processing results...",
        "✨ Generating response...",
    ]
    return animations[step % len(animations)]


def get_agent_response(query: str, namespace: Optional[str], status_placeholder) -> tuple[str, List[int]]:
    """
    Streams the agent's execution step-by-step to update the UI in real-time.
    """
    try:
        from src.genai.mutlagentic.graph import app as agent_app
        from langchain_core.messages import HumanMessage
        import datetime
        
        # 1. Construct the query
        if namespace:
            company_hint = namespace.split()[0] if namespace else ""
            modified_query = (
                f"{query}\n\n"
                f"[System Note: NAMESPACE SELECTED = '{namespace}'. "
                f"MANDATORY: You MUST use document_tool with company_names=['{company_hint}'] ONLY. "
                f"Do NOT use web_search_tool.]"
            )
        else:
            modified_query = (
                f"{query}\n\n"
                f"[System Note: NO NAMESPACE SELECTED. "
                f"Do NOT use document_tool. Use web_search_tool or calculator_tool only.]"
            )
        
        # 2. Prepare inputs
        graph_input = {
            "messages": [HumanMessage(content=modified_query)],
            "current_date": datetime.datetime.now().strftime("%Y-%m-%d"),
        }
        
        final_content = ""
        
        # 3. STREAM the graph instead of invoking it
        # This loop runs every time the agent does something (thinks, calls tool, gets result)
        for event in agent_app.stream(graph_input):
            
            # --- Event: Agent Decides what to do ---
            if "agent" in event:
                message = event["agent"]["messages"][-1]
                if message.tool_calls:
                    tool_name = message.tool_calls[0]["name"]
                    tool_args = message.tool_calls[0]["args"]
                    
                    # Update the UI Status!
                    if tool_name == "document_tool":
                        q = tool_args.get('query', 'documents')
                        status_placeholder.markdown(f"**🛠️ ACTIVATED:** `document_tool`\n\nScanning internal PDFs for: *'{q}'*...")
                    elif tool_name == "web_search_tool":
                        q = tool_args.get('query', 'web')
                        status_placeholder.markdown(f"**🌐 ACTIVATED:** `web_search_tool`\n\nSearching the live internet for: *'{q}'*...")
                    elif tool_name == "calculator_tool":
                        status_placeholder.markdown(f"**🧮 ACTIVATED:** `calculator_tool`\n\nPerforming calculations...")
                else:
                    # No tools called -> This is the final answer
                    final_content = message.content
            
            # --- Event: Tool Finished Execution ---
            elif "action" in event:
                # The tool just finished.
                status_placeholder.markdown("✅ **Data Received.** Analyzing results and formulating answer...")

        # 4. Cleanup and Return
        import re
        final_content = re.sub(r'\[\d+†source\]', '', final_content)
        final_content = re.sub(r'【[^】]+】', '', final_content)
        final_content = re.sub(r'\*\*([^*]+)\*\*', r'\1', final_content)
        final_content = re.sub(r'\s+', ' ', final_content).strip()
        final_content = final_content.replace(' ## ', '\n\n## ')
        final_content = final_content.replace(' - ', '\n- ')
        
        return final_content, []
    
    except Exception as e:
        logger.error(f"Error getting agent response: {e}")
        return f"Error processing query: {str(e)}", []


# In streamlit_app.py

def process_user_query(user_input: str):
    if not user_input.strip():
        return
    
    # 1. Add USER message to history immediately
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        status_placeholder = st.status("🧠 Agent Starting...", expanded=True)
        
        try:
            # 2. Get the response (Streamed)
            agent_response, _ = get_agent_response(
                user_input, 
                st.session_state.selected_namespace, 
                status_placeholder
            )
            
            # 3. Clear the status box
            status_placeholder.empty()
            
        except Exception as e:
            status_placeholder.update(label="❌ Error", state="error")
            agent_response = f"An error occurred: {e}"

        # 4. Clean up the response (Remove ## References)
        cleaned_response, cited_pages = extract_citations_from_response(agent_response)
        
        # 5. Display the response UI immediately
        response_placeholder.markdown(cleaned_response)
        if st.session_state.current_pdf_path:
            cited_pages = filter_valid_page_numbers(cited_pages, st.session_state.current_pdf_path)
            if cited_pages:
                st.divider()
                st.caption(f"📄 **Sources**: Pages {', '.join(map(str, cited_pages))}")

        # 6. SAVE TO HISTORY (CRITICAL STEP - Must happen before Rerun)
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": cleaned_response,
            "cited_pages": cited_pages,
        })
        st.session_state.cited_pages = cited_pages

        # 7. NOW check if we need to switch PDF and Rerun
        if st.session_state.selected_namespace:
            from ui_utils import get_pdf_from_response_match
            better_pdf = get_pdf_from_response_match(agent_response, st.session_state.selected_namespace)
            
            # Only rerun if the PDF is actually different
            if better_pdf and better_pdf != st.session_state.current_pdf_path:
                st.session_state.current_pdf_path = better_pdf
                st.rerun()

# ============================================================================
# RIGHT PANEL: PDF VIEWER
# ============================================================================

def render_pdf_viewer():
    """Render the right panel with PDF page viewer."""
    st.subheader("📄 Source Documents")
    
    if not st.session_state.current_pdf_path:
        st.info("Select a namespace to view source documents.")
        return
    
    if not validate_pdf_access(st.session_state.current_pdf_path):
        st.error(f"Cannot access PDF: {st.session_state.current_pdf_path}")
        return
    
    # Display PDF info
    st.info(f"**PDF**: {st.session_state.current_pdf_path.name}")
    
    # Display cited pages
    if st.session_state.cited_pages:
        st.success(f"**Cited Pages**: {', '.join(map(str, st.session_state.cited_pages))}")
        
        # Check if Poppler is available for PDF rendering
        poppler_available = False
        try:
            from pdf2image import convert_from_path
            from pdf2image.exceptions import PDFInfoNotInstalledError
            # Test if poppler is installed
            try:
                convert_from_path(str(st.session_state.current_pdf_path), first_page=1, last_page=1, dpi=50)
                poppler_available = True
            except PDFInfoNotInstalledError:
                poppler_available = False
            except Exception:
                poppler_available = False
        except ImportError:
            poppler_available = False
        
        if poppler_available:
            with st.expander("📖 View Cited Pages", expanded=True):
                for page_num in st.session_state.cited_pages:
                    try:
                        images = convert_from_path(
                            str(st.session_state.current_pdf_path),
                            first_page=page_num,
                            last_page=page_num,
                            dpi=150
                        )
                        if images:
                            st.markdown(f"**Page {page_num}**")
                            st.image(images[0], use_container_width=True)
                            st.divider()
                    except Exception as e:
                        st.warning(f"Could not render page {page_num}")
        else:
            # Fallback: Show PDF download link and page info
            st.info("📥 **PDF page preview unavailable** - Poppler is not installed.")
            st.caption("To enable page previews, install Poppler: https://github.com/osser/poppler-utils/releases")
            
            with st.expander("📖 Cited Page Numbers", expanded=True):
                for page_num in st.session_state.cited_pages:
                    st.markdown(f"- **Page {page_num}**")
            
            # Provide download button for the PDF
            try:
                with open(st.session_state.current_pdf_path, "rb") as pdf_file:
                    st.download_button(
                        label="📥 Download PDF to view cited pages",
                        data=pdf_file.read(),
                        file_name=st.session_state.current_pdf_path.name,
                        mime="application/pdf",
                    )
            except Exception as e:
                logger.warning(f"Could not create download button: {e}")
    
    else:
        st.info("No pages cited yet. Ask a question to see relevant source pages.")


# ============================================================================
# MAIN APPLICATION LAYOUT
# ============================================================================

def main():
    """Main application entry point."""
    
    # Header
    st.title("🤖 Multi-Agent RAG System")
    st.markdown("*Intelligent document analysis with source attribution*")
    
    # Render sidebar
    selected_namespace = render_sidebar()
    
    # Main layout: 2 columns (chat + pdf viewer)
    col1, col2 = st.columns([2, 1], gap="medium")
    
    with col1:
        st.subheader("💬 Chat")
        
        # Display chat messages
        render_chat_messages()
        
        # Add some space for the input area
        st.markdown("<br>" * 3, unsafe_allow_html=True)
    
    with col2:
        # PDF viewer
        render_pdf_viewer()
    
    # Input area (fixed at bottom)
    st.divider()
    
    # Chat input
    user_input = st.chat_input(
        "Ask a question about the selected document...",
        key="chat_input",
    )
    
    if user_input:
        process_user_query(user_input)
        st.rerun()


if __name__ == "__main__":
    main()
