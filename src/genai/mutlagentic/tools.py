# src/genai/mutlagentic/tools.py

"""
Defines the tools available to the agent.
- document_tool: A "Smart" RAG tool that finds companies from the query.
- web_search_tool: Tavily for live web search.
- calculator_tool: Safe math evaluation.
"""

import os
import math
import requests
from typing import List, Optional
from dotenv import load_dotenv
from langchain_core.tools import tool
from tavily import TavilyClient

# --- Import from our custom modules ---
from ..llm import query_ollama_rag
from ..retrivel.pince_ret import get_all_namespaces

# ---------------------------------------------------------------
# Initialize Tools
# ---------------------------------------------------------------
load_dotenv()
TAVILY_KEY = os.getenv("TAVILY_API_KEY")
tavily = TavilyClient(api_key=TAVILY_KEY)

# ---------------------------------------------------------------
# Tool Definitions
# ---------------------------------------------------------------

@tool
def calculator_tool(expression: str) -> str:
    """Safely evaluate mathematical or financial expressions."""
    allowed = {k: v for k, v in math.__dict__.items() if not k.startswith("__")}
    try:
        result = eval(expression, {"__builtins__": {}}, allowed)
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {e}"


@tool
def web_search_tool(query: str) -> str:
    """Perform a live web search using Tavily."""
    try:
        results = tavily.search(query=query, max_results=3)
        if not results.get("results"):
            return "No relevant web results found."
        snippets = "\n\n".join([r["content"] for r in results["results"]])
        return f"Web Results:\n{snippets}"
    except Exception as e:
        return f"Web Search Error: {e}"


# --- 🚀 HERE IS THE NEW, SMARTER DOCUMENT TOOL ---
@tool
def document_tool(query: str, company_names: Optional[List[str]] = None) -> str:
    """
    Queries company 10-K reports. This is the primary tool for all financial,
    risk, and business segment questions.

    Args:
        query (str): The user's full, original query.
        company_names (Optional[List[str]]): An optional list of specific
            company names (e.g., ["Amazon", "Microsoft"]).
            If this is not provided, the tool will find matching
            companies from the query string.
    """

    print(f"Document Tool called with query: '{query}'")
    if company_names:
        print(f"Explicit company namespaces provided: {company_names}")
    else:
        print("No explicit company names. Attempting to match from query...")

    try:
        all_available_namespaces = get_all_namespaces()
        if not all_available_namespaces:
            return "Error: Could not retrieve any namespaces from Pinecone."
    except Exception as e:
        return f"Error fetching namespaces: {e}"

    # --- Namespace Logic ---
    validated_namespaces = []
    invalid_names = []

    if company_names:
        # --- SCENARIO 1: EXPLICIT MODE (List is provided, e.g., from UI) ---
        for name in company_names:
            normalized_name = name.lower().strip().replace(" ", "_")
            found_match = False
            for ns in all_available_namespaces:
                if normalized_name in ns:
                    if ns not in validated_namespaces:
                        validated_namespaces.append(ns)
                    found_match = True
            if not found_match:
                invalid_names.append(name)
    else:
        # --- SCENARIO 2: IMPLICIT MODE (List is NOT provided) ---
        # We "smartly" guess from the query string.
        query_lower = query.lower()
        for ns in all_available_namespaces:
            # 'amazon_namespace' -> 'amazon'
            simple_ns_name = ns.split('_')[0].lower()
            if simple_ns_name in query_lower:
                if ns not in validated_namespaces:
                    validated_namespaces.append(ns)

    if not validated_namespaces:
        error_msg = f"Error: No valid company namespaces found for the query."
        if invalid_names:
            error_msg += f" Invalid names: {', '.join(invalid_names)}."
        error_msg += f"\nAvailable namespaces are: {', '.join(all_available_namespaces)}"
        return error_msg
    # --- End of Namespace Logic ---

    # --- RAG Loop for each *matched* namespace ---
    all_summaries = [
        f"Info: Successfully matched query to namespaces: {', '.join(validated_namespaces)}"
    ]
    if invalid_names:
        all_summaries.append(f"Info: Skipped invalid names: {', '.join(invalid_names)}")

    for ns in validated_namespaces:
        # We pass the *original query* to RAG, not a generic one
        print(f"Querying namespace: {ns} for query: '{query}'")
        try:
            summary = query_ollama_rag(query, ns)
            all_summaries.append(f"--- Summary for {ns.upper()} ---\n{summary}")
        except Exception as e:
            all_summaries.append(f"Error processing namespace {ns}: {e}")

    return "\n\n".join(all_summaries)

# --- 🚀 END OF NEW TOOL ---
