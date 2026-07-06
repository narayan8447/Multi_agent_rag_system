"""LLM helpers for the multi-agent RAG system.

The module keeps external clients lazy so the Streamlit UI can start even when
API keys or model downloads are not available yet.
"""

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from sentence_transformers import CrossEncoder

from .retrivel.pince_ret import query_pinecone

load_dotenv()

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
RERANKER_MODEL_NAME = os.getenv("RERANKER_MODEL_NAME", "BAAI/bge-reranker-large")


def get_groq_llm(model_name: str | None = None, temperature: float = 0) -> ChatGroq:
    """Create a Groq chat model using environment configuration."""
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("Missing GROQ_API_KEY. Add it to .env or Streamlit secrets.")

    return ChatGroq(
        model=model_name or GROQ_MODEL,
        api_key=groq_api_key,
        temperature=temperature,
        timeout=120,
        max_retries=2,
    )


def get_agent_brain(model_name: str | None = None) -> ChatGroq:
    """Return the LLM used by the LangGraph agent."""
    return get_groq_llm(
        model_name=model_name or os.getenv("AGENT_BRAIN_MODEL", GROQ_MODEL),
        temperature=0,
    )


def get_summarizer_llm() -> ChatGroq:
    """Return the LLM used to summarize retrieved document chunks."""
    return get_groq_llm(model_name=os.getenv("SUMMARIZER_MODEL", GROQ_MODEL), temperature=0)


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder | None:
    """Load the cross-encoder reranker only when document RAG is used."""
    try:
        return CrossEncoder(RERANKER_MODEL_NAME)
    except Exception as exc:
        print(f"Error initializing re-ranker model: {exc}")
        return None


def query_ollama_rag(query: str, namespace: str, top_k: int = 3, rerank_top_n: int = 20) -> str:
    """Retrieve, rerank, and summarize relevant chunks using Groq.

    The function name is kept for backward compatibility with older imports.
    """
    reranker = get_reranker()
    if reranker is None:
        return "Error: Re-ranker model is not available. Please check installation."

    results = query_pinecone(query, namespace, top_k=rerank_top_n)
    if not results:
        return "No relevant documents found in Pinecone."

    rerank_pairs = [[query, result["text"]] for result in results]
    scores = reranker.predict(rerank_pairs)
    for index, result in enumerate(results):
        result["rerank_score"] = scores[index]

    reranked_results = sorted(results, key=lambda item: item["rerank_score"], reverse=True)
    final_results = reranked_results[:top_k]

    context = "\n\n".join(
        [
            f"Source: {result['source']}\n"
            f"Page: {result['page']}\n"
            f"Text:\n{result['text']}"
            for result in final_results
        ]
    )

    system_prompt = """You are a financial analysis assistant. Answer only from the provided context.

Instructions:
1. Keep the answer to 3-4 sentences unless a short bullet list is clearer.
2. If the context does not contain the answer, say: "The provided documents do not contain this information."
3. Use plain Markdown headings and bullets when useful.
4. Do not use LaTeX or bold asterisks."""

    user_prompt = f"""Context:
{context}

Question:
{query}

Final answer:"""

    try:
        response = get_summarizer_llm().invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        )
    except Exception as exc:
        return f"Groq API error: {exc}"

    sources_used = {}
    for result in final_results:
        file_name = os.path.basename(result["source"])
        sources_used[f"{file_name} (Page: {result['page']})"] = True

    reference_list = "\n".join([f"- {source}" for source in sources_used])
    return f"{response.content.strip()}\n\n---\n## References\n{reference_list}\n"
