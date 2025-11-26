# src/genai/llm.py

import os
import requests
import os.path
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from sentence_transformers import CrossEncoder
from .retrivel.pince_ret import query_pinecone

load_dotenv()

# ---------------------------------------------------------------
# MODEL DEFINITIONS
# ---------------------------------------------------------------

def get_agent_brain(model_name: str = None):
    """
    Initializes the primary "brain" LLM for agentic reasoning.
    If model_name is None, it loads the default AGENT_BRAIN_MODEL.
    """
    if model_name is None:
        model_name = os.getenv("AGENT_BRAIN_MODEL", "granite4:3b")
    
    OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
    return ChatOllama(model=model_name, base_url=OLLAMA_URL)


def get_summarizer_llm_info():
    """
    Returns the model name and URL for the RAG summarizer.
    """
    model_name = os.getenv("OLLAMA_RAG_MODEL", "llama3.1:8b")
    OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
    api_url = f"{OLLAMA_URL}/api/generate"
    return model_name, api_url


# ---------------------------------------------------------------
# INITIALIZE THE RE-RANKER MODEL
# ---------------------------------------------------------------
RERANKER_MODEL_NAME = 'BAAI/bge-reranker-large'
try:
    reranker = CrossEncoder(RERANKER_MODEL_NAME)
except Exception as e:
    print(f"Error initializing re-ranker model: {e}")
    reranker = None


# ---------------------------------------------------------------
# RAG FUNCTION (with Re-ranking and Citations)
# ---------------------------------------------------------------

def query_ollama_rag(query: str, namespace: str, top_k: int = 3, rerank_top_n: int = 20):
    """
    Retrieve, RE-RANK, and summarize relevant chunks.
    Appends a formatted list of sources to the final answer.
    """
    if reranker is None:
        return "Error: Re-ranker model is not available. Please check installation."

    results = query_pinecone(query, namespace, top_k=rerank_top_n)
    if not results:
        return "No relevant documents found in Pinecone."

    rerank_pairs = [[query, r['text']] for r in results]
    scores = reranker.predict(rerank_pairs)
    for i in range(len(results)):
        results[i]['rerank_score'] = scores[i]
    reranked_results = sorted(results, key=lambda x: x['rerank_score'], reverse=True)
    
    final_results = reranked_results[:top_k]

    context = "\n\n".join([
        f"Source: {r['source']}\nPage: {r['page']}\nText:\n{r['text']}" for r in final_results
    ])

    prompt = f"""
You are a financial analysis assistant. Your role is to provide clear, simple, and well-structured answers based *only* on the provided context.
You must follow the formatting guide exactly.

---
CONTEXT:
{context}

---
QUESTION:
{query}

---
FORMATTING GUIDE:
- Structure: Use markdown headings (e.g., ## Heading) for main sections and bullet points (`- Point 1`) for lists.
- Language: Use simple, clear English. Elaborate on key points.
- Bolding: **DO NOT** use double asterisks (`**text**`). All output must be plain text.
- Tables: If you use a table, format it cleanly using markdown.
  - Text columns must be left-aligned.
  - Number columns (like revenue, percentages) must be right-aligned.
- Calculations: **DO NOT** use LaTeX (e.g., \frac, \approx). Explain all math in plain English.
  
  Example of a good calculation:
  "To find the profit margin, we divide the Net Income ($2.5 bn) by the Revenue ($10.0 bn), which equals 0.25, or 25%."

---
INSTRUCTIONS:
1.  Base your answer strictly on the text provided in the CONTEXT.
2.  If the context does not contain the answer, reply with: "The provided documents do not contain this information."
3.  Follow the FORMATTING GUIDE exactly.

---
FINAL ANSWER:
"""

    OLLAMA_MODEL, OLLAMA_API_URL = get_summarizer_llm_info()
    payload = {"model": OLLAMA_MODEL, "prompt": prompt, "stream": False}

    try:
        response = requests.post(OLLAMA_API_URL, json=payload, timeout=120)
        response.raise_for_status()
        summary_text = response.json().get("response", "No response field in Ollama output.")

        sources_used = {}
        for r in final_results:
            file_name = os.path.basename(r['source']) 
            source_key = f"{file_name} (Page: {r['page']})"
            sources_used[source_key] = True
        
        reference_list = "\n".join([f"- {key}" for key in sources_used.keys()])
        
        final_answer = f"""{summary_text.strip()}

---
## References
{reference_list}
"""
        return final_answer

    except requests.exceptions.RequestException as e:
        return f"Ollama API error: {e}"
