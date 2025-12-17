import os
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from langchain_tavily import TavilySearch

load_dotenv()
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_HOST = os.getenv("PINECONE_HOST")

# Init Global Clients
try:
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(host=PINECONE_HOST)
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    # include_raw_content=True ensures we get data even if 'answer' is missing
    tavily = TavilySearch(max_results=3, include_answer=True, include_raw_content=True)
except Exception as e:
    pass 

def calculator_tool(expression: str) -> str:
    try:
        clean_expr = "".join([c for c in expression if c in "0123456789+-*/(). "])
        if not clean_expr: return "Error: Invalid math input."
        return str(eval(clean_expr, {"__builtins__": {}}))
    except Exception as e:
        return f"Math error: {e}"

def websearch_tool(query: str) -> str:
    """Robust Web Search that prioritizes numbers and dates."""
    try:
        print(f"   (Searching Web: {query})")
        # include_raw_content helps if 'answer' is missing
        res = tavily.invoke(query)
        
        # 1. Priority: Direct Answer (Tavily's best guess)
        if isinstance(res, dict) and res.get("answer"):
            return f"Direct Answer: {res['answer']}"
            
        # 2. Fallback: Parse the list of results manually
        results_list = []
        if isinstance(res, dict):
            results_list = res.get("results", [])
        elif isinstance(res, list):
            results_list = res
            
        if not results_list:
            return "No web results found."
            
        # 3. Format the snippets clearly for the LLM
        # We take the top 3 results to ensure we catch the price
        formatted_results = ["--- Web Search Results ---"]
        for i, r in enumerate(results_list[:3]):
            content = r.get("content", "") or r.get("snippet", "")
            url = r.get("url", "")
            formatted_results.append(f"Result {i+1}: {content}\nSource: {url}")
            
        return "\n\n".join(formatted_results)

    except Exception as e:
        return f"Web search error: {e}"

def document_tool(query: str, organization: str = "default") -> str:
    clean_org = organization.lower().strip().replace(" ", "_")
    if clean_org in ["default", "unknown", "none"]: namespace = "accenture_namespace"
    else: namespace = f"{clean_org}_namespace"
    
    print(f"   (Searching Namespace: {namespace})")
    try:
        vector = embed_model.encode(query).tolist()
        results = index.query(vector=vector, top_k=3, namespace=namespace, include_metadata=True)
        matches = results.get("matches", [])
        if not matches: return "No documents found."
        
        return "\n".join([f"[Source: {m['metadata'].get('source')}]\n{m['metadata'].get('text')}" for m in matches])
    except Exception as e:
        return f"Vector DB Error: {e}"