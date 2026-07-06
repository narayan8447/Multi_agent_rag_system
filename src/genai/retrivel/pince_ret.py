# src/genai/retrivel/pince_ret.py
import os
from functools import lru_cache

from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv()


def _get_required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise ValueError(f"Missing {name}. Add it to your .env file or Streamlit secrets.")
    return value


@lru_cache(maxsize=1)
def get_index():
    pinecone_api_key = _get_required_env("PINECONE_API_KEY")
    index_name = _get_required_env("PINECONE_INDEX_NAME")
    pc = Pinecone(api_key=pinecone_api_key)
    return pc.Index(index_name)


@lru_cache(maxsize=1)
def get_embed_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


def query_pinecone(query: str, namespace: str, top_k: int = 3):
    if not namespace:
        raise ValueError("Namespace cannot be empty.")
    try:
        index = get_index()
        query_vector = get_embed_model().encode(query).tolist()
        results = index.query(
            vector=query_vector,
            top_k=top_k,
            namespace=namespace,
            include_metadata=True
        )
        matches = results.matches
        if not matches:
            return []
        formatted = []
        for match in matches:
            meta = match.metadata or {}
            page_number = meta.get("page_number", 0)
            try:
                page_label = int(page_number) + 1
            except ValueError:
                page_label = 0
            formatted.append({
                "id": match.id,
                "score": match.score,
                "namespace": namespace,
                "source": meta.get("pdf_name", meta.get("source_file", "Unknown")),
                "text": meta.get("text", meta.get("page_content", "")),
                "page": page_label
            })
        return formatted
    except Exception as e:
        print(f"Pinecone query failed for namespace '{namespace}': {e}")
        return []


def get_all_namespaces():
    try:
        index = get_index()
        stats = index.describe_index_stats()
        if not stats or not stats.get("namespaces"):
            return []
        return list(stats["namespaces"].keys())
    except Exception as e:
        print(f"Could not fetch namespaces: {e}")
        return []
