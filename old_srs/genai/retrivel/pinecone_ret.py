import os
import logging
from typing import List, Dict, Any
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

# --- Configuration ---
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_HOST = os.getenv("PINECONE_HOST")
# Must match the model used in ingestion
EMBEDDING_MODEL = "all-MiniLM-L6-v2" 

# Initialize Client
if not PINECONE_API_KEY or not PINECONE_HOST:
    raise EnvironmentError("PINECONE_API_KEY and PINECONE_HOST must be set.")

pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(host=PINECONE_HOST)
model = SentenceTransformer(EMBEDDING_MODEL)

def get_embedding(text: str) -> List[float]:
    """Generates vector embedding for the query."""
    return model.encode([text])[0].tolist()

def retrieve_context(query: str, namespace: str, top_k: int = 5) -> str:
    """
    Retrieves relevant chunks from Pinecone and formats them for the LLM.
    """
    try:
        print(f"--- RETRIEVING FROM NAMESPACE: {namespace} ---")
        vector = get_embedding(query)
        
        results = index.query(
            vector=vector,
            top_k=top_k,
            namespace=namespace,
            include_metadata=True
        )

        if not results.get("matches"):
            return "No relevant documents found."

        formatted_docs = []
        for match in results["matches"]:
            metadata = match.get("metadata", {})
            text_content = metadata.get("text", "") or metadata.get("page_content", "")
            
            # Try to get citation info (Handles cases where metadata might be missing)
            source = metadata.get("pdf_name", "Unknown PDF")
            page = metadata.get("page_number", "N/A")
            
            doc_string = (
                f"<document source='{source}' page='{page}'>\n"
                f"{text_content}\n"
                f"</document>"
            )
            formatted_docs.append(doc_string)

        return "\n\n".join(formatted_docs)

    except Exception as e:
        logging.error(f"Pinecone Retrieval Error: {e}")
        return f"Error retrieving documents: {str(e)}"