import os
import json
import random
from typing import List, Dict, Any
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from colorama import Fore, Style, init

# --- Setup ---
init(autoreset=True)
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_HOST = os.getenv("PINECONE_HOST")
INDEX_NAME = "multi-agent-rag"  # Using your index name

if not PINECONE_API_KEY or not PINECONE_HOST:
    raise EnvironmentError("PINECONE_API_KEY and PINECONE_HOST env vars must be set")

# Initialize Models
model = SentenceTransformer("all-MiniLM-L6-v2")
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(host=PINECONE_HOST)

print(f"{Fore.GREEN}Successfully connected to Pinecone index!{Style.RESET_ALL}")

# --- Helpers ---

def get_embedding(text: str) -> List[float]:
    return model.encode([text])[0].tolist()

def flatten_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Pinecone metadata must be strings, numbers, or booleans. No nested dicts."""
    clean_meta = {}
    for k, v in meta.items():
        if isinstance(v, (str, int, float, bool)):
            clean_meta[k] = v
        elif v is None:
            clean_meta[k] = ""
        else:
            clean_meta[k] = str(v)
    return clean_meta

def ingest_file(file_path: str):
    print(f"\n{Fore.CYAN}Processing: {file_path}{Style.RESET_ALL}")
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            chunks = json.load(f)
    except Exception as e:
        print(f"{Fore.RED}Failed to load {file_path}: {e}{Style.RESET_ALL}")
        return

    if not isinstance(chunks, list):
        print(f"{Fore.YELLOW}Skipping {file_path}: Expected a list of chunks.{Style.RESET_ALL}")
        return

    vectors = []
    # Determine namespace from the first chunk or filename
    namespace = "default_namespace"
    if chunks and "metadata" in chunks[0]:
        namespace = chunks[0]["metadata"].get("namespace", "default_namespace")

    print(f"Namespace: {Fore.BLUE}{namespace}{Style.RESET_ALL}")

    for item in tqdm(chunks, desc="Vectorizing"):
        # 1. Get Text
        text = item.get("page_content") or item.get("text")
        if not text:
            continue

        # 2. Get Metadata & Add Text to it (for retrieval)
        metadata = item.get("metadata", {})
        metadata["text"] = text  # Crucial: Store text in metadata to retrieve it later
        
        # 3. Map fields for the Agent
        # The agent expects 'source' and 'page'. Your JSON has 'pdf_name' and 'page_number'.
        metadata["source"] = metadata.get("pdf_name", "unknown")
        metadata["page"] = metadata.get("page_number", 0)
        
        # 4. Flatten for Pinecone
        clean_meta = flatten_metadata(metadata)

        # 5. Create Vector ID
        vector_id = clean_meta.get("chunk_id") or f"{namespace}-{random.randint(0, 999999)}"

        # 6. Embed
        embedding = get_embedding(text)

        vectors.append((vector_id, embedding, clean_meta))

    # Batch Upsert
    batch_size = 100
    for i in range(0, len(vectors), batch_size):
        batch = vectors[i:i+batch_size]
        try:
            index.upsert(vectors=batch, namespace=namespace)
        except Exception as e:
            print(f"{Fore.RED}Upsert failed for batch {i}: {e}{Style.RESET_ALL}")

    print(f"{Fore.GREEN}Uploaded {len(vectors)} chunks to '{namespace}'{Style.RESET_ALL}")

def run_ingestion_pipeline(root_dir="src/data/processed"):
    """Walks through the directory and ingests every JSON file found."""
    print(f"{Fore.MAGENTA}🚀 Starting Global Ingestion Pipeline from: {root_dir}{Style.RESET_ALL}")
    
    if not os.path.exists(root_dir):
        print(f"{Fore.RED}Directory not found: {root_dir}{Style.RESET_ALL}")
        return

    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if file.endswith(".json"):
                full_path = os.path.join(root, file)
                ingest_file(full_path)

if __name__ == "__main__":
    # Update this path if your JSONs are elsewhere
    run_ingestion_pipeline("src/data/processed")