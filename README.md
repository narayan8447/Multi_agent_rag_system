# Multi-Agent RAG Streamlit App

Streamlit UI for a multi-agent RAG system that can answer questions from annual-report PDFs through Pinecone and optionally use Tavily web search.

## Features

- Streamlit chat interface
- Namespace selector for local PDF collections
- LangGraph agent with document, web-search, and calculator tools
- Pinecone-backed document retrieval
- Groq LLM responses
- Source page extraction and PDF download links

## Local Setup

1. Create and activate a virtual environment.

```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

3. Create `.env` from the example file and fill in your keys.

```bash
copy .env.example .env
```

Required values:

```bash
GROQ_API_KEY=your_groq_api_key
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX_NAME=your_pinecone_index_name
```

Optional:

```bash
TAVILY_API_KEY=your_tavily_key
GROQ_MODEL=llama-3.3-70b-versatile
```

4. Run the app.

```bash
streamlit run streamlit_app.py
```

The app is available at `http://localhost:8501`.

## Streamlit Cloud Deployment

1. Push the repository to GitHub.
2. In Streamlit Community Cloud, create a new app from the repository.
3. Set the main file path to `streamlit_app.py`.
4. Add these secrets in the Streamlit app settings:

```toml
GROQ_API_KEY = "your_groq_api_key"
PINECONE_API_KEY = "your_pinecone_api_key"
PINECONE_INDEX_NAME = "your_pinecone_index_name"
TAVILY_API_KEY = "your_tavily_key"
GROQ_MODEL = "llama-3.3-70b-versatile"
```

Do not commit `.env` or `.streamlit/secrets.toml`.

## Docker

```bash
docker compose up --build
```

The container exposes the app at `http://localhost:8501`.

## GitHub Checklist

- `.env` is ignored by `.gitignore`
- `.streamlit/secrets.toml` is ignored
- Use `.env.example` to document required settings
- Main Streamlit entry point: `streamlit_app.py`
