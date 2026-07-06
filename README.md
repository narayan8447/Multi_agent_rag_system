## 🌐 Live Demo

🚀 Try the application here:

**🔗 https://multiagenticrag.streamlit.app/**

No installation required—simply open the link and start asking questions about your indexed documents.

> **Note:** Some features (such as document retrieval and web search) require the appropriate API keys and configured backend services. Response quality depends on the indexed document collection and available APIs.

# 🤖 Multi-Agentic RAG System with AI Agents

> **An intelligent Multi-Agent Retrieval-Augmented Generation (RAG) system that combines Large Language Models, LangGraph, Pinecone, and multiple specialized AI agents to provide accurate, citation-backed answers from enterprise documents with optional web search and reasoning capabilities.**

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-green)
![LangChain](https://img.shields.io/badge/LangChain-Framework-success)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-red)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![Pinecone](https://img.shields.io/badge/Pinecone-VectorDB-purple)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

# 📖 Overview

Traditional Large Language Models (LLMs) often struggle with:

- ❌ Hallucinating incorrect information
- ❌ Lack of access to private documents
- ❌ Outdated knowledge
- ❌ Poor mathematical reasoning
- ❌ Inability to verify retrieved information

This project overcomes these limitations by implementing an **Agentic Retrieval-Augmented Generation (RAG)** architecture powered by **multiple AI agents**, enabling the system to intelligently retrieve, reason, calculate, search the web, and generate trustworthy responses with document citations.

Instead of relying solely on an LLM's internal knowledge, the system retrieves relevant information from enterprise documents stored in a vector database and dynamically chooses the appropriate tools to answer user queries accurately.

---

# 🚀 Key Features

- 🤖 Multi-Agent AI Architecture using LangGraph
- 📄 Intelligent PDF Question Answering
- 🔍 Semantic Search with Pinecone Vector Database
- 🧠 Brain Agent for Dynamic Tool Routing
- 🌐 Optional Real-Time Web Search using Tavily
- 🧮 Calculator Tool for Accurate Mathematical Computations
- 📑 Citation-Based Answers with Source Pages
- 📚 Namespace Support for Multiple Document Collections
- 📄 PDF Download Links for Retrieved Sources
- 💬 Interactive Streamlit Chat Interface
- ⚡ FastAPI Backend APIs
- 🖥️ CLI Support
- 🔄 Graph-Based Execution with Retry Logic
- 📊 High Retrieval Accuracy using Re-ranking
- 🔒 Local LLM Support through Ollama
- ☁️ Deployable on Streamlit Cloud and Docker

---

# ❓ Problem Statement

Consider the question:

> **"What was IBM's revenue in 2023?"**

A traditional LLM may:

- Guess the answer
- Use outdated knowledge
- Hallucinate facts

Reading a 500-page annual report manually is impractical.

This system instead:

- Opens the correct document
- Retrieves only the relevant sections
- Extracts important information
- Generates a concise answer
- Provides page citations

The answer is grounded in actual documents rather than model memory.

---

# 🧠 Why Agentic RAG?

### Traditional RAG

```
User Query
      │
      ▼
Retrieve Documents
      │
      ▼
Generate Answer
```

Limitations:

- Single retrieval attempt
- No reasoning
- No verification
- High hallucination risk if retrieval fails

---

### Multi-Agentic RAG

```
              User Query
                    │
                    ▼
            Brain Agent (Router)
                    │
      ┌─────────────┼─────────────┐
      ▼             ▼             ▼
Document Tool   Web Search    Calculator
      │             │             │
      └─────────────┼─────────────┘
                    ▼
           Answer Generation
                    ▼
           Citation Verification
                    ▼
             Final Response
```

The Brain Agent decides which tools should be used before generating an answer.

---

# 🏗️ System Architecture

```
                    User
                      │
                      ▼
             Streamlit Interface
                      │
                      ▼
              LangGraph Workflow
                      │
                      ▼
              Brain Routing Agent
        ┌─────────┬───────────┬──────────┐
        ▼         ▼           ▼
  Document     Web Search   Calculator
   Retriever      Tool         Tool
        │
        ▼
     Docling Parser
        │
        ▼
     Embeddings
        │
        ▼
     Pinecone Vector DB
        │
        ▼
   Top-K Retrieval
        │
        ▼
   BGE Re-Ranker
        │
        ▼
   Context Selection
        │
        ▼
     LLM Response
        │
        ▼
   Citations + Sources
```

---

# 🤖 Multi-Agent Architecture

## 🧠 Brain Agent (Router)

Responsible for:

- Understanding user intent
- Deciding which tools to invoke
- Managing execution flow
- Orchestrating the complete pipeline

Model:

- Granite (via Ollama)

---

## 📄 Document Retrieval Agent

Responsibilities:

- Parse PDFs
- Generate embeddings
- Query Pinecone
- Retrieve relevant document chunks
- Return contextual information

Technologies:

- Pinecone
- Sentence Transformers
- Semantic Search

---

## 🌐 Web Search Agent

Used whenever real-time information is required.

Example:

- Current stock prices
- Recent news
- Latest company updates

Powered by:

- Tavily Search API

---

## 🧮 Calculator Agent

Performs mathematical computations independently of the LLM.

Example:

```
Revenue 2022 = 90

Revenue 2023 = 120

Growth = ((120-90)/90)*100

= 33.33%
```

Ensures numerical accuracy.

---

# 📂 Project Workflow

```
User Question
      │
      ▼
Brain Agent
      │
      ▼
Select Appropriate Tool
      │
      ▼
Retrieve Documents
      │
      ▼
Parse PDF (Docling)
      │
      ▼
Generate Embeddings
      │
      ▼
Pinecone Vector Search
      │
      ▼
Retrieve Top 20 Chunks
      │
      ▼
BGE Re-Ranker
      │
      ▼
Select Top 3 Chunks
      │
      ▼
LLM Answer Generation
      │
      ▼
Generate Citations
      │
      ▼
Return Final Response
```

---

# 🔍 Retrieval Pipeline

The document retrieval process consists of:

1. User submits a question
2. Query embedding generation
3. Semantic similarity search in Pinecone
4. Retrieve Top-K candidate chunks
5. Re-rank chunks using BGE Re-Ranker
6. Select highest-scoring contexts
7. Generate grounded answer
8. Return source pages and citations

---

# 📑 Why Docling?

Financial reports contain:

- Tables
- Charts
- Multi-column layouts
- Headers
- Structured data

Traditional PDF parsers often lose formatting.

Docling preserves document structure, leading to significantly better retrieval quality and higher answer accuracy.

---

# 📊 Why Re-Ranking?

Initial vector search retrieves the **Top 20** semantically similar chunks.

A dedicated **BGE Re-Ranker** evaluates their relevance.

Example:

| Chunk | Score |
|--------|-------|
| Revenue 2023 | 0.97 |
| Revenue 2019 | 0.61 |
| Employee Count | 0.14 |

Only the highest-scoring chunks are passed to the LLM.

This dramatically improves precision.

---

# 📦 Technology Stack

| Technology | Purpose |
|------------|---------|
| Python | Core Programming Language |
| Streamlit | User Interface |
| FastAPI | Backend APIs |
| LangChain | LLM Integration |
| LangGraph | Multi-Agent Workflow |
| Ollama | Local LLM Runtime |
| Granite | Routing Agent |
| Llama 3.1 / Groq Models | Answer Generation |
| Pinecone | Vector Database |
| Sentence Transformers | Embedding Generation |
| BGE Re-Ranker | Retrieval Optimization |
| Docling | Advanced PDF Parsing |
| Tavily | Web Search |
| Docker | Containerization |

---

# 📁 Project Structure

```text
Multi-Agentic-RAG/
│
├── streamlit_app.py
├── app.py
├── requirements.txt
├── docker-compose.yml
├── Dockerfile
├── .env.example
├── README.md
│
├── agents/
├── graph/
├── tools/
├── retriever/
├── parser/
├── embeddings/
├── api/
├── utils/
├── data/
├── documents/
└── notebooks/
```

---

# ⚙️ Installation

## 1. Clone Repository

```bash
git clone https://github.com/yourusername/multi-agentic-rag.git

cd multi-agentic-rag
```

---

## 2. Create Virtual Environment

```bash
python -m venv .venv
```

Activate

Windows

```bash
.venv\Scripts\activate
```

Linux / macOS

```bash
source .venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Configure Environment

Create

```
.env
```

using

```
.env.example
```

Required

```env
GROQ_API_KEY=your_api_key

PINECONE_API_KEY=your_api_key

PINECONE_INDEX_NAME=your_index_name
```

Optional

```env
TAVILY_API_KEY=your_api_key

GROQ_MODEL=llama-3.3-70b-versatile
```

---

# ▶️ Run the Application

## Streamlit

```bash
streamlit run streamlit_app.py
```

Application runs at

```
http://localhost:8501
```

---

## FastAPI

```bash
uvicorn app:app --reload
```

---

## Docker

```bash
docker compose up --build
```

---

# ☁️ Streamlit Cloud Deployment

1. Push repository to GitHub
2. Create a new Streamlit Community Cloud app
3. Select:

```
streamlit_app.py
```

as the entry point.

Add the following secrets:

```text
GROQ_API_KEY

PINECONE_API_KEY

PINECONE_INDEX_NAME

TAVILY_API_KEY

GROQ_MODEL
```

Do **not** commit:

```
.env

.streamlit/secrets.toml
```

---

# 📈 Performance Highlights

✅ Multi-Agent Graph-Based Architecture

✅ Dynamic Tool Selection

✅ Citation-Based Responses

✅ Semantic Search with Pinecone

✅ Context Re-Ranking

✅ Multiple Interfaces

- Streamlit
- REST API
- CLI

✅ Supports Local and Cloud LLMs

✅ Modular and Extensible Design

---

# 🎯 Applications

- Financial Report Analysis
- Enterprise Knowledge Management
- Annual Report QA
- Research Paper Assistant
- Internal Company Chatbots
- Compliance & Audit Support
- Policy Document Analysis
- Business Intelligence
- Educational Document Search

---

# 🔮 Future Enhancements

- Multi-modal Retrieval
- Image & Table Question Answering
- OCR Support
- Conversation Memory
- Hybrid Search (BM25 + Vector)
- Authentication & User Management
- Feedback Learning Loop
- Multi-Language Support
- Kubernetes Deployment
- Agent Evaluation Dashboard

---

# 🤝 Contributing

Contributions are welcome!

1. Fork the repository
2. Create a feature branch

```bash
git checkout -b feature-name
```

3. Commit your changes

```bash
git commit -m "Added new feature"
```

4. Push to GitHub

```bash
git push origin feature-name
```

5. Open a Pull Request

---

# 📄 License

This project is licensed under the MIT License.

---

# 👨‍💻 Author

**Narayan Singh**

If you found this project useful, consider giving it a ⭐ on GitHub!
