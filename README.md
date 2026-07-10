# 🏥 MEDILOO — Medical RAG Assistant

[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)
[![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=chainlink)](https://github.com/langchain-ai/langchain)
[![Qdrant](https://img.shields.io/badge/Qdrant-D12E27?style=for-the-badge&logo=qdrant)](https://qdrant.tech/)
[![Groq](https://img.shields.io/badge/Groq-f55?style=for-the-badge&logo=groq)](https://groq.com/)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-38B2AC?style=for-the-badge&logo=tailwind-css)](https://tailwindcss.com/)

**MEDILOO** is a modern, blazing-fast, and user-friendly **Retrieval-Augmented Generation (RAG)** web application designed specifically for querying medical documents. It allows users to upload/ingest medical PDFs, indexes their contents semantically using a local vector store, and provides context-grounded medical answers using state-of-the-art LLMs powered by Groq's high-speed inference engine.

---

## ⚡ Key Features

*   🤖 **Advanced RAG Pipeline**: Combines local context search with highly accurate LLM text generation.
*   🚀 **Groq-Powered LLM**: Integrates with Groq's `llama-3.1-8b-instant` for near-instant responses.
*   🧪 **Biomedical Semantic Embeddings**: Employs `NeuML/pubmedbert-base-embeddings`, specifically pre-trained on biomedical and health-related literature.
*   📁 **Local Vector DB**: Utilizes a lightweight, disk-persisted **Qdrant** database running directly in the project directory.
*   🎨 **Next.js Inspired UI**: Modern, responsive, and gorgeous web interface styled with Tailwind CSS, supporting interactive markdown rendering and auto-scroll.
*   🔒 **Grounded Answers**: Prevents hallucinations by strictly confining answers to retrieved medical context.

---

## 🏗️ System Architecture & Data Flow

Below is the step-by-step breakdown of how data propagates through the application during a user query.

```mermaid
sequenceDiagram
    participant User as User (Browser)
    participant UI as index.html (Frontend)
    participant FastAPI as main.py (Backend)
    participant Retriever as retriever.py
    participant Qdrant as Qdrant DB (Vector Store)
    participant Groq as Groq API (LLM)

    User->>UI: Types question & hits Send
    UI->>FastAPI: POST /chat {"query": "User question"}
    
    rect rgb(30, 41, 59)
    Note over FastAPI,Qdrant: 1. Retrieval Phase
    FastAPI->>Retriever: retriever.invoke(query)
    Retriever->>Qdrant: Search for semantically similar vector embeddings
    Qdrant-->>Retriever: Returns top K relevant Document Chunks
    Retriever-->>FastAPI: Returns Document objects (text + metadata)
    end
    
    rect rgb(15, 23, 42)
    Note over FastAPI,Groq: 2. Generation Phase (LCEL)
    FastAPI->>FastAPI: Formats chunks into single Context String
    FastAPI->>Groq: rag_chain.invoke({context, question})
    Note over Groq: Assembles Prompt Template<br>using Context + Question
    Groq-->>FastAPI: Returns generated Answer String
    end
    
    FastAPI-->>UI: {"answer": "Medical Response"}
    UI-->>User: Displays response in markdown-formatted bubble
```

### Technical Workflow:
1.  **Client Request (`templates/index.html`)**: The client-side UI initiates a `POST` request to `/chat` with the user query.
2.  **Backend Routing (`main.py`)**: FastAPI intercepts the query, validates it via Pydantic (`ChatRequest`), and triggers the retriever.
3.  **Context Retrieval (`retriever.py` & Qdrant)**: The query is vectorized and compared against indexed document chunks inside the local Qdrant collection.
4.  **Prompt Assembly & LLM Generation (LangChain & Groq)**: Relevant chunks are merged as context. The `rag_chain` formats the prompt, makes a secure API request to Groq, and parses the response.
5.  **Markdown Render**: The browser receives the JSON response and dynamically renders markdown text into a sleek response block.

---

## 🛠️ Tech Stack & Dependencies

*   **Backend Framework**: FastAPI (high-performance asynchronous Python framework)
*   **Vector Engine**: `langchain-qdrant` & `qdrant-client`
*   **Text Embedding**: `langchain-huggingface` (`NeuML/pubmedbert-base-embeddings`)
*   **LLM Integration**: `langchain-groq` (accessing Llama 3.1 models via Groq API)
*   **Frontend**: Tailwind CSS CDN, Vanilla Javascript, Lucide Icons, Marked.js (for rendering markdown text in chat)

---

## 🚀 Quick Start Guide

Follow these steps to run the application locally from scratch.

### Step 1: Environment Setup
First, clone the repository and activate your Python virtual environment:
```bash
# On Mac/Linux:
source .venv/bin/activate

# On Windows:
.venv\Scripts\activate
```

### Step 2: Install Dependencies
Install all package requirements:
```bash
# Using standard pip
pip install -r requirements.txt

# Or using uv for ultra-fast installation
uv pip install -r requirements.txt
```

### Step 3: Configure API Keys
This project requires a Groq API key for inference.
1. Obtain an API key from the [Groq Console](https://console.groq.com/).
2. Create a file named `.env` in the root of the project:
   ```env
   GROQ_API_KEY=your_actual_groq_api_key_here
   ```

### Step 4: PDF Ingestion (Run Once)
Place your medical PDFs inside the `data/` folder (e.g., medical books, reports, or brochures). Then run the ingestion script to process the documents and build the database:
```bash
python ingestion.py
```
*Note: This will read the PDF, split it into chunks, convert them to PubMedBERT embeddings, and write the vectors locally to the `local_qdrant/` directory.*

### Step 5: Run the Server
Start the FastAPI server using Uvicorn:
```bash
uvicorn main:app --port 8000 --reload
```

### Step 6: Query the App
Open your browser and navigate to:
👉 **[http://localhost:8000](http://localhost:8000)**

---

## 📂 Project Structure

```bash
MEDILOO/
├── data/                    # Place your medical PDFs here
├── local_qdrant/            # Local vector DB storage (created during ingestion)
├── templates/
│   └── index.html           # Next.js style responsive chat interface
├── .env                     # App configurations & API Keys (git-ignored)
├── .gitignore               # Ignored files (secrets, environments, DBs)
├── ingestion.py             # Script to split PDFs and index them into Qdrant
├── main.py                  # FastAPI server, endpoints, and LCEL chain definition
├── retriever.py             # Configures the Qdrant retriever with PubMedBERT embeddings
├── requirements.txt         # Core dependencies
└── README.md                # Project documentation
```

---

## 👨‍💻 Interview Explanations (Cheat Sheet)

If presenting this project in an interview, be prepared to explain:
1.  **Why PubMedBERT?** Unlike general-purpose embeddings (like OpenAI's text-embedding-ada-002), PubMedBERT is pre-trained specifically on medical literature, capturing complex medical terminology far better.
2.  **Why Qdrant?** Qdrant is a high-performance vector DB. Running it locally in disk-storage mode allows for quick prototyping without docker/cloud dependencies.
3.  **Why Groq?** Groq’s LPU (Language Processing Unit) offers incredibly low latency (often 200+ tokens/sec), making the chatbot experience feel native and instant.
4.  **Why LCEL (LangChain Expression Language)?** LCEL (`prompt | llm | parser`) makes it very easy to chain components, handles streaming natively, and simplifies debugging compared to legacy LangChain classes.
