# Custom RAG Pipeline

A local Retrieval-Augmented Generation (RAG) system using **Ollama**, **ChromaDB**, and **FAISS**.

---

## Architecture

```
User Query
    │
    ▼
Embedding Model (Ollama → nomic-embed-text)
    │
    ▼
Vector Search (ChromaDB / FAISS)
    │
    ▼
Retrieved Chunks
    │
    ▼
Language Model (Ollama → llama3.2)
    │
    ▼
Final Answer
```

---

## Prerequisites

| Tool | Install |
|------|---------|
| Python 3.10+ | https://python.org |
| Ollama | https://ollama.com |

---

## Setup & Run

### Step 1 — Install Ollama

```bash
# macOS / Linux
curl -fsSL https://ollama.com/install.sh | sh

# Windows: download from https://ollama.com/download
```

### Step 2 — Pull the models

```bash
ollama pull nomic-embed-text   # embedding model
ollama pull llama3.2           # language model
```

### Step 3 — Install Python dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Run the RAG pipeline

```bash
# Interactive mode with built-in sample docs
python rag_pipeline.py

# Load your own text file
python rag_pipeline.py data/sample.txt
```

---

## Configuration (optional)

You can override defaults via environment variables:

```bash
export OLLAMA_BASE_URL=http://localhost:11434   # default
export EMBED_MODEL=nomic-embed-text            # embedding model
export LLM_MODEL=llama3.2                      # language model
```

---

## Project Structure

```
rag_project/
├── rag_pipeline.py      # Main RAG pipeline
├── requirements.txt     # Python dependencies
├── README.md            # This file
└── data/
    └── sample.txt       # Sample knowledge base document
```

---

## Adding Your Own Documents

In `rag_pipeline.py`, replace or extend `sample_docs` list:

```python
sample_docs = [
    "Your first document text here...",
    "Your second document text here...",
]
```

Or pass a `.txt` file as a command-line argument:

```bash
python rag_pipeline.py my_document.txt
```

---

## Submission

- Group of **not more than 4 people**
- Submit individually as a **GitHub repository link**
- README.md must be updated with project information

---

## Group Members

| Name | Role |
|------|------|
|      |      |
|      |      |
|      |      |
|      |      |
