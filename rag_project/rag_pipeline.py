"""
Custom RAG Pipeline
Uses Ollama (llama3.2 for LLM + nomic-embed-text for embeddings)
Vector DB: ChromaDB (primary) with FAISS (secondary)
"""

import os
import sys
import requests
import json
import numpy as np

# ── ChromaDB ──────────────────────────────────────────────────────────────────
try:
    import chromadb
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False
    print("[WARN] chromadb not installed. Run: pip install chromadb")

# ── FAISS ─────────────────────────────────────────────────────────────────────
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("[WARN] faiss-cpu not installed. Run: pip install faiss-cpu")

OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")   # embedding model
LLM_MODEL   = os.getenv("LLM_MODEL",   "llama3.2")          # language model


# ══════════════════════════════════════════════════════════════════════════════
# 1.  OLLAMA HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def ollama_embed(text: str) -> list[float]:
    """Get embedding vector from Ollama."""
    resp = requests.post(
        f"{OLLAMA_BASE}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["embedding"]


def ollama_generate(prompt: str, context_docs: list[str]) -> str:
    """Generate an answer using the LLM with retrieved context."""
    context = "\n\n".join(f"[Doc {i+1}]\n{d}" for i, d in enumerate(context_docs))
    full_prompt = (
        f"You are a helpful assistant. Use the context below to answer the question.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{prompt}\n\n"
        f"ANSWER:"
    )
    resp = requests.post(
        f"{OLLAMA_BASE}/api/generate",
        json={"model": LLM_MODEL, "prompt": full_prompt, "stream": False},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["response"].strip()


# ══════════════════════════════════════════════════════════════════════════════
# 2.  VECTOR STORE  (ChromaDB + FAISS)
# ══════════════════════════════════════════════════════════════════════════════

class VectorStore:
    def __init__(self, collection_name: str = "rag_docs"):
        self.collection_name = collection_name
        self._docs: list[str] = []          # raw texts (shared)
        self._chroma = None
        self._faiss_index = None
        self._faiss_vecs: list[list[float]] = []

        # ── ChromaDB ──
        if CHROMA_AVAILABLE:
            client = chromadb.Client()
            self._chroma = client.get_or_create_collection(collection_name)
            print(f"[INFO] ChromaDB collection '{collection_name}' ready.")

        # ── FAISS ──
        if FAISS_AVAILABLE:
            print("[INFO] FAISS index will be initialised after first embedding.")

    # ── Indexing ──────────────────────────────────────────────────────────────
    def add_documents(self, texts: list[str]):
        """Embed and index a list of text chunks."""
        for i, text in enumerate(texts):
            print(f"  Embedding chunk {i+1}/{len(texts)} …", end="\r")
            vec = ollama_embed(text)
            doc_id = str(len(self._docs))
            self._docs.append(text)

            # ChromaDB
            if self._chroma is not None:
                self._chroma.add(
                    ids=[doc_id],
                    embeddings=[vec],
                    documents=[text],
                )

            # FAISS
            if FAISS_AVAILABLE:
                self._faiss_vecs.append(vec)
                arr = np.array(self._faiss_vecs, dtype="float32")
                dim = arr.shape[1]
                self._faiss_index = faiss.IndexFlatL2(dim)
                self._faiss_index.add(arr)

        print(f"\n[INFO] Indexed {len(texts)} chunks. Total docs: {len(self._docs)}")

    # ── Retrieval ─────────────────────────────────────────────────────────────
    def query(self, query_text: str, top_k: int = 3, backend: str = "chroma") -> list[str]:
        """
        Retrieve top-k relevant chunks.
        backend: 'chroma' | 'faiss'
        """
        vec = ollama_embed(query_text)

        if backend == "chroma" and self._chroma is not None:
            results = self._chroma.query(
                query_embeddings=[vec],
                n_results=min(top_k, len(self._docs)),
            )
            return results["documents"][0]

        if backend == "faiss" and self._faiss_index is not None:
            arr = np.array([vec], dtype="float32")
            _, indices = self._faiss_index.search(arr, min(top_k, len(self._docs)))
            return [self._docs[i] for i in indices[0] if i < len(self._docs)]

        # Fallback: return all docs (for small sets)
        return self._docs[:top_k]


# ══════════════════════════════════════════════════════════════════════════════
# 3.  RAG PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

class RAGPipeline:
    def __init__(self, backend: str = "chroma"):
        self.store   = VectorStore()
        self.backend = backend          # "chroma" or "faiss"

    def ingest(self, texts: list[str]):
        """Add documents to the vector store."""
        print(f"[RAG] Ingesting {len(texts)} document(s) …")
        self.store.add_documents(texts)

    def ingest_file(self, filepath: str, chunk_size: int = 500):
        """Read a plain-text file, chunk it, and ingest."""
        with open(filepath, "r", encoding="utf-8") as f:
            raw = f.read()
        chunks = [raw[i:i+chunk_size] for i in range(0, len(raw), chunk_size)]
        self.ingest(chunks)

    def ask(self, question: str, top_k: int = 3) -> str:
        """Retrieve relevant context, then generate an answer."""
        print(f"\n[RAG] Retrieving top-{top_k} chunks from '{self.backend}' …")
        docs = self.store.query(question, top_k=top_k, backend=self.backend)
        print(f"[RAG] Generating answer with '{LLM_MODEL}' …")
        answer = ollama_generate(question, docs)
        return answer


# ══════════════════════════════════════════════════════════════════════════════
# 4.  INTERACTIVE CLI
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  Custom RAG Pipeline  |  Ollama + ChromaDB + FAISS")
    print("=" * 60)
    print(f"  Embedding model : {EMBED_MODEL}")
    print(f"  Language model  : {LLM_MODEL}")
    print(f"  Ollama URL      : {OLLAMA_BASE}")
    print("=" * 60)

    pipeline = RAGPipeline(backend="chroma")

    # ── Ingest sample documents (replace / extend as needed) ──
    sample_docs = [
        "Retrieval-Augmented Generation (RAG) combines a retrieval system with a generative model to produce grounded answers.",
        "ChromaDB is an open-source embedding database that stores vectors and associated metadata for fast similarity search.",
        "FAISS (Facebook AI Similarity Search) is a library for efficient similarity search over dense vectors.",
        "Ollama lets you run large language models locally without internet access, supporting models like LLaMA, Mistral, etc.",
        "The embedding model converts text into a dense vector representation that captures semantic meaning.",
        "The language model takes a user question and retrieved context chunks to generate a coherent natural language answer.",
    ]

    # Allow loading an external file via command-line argument
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        print(f"[INFO] Loading file: {sys.argv[1]}")
        pipeline.ingest_file(sys.argv[1])
    else:
        print("[INFO] Loading built-in sample documents …")
        pipeline.ingest(sample_docs)

    print("\n[INFO] RAG pipeline ready!  Type your question (or 'quit' to exit).\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not question:
            continue
        if question.lower() in {"quit", "exit", "q"}:
            print("Bye!")
            break

        answer = pipeline.ask(question)
        print(f"\nAssistant: {answer}\n")
        print("-" * 60)


if __name__ == "__main__":
    main()
