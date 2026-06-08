# Simple RAG from Scratch

A minimal, dependency-light **Retrieval-Augmented Generation (RAG)** system built in pure Python using [ollama](https://ollama.com). No vector databases, no LangChain, no heavy frameworks — just the core concepts implemented from first principles.

> Based on the Hugging Face blog post: [Code a simple RAG from scratch](https://huggingface.co/blog/ngxson/make-your-own-rag) by Xuan-Son Nguyen.

---

## Architecture

```
┌─────────────────── INDEXING PHASE ───────────────────┐
│                                                       │
│  cats-data.txt  ──▶  Chunk Lines  ──▶  Embed Each    │
│                                         Chunk         │
│                                           │           │
│                                      VECTOR_DB        │
│                                   [(chunk, vector)]   │
└───────────────────────────────────────────────────────┘

┌─────────────────── RETRIEVAL + GENERATION ───────────┐
│                                                       │
│  User Query  ──▶  Embed Query  ──▶  Cosine Similarity │
│                                         │             │
│                                    Top-N Chunks       │
│                                         │             │
│                                  System Prompt        │
│                                         │             │
│                                    LLM Response       │
└───────────────────────────────────────────────────────┘
```

---

## Components

| Component | Description | Model Used |
|---|---|---|
| **Embedding Model** | Converts text to semantic vectors | `CompendiumLabs/bge-base-en-v1.5-gguf` |
| **Vector DB** | In-memory list of `(chunk, embedding)` tuples | — |
| **Language Model** | Generates response from retrieved context | `bartowski/Llama-3.2-1B-Instruct-GGUF` |
| **Dataset** | Domain knowledge source | `cats-data.txt` (one fact per line) |

---

## Prerequisites

- Python 3.8+
- [ollama](https://ollama.com) installed and running locally

---

## Setup & Usage

### 1. Install ollama

Download from [ollama.com](https://ollama.com) and ensure it's running.

### 2. Pull required models

```bash
ollama pull hf.co/CompendiumLabs/bge-base-en-v1.5-gguf
ollama pull hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF
```

### 3. Install Python dependency

```bash
pip install ollama
```

### 4. Run the demo

```bash
python demo.py
```

### 5. Ask questions

```
Ask me a question: tell me about cat speed
Retrieved knowledge:
 - (similarity: 0.87) Cats can run up to 31 mph (49 km/h) over short distances.
 ...
Chatbot response:
According to the context, cats can travel at approximately 31 mph over a short distance...
```

---

## Project Structure

```
simple-rag/
├── demo.py          # Main RAG pipeline (indexing + retrieval + generation)
├── cats-data.txt    # Knowledge base — one fact per line
└── README.md        # This file
```

---

## Next Steps

This is a base version. The following are known limitations and planned improvements:

- [ ] **Multi-topic queries** — the system retrieves chunks based on surface similarity only; consider having the LLM rewrite or decompose the query before retrieval
- [ ] **Reranking** — add a cross-encoder reranker to re-score retrieved chunks for better precision
- [ ] **Persistent vector store** — replace the in-memory list with a real vector database (Qdrant, pgvector, Pinecone, ChromaDB)
- [ ] **Smarter chunking** — current chunking is one line = one chunk; explore sentence-level, paragraph-level, or sliding-window chunking
- [ ] **Larger LLM** — the 1B Llama model is intentionally lightweight; swap in a larger model for more complex reasoning
- [ ] **Streaming UI** — wrap in a simple web interface (Flask, Gradio, Streamlit) for interactive use
- [ ] **Evaluation** — add RAGAS or a similar framework to measure retrieval precision and answer faithfulness

---

## References

- [Original blog post — Xuan-Son Nguyen, HuggingFace](https://huggingface.co/blog/ngxson/make-your-own-rag)
- [RAG original paper — Lewis et al. 2020](https://arxiv.org/abs/2005.11401)
- [AWS — What is RAG?](https://aws.amazon.com/what-is/retrieval-augmented-generation/)
- [Rerankers — Pinecone](https://www.pinecone.io/learn/series/rag/rerankers/)
- [Modular RAG paper](https://arxiv.org/html/2407.21059v1)
- [ollama Python client](https://github.com/ollama/ollama-python)

