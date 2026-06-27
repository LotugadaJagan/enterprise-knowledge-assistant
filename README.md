# Enterprise Knowledge Assistant

A production‑oriented Retrieval Augmented Generation (RAG) system built for the AI Engineer assignment.  
This application allows employees to ask natural language questions across a collection of internal documents and receive accurate, source‑backed answers.

---

## Features

- **Document Ingestion** – Supports PDF, DOCX, and TXT files.
- **Hybrid Retrieval** – Combines semantic search (ChromaDB) with BM25 keyword search.
- **Re‑ranking** – Uses a cross‑encoder to re‑rank the top retrieved chunks for higher precision.
- **LLM Integration** – Runs Meta‑Llama 3.1 8B locally via Llamafile (OpenAI‑compatible API).
- **Source Citations** – Returns the document name and confidence score for every answer.
- **Hallucination Prevention** – Strict system prompt forces the model to answer only from the provided context.
- **Streamlit UI** – Simple interface for uploading documents, building the index, and asking questions.
- **FastAPI Backend** – Exposes REST endpoints for upload, indexing, and question answering.

---

## Architecture Overview

The system follows a standard RAG pipeline:

1. **Ingestion**:
   - Document loaders extract text from PDF, DOCX, or TXT files.
   - Text is split into overlapping chunks (size: 512, overlap: 50) using a recursive character splitter.
   - Metadata (document name, chunk ID) is attached to each chunk.
   - Embeddings are generated using `sentence-transformers/all-MiniLM-L6-v2`.
   - Vectors are stored in a persistent ChromaDB collection.
   - A BM25 index is built from the chunk texts for keyword search.

2. **Retrieval**:
   - User query is embedded using the same sentence‑transformer model.
   - Hybrid search returns the top‑10 semantic (ChromaDB) and top‑10 BM25 results.
   - Results are combined and deduplicated.
   - A cross‑encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) re‑ranks the candidates to select the top‑3 most relevant chunks.

3. **Generation**:
   - The top chunks are passed as context to the LLM (Meta‑Llama 3.1 8B via Llamafile).
   - A strict system prompt instructs the model to answer only from the context.
   - If no relevant chunks are found, the system returns: _"I could not find this information in the provided documents."_
   - The final response includes the answer, source citations, and a confidence score (average re‑ranker score).

---

## Technology Stack

| Component         | Technology                                 |
| ----------------- | ------------------------------------------ |
| Backend Framework | FastAPI                                    |
| Frontend          | Streamlit                                  |
| LLM               | Meta‑Llama 3.1 8B (via Llamafile)          |
| Embeddings        | `sentence-transformers/all-MiniLM-L6-v2`   |
| Vector Database   | ChromaDB (persistent, local)               |
| Keyword Search    | BM25 (`rank_bm25` with NLTK tokenizer)     |
| Re‑ranker         | `cross-encoder/ms-marco-MiniLM-L-6-v2`     |
| Chunking          | LangChain `RecursiveCharacterTextSplitter` |
| Language          | Python 3.10                                |

---

## Setup and Installation

1. **Clone the repository** (or navigate to the project folder).

2. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```
