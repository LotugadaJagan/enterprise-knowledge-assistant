# System Design Document – Enterprise Knowledge Assistant

## 1. High-Level Architecture

The Enterprise Knowledge Assistant is built as a modular Retrieval Augmented Generation (RAG) system. It follows a clean separation of concerns across three main layers: **Ingestion**, **Retrieval**, and **Generation**.

The system consists of:
- A **FastAPI backend** exposing REST APIs for document upload, indexing, and question answering.
- A **Streamlit frontend** providing an intuitive user interface.
- A **Llamafile server** hosting the Meta‑Llama 3.1 8B model locally.
- **ChromaDB** as the persistent vector store.
- A **BM25 index** for keyword‑based retrieval.

All components are orchestrated on a local machine, with configuration managed via environment variables.

---

## 2. Data Flow

### Ingestion Pipeline
1. User uploads a document (PDF, DOCX, or TXT) via the Streamlit UI or `/upload` API.
2. The document is saved to the `uploads/` directory.
3. The `/index` endpoint triggers the ingestion process:
   - The appropriate document loader extracts raw text.
   - The text is split into overlapping chunks using a recursive character splitter (`chunk_size=512`, `overlap=50`).
   - Metadata (`doc_name`, `chunk_id`) is attached to each chunk.
   - The `all-MiniLM-L6-v2` sentence‑transformer model generates embeddings for each chunk.
   - Vectors are stored in ChromaDB.
   - All chunk texts and metadata are indexed in the BM25 store.

### Query Pipeline
1. User submits a question via the UI or `/ask` API.
2. The query is embedded using the same sentence‑transformer model.
3. **Hybrid Retrieval**:
   - Top‑10 semantically similar chunks are retrieved from ChromaDB.
   - Top‑10 BM25 keyword matches are retrieved.
   - Results are combined and deduplicated.
4. **Re‑ranking**:
   - The `ms-marco-MiniLM-L-6-v2` cross‑encoder scores each candidate.
   - The top‑3 most relevant chunks are selected.
5. **Generation**:
   - The top chunks are formatted as context.
   - A strict system prompt instructs the LLM to answer only from this context.
   - The Meta‑Llama 3.1 8B model generates the final answer.
6. **Response**:
   - The answer, source citations, and confidence score are returned to the user.

---

## 3. Component Explanation

| Component | Role | Implementation Detail |
|-----------|------|------------------------|
| **Document Loaders** | Extract raw text from files. | `PyPDF2` for PDFs, `python-docx` for DOCX, native `open()` for TXT. |
| **Chunker** | Splits text into manageable segments. | LangChain's `RecursiveCharacterTextSplitter` with 512 token size and 50 token overlap. |
| **Embedder** | Converts text to vector representations. | `sentence-transformers/all-MiniLM-L6-v2` (384‑dim, fast and accurate). |
| **Vector Store** | Persists and searches embeddings. | ChromaDB (local, persistent, uses HNSW for efficient similarity search). |
| **Keyword Store** | Provides exact‑match retrieval. | BM25 via `rank_bm25` library, tokenized with NLTK. |
| **Reranker** | Improves retrieval precision. | Cross‑encoder `ms-marco-MiniLM-L-6-v2` evaluates pairwise query‑chunk relevance. |
| **LLM** | Generates final answers. | Meta‑Llama 3.1 8B served locally via Llamafile (OpenAI‑compatible `/v1/chat/completions` endpoint). |
| **API Layer** | Exposes functionality. | FastAPI routes: `/upload`, `/index`, `/ask`, `/health`. |
| **UI Layer** | User interaction. | Streamlit with upload, indexing, chat, and source display. |

---

## 4. Scalability Considerations

While the current implementation is designed for local prototyping, the architecture supports scaling:

- **Vector Database**: ChromaDB is suitable for small‑to‑medium datasets. For millions of vectors, the `VectorStore` interface can be swapped with Pinecone, Weaviate, or Qdrant.
- **LLM**: The Llamafile server runs locally. In production, it can be replaced with a cloud LLM (OpenAI, Anthropic, or hosted open‑source models) via the abstract `LLM` interface.
- **API Layer**: The FastAPI backend is stateless and can be horizontally scaled behind a load balancer.
- **Asynchronous Processing**: The ingestion pipeline can be offloaded to a background task queue (e.g., Celery) to handle large document batches.
- **Caching**: Embedding generation and cross‑encoder scoring can be cached for repeated queries to reduce latency.

---

## 5. Trade-offs and Design Decisions

| Decision | Trade-off | Justification |
|----------|-----------|---------------|
| **Hybrid Retrieval** (Semantic + BM25) | Adds complexity, but improves recall for specific keywords. | Enterprise documents contain both conceptual topics and exact terminology. |
| **Cross‑Encoder Re‑ranking** | Adds ~200ms latency per query, but significantly boosts precision. | Accuracy is prioritized over speed for this knowledge‑assistant use case. |
| **Local LLM (Llamafile)** | Requires local compute (4.6 GB model), but ensures data privacy. | No API keys required; suitable for confidential enterprise documents. |
| **Overlapping Chunks** | Increases storage, but preserves context across chunk boundaries. | Prevents loss of information when sentences are split. |

---

## 6. Security and Reliability

- All sensitive configurations (API keys, if any) are managed via `.env` and excluded from version control.
- Error handling at the API level prevents crashes; invalid queries or missing documents return graceful messages.
- The system explicitly prevents hallucinations by enforcing a strict system prompt and returning a "not found" message when retrieval is empty.

---

## 7. Future Scalability Roadmap

- **Conversation Memory**: Add a sliding window of previous exchanges for multi‑turn dialogue.
- **Docker Compose**: Containerise the entire stack for one‑click deployment.
- **Evaluation Suite**: Implement precision@k, recall, and faithfulness metrics to measure performance.
- **Cloud Deployment**: Replace ChromaDB with a managed vector database and deploy the LLM via an API gateway.

---

