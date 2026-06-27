import os

# Define all files and their content
files = {
    "backend/__init__.py": "",
    "backend/domain/__init__.py": "",
    "backend/domain/entities.py": """
from dataclasses import dataclass
from typing import Dict, Any, List, Optional

@dataclass
class Chunk:
    text: str
    metadata: Dict[str, Any]

@dataclass
class Document:
    filename: str
    content: str
    chunks: Optional[List[Chunk]] = None

@dataclass
class Answer:
    text: str
    sources: List[Dict]
    confidence: float
""",
    "backend/domain/interfaces.py": """
from abc import ABC, abstractmethod
from typing import List, Dict, Any
from .entities import Chunk

class DocumentLoader(ABC):
    @abstractmethod
    def load(self, file_path: str) -> str:
        pass

class Chunker(ABC):
    @abstractmethod
    def chunk(self, text: str, metadata: Dict[str, Any]) -> List[Chunk]:
        pass

class Embedder(ABC):
    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]:
        pass

class VectorStore(ABC):
    @abstractmethod
    def add(self, chunks: List[Chunk], embeddings: List[List[float]]):
        pass
    @abstractmethod
    def search(self, query_embedding: List[float], k: int) -> List[Dict]:
        pass

class KeywordStore(ABC):
    @abstractmethod
    def index(self, corpus: List[str], metadatas: List[Dict]):
        pass
    @abstractmethod
    def search(self, query: str, k: int) -> List[Dict]:
        pass

class Reranker(ABC):
    @abstractmethod
    def rerank(self, query: str, candidates: List[Dict], top_k: int) -> List[Dict]:
        pass

class LLM(ABC):
    @abstractmethod
    async def generate(self, prompt: str) -> str:
        pass
""",
    "backend/adapters/__init__.py": "",
    "backend/adapters/document_loaders/__init__.py": "",
    "backend/adapters/document_loaders/pdf_loader.py": """
import PyPDF2
from backend.domain.interfaces import DocumentLoader

class PDFLoader(DocumentLoader):
    def load(self, file_path: str) -> str:
        text = ""
        with open(file_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text += page.extract_text() or ""
        return text
""",
    "backend/adapters/document_loaders/docx_loader.py": """
import docx
from backend.domain.interfaces import DocumentLoader

class DocxLoader(DocumentLoader):
    def load(self, file_path: str) -> str:
        doc = docx.Document(file_path)
        return "\\n".join([p.text for p in doc.paragraphs])
""",
    "backend/adapters/document_loaders/txt_loader.py": """
from backend.domain.interfaces import DocumentLoader

class TxtLoader(DocumentLoader):
    def load(self, file_path: str) -> str:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
""",
    "backend/adapters/chunkers/__init__.py": "",
    "backend/adapters/chunkers/recursive_chunker.py": """
from langchain.text_splitter import RecursiveCharacterTextSplitter
from backend.domain.interfaces import Chunker
from backend.domain.entities import Chunk
from backend.core.config import settings

class RecursiveChunker(Chunker):
    def chunk(self, text: str, metadata: dict) -> list:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP
        )
        texts = splitter.split_text(text)
        chunks = []
        for i, t in enumerate(texts):
            m = metadata.copy()
            m["chunk_id"] = i
            chunks.append(Chunk(text=t, metadata=m))
        return chunks
""",
    "backend/adapters/embeddings/__init__.py": "",
    "backend/adapters/embeddings/sentence_transformer_embedder.py": """
from sentence_transformers import SentenceTransformer
from backend.domain.interfaces import Embedder
from backend.core.config import settings

class SentenceTransformerEmbedder(Embedder):
    def __init__(self):
        self.model = SentenceTransformer(settings.EMBEDDING_MODEL)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, convert_to_numpy=True).tolist()
""",
    "backend/adapters/vector_store/__init__.py": "",
    "backend/adapters/vector_store/chromadb_store.py": """
import chromadb
from chromadb.config import Settings as ChromaSettings
from backend.domain.interfaces import VectorStore
from backend.core.config import settings
import uuid
from typing import List, Dict

class ChromaDBStore(VectorStore):
    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=settings.CHROMA_PERSIST_DIR,
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(
            name=settings.COLLECTION_NAME
        )

    def add(self, chunks: List, embeddings: List[List[float]]):
        ids = [str(uuid.uuid4()) for _ in chunks]
        documents = [c.text for c in chunks]
        metadatas = [c.metadata for c in chunks]
        self.collection.add(
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )

    def search(self, query_embedding: List[float], k: int) -> List[Dict]:
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"]
        )
        hits = []
        for i in range(len(results["ids"][0])):
            hits.append({
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "score": 1 - results["distances"][0][i]
            })
        return hits
""",
    "backend/adapters/keyword_store/__init__.py": "",
    "backend/adapters/keyword_store/bm25_store.py": """
from rank_bm25 import BM25Okapi
from backend.domain.interfaces import KeywordStore
import nltk
from nltk.tokenize import word_tokenize
from typing import List, Dict

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

class BM25Store(KeywordStore):
    def __init__(self):
        self.index = None
        self.corpus = []
        self.metadatas = []

    def index(self, corpus: List[str], metadatas: List[Dict]):
        self.corpus = corpus
        self.metadatas = metadatas
        tokenized = [word_tokenize(doc.lower()) for doc in corpus]
        self.index = BM25Okapi(tokenized)

    def search(self, query: str, k: int) -> List[Dict]:
        if not self.index:
            return []
        tokenized_query = word_tokenize(query.lower())
        scores = self.index.get_scores(tokenized_query)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        results = []
        for idx in top_indices:
            results.append({
                "text": self.corpus[idx],
                "metadata": self.metadatas[idx] if idx < len(self.metadatas) else {},
                "score": float(scores[idx])
            })
        return results
""",
    "backend/adapters/reranker/__init__.py": "",
    "backend/adapters/reranker/cross_encoder_reranker.py": """
from sentence_transformers import CrossEncoder
from backend.domain.interfaces import Reranker
from backend.core.config import settings

class CrossEncoderReranker(Reranker):
    def __init__(self):
        self.model = CrossEncoder(settings.RERANKER_MODEL)

    def rerank(self, query: str, candidates: List[Dict], top_k: int) -> List[Dict]:
        if not candidates:
            return []
        pairs = [(query, c["text"]) for c in candidates]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        result = []
        for cand, score in ranked[:top_k]:
            cand["rerank_score"] = float(score)
            result.append(cand)
        return result
""",
    "backend/adapters/llm/__init__.py": "",
    "backend/adapters/llm/llamafile_llm.py": """
import httpx
from backend.domain.interfaces import LLM
from backend.core.config import settings

class LlamafileLLM(LLM):
    def __init__(self):
        self.base_url = settings.LLAMAFILE_BASE_URL
        self.model = settings.LLAMAFILE_MODEL

    async def generate(self, prompt: str) -> str:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{self.base_url}/v1/chat/completions",
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "stream": False
                }
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]
""",
    "backend/application/__init__.py": "",
    "backend/application/retrieval_service.py": """
from backend.domain.interfaces import VectorStore, KeywordStore, Reranker, Embedder
from backend.core.config import settings
from typing import List, Dict

class RetrievalService:
    def __init__(self, vector_store: VectorStore, keyword_store: KeywordStore,
                 embedder: Embedder, reranker: Reranker):
        self.vector_store = vector_store
        self.keyword_store = keyword_store
        self.embedder = embedder
        self.reranker = reranker

    async def retrieve(self, query: str) -> List[Dict]:
        emb = self.embedder.embed([query])[0]
        semantic = self.vector_store.search(emb, settings.TOP_K_SEMANTIC)
        keyword = self.keyword_store.search(query, settings.TOP_K_BM25)
        
        combined = semantic + keyword
        seen = set()
        deduped = []
        for item in combined:
            if item["text"] not in seen:
                seen.add(item["text"])
                deduped.append(item)
        
        reranked = self.reranker.rerank(query, deduped, settings.TOP_K_RERANK)
        return reranked
""",
    "backend/application/generation_service.py": """
from backend.domain.interfaces import LLM
from backend.domain.entities import Answer
from typing import List, Dict

class GenerationService:
    def __init__(self, llm: LLM):
        self.llm = llm

    async def generate(self, query: str, context_chunks: List[Dict]) -> Answer:
        if not context_chunks:
            return Answer(
                text="I could not find this information in the provided documents.",
                sources=[],
                confidence=0.0
            )
        
        context_text = "\\n\\n".join([
            f"Source {i+1}: {c['text']}" for i, c in enumerate(context_chunks)
        ])
        
        system = "You are a helpful assistant. Answer based ONLY on the context. If the answer is not in the context, say 'I could not find this information in the provided documents.' Always cite sources like [Source 1]."
        
        prompt = f"{system}\\n\\nContext:\\n{context_text}\\n\\nQuestion: {query}\\nAnswer:"
        
        response = await self.llm.generate(prompt)
        
        avg_conf = sum(c.get("rerank_score", 0) for c in context_chunks) / len(context_chunks)
        
        return Answer(
            text=response,
            sources=context_chunks,
            confidence=round(avg_conf, 3)
        )
""",
    "backend/application/ingestion_service.py": """
from backend.domain.interfaces import DocumentLoader, Chunker, Embedder, VectorStore, KeywordStore
from backend.domain.entities import Chunk
import os
from typing import List, Dict

class IngestionService:
    def __init__(self, loader: DocumentLoader, chunker: Chunker,
                 embedder: Embedder, vector_store: VectorStore,
                 keyword_store: KeywordStore):
        self.loader = loader
        self.chunker = chunker
        self.embedder = embedder
        self.vector_store = vector_store
        self.keyword_store = keyword_store
        self.all_chunks: List[Chunk] = []

    async def ingest(self, file_path: str, metadata: Dict) -> int:
        text = self.loader.load(file_path)
        chunks = self.chunker.chunk(text, metadata)
        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed(texts)
        self.vector_store.add(chunks, embeddings)
        self.all_chunks.extend(chunks)
        corpus = [c.text for c in self.all_chunks]
        metadatas = [c.metadata for c in self.all_chunks]
        self.keyword_store.index(corpus, metadatas)
        return len(chunks)
""",
    "backend/routes/__init__.py": "",
    "backend/routes/upload.py": """
from fastapi import APIRouter, UploadFile, File
import os
import shutil

router = APIRouter()
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@router.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    return {"filename": file.filename, "path": file_path}
""",
    "backend/routes/index.py": """
from fastapi import APIRouter
from backend.application.ingestion_service import IngestionService
from backend.adapters.document_loaders.pdf_loader import PDFLoader
from backend.adapters.document_loaders.docx_loader import DocxLoader
from backend.adapters.document_loaders.txt_loader import TxtLoader
from backend.adapters.chunkers.recursive_chunker import RecursiveChunker
from backend.adapters.embeddings.sentence_transformer_embedder import SentenceTransformerEmbedder
from backend.adapters.vector_store.chromadb_store import ChromaDBStore
from backend.adapters.keyword_store.bm25_store import BM25Store
import os

router = APIRouter()
UPLOAD_DIR = "uploads"

@router.post("/index")
async def index_documents():
    embedder = SentenceTransformerEmbedder()
    vector_store = ChromaDBStore()
    keyword_store = BM25Store()
    chunker = RecursiveChunker()
    
    loader_map = {
        ".pdf": PDFLoader(),
        ".docx": DocxLoader(),
        ".txt": TxtLoader()
    }
    
    ingestion = IngestionService(None, chunker, embedder, vector_store, keyword_store)
    
    files = os.listdir(UPLOAD_DIR) if os.path.exists(UPLOAD_DIR) else []
    if not files:
        return {"message": "No files to index"}
    
    total_chunks = 0
    for f in files:
        ext = os.path.splitext(f)[1].lower()
        if ext not in loader_map:
            continue
        loader = loader_map[ext]
        ingestion.loader = loader
        file_path = os.path.join(UPLOAD_DIR, f)
        metadata = {"doc_name": f, "page": 1}
        chunks = await ingestion.ingest(file_path, metadata)
        total_chunks += chunks
    
    return {"message": f"Indexed {total_chunks} chunks from {len(files)} files"}
""",
    "backend/routes/ask.py": """
from fastapi import APIRouter
from pydantic import BaseModel
from backend.application.retrieval_service import RetrievalService
from backend.application.generation_service import GenerationService
from backend.adapters.llm.llamafile_llm import LlamafileLLM
from backend.adapters.embeddings.sentence_transformer_embedder import SentenceTransformerEmbedder
from backend.adapters.vector_store.chromadb_store import ChromaDBStore
from backend.adapters.keyword_store.bm25_store import BM25Store
from backend.adapters.reranker.cross_encoder_reranker import CrossEncoderReranker

router = APIRouter()

embedder = SentenceTransformerEmbedder()
vector_store = ChromaDBStore()
keyword_store = BM25Store()
reranker = CrossEncoderReranker()
llm = LlamafileLLM()

retrieval_service = RetrievalService(vector_store, keyword_store, embedder, reranker)
generation_service = GenerationService(llm)

class AskRequest(BaseModel):
    question: str

class AskResponse(BaseModel):
    answer: str
    sources: list
    confidence: float

@router.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest):
    chunks = await retrieval_service.retrieve(request.question)
    answer_obj = await generation_service.generate(request.question, chunks)
    return AskResponse(
        answer=answer_obj.text,
        sources=answer_obj.sources,
        confidence=answer_obj.confidence
    )
""",
    "backend/routes/health.py": """
from fastapi import APIRouter

router = APIRouter()

@router.get("/health")
async def health():
    return {"status": "ok"}
""",
    "backend/core/__init__.py": "",
    "backend/core/config.py": """
from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    LLM_PROVIDER: str = "llamafile"
    LLAMAFILE_BASE_URL: str = "http://localhost:8080"
    LLAMAFILE_MODEL: str = "llama"
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    CHROMA_PERSIST_DIR: str = "./chroma_db"
    COLLECTION_NAME: str = "documents"
    TOP_K_SEMANTIC: int = 10
    TOP_K_BM25: int = 10
    TOP_K_RERANK: int = 3
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 50
    LOG_LEVEL: str = "INFO"

    class Config:
        env_file = ".env"

settings = Settings()
""",
    "backend/core/logging.py": """
import logging

def setup_logging():
    logging.basicConfig(level=logging.INFO)
    logging.info("Logging configured")
""",
    "backend/core/exceptions.py": "",
    "backend/utils/__init__.py": "",
    "backend/utils/file_utils.py": "",
    "backend/utils/text_utils.py": "",
    "backend/main.py": """
from fastapi import FastAPI
from backend.routes import upload, index, ask, health

app = FastAPI(title="Enterprise Knowledge Assistant API")

app.include_router(upload.router)
app.include_router(index.router)
app.include_router(ask.router)
app.include_router(health.router)

@app.get("/")
async def root():
    return {"message": "Enterprise Knowledge Assistant API"}
""",
    "frontend/__init__.py": "",
    "frontend/streamlit_app.py": """
import streamlit as st
import requests

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Enterprise Knowledge Assistant", layout="wide")
st.title("📚 Enterprise Knowledge Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Document Management")
    uploaded_file = st.file_uploader("Upload", type=["pdf", "docx", "txt"])
    if uploaded_file:
        files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
        resp = requests.post(f"{API_URL}/upload", files=files)
        if resp.status_code == 200:
            st.success("Uploaded!")
            if st.button("Build Index"):
                idx_resp = requests.post(f"{API_URL}/index")
                if idx_resp.status_code == 200:
                    st.success("Index built!")
    
    if st.button("Clear Chat"):
        st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg and msg["sources"]:
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.write(f"- {s['metadata'].get('doc_name', 'Unknown')}, conf: {s.get('rerank_score', 0):.2f}")

if prompt := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    resp = requests.post(f"{API_URL}/ask", json={"question": prompt})
    if resp.status_code == 200:
        data = resp.json()
        with st.chat_message("assistant"):
            st.markdown(data["answer"])
            if data["sources"]:
                with st.expander("Sources"):
                    for s in data["sources"]:
                        st.write(f"- {s['metadata'].get('doc_name', 'Unknown')}, conf: {s.get('rerank_score', 0):.2f}")
        st.session_state.messages.append({"role": "assistant", "content": data["answer"], "sources": data["sources"]})
"""
}

# Create directories and files
for path, content in files.items():
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(content.strip() if content else "")
    print(f"Created {path}")

print("✅ All files created successfully!")
