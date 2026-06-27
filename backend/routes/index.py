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