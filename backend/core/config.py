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