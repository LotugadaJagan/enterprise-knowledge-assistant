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