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