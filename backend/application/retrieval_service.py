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