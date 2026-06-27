from sentence_transformers import CrossEncoder
from backend.domain.interfaces import Reranker
from backend.core.config import settings
from typing import List, Dict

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
