from sentence_transformers import SentenceTransformer
from backend.domain.interfaces import Embedder
from backend.core.config import settings

class SentenceTransformerEmbedder(Embedder):
    def __init__(self):
        self.model = SentenceTransformer(settings.EMBEDDING_MODEL)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, convert_to_numpy=True).tolist()