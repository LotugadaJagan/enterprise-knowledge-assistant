from langchain_text_splitters import RecursiveCharacterTextSplitter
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