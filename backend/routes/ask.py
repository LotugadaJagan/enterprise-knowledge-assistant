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