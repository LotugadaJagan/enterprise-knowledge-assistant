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
        
        context_text = "\n\n".join([
            f"Source {i+1}: {c['text']}" for i, c in enumerate(context_chunks)
        ])
        
        system = "You are a helpful assistant. Answer based ONLY on the context. If the answer is not in the context, say 'I could not find this information in the provided documents.' Always cite sources like [Source 1]."
        
        prompt = f"{system}\n\nContext:\n{context_text}\n\nQuestion: {query}\nAnswer:"
        
        response = await self.llm.generate(prompt)
        
        avg_conf = sum(c.get("rerank_score", 0) for c in context_chunks) / len(context_chunks)
        
        return Answer(
            text=response,
            sources=context_chunks,
            confidence=round(avg_conf, 3)
        )