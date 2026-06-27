import httpx
from backend.domain.interfaces import LLM
from backend.core.config import settings

class LlamafileLLM(LLM):
    def __init__(self):
        self.base_url = settings.LLAMAFILE_BASE_URL
        self.model = settings.LLAMAFILE_MODEL

    async def generate(self, prompt: str) -> str:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{self.base_url}/v1/chat/completions",
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "stream": False
                }
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]