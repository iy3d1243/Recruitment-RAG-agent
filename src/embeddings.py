import os
from typing import List

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_random_exponential


class MistralEmbeddingsClient:
    def __init__(self, api_key_env: str = "MISTRAL_API_KEY", model: str = "mistral-embed") -> None:
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(f"Missing {api_key_env} environment variable for Mistral API key")
        self.api_key = api_key
        self.model = model
        self.client = httpx.Client(base_url="https://api.mistral.ai/v1", timeout=60)

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        if isinstance(exc, httpx.HTTPStatusError):
            code = exc.response.status_code
            return code in (429, 500, 502, 503, 504)
        if isinstance(exc, httpx.HTTPError):
            return True
        return False

    @retry(reraise=True, stop=stop_after_attempt(6), wait=wait_random_exponential(multiplier=1, max=10), retry=retry_if_exception(_is_retryable))
    def _embed_batch(self, batch: List[str]) -> List[List[float]]:
        payload = {"model": self.model, "input": batch}
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        resp = self.client.post("/embeddings", json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        return [row["embedding"] for row in data.get("data", [])]

    def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        if not texts:
            return []
        all_embs: List[List[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            embs = self._embed_batch(batch)
            all_embs.extend(embs)
        return all_embs

