import os
import json
import hashlib
from typing import Dict, List, Optional

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_random_exponential


class MistralEmbeddingsClient:
    def __init__(self, api_key_env: str = "MISTRAL_API_KEY", model: str = "mistral-embed", cache_dir: Optional[str] = ".cache") -> None:
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(f"Missing {api_key_env} environment variable for Mistral API key")
        self.api_key = api_key
        self.model = model
        self.client = httpx.Client(base_url="https://api.mistral.ai/v1", timeout=60)
        self.cache_dir = cache_dir
        self._cache: Dict[str, List[float]] = {}
        self._cache_path: Optional[str] = None
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            self._cache_path = os.path.join(cache_dir, f"embeddings_{self.model}.jsonl")
            if os.path.exists(self._cache_path):
                try:
                    with open(self._cache_path, "r", encoding="utf-8", errors="ignore") as f:
                        for line in f:
                            try:
                                obj = json.loads(line)
                                if obj.get("model") == self.model and "key" in obj and "embedding" in obj:
                                    self._cache[obj["key"]] = obj["embedding"]
                            except Exception:
                                continue
                except Exception:
                    # ignore cache load errors
                    pass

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

    @staticmethod
    def _hash_key(text: str, model: str) -> str:
        h = hashlib.sha256()
        h.update(model.encode("utf-8"))
        h.update(b"::")
        h.update(text.encode("utf-8", errors="ignore"))
        return h.hexdigest()

    def _cache_write(self, key: str, embedding: List[float]) -> None:
        if not self._cache_path:
            return
        try:
            with open(self._cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"model": self.model, "key": key, "embedding": embedding}) + "\n")
        except Exception:
            pass

    def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        if not texts:
            return []
        # Serve from cache where possible
        keys = [self._hash_key(t, self.model) for t in texts]
        outputs: List[Optional[List[float]]] = [None] * len(texts)
        to_fetch: List[str] = []
        to_fetch_indices: List[int] = []
        for idx, (k, t) in enumerate(zip(keys, texts)):
            if k in self._cache:
                outputs[idx] = self._cache[k]
            else:
                to_fetch.append(t)
                to_fetch_indices.append(idx)

        # Fetch missing via API in batches
        for i in range(0, len(to_fetch), batch_size):
            batch = to_fetch[i : i + batch_size]
            embs = self._embed_batch(batch)
            for j, emb in enumerate(embs):
                orig_idx = to_fetch_indices[i + j]
                k = keys[orig_idx]
                outputs[orig_idx] = emb
                self._cache[k] = emb
                self._cache_write(k, emb)

        # All should be filled now
        return [e or [] for e in outputs]

