from __future__ import annotations

import os
from typing import List, Optional

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_random_exponential


class MistralChatClient:
    def __init__(self, api_key_env: str = "MISTRAL_API_KEY", model: str = "mistral-large-latest") -> None:
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(f"Missing {api_key_env} environment variable for Mistral API key")
        self.api_key = api_key
        self.model = model
        self.client = httpx.Client(base_url="https://api.mistral.ai/v1", timeout=120)

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        if isinstance(exc, httpx.HTTPStatusError):
            code = exc.response.status_code
            return code in (429, 500, 502, 503, 504)
        if isinstance(exc, httpx.HTTPError):
            return True
        return False

    @retry(reraise=True, stop=stop_after_attempt(6), wait=wait_random_exponential(multiplier=1, max=10), retry=retry_if_exception(_is_retryable))
    def complete(self, messages: List[dict]) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
        }
        resp = self.client.post("/chat/completions", json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()


def load_prompt(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


class RagAgent:
    def __init__(self, chat: MistralChatClient, system_prompt: str, qa_prompt_template: str, top_k: int = 5) -> None:
        self.chat = chat
        self.system_prompt = system_prompt
        self.qa_prompt_template = qa_prompt_template
        self.top_k = top_k

    def answer(self, question: str, retrieved_context: str) -> str:
        qa_prompt = self.qa_prompt_template.replace("{retrieved_context}", retrieved_context).replace("{question}", question)
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": qa_prompt},
        ]
        return self.chat.complete(messages)

