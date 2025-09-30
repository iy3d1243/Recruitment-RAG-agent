from __future__ import annotations

import json
from typing import Dict, List, Optional

from rapidfuzz import fuzz

from .rag_agent import MistralChatClient


def lexical_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return float(fuzz.token_set_ratio(a, b)) / 100.0


def build_score_prompt(template: str, job_description: Optional[str], retrieved_context: str) -> str:
    jd_text = job_description or "(No job description provided)"
    return template.replace("{job_description}", jd_text).replace("{retrieved_context}", retrieved_context)


def evaluate_fit(chat: MistralChatClient, prompt_template: str, job_description: Optional[str], retrieved_context: str) -> Dict:
    user_prompt = build_score_prompt(prompt_template, job_description, retrieved_context)
    messages = [
        {"role": "user", "content": user_prompt},
    ]
    content = chat.complete(messages)
    try:
        return json.loads(content)
    except Exception:
        # best-effort JSON recovery
        start = content.find("{")
        end = content.rfind("}")
        if start != -1 and end != -1:
            try:
                return json.loads(content[start : end + 1])
            except Exception:
                pass
        return {"score": 0, "strengths": [], "weaknesses": [], "questions": []}


def blend_scores(embedding_score: float, lexical_score: float) -> int:
    # Weighted blend; embedding_score expected as cosine similarity in [0,1]
    blended = 0.7 * embedding_score + 0.3 * lexical_score
    return max(0, min(100, int(round(blended * 100))))

