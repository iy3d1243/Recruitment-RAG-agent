from __future__ import annotations

import os
from typing import List, Tuple

import faiss
import numpy as np


class FaissVectorStore:
    def __init__(self, dim: int, index_path: str) -> None:
        self.dim = dim
        self.index_path = index_path
        self.texts: List[str] = []
        self._index = faiss.IndexFlatIP(dim)

    @staticmethod
    def _normalize(vecs: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
        return vecs / norms

    def add(self, embeddings: List[List[float]], texts: List[str]) -> None:
        if not embeddings:
            return
        arr = np.array(embeddings, dtype=np.float32)
        arr = self._normalize(arr)
        self._index.add(arr)
        self.texts.extend(texts)

    def search(self, query_emb: List[float], top_k: int = 5) -> List[Tuple[str, float]]:
        q = np.array([query_emb], dtype=np.float32)
        q = self._normalize(q)
        scores, idxs = self._index.search(q, top_k)
        results: List[Tuple[str, float]] = []
        for i, score in zip(idxs[0], scores[0]):
            if i == -1:
                continue
            results.append((self.texts[i], float(score)))
        return results

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.index_path) or ".", exist_ok=True)
        faiss.write_index(self._index, self.index_path)
        meta_path = self.index_path + ".meta.txt"
        with open(meta_path, "w", encoding="utf-8") as f:
            for t in self.texts:
                f.write(t.replace("\n", " ") + "\n")

    def load(self) -> None:
        if os.path.exists(self.index_path):
            self._index = faiss.read_index(self.index_path)
        meta_path = self.index_path + ".meta.txt"
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8", errors="ignore") as f:
                self.texts = [line.strip() for line in f if line.strip()]

