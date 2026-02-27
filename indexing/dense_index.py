from __future__ import annotations

from typing import Dict, List

import numpy as np
from sentence_transformers import SentenceTransformer


def _normalize(x: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / denom


class DenseIndex:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", normalize: bool = True) -> None:
        self._embedder = SentenceTransformer(model_name)
        self._normalize = normalize
        self._chunks: List[Dict] = []
        self._embeddings: np.ndarray | None = None
        self._faiss_index = None

    def build(self, chunks: List[Dict], use_faiss: bool = False) -> None:
        self._chunks = chunks
        texts = [c["text"] for c in chunks]
        emb = np.asarray(self._embedder.encode(texts, show_progress_bar=False), dtype=np.float32)
        if self._normalize:
            emb = _normalize(emb)
        self._embeddings = emb

        if use_faiss:
            try:
                import faiss

                dim = emb.shape[1]
                index = faiss.IndexFlatIP(dim)
                index.add(emb)
                self._faiss_index = index
            except ImportError:
                self._faiss_index = None

    @property
    def embedder(self) -> SentenceTransformer:
        return self._embedder

    def query(self, query: str, top_k: int = 20) -> List[Dict]:
        if self._embeddings is None:
            raise RuntimeError("Dense index has not been built")

        q = np.asarray(self._embedder.encode([query], show_progress_bar=False), dtype=np.float32)
        if self._normalize:
            q = _normalize(q)

        if self._faiss_index is not None:
            scores, idxs = self._faiss_index.search(q, top_k)
            idxs = idxs[0]
            scores = scores[0]
        else:
            scores_all = self._embeddings @ q[0]
            idxs = np.argsort(-scores_all)[:top_k]
            scores = scores_all[idxs]

        results: List[Dict] = []
        for rank, (idx, score) in enumerate(zip(idxs, scores), start=1):
            row = dict(self._chunks[int(idx)])
            row["dense_score"] = float(score)
            row["dense_rank"] = rank
            results.append(row)
        return results
