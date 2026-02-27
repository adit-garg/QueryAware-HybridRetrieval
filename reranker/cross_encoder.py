from __future__ import annotations

from typing import Dict, List, Optional


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model = None
        self._load_error: Optional[Exception] = None
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(model_name)
        except Exception as exc:  # pragma: no cover - fallback path
            self._load_error = exc

    @staticmethod
    def _lexical_score(query: str, text: str) -> float:
        q = set(query.lower().split())
        t = set(text.lower().split())
        if not q:
            return 0.0
        return len(q & t) / len(q)

    def rerank(self, query: str, hits: List[Dict], top_k: int = 10) -> List[Dict]:
        if not hits:
            return []

        if self._model is None:
            rescored = []
            for h in hits:
                row = dict(h)
                row["rerank_score"] = self._lexical_score(query, h["text"])
                rescored.append(row)
            rescored.sort(key=lambda x: x["rerank_score"], reverse=True)
            return rescored[:top_k]

        pairs = [(query, h["text"]) for h in hits]
        scores = self._model.predict(pairs)

        rescored = []
        for hit, score in zip(hits, scores):
            row = dict(hit)
            row["rerank_score"] = float(score)
            rescored.append(row)

        rescored.sort(key=lambda x: x["rerank_score"], reverse=True)
        return rescored[:top_k]
