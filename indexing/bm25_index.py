from __future__ import annotations

from typing import Dict, List

from rank_bm25 import BM25Okapi

from ingestion.preprocess import tokenize_words


class BM25Index:
    def __init__(self) -> None:
        self._model: BM25Okapi | None = None
        self._chunks: List[Dict] = []
        self._tokenized: List[List[str]] = []

    def build(self, chunks: List[Dict]) -> None:
        self._chunks = chunks
        self._tokenized = [tokenize_words(c["text"]) for c in chunks]
        self._model = BM25Okapi(self._tokenized)

    def query(self, query: str, top_k: int = 20) -> List[Dict]:
        if self._model is None:
            raise RuntimeError("BM25 index has not been built")

        scores = self._model.get_scores(tokenize_words(query))
        order = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)[:top_k]

        results: List[Dict] = []
        for rank, idx in enumerate(order, start=1):
            row = dict(self._chunks[idx])
            row["bm25_score"] = float(scores[idx])
            row["bm25_rank"] = rank
            results.append(row)
        return results
