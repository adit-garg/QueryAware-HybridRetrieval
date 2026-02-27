from __future__ import annotations

from typing import Dict, List

from indexing.bm25_index import BM25Index


class BM25Retriever:
    def __init__(self, index: BM25Index):
        self.index = index

    def retrieve(self, query: str, top_k: int = 50) -> List[Dict]:
        return self.index.query(query=query, top_k=top_k)
