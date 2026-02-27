from __future__ import annotations

from typing import Dict, List

from indexing.dense_index import DenseIndex


class DenseRetriever:
    def __init__(self, index: DenseIndex):
        self.index = index

    def retrieve(self, query: str, top_k: int = 50) -> List[Dict]:
        return self.index.query(query=query, top_k=top_k)
