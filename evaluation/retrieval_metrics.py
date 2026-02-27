from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence


def precision_at_k(ranked_doc_ids: Sequence[str], relevant_doc_ids: Iterable[str], k: int) -> float:
    rel = set(relevant_doc_ids)
    if k <= 0:
        return 0.0
    top = ranked_doc_ids[:k]
    if not top:
        return 0.0
    hits = sum(1 for d in top if d in rel)
    return hits / k


def recall_at_k(ranked_doc_ids: Sequence[str], relevant_doc_ids: Iterable[str], k: int) -> float:
    rel = set(relevant_doc_ids)
    if not rel:
        return 0.0
    top = ranked_doc_ids[:k]
    hits = sum(1 for d in top if d in rel)
    return hits / len(rel)


def mrr(ranked_doc_ids: Sequence[str], relevant_doc_ids: Iterable[str]) -> float:
    rel = set(relevant_doc_ids)
    if not rel:
        return 0.0
    for i, d in enumerate(ranked_doc_ids, start=1):
        if d in rel:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked_doc_ids: Sequence[str], relevant_doc_ids: Iterable[str], k: int) -> float:
    rel = set(relevant_doc_ids)
    if not rel:
        return 0.0

    dcg = 0.0
    for i, d in enumerate(ranked_doc_ids[:k], start=1):
        gain = 1.0 if d in rel else 0.0
        dcg += gain / math.log2(i + 1)

    ideal_hits = min(len(rel), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    if idcg == 0:
        return 0.0
    return dcg / idcg


def compute_retrieval_metrics(
    ranked_doc_ids: Sequence[str], relevant_doc_ids: Iterable[str], k_values: List[int]
) -> Dict[str, float]:
    out: Dict[str, float] = {"mrr": mrr(ranked_doc_ids, relevant_doc_ids)}
    for k in k_values:
        out[f"precision@{k}"] = precision_at_k(ranked_doc_ids, relevant_doc_ids, k)
        out[f"recall@{k}"] = recall_at_k(ranked_doc_ids, relevant_doc_ids, k)
        out[f"ndcg@{k}"] = ndcg_at_k(ranked_doc_ids, relevant_doc_ids, k)
    return out
