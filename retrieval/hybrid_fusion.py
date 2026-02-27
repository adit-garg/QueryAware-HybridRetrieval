from __future__ import annotations

from typing import Dict, List


def _minmax(values: List[float]) -> List[float]:
    if not values:
        return values
    lo, hi = min(values), max(values)
    if hi - lo < 1e-12:
        return [1.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def weighted_linear_fusion(bm25_hits: List[Dict], dense_hits: List[Dict], alpha: float = 0.5) -> List[Dict]:
    by_id: Dict[str, Dict] = {}

    bm25_scores = _minmax([h.get("bm25_score", 0.0) for h in bm25_hits])
    dense_scores = _minmax([h.get("dense_score", 0.0) for h in dense_hits])

    for hit, score in zip(bm25_hits, bm25_scores):
        key = hit["chunk_id"]
        row = by_id.setdefault(key, dict(hit))
        row["bm25_norm"] = float(score)

    for hit, score in zip(dense_hits, dense_scores):
        key = hit["chunk_id"]
        row = by_id.setdefault(key, dict(hit))
        row["dense_norm"] = float(score)

    fused: List[Dict] = []
    for row in by_id.values():
        b = row.get("bm25_norm", 0.0)
        d = row.get("dense_norm", 0.0)
        row["fusion_score"] = float(alpha * b + (1.0 - alpha) * d)
        fused.append(row)

    fused.sort(key=lambda x: x["fusion_score"], reverse=True)
    return fused


def reciprocal_rank_fusion(bm25_hits: List[Dict], dense_hits: List[Dict], k: int = 60) -> List[Dict]:
    by_id: Dict[str, Dict] = {}

    for rank, hit in enumerate(bm25_hits, start=1):
        key = hit["chunk_id"]
        row = by_id.setdefault(key, dict(hit))
        row["rrf_score"] = row.get("rrf_score", 0.0) + 1.0 / (k + rank)

    for rank, hit in enumerate(dense_hits, start=1):
        key = hit["chunk_id"]
        row = by_id.setdefault(key, dict(hit))
        row["rrf_score"] = row.get("rrf_score", 0.0) + 1.0 / (k + rank)

    fused = list(by_id.values())
    fused.sort(key=lambda x: x.get("rrf_score", 0.0), reverse=True)
    return fused
