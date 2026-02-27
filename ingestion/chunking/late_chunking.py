from __future__ import annotations

from typing import Callable, Dict, List, Sequence

import numpy as np

from ingestion.preprocess import split_sentences


def _normalize(vectors: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12
    return vectors / denom


def late_chunk_document(
    doc: Dict,
    query: str,
    embed_fn: Callable[[Sequence[str]], np.ndarray],
    window_sentences: int = 3,
    top_spans: int = 3,
) -> List[Dict]:
    """
    Late chunking strategy:
    1) Keep full document indexed during retrieval.
    2) After retrieval, segment into sentence windows.
    3) Score windows against query embedding and keep highest spans.
    """
    sentences = split_sentences(doc["text"])
    if not sentences:
        return []

    windows: List[str] = []
    indices: List[tuple[int, int]] = []
    for i in range(0, len(sentences)):
        j = min(i + window_sentences, len(sentences))
        windows.append(" ".join(sentences[i:j]))
        indices.append((i, j))

    span_emb = np.asarray(embed_fn(windows))
    query_emb = np.asarray(embed_fn([query]))[0]

    span_emb = _normalize(span_emb)
    query_emb = query_emb / (np.linalg.norm(query_emb) + 1e-12)

    scores = span_emb @ query_emb
    best_idx = np.argsort(-scores)[:top_spans]

    out: List[Dict] = []
    for rank, idx in enumerate(best_idx):
        start, end = indices[int(idx)]
        out.append(
            {
                "chunk_id": f"{doc['doc_id']}::late::{rank}",
                "doc_id": doc["doc_id"],
                "text": windows[int(idx)],
                "start_sentence": int(start),
                "end_sentence": int(end),
                "late_score": float(scores[int(idx)]),
                "chunking": "late",
            }
        )
    return out
