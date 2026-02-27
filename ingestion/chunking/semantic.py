from __future__ import annotations

from typing import Callable, Dict, List, Sequence

import numpy as np

from ingestion.preprocess import split_sentences


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return float(np.dot(a, b) / denom)


def semantic_chunk_document(
    doc: Dict,
    embed_fn: Callable[[Sequence[str]], np.ndarray],
    similarity_threshold: float = 0.35,
    min_sentences: int = 2,
) -> List[Dict]:
    sentences = split_sentences(doc["text"])
    if not sentences:
        return []
    if len(sentences) == 1:
        return [
            {
                "chunk_id": f"{doc['doc_id']}::semantic::0",
                "doc_id": doc["doc_id"],
                "text": sentences[0],
                "chunking": "semantic",
            }
        ]

    sent_vecs = np.asarray(embed_fn(sentences))
    chunks: List[List[str]] = [[sentences[0]]]

    for i in range(1, len(sentences)):
        sim = _cosine(sent_vecs[i - 1], sent_vecs[i])
        if sim < similarity_threshold and len(chunks[-1]) >= min_sentences:
            chunks.append([sentences[i]])
        else:
            chunks[-1].append(sentences[i])

    out: List[Dict] = []
    for idx, chunk_sents in enumerate(chunks):
        out.append(
            {
                "chunk_id": f"{doc['doc_id']}::semantic::{idx}",
                "doc_id": doc["doc_id"],
                "text": " ".join(chunk_sents),
                "chunking": "semantic",
            }
        )
    return out
