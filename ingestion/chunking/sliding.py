from __future__ import annotations

from typing import Dict, List

from ingestion.preprocess import tokenize_words


def sliding_chunk_document(doc: Dict, chunk_size: int = 180, overlap: int = 40) -> List[Dict]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be < chunk_size")

    words = tokenize_words(doc["text"])
    step = chunk_size - overlap
    chunks: List[Dict] = []
    for i in range(0, len(words), step):
        segment = words[i : i + chunk_size]
        if not segment:
            continue
        chunks.append(
            {
                "chunk_id": f"{doc['doc_id']}::sliding::{len(chunks)}",
                "doc_id": doc["doc_id"],
                "text": " ".join(segment),
                "start_token": i,
                "end_token": i + len(segment),
                "chunking": "sliding",
            }
        )
        if i + chunk_size >= len(words):
            break
    return chunks
