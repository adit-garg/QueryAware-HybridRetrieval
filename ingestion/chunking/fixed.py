from __future__ import annotations

from typing import Dict, List

from ingestion.preprocess import tokenize_words


def fixed_chunk_document(doc: Dict, chunk_size: int = 180) -> List[Dict]:
    words = tokenize_words(doc["text"])
    chunks: List[Dict] = []
    for i in range(0, len(words), chunk_size):
        segment = words[i : i + chunk_size]
        if not segment:
            continue
        chunks.append(
            {
                "chunk_id": f"{doc['doc_id']}::fixed::{len(chunks)}",
                "doc_id": doc["doc_id"],
                "text": " ".join(segment),
                "start_token": i,
                "end_token": i + len(segment),
                "chunking": "fixed",
            }
        )
    return chunks
