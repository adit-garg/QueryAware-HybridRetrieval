from __future__ import annotations

from typing import Dict, List

from ingestion.chunking.fixed import fixed_chunk_document
from ingestion.chunking.semantic import semantic_chunk_document
from ingestion.chunking.sliding import sliding_chunk_document
from indexing.bm25_index import BM25Index
from indexing.dense_index import DenseIndex


class HybridIndex:
    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        normalize: bool = True,
    ) -> None:
        self.bm25 = BM25Index()
        self.dense = DenseIndex(model_name=embedding_model, normalize=normalize)
        self.chunks: List[Dict] = []

    def _embed_fn(self, texts: List[str]):
        return self.dense.embedder.encode(texts, show_progress_bar=False)

    def build(self, docs: List[Dict], chunk_cfg: Dict, use_faiss: bool = False) -> List[Dict]:
        strategy = chunk_cfg.get("strategy", "fixed")
        chunks: List[Dict] = []

        for doc in docs:
            if strategy == "fixed":
                chunks.extend(fixed_chunk_document(doc, chunk_size=int(chunk_cfg.get("chunk_size", 180))))
            elif strategy == "sliding":
                chunks.extend(
                    sliding_chunk_document(
                        doc,
                        chunk_size=int(chunk_cfg.get("chunk_size", 180)),
                        overlap=int(chunk_cfg.get("overlap", 40)),
                    )
                )
            elif strategy == "semantic":
                chunks.extend(
                    semantic_chunk_document(
                        doc,
                        embed_fn=self._embed_fn,
                        similarity_threshold=float(chunk_cfg.get("semantic_threshold", 0.35)),
                        min_sentences=int(chunk_cfg.get("min_sentences", 2)),
                    )
                )
            elif strategy == "late":
                chunks.append(
                    {
                        "chunk_id": f"{doc['doc_id']}::late::full",
                        "doc_id": doc["doc_id"],
                        "text": doc["text"],
                        "chunking": "late_full_doc",
                    }
                )
            else:
                raise ValueError(f"Unsupported chunking strategy: {strategy}")

        self.chunks = chunks
        self.bm25.build(chunks)
        self.dense.build(chunks, use_faiss=use_faiss)
        return chunks
