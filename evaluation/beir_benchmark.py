from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List

import yaml
from tqdm import tqdm

from evaluation.retrieval_metrics import compute_retrieval_metrics, mrr
from indexing.hybrid_index import HybridIndex
from ingestion.chunking.late_chunking import late_chunk_document
from ingestion.beir_loader import load_beir_dataset, resolve_or_download_beir_dataset
from reranker.cross_encoder import CrossEncoderReranker
from retrieval.bm25_retriever import BM25Retriever
from retrieval.dense_retriever import DenseRetriever
from retrieval.hybrid_fusion import reciprocal_rank_fusion, weighted_linear_fusion
from retrieval.query_expansion import QueryExpander


def _load_yaml(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _aggregate(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    keys = sorted({k for row in rows for k in row.keys()})
    return {k: mean([row[k] for row in rows if k in row]) for k in keys}


def _unique_doc_ids(hits: List[Dict]) -> List[str]:
    seen = set()
    out = []
    for h in hits:
        doc_id = h["doc_id"]
        if doc_id not in seen:
            seen.add(doc_id)
            out.append(doc_id)
    return out


def run_beir_benchmark(
    docs: List[Dict],
    queries: List[Dict],
    config: Dict,
    run_label: str = "",
    show_progress: bool = False,
) -> Dict:
    retrieval_cfg = config.get("retrieval", {})
    chunk_cfg = config.get("chunking", {})
    rerank_cfg = config.get("reranking", {})
    embed_cfg = config.get("embeddings", {})
    eval_cfg = config.get("evaluation", {})
    qe_cfg = retrieval_cfg.get("query_expansion", {})

    k_values = eval_cfg.get("k_values", [1, 3, 5, 10])

    index = HybridIndex(
        embedding_model=embed_cfg.get("model_name", "sentence-transformers/all-MiniLM-L6-v2"),
        normalize=bool(embed_cfg.get("normalize", True)),
    )
    index.build(docs=docs, chunk_cfg=chunk_cfg, use_faiss=bool(embed_cfg.get("use_faiss", False)))

    bm25 = BM25Retriever(index.bm25)
    dense = DenseRetriever(index.dense)
    reranker = CrossEncoderReranker(model_name=rerank_cfg.get("model_name", "cross-encoder/ms-marco-MiniLM-L-6-v2"))
    expander = QueryExpander(
        enabled=bool(qe_cfg.get("enabled", False)),
        synonyms=qe_cfg.get("synonyms"),
        max_extra_terms=int(qe_cfg.get("max_extra_terms", 8)),
    )

    retrieval_rows = []
    timing_rows = []
    rerank_gains = []
    predictions = []

    query_iter: Iterable[Dict]
    if show_progress:
        label = run_label or "beir"
        query_iter = tqdm(queries, desc=f"[{label}] queries", unit="query")
    else:
        query_iter = queries

    for q in query_iter:
        qtext = q["question"]
        relevant_doc_ids = q.get("relevant_doc_ids", [])

        total_start = time.perf_counter()

        t0 = time.perf_counter()
        expansion = expander.expand(qtext)
        retrieval_query = expansion["query"]
        added_terms = expansion["added_terms"]
        query_expansion_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        bm25_hits = bm25.retrieve(retrieval_query, top_k=int(retrieval_cfg.get("top_k_bm25", 50)))
        bm25_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        dense_hits = dense.retrieve(retrieval_query, top_k=int(retrieval_cfg.get("top_k_dense", 50)))
        dense_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        fusion = retrieval_cfg.get("fusion", "rrf")
        if fusion == "weighted":
            fused = weighted_linear_fusion(bm25_hits, dense_hits, alpha=float(retrieval_cfg.get("alpha", 0.5)))
        else:
            fused = reciprocal_rank_fusion(bm25_hits, dense_hits, k=int(retrieval_cfg.get("rrf_k", 60)))
        fusion_ms = (time.perf_counter() - t0) * 1000

        pre_rerank_mrr = mrr(_unique_doc_ids(fused), relevant_doc_ids)

        late_ms = 0.0
        if chunk_cfg.get("strategy") == "late":
            t0 = time.perf_counter()
            embed_fn = lambda texts: index.dense.embedder.encode(texts, show_progress_bar=False)
            late_hits: List[Dict] = []
            for hit in fused[: int(retrieval_cfg.get("top_k_final", 10))]:
                spans = late_chunk_document(
                    doc={"doc_id": hit["doc_id"], "text": hit["text"]},
                    query=qtext,
                    embed_fn=embed_fn,
                    window_sentences=int(chunk_cfg.get("window_sentences", 3)),
                    top_spans=int(chunk_cfg.get("top_spans", 3)),
                )
                for s in spans:
                    base = hit.get("rrf_score", hit.get("fusion_score", 0.0))
                    s["fusion_score"] = float(base * 0.5 + s.get("late_score", 0.0) * 0.5)
                    late_hits.append(s)
            late_hits.sort(key=lambda x: x.get("fusion_score", 0.0), reverse=True)
            fused = late_hits
            late_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        if rerank_cfg.get("enabled", True):
            rerank_top = int(rerank_cfg.get("top_k", retrieval_cfg.get("top_k_final", 10)))
            final_hits = reranker.rerank(qtext, fused[: max(50, rerank_top)], top_k=rerank_top)
        else:
            final_hits = fused[: int(retrieval_cfg.get("top_k_final", 10))]
        rerank_ms = (time.perf_counter() - t0) * 1000

        ranked_doc_ids = _unique_doc_ids(final_hits)
        retrieval_metrics = compute_retrieval_metrics(ranked_doc_ids, relevant_doc_ids, k_values)
        post_rerank_mrr = retrieval_metrics.get("mrr", 0.0)

        if pre_rerank_mrr > 0:
            rerank_gain_pct = ((post_rerank_mrr - pre_rerank_mrr) / pre_rerank_mrr) * 100.0
        else:
            rerank_gain_pct = 100.0 if post_rerank_mrr > 0 else 0.0
        rerank_gains.append(rerank_gain_pct)

        total_ms = (time.perf_counter() - total_start) * 1000
        timing = {
            "query_expansion_ms": query_expansion_ms,
            "bm25_ms": bm25_ms,
            "dense_ms": dense_ms,
            "fusion_ms": fusion_ms,
            "late_chunking_ms": late_ms,
            "rerank_ms": rerank_ms,
            "total_ms": total_ms,
        }

        retrieval_rows.append(retrieval_metrics)
        timing_rows.append(timing)
        predictions.append(
            {
                "id": q["id"],
                "question": qtext,
                "retrieval_query": retrieval_query,
                "query_expansion_terms": added_terms,
                "relevant_doc_ids": relevant_doc_ids,
                "ranked_doc_ids": ranked_doc_ids,
                "retrieval_metrics": retrieval_metrics,
                "timing": timing,
                "rerank_gain_pct": rerank_gain_pct,
            }
        )

    return {
        "num_queries": len(queries),
        "config": config,
        "summary": {
            "retrieval": _aggregate(retrieval_rows),
            "timing_ms": _aggregate(timing_rows),
            "rerank_gain_pct_avg": mean(rerank_gains) if rerank_gains else 0.0,
        },
        "predictions": predictions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BEIR retrieval benchmark")
    parser.add_argument("--dataset", default="fiqa", help="BEIR dataset name, e.g. fiqa")
    parser.add_argument("--beir-root", default="data/beir", help="Root directory for BEIR datasets")
    parser.add_argument("--data-folder", default="", help="Optional direct dataset folder path")
    parser.add_argument("--split", default="test", help="BEIR split (train/dev/test)")
    parser.add_argument("--max-queries", type=int, default=0, help="Optional cap on number of queries (0 = all)")
    parser.add_argument("--config", required=True, help="Path to retrieval YAML config")
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument("--force-download", action="store_true", help="Force re-download dataset")
    parser.add_argument("--exclude-title", action="store_true", help="Do not prepend title to document text")
    args = parser.parse_args()

    config = _load_yaml(args.config)

    if args.data_folder:
        data_folder = args.data_folder
    else:
        data_folder = resolve_or_download_beir_dataset(
            dataset=args.dataset,
            beir_root=args.beir_root,
            force_download=bool(args.force_download),
        )

    docs, queries = load_beir_dataset(
        data_folder=data_folder,
        split=args.split,
        include_title=not bool(args.exclude_title),
    )
    if args.max_queries and args.max_queries > 0:
        queries = queries[: args.max_queries]

    results = run_beir_benchmark(docs=docs, queries=queries, config=config)
    results["beir_dataset"] = args.dataset
    results["beir_split"] = args.split
    results["beir_data_folder"] = data_folder

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
