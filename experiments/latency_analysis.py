from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd
import yaml

from evaluation.benchmark_runner import run_benchmark
from ingestion.loader import load_documents, load_queries


def _load_yaml(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _parse_chunk_sizes(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Quality vs latency analysis")
    parser.add_argument("--docs", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--config", default="configs/retrieval.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--chunk-sizes", default="120,180,240")
    args = parser.parse_args()

    docs = load_documents(args.docs)
    queries = load_queries(args.queries)
    base = _load_yaml(args.config)

    rows = []
    for size in _parse_chunk_sizes(args.chunk_sizes):
        cfg = copy.deepcopy(base)
        cfg.setdefault("chunking", {})
        cfg["chunking"]["chunk_size"] = size
        if cfg["chunking"].get("strategy") == "late":
            cfg["chunking"]["strategy"] = "fixed"

        result = run_benchmark(docs=docs, queries=queries, config=cfg)
        summary = result["summary"]
        rows.append(
            {
                "chunk_size": size,
                "mrr": summary["retrieval"].get("mrr", 0.0),
                "recall@10": summary["retrieval"].get("recall@10", 0.0),
                "answer_similarity": summary["generation"].get("answer_similarity", 0.0),
                "faithfulness": summary["generation"].get("faithfulness", 0.0),
                "query_expansion_ms": summary["timing_ms"].get("query_expansion_ms", 0.0),
                "bm25_ms": summary["timing_ms"].get("bm25_ms", 0.0),
                "dense_ms": summary["timing_ms"].get("dense_ms", 0.0),
                "fusion_ms": summary["timing_ms"].get("fusion_ms", 0.0),
                "rerank_ms": summary["timing_ms"].get("rerank_ms", 0.0),
                "total_ms": summary["timing_ms"].get("total_ms", 0.0),
            }
        )

    df = pd.DataFrame(rows).sort_values("chunk_size")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(df.to_json(orient="records", indent=2), encoding="utf-8")
    df.to_csv(output_path.with_suffix(".csv"), index=False)


if __name__ == "__main__":
    main()
