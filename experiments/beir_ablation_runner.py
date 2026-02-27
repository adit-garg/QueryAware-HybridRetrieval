from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Dict, List

import pandas as pd
import yaml

from evaluation.beir_benchmark import run_beir_benchmark
from ingestion.beir_loader import load_beir_dataset, resolve_or_download_beir_dataset


def _load_yaml(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _ablation_configs(base: Dict) -> List[Dict]:
    configs = []

    def make_config(name: str, retrieval_mode: str, rerank: bool, chunking: str) -> Dict:
        cfg = copy.deepcopy(base)
        cfg["name"] = name
        cfg.setdefault("retrieval", {})
        cfg.setdefault("reranking", {})
        cfg.setdefault("chunking", {})

        if retrieval_mode == "bm25":
            cfg["retrieval"]["fusion"] = "weighted"
            cfg["retrieval"]["alpha"] = 1.0
        elif retrieval_mode == "dense":
            cfg["retrieval"]["fusion"] = "weighted"
            cfg["retrieval"]["alpha"] = 0.0
        else:
            cfg["retrieval"]["fusion"] = "rrf"

        cfg["reranking"]["enabled"] = rerank

        cfg["chunking"]["strategy"] = chunking
        if chunking == "fixed":
            cfg["chunking"].setdefault("chunk_size", 80)
            cfg["chunking"]["overlap"] = 0
        elif chunking == "sliding":
            cfg["chunking"].setdefault("chunk_size", 80)
            cfg["chunking"].setdefault("overlap", 20)
        elif chunking == "late":
            cfg["chunking"].setdefault("window_sentences", 3)
            cfg["chunking"].setdefault("top_spans", 3)

        return cfg

    configs.append(make_config("A", "bm25", False, "fixed"))
    configs.append(make_config("B", "dense", False, "fixed"))
    configs.append(make_config("C", "hybrid", False, "fixed"))
    configs.append(make_config("D", "hybrid", True, "fixed"))
    configs.append(make_config("E", "hybrid", True, "sliding"))
    configs.append(make_config("F", "hybrid", True, "late"))

    return configs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BEIR ablation experiments A-F")
    parser.add_argument("--dataset", default="fiqa")
    parser.add_argument("--beir-root", default="data/beir")
    parser.add_argument("--data-folder", default="")
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-queries", type=int, default=0, help="Optional cap on number of queries (0 = all)")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--base-config", default="configs/retrieval.yaml")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--exclude-title", action="store_true")
    args = parser.parse_args()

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
    base = _load_yaml(args.base_config)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    configs = _ablation_configs(base)
    total = len(configs)
    print(f"Running {total} BEIR ablation configs on {len(queries)} queries...")

    for idx, cfg in enumerate(configs, start=1):
        run_name = cfg["name"]
        print(f"[{idx}/{total}] {run_name} START")
        started = time.perf_counter()
        result = run_beir_benchmark(
            docs=docs,
            queries=queries,
            config=cfg,
            run_label=run_name,
            show_progress=True,
        )
        elapsed_s = time.perf_counter() - started
        result["beir_dataset"] = args.dataset
        result["beir_split"] = args.split
        result["beir_data_folder"] = data_folder

        (output_dir / f"{run_name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

        summary = result["summary"]
        mrr = summary["retrieval"].get("mrr", 0.0)
        recall10 = summary["retrieval"].get("recall@10", 0.0)
        print(f"[{idx}/{total}] {run_name} DONE in {elapsed_s:.1f}s | mrr={mrr:.4f} recall@10={recall10:.4f}")
        rows.append(
            {
                "config": run_name,
                "retrieval_mode": "hybrid" if cfg["retrieval"].get("fusion") == "rrf" else ("bm25" if cfg["retrieval"].get("alpha") == 1.0 else "dense"),
                "rerank": cfg["reranking"].get("enabled", True),
                "chunking": cfg["chunking"].get("strategy"),
                "mrr": summary["retrieval"].get("mrr", 0.0),
                "recall@10": summary["retrieval"].get("recall@10", 0.0),
                "ndcg@10": summary["retrieval"].get("ndcg@10", 0.0),
                "rerank_gain_pct_avg": summary.get("rerank_gain_pct_avg", 0.0),
                "latency_total_ms": summary["timing_ms"].get("total_ms", 0.0),
            }
        )

    df = pd.DataFrame(rows).sort_values("config")
    df.to_csv(output_dir / "comparison.csv", index=False)
    (output_dir / "comparison.json").write_text(df.to_json(orient="records", indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
