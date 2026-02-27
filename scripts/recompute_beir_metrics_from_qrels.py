from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from evaluation.retrieval_metrics import compute_retrieval_metrics


def load_qrels(path: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    with path.open("r", encoding="utf-8") as f:
        _ = f.readline()
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t") if "\t" in line else line.split()
            if len(parts) != 3:
                continue
            qid, did, score_raw = parts
            try:
                score = float(score_raw)
            except Exception:
                score = 0.0
            if score <= 0:
                continue
            out.setdefault(qid, []).append(did)
    return out


def aggregate(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = sorted({k for r in rows for k in r})
    return {k: mean([r[k] for r in rows if k in r]) for k in keys}


def refresh_file(path: Path, qrels_map: dict[str, list[str]], k_values: list[int]) -> dict:
    obj = json.loads(path.read_text(encoding="utf-8"))
    preds = obj.get("predictions", [])

    retrieval_rows: list[dict[str, float]] = []
    for p in preds:
        qid = str(p.get("id", ""))
        relevant = qrels_map.get(qid, [])
        ranked = p.get("ranked_doc_ids", [])
        metrics = compute_retrieval_metrics(ranked_doc_ids=ranked, relevant_doc_ids=relevant, k_values=k_values)
        p["relevant_doc_ids"] = relevant
        p["retrieval_metrics"] = metrics
        retrieval_rows.append(metrics)

    obj.setdefault("summary", {})
    obj["summary"]["retrieval"] = aggregate(retrieval_rows)
    obj["num_queries"] = len(preds)

    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute BEIR output retrieval metrics from qrels.")
    parser.add_argument("--run-dir", required=True, help="Folder containing A.json ... F.json")
    parser.add_argument("--qrels", required=True, help="Qrels file path, e.g. data/beir/arguana_500/qrels/test.tsv")
    parser.add_argument("--k-values", default="1,3,5,10", help="Comma-separated k values")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    qrels_map = load_qrels(Path(args.qrels))
    k_values = [int(x.strip()) for x in args.k_values.split(",") if x.strip()]

    rows = []
    for name in ["A", "B", "C", "D", "E", "F"]:
        p = run_dir / f"{name}.json"
        if not p.exists():
            continue
        obj = refresh_file(p, qrels_map=qrels_map, k_values=k_values)
        summary = obj.get("summary", {})
        retrieval = summary.get("retrieval", {})
        timing = summary.get("timing_ms", {})
        cfg = obj.get("config", {})
        retrieval_mode = "hybrid"
        if cfg.get("retrieval", {}).get("fusion") != "rrf":
            alpha = cfg.get("retrieval", {}).get("alpha")
            if alpha == 1.0:
                retrieval_mode = "bm25"
            elif alpha == 0.0:
                retrieval_mode = "dense"
        rows.append(
            {
                "config": name,
                "retrieval_mode": retrieval_mode,
                "rerank": bool(cfg.get("reranking", {}).get("enabled", False)),
                "chunking": cfg.get("chunking", {}).get("strategy", ""),
                "mrr": retrieval.get("mrr", 0.0),
                "recall@10": retrieval.get("recall@10", 0.0),
                "ndcg@10": retrieval.get("ndcg@10", 0.0),
                "rerank_gain_pct_avg": summary.get("rerank_gain_pct_avg", 0.0),
                "latency_total_ms": timing.get("total_ms", 0.0),
            }
        )

    rows.sort(key=lambda x: x["config"])
    (run_dir / "comparison.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    csv_lines = [
        "config,retrieval_mode,rerank,chunking,mrr,recall@10,ndcg@10,rerank_gain_pct_avg,latency_total_ms"
    ]
    for r in rows:
        csv_lines.append(
            f"{r['config']},{r['retrieval_mode']},{r['rerank']},{r['chunking']},{r['mrr']},{r['recall@10']},{r['ndcg@10']},{r['rerank_gain_pct_avg']},{r['latency_total_ms']}"
        )
    (run_dir / "comparison.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    print(json.dumps({"run_dir": str(run_dir), "qrels_queries": len(qrels_map), "configs_refreshed": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
