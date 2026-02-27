from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def infer_dataset_name(run_dir: Path) -> str:
    name = run_dir.name
    if name.startswith("beir_") and name.endswith("_ablations_500"):
        return name[len("beir_") : -len("_ablations_500")]
    if name.startswith("beir_") and name.endswith("_ablations"):
        return name[len("beir_") : -len("_ablations")]
    return name


def load_comparison(path: Path, dataset: str) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            row = {"dataset": dataset}
            row.update(r)
            for k in ("mrr", "recall@10", "ndcg@10", "rerank_gain_pct_avg", "latency_total_ms"):
                row[k] = float(row[k])
            row["rerank"] = str(row["rerank"]).lower() == "true"
            rows.append(row)
    return rows


def md_table(rows: list[dict], headers: list[str]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(r[h]) for h in headers) + " |")
    return "\n".join(lines)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build cross-domain summary from multiple BEIR ablation run folders.")
    parser.add_argument(
        "--run-dirs",
        nargs="+",
        required=True,
        help="Run directories containing comparison.csv, e.g. runs/beir_fiqa_ablations_500",
    )
    parser.add_argument("--outdir", default="runs/beir_multi_domain_analysis")
    args = parser.parse_args()

    all_rows: list[dict] = []
    for run_dir_raw in args.run_dirs:
        run_dir = Path(run_dir_raw)
        cmp = run_dir / "comparison.csv"
        if not cmp.exists():
            raise FileNotFoundError(f"Missing comparison.csv in {run_dir}")
        dataset = infer_dataset_name(run_dir)
        all_rows.extend(load_comparison(cmp, dataset))

    if not all_rows:
        raise SystemExit("No rows loaded from run directories.")

    dataset_order = []
    for r in all_rows:
        if r["dataset"] not in dataset_order:
            dataset_order.append(r["dataset"])

    best_by_dataset: list[dict] = []
    for ds in dataset_order:
        sub = [r for r in all_rows if r["dataset"] == ds]
        best = max(sub, key=lambda x: x["mrr"])
        best_by_dataset.append(
            {
                "dataset": ds,
                "best_config": best["config"],
                "retrieval_mode": best["retrieval_mode"],
                "rerank": best["rerank"],
                "chunking": best["chunking"],
                "mrr": round(best["mrr"], 4),
                "recall@10": round(best["recall@10"], 4),
                "ndcg@10": round(best["ndcg@10"], 4),
                "latency_total_ms": round(best["latency_total_ms"], 2),
            }
        )

    config_average: list[dict] = []
    for cfg in ["A", "B", "C", "D", "E", "F"]:
        sub = [r for r in all_rows if r["config"] == cfg]
        if not sub:
            continue
        config_average.append(
            {
                "config": cfg,
                "avg_mrr": round(mean(r["mrr"] for r in sub), 4),
                "avg_recall@10": round(mean(r["recall@10"] for r in sub), 4),
                "avg_ndcg@10": round(mean(r["ndcg@10"] for r in sub), 4),
                "avg_latency_ms": round(mean(r["latency_total_ms"] for r in sub), 2),
            }
        )

    metrics_by_dataset = []
    for ds in dataset_order:
        row = {"dataset": ds}
        for cfg in ["A", "B", "C", "D", "E", "F"]:
            rec = next((r for r in all_rows if r["dataset"] == ds and r["config"] == cfg), None)
            row[cfg] = round(rec["mrr"], 4) if rec else ""
        metrics_by_dataset.append(row)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    write_csv(
        outdir / "all_results.csv",
        all_rows,
        [
            "dataset",
            "config",
            "retrieval_mode",
            "rerank",
            "chunking",
            "mrr",
            "recall@10",
            "ndcg@10",
            "rerank_gain_pct_avg",
            "latency_total_ms",
        ],
    )
    write_csv(outdir / "best_by_dataset.csv", best_by_dataset, list(best_by_dataset[0].keys()))
    write_csv(outdir / "config_average.csv", config_average, list(config_average[0].keys()))
    write_csv(outdir / "mrr_matrix.csv", metrics_by_dataset, ["dataset", "A", "B", "C", "D", "E", "F"])

    (outdir / "best_by_dataset.json").write_text(json.dumps(best_by_dataset, indent=2), encoding="utf-8")
    (outdir / "config_average.json").write_text(json.dumps(config_average, indent=2), encoding="utf-8")

    report = f"""# Multi-Domain BEIR Analysis

Run directories:
{chr(10).join(f"- `{d}`" for d in args.run_dirs)}

## Best Config Per Dataset (by MRR)
{md_table(best_by_dataset, ['dataset', 'best_config', 'retrieval_mode', 'rerank', 'chunking', 'mrr', 'recall@10', 'ndcg@10', 'latency_total_ms'])}

## Config A-F Average Across Datasets
{md_table(config_average, ['config', 'avg_mrr', 'avg_recall@10', 'avg_ndcg@10', 'avg_latency_ms'])}

## MRR Matrix
{md_table(metrics_by_dataset, ['dataset', 'A', 'B', 'C', 'D', 'E', 'F'])}
"""
    (outdir / "REPORT.md").write_text(report, encoding="utf-8")

    print(f"Wrote multi-domain analysis to: {outdir}")


if __name__ == "__main__":
    main()
