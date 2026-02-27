from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from typing import Dict, List, Tuple


CONFIGS = ["A", "B", "C", "D", "E", "F"]
BUCKETS = ["hard", "medium", "easy"]


def infer_dataset_name(run_dir: Path) -> str:
    name = run_dir.name
    if name.startswith("beir_") and name.endswith("_ablations_500"):
        return name[len("beir_") : -len("_ablations_500")]
    if name.startswith("beir_") and name.endswith("_ablations"):
        return name[len("beir_") : -len("_ablations")]
    return name


def load_run(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def avg_or_zero(xs: List[float]) -> float:
    return mean(xs) if xs else 0.0


def assign_buckets_by_rank(score_by_qid: Dict[str, float]) -> Tuple[Dict[str, str], Dict[str, float]]:
    """
    Assign hard/medium/easy by ranked terciles of baseline score.
    This avoids degenerate quantiles when many scores are tied (common with MRR=0).
    """
    items = sorted(score_by_qid.items(), key=lambda x: (x[1], x[0]))
    n = len(items)
    if n == 0:
        return {}, {"hard_max": 0.0, "medium_max": 0.0}

    cut1 = n // 3
    cut2 = (2 * n) // 3

    bucket_by_qid: Dict[str, str] = {}
    for idx, (qid, _score) in enumerate(items):
        if idx < cut1:
            bucket_by_qid[qid] = "hard"
        elif idx < cut2:
            bucket_by_qid[qid] = "medium"
        else:
            bucket_by_qid[qid] = "easy"

    hard_max = items[cut1 - 1][1] if cut1 > 0 else items[0][1]
    medium_max = items[cut2 - 1][1] if cut2 > 0 else items[-1][1]
    return bucket_by_qid, {"hard_max": hard_max, "medium_max": medium_max}


def write_csv(path: Path, rows: List[dict], fieldnames: List[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze A-F performance by query difficulty tiers.")
    parser.add_argument(
        "--run-dirs",
        nargs="+",
        required=True,
        help="Ablation output folders (each containing A.json ... F.json)",
    )
    parser.add_argument("--outdir", default="runs/difficulty_analysis")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    per_bucket_rows: List[dict] = []
    winners_rows: List[dict] = []
    thresholds_rows: List[dict] = []

    # Macro average by bucket/config across datasets.
    macro_store: Dict[Tuple[str, str], List[dict]] = {}

    for run_dir_raw in args.run_dirs:
        run_dir = Path(run_dir_raw)
        dataset = infer_dataset_name(run_dir)
        a_path = run_dir / "A.json"
        if not a_path.exists():
            raise FileNotFoundError(f"Missing A.json in {run_dir}")

        a_obj = load_run(a_path)
        a_preds = a_obj.get("predictions", [])

        # BM25 baseline score per query (from config A per-query MRR).
        baseline_score_by_qid: Dict[str, float] = {}
        for p in a_preds:
            qid = str(p.get("id", ""))
            m = p.get("retrieval_metrics", {})
            baseline_score_by_qid[qid] = float(m.get("mrr", 0.0))

        bucket_by_qid, qmeta = assign_buckets_by_rank(baseline_score_by_qid)

        bucket_counts = {b: 0 for b in BUCKETS}
        for b in bucket_by_qid.values():
            bucket_counts[b] += 1

        thresholds_rows.append(
            {
                "dataset": dataset,
                "hard_max_baseline_mrr": round(qmeta["hard_max"], 6),
                "medium_max_baseline_mrr": round(qmeta["medium_max"], 6),
                "num_queries": len(baseline_score_by_qid),
                "hard_queries": bucket_counts["hard"],
                "medium_queries": bucket_counts["medium"],
                "easy_queries": bucket_counts["easy"],
            }
        )

        config_bucket_metrics: Dict[Tuple[str, str], dict] = {}

        for cfg in CONFIGS:
            path = run_dir / f"{cfg}.json"
            if not path.exists():
                continue
            obj = load_run(path)
            preds = obj.get("predictions", [])

            bucket_mrr: Dict[str, List[float]] = {b: [] for b in BUCKETS}
            bucket_r10: Dict[str, List[float]] = {b: [] for b in BUCKETS}
            bucket_n10: Dict[str, List[float]] = {b: [] for b in BUCKETS}

            for p in preds:
                qid = str(p.get("id", ""))
                bucket = bucket_by_qid.get(qid)
                if bucket is None:
                    continue
                rm = p.get("retrieval_metrics", {})
                bucket_mrr[bucket].append(float(rm.get("mrr", 0.0)))
                bucket_r10[bucket].append(float(rm.get("recall@10", 0.0)))
                bucket_n10[bucket].append(float(rm.get("ndcg@10", 0.0)))

            for bucket in BUCKETS:
                row = {
                    "dataset": dataset,
                    "config": cfg,
                    "bucket": bucket,
                    "num_queries": len(bucket_mrr[bucket]),
                    "mrr": avg_or_zero(bucket_mrr[bucket]),
                    "recall@10": avg_or_zero(bucket_r10[bucket]),
                    "ndcg@10": avg_or_zero(bucket_n10[bucket]),
                }
                per_bucket_rows.append(row)
                config_bucket_metrics[(cfg, bucket)] = row
                macro_store.setdefault((cfg, bucket), []).append(row)

        for bucket in BUCKETS:
            candidates = [config_bucket_metrics[(cfg, bucket)] for cfg in CONFIGS if (cfg, bucket) in config_bucket_metrics]
            if not candidates:
                continue
            best = max(candidates, key=lambda r: r["mrr"])
            winners_rows.append(
                {
                    "dataset": dataset,
                    "bucket": bucket,
                    "winner_config_by_mrr": best["config"],
                    "winner_mrr": round(best["mrr"], 6),
                    "winner_recall@10": round(best["recall@10"], 6),
                    "winner_ndcg@10": round(best["ndcg@10"], 6),
                }
            )

    macro_rows: List[dict] = []
    for bucket in BUCKETS:
        for cfg in CONFIGS:
            vals = macro_store.get((cfg, bucket), [])
            if not vals:
                continue
            macro_rows.append(
                {
                    "bucket": bucket,
                    "config": cfg,
                    "macro_mrr": mean(v["mrr"] for v in vals),
                    "macro_recall@10": mean(v["recall@10"] for v in vals),
                    "macro_ndcg@10": mean(v["ndcg@10"] for v in vals),
                }
            )

    macro_winners: List[dict] = []
    for bucket in BUCKETS:
        cand = [r for r in macro_rows if r["bucket"] == bucket]
        if not cand:
            continue
        best = max(cand, key=lambda r: r["macro_mrr"])
        macro_winners.append(
            {
                "bucket": bucket,
                "winner_config_by_macro_mrr": best["config"],
                "macro_mrr": round(best["macro_mrr"], 6),
                "macro_recall@10": round(best["macro_recall@10"], 6),
                "macro_ndcg@10": round(best["macro_ndcg@10"], 6),
            }
        )

    write_csv(
        outdir / "difficulty_by_config.csv",
        per_bucket_rows,
        ["dataset", "config", "bucket", "num_queries", "mrr", "recall@10", "ndcg@10"],
    )
    write_csv(
        outdir / "difficulty_winners_by_dataset.csv",
        winners_rows,
        ["dataset", "bucket", "winner_config_by_mrr", "winner_mrr", "winner_recall@10", "winner_ndcg@10"],
    )
    write_csv(
        outdir / "difficulty_thresholds.csv",
        thresholds_rows,
        [
            "dataset",
            "hard_max_baseline_mrr",
            "medium_max_baseline_mrr",
            "num_queries",
            "hard_queries",
            "medium_queries",
            "easy_queries",
        ],
    )
    write_csv(
        outdir / "difficulty_macro_by_config.csv",
        macro_rows,
        ["bucket", "config", "macro_mrr", "macro_recall@10", "macro_ndcg@10"],
    )
    write_csv(
        outdir / "difficulty_macro_winners.csv",
        macro_winners,
        ["bucket", "winner_config_by_macro_mrr", "macro_mrr", "macro_recall@10", "macro_ndcg@10"],
    )

    report_lines = [
        "# Query Difficulty Analysis",
        "",
        "Difficulty buckets are defined per dataset using BM25 baseline per-query MRR from config A and rank-tercile splits:",
        "- `hard`: bottom third of baseline scores",
        "- `medium`: middle third",
        "- `easy`: top third",
        "",
        "## Macro winners by bucket (across datasets)",
        "| bucket | winner_config_by_macro_mrr | macro_mrr | macro_recall@10 | macro_ndcg@10 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for r in macro_winners:
        report_lines.append(
            f"| {r['bucket']} | {r['winner_config_by_macro_mrr']} | {r['macro_mrr']:.4f} | {r['macro_recall@10']:.4f} | {r['macro_ndcg@10']:.4f} |"
        )
    report_lines.extend(
        [
            "",
            "Artifacts:",
            "- `difficulty_by_config.csv`",
            "- `difficulty_winners_by_dataset.csv`",
            "- `difficulty_macro_by_config.csv`",
            "- `difficulty_macro_winners.csv`",
            "- `difficulty_thresholds.csv`",
        ]
    )
    (outdir / "REPORT.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(json.dumps({"outdir": str(outdir), "datasets": len(set(r["dataset"] for r in per_bucket_rows))}, indent=2))


if __name__ == "__main__":
    main()
