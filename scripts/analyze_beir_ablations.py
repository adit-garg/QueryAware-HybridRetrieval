from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable


DEFAULT_ORDER = ["A", "B", "C", "D", "E", "F"]
STAGE_KEYS = [
    "bm25_ms",
    "dense_ms",
    "fusion_ms",
    "rerank_ms",
    "late_chunking_ms",
]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def detect_retrieval_mode(cfg: dict) -> str:
    retrieval = cfg.get("retrieval", {})
    fusion = retrieval.get("fusion")
    alpha = retrieval.get("alpha")
    if fusion == "rrf":
        return "hybrid"
    if alpha == 1.0:
        return "bm25"
    if alpha == 0.0:
        return "dense"
    return "hybrid"


def fmt(v: float, digits: int = 4) -> str:
    return f"{v:.{digits}f}"


def fmt_ms(v: float) -> str:
    return f"{v:.2f}"


def write_csv(path: Path, rows: Iterable[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def to_markdown_table(rows: list[dict], fieldnames: list[str]) -> str:
    header = "| " + " | ".join(fieldnames) + " |"
    sep = "| " + " | ".join(["---"] * len(fieldnames)) + " |"
    body = []
    for row in rows:
        body.append("| " + " | ".join(str(row.get(k, "")) for k in fieldnames) + " |")
    return "\n".join([header, sep, *body])


def write_svg_grouped_bar(
    path: Path,
    title: str,
    labels: list[str],
    series: list[tuple[str, list[float], str]],
    y_label: str,
) -> None:
    width, height = 1200, 700
    margin_left, margin_right, margin_top, margin_bottom = 100, 50, 90, 110
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    max_y = max(max(vals) for _, vals, _ in series) if series else 1.0
    max_y = max(max_y, 1.0)

    n_groups = len(labels)
    n_series = len(series)
    group_w = plot_w / max(n_groups, 1)
    bar_w = group_w / max(n_series + 1, 1)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2}" y="42" text-anchor="middle" font-size="30" font-family="Arial">{title}</text>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_h}" stroke="#222" stroke-width="1.5"/>',
        f'<line x1="{margin_left}" y1="{margin_top + plot_h}" x2="{margin_left + plot_w}" y2="{margin_top + plot_h}" stroke="#222" stroke-width="1.5"/>',
    ]

    for t in range(6):
        y_val = max_y * t / 5
        y = margin_top + plot_h - (y_val / max_y) * plot_h
        parts.append(f'<line x1="{margin_left}" y1="{y:.1f}" x2="{margin_left + plot_w}" y2="{y:.1f}" stroke="#ececec"/>')
        parts.append(
            f'<text x="{margin_left - 12}" y="{y + 4:.1f}" text-anchor="end" font-size="12" font-family="Arial">{y_val:.2f}</text>'
        )

    for i, label in enumerate(labels):
        base_x = margin_left + i * group_w
        for s_idx, (_, vals, color) in enumerate(series):
            v = vals[i]
            h = (v / max_y) * plot_h
            x = base_x + (s_idx + 0.6) * bar_w
            y = margin_top + plot_h - h
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w * 0.7:.1f}" height="{h:.1f}" fill="{color}"/>')
        parts.append(
            f'<text x="{base_x + group_w/2:.1f}" y="{margin_top + plot_h + 28}" text-anchor="middle" font-size="14" font-family="Arial">{label}</text>'
        )

    legend_y = height - 32
    for s_idx, (name, _, color) in enumerate(series):
        lx = margin_left + s_idx * 190
        parts.append(f'<rect x="{lx}" y="{legend_y - 14}" width="20" height="14" fill="{color}"/>')
        parts.append(f'<text x="{lx + 28}" y="{legend_y - 2}" font-size="14" font-family="Arial">{name}</text>')

    parts.append(
        f'<text x="26" y="{margin_top + plot_h/2}" transform="rotate(-90,26,{margin_top + plot_h/2})" font-size="15" font-family="Arial">{y_label}</text>'
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def write_svg_scatter(
    path: Path,
    title: str,
    points: list[tuple[str, float, float]],
    x_label: str,
    y_label: str,
) -> None:
    width, height = 1200, 700
    margin_left, margin_right, margin_top, margin_bottom = 110, 60, 90, 100
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    x_vals = [p[1] for p in points] or [0.0]
    y_vals = [p[2] for p in points] or [0.0]
    x_min = min(x_vals)
    x_max = max(x_vals)
    y_min = min(y_vals)
    y_max = max(y_vals)

    x_pad = max((x_max - x_min) * 0.12, 1.0)
    y_pad = max((y_max - y_min) * 0.12, 0.01)
    x0, x1 = x_min - x_pad, x_max + x_pad
    y0, y1 = max(0.0, y_min - y_pad), y_max + y_pad

    def x_map(x: float) -> float:
        return margin_left + ((x - x0) / (x1 - x0)) * plot_w

    def y_map(y: float) -> float:
        return margin_top + plot_h - ((y - y0) / (y1 - y0)) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2}" y="42" text-anchor="middle" font-size="30" font-family="Arial">{title}</text>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_h}" stroke="#222" stroke-width="1.5"/>',
        f'<line x1="{margin_left}" y1="{margin_top + plot_h}" x2="{margin_left + plot_w}" y2="{margin_top + plot_h}" stroke="#222" stroke-width="1.5"/>',
    ]

    for t in range(6):
        xv = x0 + (x1 - x0) * t / 5
        x = x_map(xv)
        parts.append(f'<line x1="{x:.1f}" y1="{margin_top}" x2="{x:.1f}" y2="{margin_top + plot_h}" stroke="#efefef"/>')
        parts.append(
            f'<text x="{x:.1f}" y="{margin_top + plot_h + 24}" text-anchor="middle" font-size="12" font-family="Arial">{xv:.0f}</text>'
        )

        yv = y0 + (y1 - y0) * t / 5
        y = y_map(yv)
        parts.append(f'<line x1="{margin_left}" y1="{y:.1f}" x2="{margin_left + plot_w}" y2="{y:.1f}" stroke="#efefef"/>')
        parts.append(f'<text x="{margin_left - 14}" y="{y + 4:.1f}" text-anchor="end" font-size="12" font-family="Arial">{yv:.3f}</text>')

    for label, x, y in points:
        px, py = x_map(x), y_map(y)
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6.5" fill="#1d3557"/>')
        parts.append(f'<text x="{px + 10:.1f}" y="{py - 10:.1f}" font-size="14" font-family="Arial">{label}</text>')

    parts.append(f'<text x="{margin_left + plot_w/2}" y="{height - 28}" text-anchor="middle" font-size="15" font-family="Arial">{x_label}</text>')
    parts.append(
        f'<text x="30" y="{margin_top + plot_h/2}" transform="rotate(-90,30,{margin_top + plot_h/2})" font-size="15" font-family="Arial">{y_label}</text>'
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def write_svg_stacked_bar(
    path: Path,
    title: str,
    labels: list[str],
    stacks: list[tuple[str, str]],
    values_by_label: dict[str, dict[str, float]],
) -> None:
    width, height = 1200, 700
    margin_left, margin_right, margin_top, margin_bottom = 110, 50, 90, 110
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    totals = []
    for lab in labels:
        totals.append(sum(values_by_label[lab].get(k, 0.0) for k, _ in stacks))
    max_y = max(totals) if totals else 1.0
    max_y = max(max_y, 1.0)
    bar_w = plot_w / max(len(labels) * 1.5, 1)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2}" y="42" text-anchor="middle" font-size="30" font-family="Arial">{title}</text>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_h}" stroke="#222" stroke-width="1.5"/>',
        f'<line x1="{margin_left}" y1="{margin_top + plot_h}" x2="{margin_left + plot_w}" y2="{margin_top + plot_h}" stroke="#222" stroke-width="1.5"/>',
    ]

    for t in range(6):
        y_val = max_y * t / 5
        y = margin_top + plot_h - (y_val / max_y) * plot_h
        parts.append(f'<line x1="{margin_left}" y1="{y:.1f}" x2="{margin_left + plot_w}" y2="{y:.1f}" stroke="#ececec"/>')
        parts.append(f'<text x="{margin_left - 12}" y="{y + 4:.1f}" text-anchor="end" font-size="12" font-family="Arial">{y_val:.0f}</text>')

    step_x = plot_w / max(len(labels), 1)
    for i, lab in enumerate(labels):
        x = margin_left + i * step_x + (step_x - bar_w) / 2
        y_cursor = margin_top + plot_h
        for key, color in stacks:
            v = values_by_label[lab].get(key, 0.0)
            h = (v / max_y) * plot_h
            y_cursor -= h
            parts.append(f'<rect x="{x:.1f}" y="{y_cursor:.1f}" width="{bar_w:.1f}" height="{h:.1f}" fill="{color}"/>')
        parts.append(
            f'<text x="{x + bar_w/2:.1f}" y="{margin_top + plot_h + 28}" text-anchor="middle" font-size="14" font-family="Arial">{lab}</text>'
        )

    legend_y = height - 30
    for idx, (name, color) in enumerate(stacks):
        lx = margin_left + idx * 170
        parts.append(f'<rect x="{lx}" y="{legend_y - 14}" width="20" height="14" fill="{color}"/>')
        parts.append(f'<text x="{lx + 27}" y="{legend_y - 2}" font-size="14" font-family="Arial">{name}</text>')

    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create tables + plots from BEIR ablation results.")
    parser.add_argument("--run-dir", required=True, help="Directory containing A.json ... F.json")
    parser.add_argument("--outdir", default="", help="Output directory (default: <run-dir>/analysis)")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    outdir = Path(args.outdir) if args.outdir else (run_dir / "analysis")
    plots_dir = outdir / "plots"
    ensure_dir(plots_dir)

    records: list[dict] = []
    for name in DEFAULT_ORDER:
        path = run_dir / f"{name}.json"
        if not path.exists():
            continue
        obj = load_json(path)
        retrieval = obj.get("summary", {}).get("retrieval", {})
        timing = obj.get("summary", {}).get("timing_ms", {})
        cfg = obj.get("config", {})
        records.append(
            {
                "config": name,
                "retrieval_mode": detect_retrieval_mode(cfg),
                "rerank": bool(cfg.get("reranking", {}).get("enabled", False)),
                "chunking": cfg.get("chunking", {}).get("strategy", ""),
                "mrr": float(retrieval.get("mrr", 0.0)),
                "ndcg@10": float(retrieval.get("ndcg@10", 0.0)),
                "recall@10": float(retrieval.get("recall@10", 0.0)),
                "precision@1": float(retrieval.get("precision@1", 0.0)),
                "precision@10": float(retrieval.get("precision@10", 0.0)),
                "latency_total_ms": float(timing.get("total_ms", 0.0)),
                "bm25_ms": float(timing.get("bm25_ms", 0.0)),
                "dense_ms": float(timing.get("dense_ms", 0.0)),
                "fusion_ms": float(timing.get("fusion_ms", 0.0)),
                "rerank_ms": float(timing.get("rerank_ms", 0.0)),
                "late_chunking_ms": float(timing.get("late_chunking_ms", 0.0)),
                "query_expansion_ms": float(timing.get("query_expansion_ms", 0.0)),
                "rerank_gain_pct_avg": float(obj.get("summary", {}).get("rerank_gain_pct_avg", 0.0)),
            }
        )

    records.sort(key=lambda r: r["config"])
    if not records:
        raise SystemExit(f"No A-F JSON files found in {run_dir}")

    baseline = next((r for r in records if r["config"] == "A"), records[0])
    for r in records:
        r["delta_mrr_vs_a_pct"] = (
            ((r["mrr"] - baseline["mrr"]) / baseline["mrr"]) * 100.0 if baseline["mrr"] else 0.0
        )
        r["delta_latency_vs_a_pct"] = (
            ((r["latency_total_ms"] - baseline["latency_total_ms"]) / baseline["latency_total_ms"]) * 100.0
            if baseline["latency_total_ms"]
            else 0.0
        )

    metrics_rows = []
    for r in records:
        metrics_rows.append(
            {
                "config": r["config"],
                "retrieval_mode": r["retrieval_mode"],
                "rerank": r["rerank"],
                "chunking": r["chunking"],
                "mrr": fmt(r["mrr"]),
                "ndcg@10": fmt(r["ndcg@10"]),
                "recall@10": fmt(r["recall@10"]),
                "precision@1": fmt(r["precision@1"]),
                "latency_total_ms": fmt_ms(r["latency_total_ms"]),
                "delta_mrr_vs_a_pct": f"{r['delta_mrr_vs_a_pct']:.2f}",
                "delta_latency_vs_a_pct": f"{r['delta_latency_vs_a_pct']:.2f}",
            }
        )

    latency_rows = []
    for r in records:
        latency_rows.append(
            {
                "config": r["config"],
                "bm25_ms": fmt_ms(r["bm25_ms"]),
                "dense_ms": fmt_ms(r["dense_ms"]),
                "fusion_ms": fmt_ms(r["fusion_ms"]),
                "rerank_ms": fmt_ms(r["rerank_ms"]),
                "late_chunking_ms": fmt_ms(r["late_chunking_ms"]),
                "total_ms": fmt_ms(r["latency_total_ms"]),
            }
        )

    write_csv(
        outdir / "metrics_table.csv",
        metrics_rows,
        fieldnames=[
            "config",
            "retrieval_mode",
            "rerank",
            "chunking",
            "mrr",
            "ndcg@10",
            "recall@10",
            "precision@1",
            "latency_total_ms",
            "delta_mrr_vs_a_pct",
            "delta_latency_vs_a_pct",
        ],
    )
    write_csv(
        outdir / "latency_table.csv",
        latency_rows,
        fieldnames=["config", "bm25_ms", "dense_ms", "fusion_ms", "rerank_ms", "late_chunking_ms", "total_ms"],
    )

    labels = [r["config"] for r in records]
    write_svg_grouped_bar(
        path=plots_dir / "quality_metrics.svg",
        title="BEIR A-F: Retrieval Quality",
        labels=labels,
        series=[
            ("MRR", [r["mrr"] for r in records], "#1d3557"),
            ("Recall@10", [r["recall@10"] for r in records], "#2a9d8f"),
            ("nDCG@10", [r["ndcg@10"] for r in records], "#e76f51"),
        ],
        y_label="Score",
    )
    write_svg_grouped_bar(
        path=plots_dir / "latency_total.svg",
        title="BEIR A-F: End-to-End Latency",
        labels=labels,
        series=[("Total Latency (ms)", [r["latency_total_ms"] for r in records], "#264653")],
        y_label="Milliseconds",
    )
    write_svg_scatter(
        path=plots_dir / "quality_vs_latency.svg",
        title="BEIR A-F: Quality vs Latency",
        points=[(r["config"], r["latency_total_ms"], r["mrr"]) for r in records],
        x_label="Total latency (ms)",
        y_label="MRR",
    )
    write_svg_stacked_bar(
        path=plots_dir / "latency_breakdown.svg",
        title="BEIR A-F: Latency Breakdown",
        labels=labels,
        stacks=[
            ("bm25_ms", "#457b9d"),
            ("dense_ms", "#2a9d8f"),
            ("fusion_ms", "#e9c46a"),
            ("rerank_ms", "#f4a261"),
            ("late_chunking_ms", "#e76f51"),
        ],
        values_by_label={
            r["config"]: {
                "bm25_ms": r["bm25_ms"],
                "dense_ms": r["dense_ms"],
                "fusion_ms": r["fusion_ms"],
                "rerank_ms": r["rerank_ms"],
                "late_chunking_ms": r["late_chunking_ms"],
            }
            for r in records
        },
    )

    best_mrr = max(records, key=lambda r: r["mrr"])
    best_recall = max(records, key=lambda r: r["recall@10"])
    fastest = min(records, key=lambda r: r["latency_total_ms"])

    report = f"""# BEIR Ablation Analysis

Source run directory: `{run_dir}`

## Key outcomes
- Best MRR: **{best_mrr["config"]}** ({best_mrr["mrr"]:.4f})
- Best Recall@10: **{best_recall["config"]}** ({best_recall["recall@10"]:.4f})
- Fastest pipeline: **{fastest["config"]}** ({fastest["latency_total_ms"]:.2f} ms/query)

## Metrics table
{to_markdown_table(metrics_rows, ['config','retrieval_mode','rerank','chunking','mrr','ndcg@10','recall@10','precision@1','latency_total_ms','delta_mrr_vs_a_pct','delta_latency_vs_a_pct'])}

## Latency breakdown table
{to_markdown_table(latency_rows, ['config','bm25_ms','dense_ms','fusion_ms','rerank_ms','late_chunking_ms','total_ms'])}

## Plots
- `plots/quality_metrics.svg`
- `plots/latency_total.svg`
- `plots/quality_vs_latency.svg`
- `plots/latency_breakdown.svg`
"""
    (outdir / "REPORT.md").write_text(report, encoding="utf-8")

    print(f"Wrote BEIR analysis to: {outdir}")
    print("Generated files:")
    print(f"- {outdir / 'metrics_table.csv'}")
    print(f"- {outdir / 'latency_table.csv'}")
    print(f"- {outdir / 'REPORT.md'}")
    print(f"- {plots_dir / 'quality_metrics.svg'}")
    print(f"- {plots_dir / 'latency_total.svg'}")
    print(f"- {plots_dir / 'quality_vs_latency.svg'}")
    print(f"- {plots_dir / 'latency_breakdown.svg'}")


if __name__ == "__main__":
    main()
