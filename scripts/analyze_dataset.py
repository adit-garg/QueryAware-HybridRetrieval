from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from statistics import mean, median
from typing import Iterable


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def percentile(sorted_values: list[int], q: float) -> float:
    if not sorted_values:
        return 0.0
    if q <= 0:
        return float(sorted_values[0])
    if q >= 1:
        return float(sorted_values[-1])
    idx = (len(sorted_values) - 1) * q
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(sorted_values[lo])
    frac = idx - lo
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]


def word_count(text: str) -> int:
    return len(text.split())


def fixed_chunk_count(words: int, chunk_size: int) -> int:
    return max(1, math.ceil(words / chunk_size))


def sliding_chunk_count(words: int, chunk_size: int, overlap: int) -> int:
    if words <= chunk_size:
        return 1
    step = chunk_size - overlap
    return math.ceil((words - chunk_size) / step) + 1


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def histogram(values: list[int], bins: int) -> tuple[list[int], list[int]]:
    if not values:
        return [0, 1], [0]
    lo, hi = min(values), max(values)
    if lo == hi:
        return [lo, hi + 1], [len(values)]
    width = (hi - lo) / bins
    edges = [lo + i * width for i in range(bins + 1)]
    counts = [0 for _ in range(bins)]
    for v in values:
        idx = int((v - lo) / width)
        if idx == bins:
            idx -= 1
        counts[idx] += 1
    return [int(round(x)) for x in edges], counts


def write_svg_bar_chart(
    path: Path,
    title: str,
    labels: list[str],
    series: list[tuple[str, list[float], str]],
    y_label: str,
) -> None:
    width, height = 1000, 600
    margin_left, margin_right, margin_top, margin_bottom = 90, 40, 80, 90
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    max_y = max(max(vals) for _, vals, _ in series) if series else 1.0
    max_y = max(max_y, 1.0)

    n_groups = len(labels)
    n_series = len(series)
    group_w = plot_w / max(n_groups, 1)
    bar_w = group_w / (n_series + 1)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2}" y="40" text-anchor="middle" font-size="26" font-family="Arial">{title}</text>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_h}" stroke="#222"/>',
        f'<line x1="{margin_left}" y1="{margin_top + plot_h}" x2="{margin_left + plot_w}" y2="{margin_top + plot_h}" stroke="#222"/>',
    ]

    for t in range(6):
        y_val = max_y * t / 5
        y = margin_top + plot_h - (y_val / max_y) * plot_h
        parts.append(f'<line x1="{margin_left}" y1="{y:.1f}" x2="{margin_left + plot_w}" y2="{y:.1f}" stroke="#eee"/>')
        parts.append(f'<text x="{margin_left - 10}" y="{y + 4:.1f}" text-anchor="end" font-size="12" font-family="Arial">{y_val:.1f}</text>')

    for i, label in enumerate(labels):
        base_x = margin_left + i * group_w
        for s_idx, (_, vals, color) in enumerate(series):
            v = vals[i]
            h = (v / max_y) * plot_h
            x = base_x + (s_idx + 0.5) * bar_w
            y = margin_top + plot_h - h
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w * 0.8:.1f}" height="{h:.1f}" fill="{color}"/>')
        parts.append(
            f'<text x="{base_x + group_w/2:.1f}" y="{margin_top + plot_h + 24}" text-anchor="middle" font-size="13" font-family="Arial">{label}</text>'
        )

    for s_idx, (name, _, color) in enumerate(series):
        lx = margin_left + s_idx * 180
        ly = height - 32
        parts.append(f'<rect x="{lx}" y="{ly - 12}" width="18" height="12" fill="{color}"/>')
        parts.append(f'<text x="{lx + 24}" y="{ly - 1}" font-size="13" font-family="Arial">{name}</text>')

    parts.append(f'<text x="20" y="{margin_top + plot_h/2}" transform="rotate(-90,20,{margin_top + plot_h/2})" font-size="14" font-family="Arial">{y_label}</text>')
    parts.append('</svg>')

    path.write_text("\n".join(parts), encoding="utf-8")


def write_svg_histogram(path: Path, title: str, values: list[int], bins: int, x_label: str) -> None:
    edges, counts = histogram(values, bins=bins)
    labels = [f"{edges[i]}-{edges[i+1]}" for i in range(len(counts))]
    write_svg_bar_chart(
        path=path,
        title=title,
        labels=labels,
        series=[("count", [float(c) for c in counts], "#2a9d8f")],
        y_label="Count",
    )


def write_csv(path: Path, rows: Iterable[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze dataset scale/chunkability and output report + plots")
    parser.add_argument("--docs", default="data/docs.jsonl")
    parser.add_argument("--queries", default="data/benchmark.jsonl")
    parser.add_argument("--outdir", default="runs/analysis")
    parser.add_argument("--chunk-sizes", default="80,120,180")
    parser.add_argument("--overlap", type=int, default=20)
    args = parser.parse_args()

    docs = load_jsonl(Path(args.docs))
    queries = load_jsonl(Path(args.queries))
    outdir = Path(args.outdir)
    plots_dir = outdir / "plots"
    ensure_dir(plots_dir)

    doc_word_counts = [word_count(d["text"]) for d in docs]
    doc_sentence_counts = [len(split_sentences(d["text"])) for d in docs]
    query_word_counts = [word_count(q["question"]) for q in queries]

    doc_sorted = sorted(doc_word_counts)
    query_sorted = sorted(query_word_counts)

    doc_ids = {d["doc_id"] for d in docs}
    coverage_hits = 0
    total_relevant = 0
    for q in queries:
        rel = q.get("relevant_doc_ids", [])
        total_relevant += len(rel)
        coverage_hits += sum(1 for d in rel if d in doc_ids)
    relevance_coverage = (coverage_hits / total_relevant) if total_relevant else 0.0

    chunk_sizes = [int(x.strip()) for x in args.chunk_sizes.split(",") if x.strip()]
    chunk_rows = []
    fixed_avg = []
    sliding_avg = []

    for cs in chunk_sizes:
        fixed_counts = [fixed_chunk_count(w, cs) for w in doc_word_counts]
        sliding_counts = [sliding_chunk_count(w, cs, args.overlap) for w in doc_word_counts]

        f_avg = mean(fixed_counts)
        s_avg = mean(sliding_counts)
        fixed_avg.append(f_avg)
        sliding_avg.append(s_avg)

        chunk_rows.append(
            {
                "chunk_size": cs,
                "overlap": 0,
                "strategy": "fixed",
                "avg_chunks_per_doc": round(f_avg, 4),
                "p95_chunks_per_doc": round(percentile(sorted(fixed_counts), 0.95), 2),
            }
        )
        chunk_rows.append(
            {
                "chunk_size": cs,
                "overlap": args.overlap,
                "strategy": "sliding",
                "avg_chunks_per_doc": round(s_avg, 4),
                "p95_chunks_per_doc": round(percentile(sorted(sliding_counts), 0.95), 2),
            }
        )

    summary = {
        "docs": {
            "count": len(docs),
            "avg_words": round(mean(doc_word_counts), 3) if doc_word_counts else 0,
            "median_words": round(median(doc_word_counts), 3) if doc_word_counts else 0,
            "p95_words": round(percentile(doc_sorted, 0.95), 3) if doc_sorted else 0,
            "avg_sentences": round(mean(doc_sentence_counts), 3) if doc_sentence_counts else 0,
        },
        "queries": {
            "count": len(queries),
            "avg_words": round(mean(query_word_counts), 3) if query_word_counts else 0,
            "median_words": round(median(query_word_counts), 3) if query_word_counts else 0,
            "p95_words": round(percentile(query_sorted, 0.95), 3) if query_sorted else 0,
        },
        "ground_truth": {
            "total_relevant_links": total_relevant,
            "coverage_ratio": round(relevance_coverage, 6),
        },
        "chunking": {
            "sizes_evaluated": chunk_sizes,
            "overlap_for_sliding": args.overlap,
            "rows": chunk_rows,
        },
    }

    (outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    write_csv(
        outdir / "chunking_summary.csv",
        chunk_rows,
        ["chunk_size", "overlap", "strategy", "avg_chunks_per_doc", "p95_chunks_per_doc"],
    )

    write_svg_histogram(
        plots_dir / "doc_length_hist.svg",
        "Document Length Distribution (words)",
        doc_word_counts,
        bins=20,
        x_label="Words per document",
    )
    write_svg_histogram(
        plots_dir / "query_length_hist.svg",
        "Query Length Distribution (words)",
        query_word_counts,
        bins=12,
        x_label="Words per query",
    )
    write_svg_bar_chart(
        plots_dir / "chunk_count_by_size.svg",
        "Average Chunks Per Doc vs Chunk Size",
        labels=[str(x) for x in chunk_sizes],
        series=[
            ("fixed", fixed_avg, "#264653"),
            (f"sliding(overlap={args.overlap})", sliding_avg, "#e76f51"),
        ],
        y_label="Avg chunks per doc",
    )
    write_svg_bar_chart(
        plots_dir / "dataset_scale.svg",
        "Dataset Scale",
        labels=["docs", "queries"],
        series=[("count", [float(len(docs)), float(len(queries))], "#3a86ff")],
        y_label="Rows",
    )

    report = f"""# Dataset Analysis Report

## Scope
- Docs file: `{args.docs}`
- Queries file: `{args.queries}`
- Generated at: `{outdir}`

## Dataset Scale
- Documents: **{len(docs)}**
- Queries: **{len(queries)}**
- Ground-truth relevance coverage: **{relevance_coverage:.4f}**

## Document Statistics
- Average words/doc: **{summary['docs']['avg_words']}**
- Median words/doc: **{summary['docs']['median_words']}**
- P95 words/doc: **{summary['docs']['p95_words']}**
- Average sentences/doc: **{summary['docs']['avg_sentences']}**

## Query Statistics
- Average words/query: **{summary['queries']['avg_words']}**
- Median words/query: **{summary['queries']['median_words']}**
- P95 words/query: **{summary['queries']['p95_words']}**

## Chunking Stress Test (Analytical)
"""

    for row in chunk_rows:
        report += (
            f"- {row['strategy']} chunk_size={row['chunk_size']} overlap={row['overlap']}: "
            f"avg_chunks_per_doc={row['avg_chunks_per_doc']}, "
            f"p95_chunks_per_doc={row['p95_chunks_per_doc']}\n"
        )

    report += """

## Plots
- `plots/dataset_scale.svg`
- `plots/doc_length_hist.svg`
- `plots/query_length_hist.svg`
- `plots/chunk_count_by_size.svg`
"""

    (outdir / "REPORT.md").write_text(report, encoding="utf-8")
    print(f"Analysis written to {outdir}")


if __name__ == "__main__":
    main()
