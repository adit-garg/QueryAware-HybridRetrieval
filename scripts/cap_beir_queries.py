from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def _read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def _filter_qrels(src: Path, dst: Path, kept_qids: set[str]) -> int:
    kept = 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open("r", encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
        header = fin.readline()
        fout.write(header)
        for line in fin:
            line = line.rstrip("\n")
            if not line:
                continue
            qid = line.split("\t", 1)[0]
            if qid in kept_qids:
                fout.write(line + "\n")
                kept += 1
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description="Cap BEIR dataset to first N queries and matching qrels")
    parser.add_argument("--src", required=True, help="Source BEIR dataset folder (e.g., data/beir/fiqa)")
    parser.add_argument("--dst", required=True, help="Destination folder (e.g., data/beir/fiqa_500)")
    parser.add_argument("--max-queries", type=int, default=500, help="Number of queries to keep")
    parser.add_argument("--split", default="test", help="Target split to cap (train/dev/test)")
    parser.add_argument("--copy-corpus", action="store_true", help="Copy corpus.jsonl (default uses symlink if possible)")
    args = parser.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)

    if not src.exists():
        raise FileNotFoundError(f"Source dataset folder not found: {src}")

    queries_src = src / "queries.jsonl"
    corpus_src = src / "corpus.jsonl"
    qrels_src = src / "qrels"

    if not queries_src.exists() or not corpus_src.exists() or not qrels_src.exists():
        raise FileNotFoundError("Source dataset is missing queries.jsonl, corpus.jsonl, or qrels/")

    split_path = qrels_src / f"{args.split}.tsv"
    if not split_path.exists():
        raise FileNotFoundError(f"Split qrels file not found: {split_path}")

    split_qids_ordered = []
    seen_qids = set()
    with split_path.open("r", encoding="utf-8") as f:
        _ = f.readline()  # header
        for line in f:
            line = line.strip()
            if not line:
                continue
            qid = line.split("\t", 1)[0]
            if qid not in seen_qids:
                seen_qids.add(qid)
                split_qids_ordered.append(qid)

    kept_qids = set(split_qids_ordered[: args.max_queries])
    queries = list(_read_jsonl(queries_src))
    capped = [q for q in queries if str(q.get("_id")) in kept_qids]
    capped.sort(key=lambda x: split_qids_ordered.index(str(x.get("_id"))))

    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    _write_jsonl(dst / "queries.jsonl", capped)

    # corpus can be large; symlink by default to avoid duplication.
    corpus_dst = dst / "corpus.jsonl"
    if args.copy_corpus:
        shutil.copy2(corpus_src, corpus_dst)
    else:
        try:
            corpus_dst.symlink_to(corpus_src.resolve())
        except Exception:
            shutil.copy2(corpus_src, corpus_dst)

    (dst / "qrels").mkdir(parents=True, exist_ok=True)
    kept_counts = {}
    for split_file in sorted(qrels_src.glob("*.tsv")):
        out_file = dst / "qrels" / split_file.name
        kept_counts[split_file.name] = _filter_qrels(split_file, out_file, kept_qids)

    summary = {
        "source": str(src),
        "destination": str(dst),
        "max_queries": args.max_queries,
        "kept_queries": len(capped),
        "qrels_kept_rows": kept_counts,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
