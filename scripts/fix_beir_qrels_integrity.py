from __future__ import annotations

import argparse
import json
from pathlib import Path


def _read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _split_qrels_line(line: str) -> list[str]:
    line = line.strip()
    if "\t" in line:
        return line.split("\t")
    return line.split()


def main() -> None:
    parser = argparse.ArgumentParser(description="Fix BEIR qrels integrity by removing invalid query/doc references.")
    parser.add_argument("--data-folder", required=True, help="BEIR dataset folder, e.g. data/beir/arguana")
    parser.add_argument(
        "--splits",
        default="",
        help="Comma-separated qrels split files (without .tsv). Empty means all .tsv files under qrels/",
    )
    parser.add_argument(
        "--drop-non-positive",
        action="store_true",
        help="Also drop rows with score <= 0 (default keeps them).",
    )
    args = parser.parse_args()

    data_folder = Path(args.data_folder)
    corpus_path = data_folder / "corpus.jsonl"
    queries_path = data_folder / "queries.jsonl"
    qrels_dir = data_folder / "qrels"

    if not corpus_path.exists() or not queries_path.exists() or not qrels_dir.exists():
        raise FileNotFoundError("Expected corpus.jsonl, queries.jsonl and qrels/ under --data-folder")

    doc_ids = {str(r["_id"]) for r in _read_jsonl(corpus_path)}
    query_ids = {str(r["_id"]) for r in _read_jsonl(queries_path)}

    if args.splits.strip():
        qrels_files = [qrels_dir / f"{x.strip()}.tsv" for x in args.splits.split(",") if x.strip()]
    else:
        qrels_files = sorted(qrels_dir.glob("*.tsv"))

    summary: dict[str, dict] = {}
    for qf in qrels_files:
        if not qf.exists():
            raise FileNotFoundError(f"Missing qrels file: {qf}")

        kept: list[str] = []
        dropped_missing_query = 0
        dropped_missing_doc = 0
        dropped_non_positive = 0
        malformed = 0

        with qf.open("r", encoding="utf-8") as f:
            header = f.readline().rstrip("\n")
            for line in f:
                raw = line.rstrip("\n")
                if not raw.strip():
                    continue
                parts = _split_qrels_line(raw)
                if len(parts) != 3:
                    malformed += 1
                    continue
                qid, did, score_raw = parts[0], parts[1], parts[2]
                if qid not in query_ids:
                    dropped_missing_query += 1
                    continue
                if did not in doc_ids:
                    dropped_missing_doc += 1
                    continue
                if args.drop_non_positive:
                    try:
                        score = float(score_raw)
                    except Exception:
                        score = 0.0
                    if score <= 0:
                        dropped_non_positive += 1
                        continue
                kept.append("\t".join([qid, did, score_raw]))

        backup = qf.with_suffix(qf.suffix + ".bak")
        if not backup.exists():
            backup.write_text(qf.read_text(encoding="utf-8"), encoding="utf-8")

        with qf.open("w", encoding="utf-8") as f:
            f.write(header + "\n")
            for row in kept:
                f.write(row + "\n")

        summary[qf.name] = {
            "kept_rows": len(kept),
            "dropped_missing_query": dropped_missing_query,
            "dropped_missing_doc": dropped_missing_doc,
            "dropped_non_positive": dropped_non_positive,
            "malformed_rows": malformed,
            "backup_file": str(backup),
        }

    print(json.dumps({"data_folder": str(data_folder), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
