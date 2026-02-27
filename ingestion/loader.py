from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List

from ingestion.preprocess import normalize_text


_REQUIRED_DOC_FIELDS = {"doc_id", "text"}
_REQUIRED_QUERY_FIELDS = {"id", "question"}


def _read_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _read_csv(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        yield from reader


def _read_text(path: Path) -> Iterable[Dict]:
    text = path.read_text(encoding="utf-8")
    yield {"doc_id": path.stem, "text": text}


def _load_rows(path: str) -> List[Dict]:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".jsonl":
        return list(_read_jsonl(p))
    if suffix == ".csv":
        return list(_read_csv(p))
    if suffix in {".txt", ".md"}:
        return list(_read_text(p))
    raise ValueError(f"Unsupported file format for {path}")


def load_documents(path: str) -> List[Dict]:
    docs = _load_rows(path)
    normalized = []
    for d in docs:
        missing = _REQUIRED_DOC_FIELDS - set(d.keys())
        if missing:
            raise ValueError(f"Document missing required fields: {missing}")
        normalized.append({
            "doc_id": str(d["doc_id"]),
            "text": normalize_text(str(d["text"])),
            "meta": d.get("meta", {}),
        })
    return normalized


def load_queries(path: str) -> List[Dict]:
    queries = _load_rows(path)
    normalized = []
    for q in queries:
        missing = _REQUIRED_QUERY_FIELDS - set(q.keys())
        if missing:
            raise ValueError(f"Query missing required fields: {missing}")
        relevant_doc_ids = q.get("relevant_doc_ids", [])
        if isinstance(relevant_doc_ids, str):
            relevant_doc_ids = [x.strip() for x in relevant_doc_ids.split(",") if x.strip()]
        normalized.append({
            "id": str(q["id"]),
            "question": normalize_text(str(q["question"])),
            "answer": q.get("answer", ""),
            "relevant_doc_ids": relevant_doc_ids,
        })
    return normalized
