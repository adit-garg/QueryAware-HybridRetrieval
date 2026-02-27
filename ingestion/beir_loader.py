from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple


def download_beir_dataset(dataset: str, out_dir: str) -> str:
    """Download and unzip a BEIR dataset. Returns local dataset folder."""
    try:
        from beir import util
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "BEIR package is not installed. Install with `pip install -e .[beir]`"
        ) from exc

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    dataset = dataset.strip().lower()
    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip"
    return util.download_and_unzip(url, str(out))


def _format_corpus_doc(doc_id: str, row: Dict, include_title: bool = True) -> Dict:
    title = str(row.get("title", "")).strip()
    text = str(row.get("text", "")).strip()

    if include_title and title:
        content = f"{title}. {text}" if text else title
    else:
        content = text or title

    return {
        "doc_id": str(doc_id),
        "text": content,
        "meta": {
            "title": title,
            **{k: v for k, v in row.items() if k not in {"title", "text"}},
        },
    }


def load_beir_dataset(
    data_folder: str,
    split: str = "test",
    include_title: bool = True,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Load BEIR data and convert to the project's internal schema.

    Returns:
      docs: [{doc_id, text, meta}]
      queries: [{id, question, answer, relevant_doc_ids}]
    """
    try:
        from beir.datasets.data_loader import GenericDataLoader
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "BEIR package is not installed. Install with `pip install -e .[beir]`"
        ) from exc

    folder = Path(data_folder)
    if not folder.exists():
        raise FileNotFoundError(f"BEIR data folder not found: {data_folder}")

    corpus, queries, qrels = GenericDataLoader(data_folder=str(folder)).load(split=split)

    docs: List[Dict] = [_format_corpus_doc(doc_id, row, include_title=include_title) for doc_id, row in corpus.items()]

    out_queries: List[Dict] = []
    for qid, qtext in queries.items():
        rel_map = qrels.get(qid, {})
        relevant_doc_ids = [doc_id for doc_id, score in rel_map.items() if score > 0]
        out_queries.append(
            {
                "id": str(qid),
                "question": str(qtext).strip(),
                "answer": "",
                "relevant_doc_ids": relevant_doc_ids,
            }
        )

    return docs, out_queries


def resolve_or_download_beir_dataset(
    dataset: str,
    beir_root: str,
    force_download: bool = False,
) -> str:
    root = Path(beir_root)
    data_dir = root / dataset
    if force_download or not data_dir.exists():
        downloaded = download_beir_dataset(dataset=dataset, out_dir=str(root))
        return downloaded
    return str(data_dir)
