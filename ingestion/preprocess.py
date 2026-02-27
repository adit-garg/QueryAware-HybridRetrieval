from __future__ import annotations

import re
from typing import List


_WHITESPACE_RE = re.compile(r"\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def normalize_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def tokenize_words(text: str) -> List[str]:
    return normalize_text(text).split(" ") if text else []


def split_sentences(text: str) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
