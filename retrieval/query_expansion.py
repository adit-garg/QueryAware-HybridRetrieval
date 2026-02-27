from __future__ import annotations

import re
from typing import Dict, List, Sequence


_TOKEN_RE = re.compile(r"\b[a-z0-9]+(?:-[a-z0-9]+)?\b")

_DEFAULT_SYNONYMS: Dict[str, List[str]] = {
    "revenue": ["sales", "topline"],
    "guidance": ["outlook", "forecast"],
    "year-over-year": ["yoy", "annual growth"],
    "yoy": ["year-over-year"],
    "gross margin": ["gross profit margin"],
    "operating margin": ["op margin"],
    "operating expense": ["opex"],
    "expense pressure": ["cost pressure"],
    "next quarter": ["upcoming quarter"],
    "quarter": ["qtr"],
}


class QueryExpander:
    def __init__(
        self,
        enabled: bool = False,
        synonyms: Dict[str, Sequence[str]] | None = None,
        max_extra_terms: int = 8,
    ) -> None:
        self.enabled = enabled
        self.max_extra_terms = max_extra_terms

        merged = dict(_DEFAULT_SYNONYMS)
        if synonyms:
            for key, values in synonyms.items():
                merged[str(key).strip().lower()] = [str(v).strip().lower() for v in values if str(v).strip()]
        self.synonyms = merged

    @staticmethod
    def _normalize_text(text: str) -> str:
        return text.lower().replace("-", " ")

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return [m.group(0).lower() for m in _TOKEN_RE.finditer(text)]

    def expand(self, query: str) -> Dict:
        if not self.enabled:
            return {"query": query, "added_terms": []}

        query_norm = self._normalize_text(query)
        query_tokens = set(self._tokenize(query_norm))

        added: List[str] = []
        seen = set(query_tokens)

        for key, syns in self.synonyms.items():
            key_norm = self._normalize_text(key)
            key_match = key_norm in query_norm
            if not key_match and " " not in key_norm:
                key_match = key_norm in query_tokens

            if not key_match:
                continue

            for syn in syns:
                syn_norm = self._normalize_text(syn)
                syn_tokens = self._tokenize(syn_norm)
                if not syn_tokens:
                    continue
                if all(tok in seen for tok in syn_tokens):
                    continue

                added.append(syn_norm)
                seen.update(syn_tokens)
                if len(added) >= self.max_extra_terms:
                    expanded = f"{query} {' '.join(added)}"
                    return {"query": expanded, "added_terms": added}

        expanded = f"{query} {' '.join(added)}" if added else query
        return {"query": expanded, "added_terms": added}
