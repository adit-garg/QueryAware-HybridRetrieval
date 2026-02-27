from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List


_TOKEN_RE = re.compile(r"\b\w+\b")


def _tokens(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def answer_similarity(prediction: str, reference: str) -> float:
    pred_tokens = _tokens(prediction)
    ref_tokens = _tokens(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0

    pred_counter = Counter(pred_tokens)
    ref_counter = Counter(ref_tokens)
    overlap = sum((pred_counter & ref_counter).values())

    precision = overlap / max(len(pred_tokens), 1)
    recall = overlap / max(len(ref_tokens), 1)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def context_relevance(question: str, contexts: List[str]) -> float:
    q = set(_tokens(question))
    if not q or not contexts:
        return 0.0
    joined = set(_tokens(" ".join(contexts)))
    return len(q & joined) / len(q)


def hallucination_rate(prediction: str, contexts: List[str]) -> float:
    pred = _tokens(prediction)
    if not pred:
        return 0.0
    ctx = set(_tokens(" ".join(contexts)))
    unsupported = sum(1 for token in pred if token not in ctx)
    return unsupported / len(pred)


def faithfulness(prediction: str, contexts: List[str]) -> float:
    return max(0.0, 1.0 - hallucination_rate(prediction, contexts))


def compute_generation_metrics(question: str, prediction: str, reference: str, contexts: List[str]) -> Dict[str, float]:
    return {
        "answer_similarity": answer_similarity(prediction, reference),
        "context_relevance": context_relevance(question, contexts),
        "hallucination_rate": hallucination_rate(prediction, contexts),
        "faithfulness": faithfulness(prediction, contexts),
    }
