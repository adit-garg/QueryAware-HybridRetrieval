from __future__ import annotations

from typing import Dict, List, Optional


class Generator:
    def __init__(self, provider: str = "extractive", model: Optional[str] = None) -> None:
        self.provider = provider
        self.model = model

    @staticmethod
    def _build_prompt(query: str, contexts: List[str]) -> str:
        joined = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(contexts))
        return (
            "Use only the context below to answer the question. "
            "If the answer is unknown, say unknown.\n\n"
            f"Question: {query}\n\nContext:\n{joined}"
        )

    def _extractive(self, query: str, contexts: List[str]) -> str:
        if not contexts:
            return "unknown"
        # Extractive baseline: return the highest-ranked context.
        return contexts[0]

    def _openai(self, query: str, contexts: List[str]) -> str:
        try:
            from openai import OpenAI
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("OpenAI dependency missing. Install with `pip install -e .[llm]`") from exc

        client = OpenAI()
        prompt = self._build_prompt(query, contexts)
        response = client.responses.create(
            model=self.model or "gpt-4.1-mini",
            input=prompt,
            temperature=0.0,
        )
        return response.output_text

    def generate(self, query: str, contexts: List[str]) -> str:
        if self.provider == "extractive":
            return self._extractive(query, contexts)
        if self.provider == "openai":
            return self._openai(query, contexts)
        raise ValueError(f"Unsupported generation provider: {self.provider}")


def select_contexts(hits: List[Dict], max_contexts: int = 5) -> List[str]:
    return [h["text"] for h in hits[:max_contexts]]
