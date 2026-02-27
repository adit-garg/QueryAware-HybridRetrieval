from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def estimate_tokens_from_words(words: float, tokens_per_word: float = 1.3) -> int:
    return int(math.ceil(words * tokens_per_word))


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate OpenAI generation cost for benchmark runs")
    parser.add_argument("--queries", default="data/benchmark.jsonl")
    parser.add_argument("--chunk-size", type=int, default=80)
    parser.add_argument("--max-contexts", type=int, default=5)
    parser.add_argument("--prompt-overhead-tokens", type=int, default=40)
    parser.add_argument("--tokens-per-word", type=float, default=1.3)
    parser.add_argument("--input-price-per-1m", type=float, default=0.40)
    parser.add_argument("--output-price-per-1m", type=float, default=1.60)
    parser.add_argument("--output-mode", choices=["answer_based", "fixed"], default="answer_based")
    parser.add_argument("--fixed-output-tokens", type=int, default=60)
    parser.add_argument("--output", default="runs/analysis/openai_cost_estimate.json")
    args = parser.parse_args()

    queries = load_jsonl(Path(args.queries))
    if not queries:
        raise ValueError("No queries found")

    q_words = [len(q.get("question", "").split()) for q in queries]
    a_words = [len(q.get("answer", "").split()) for q in queries]

    context_words = args.chunk_size * args.max_contexts
    avg_q_words = sum(q_words) / len(q_words)
    avg_a_words = sum(a_words) / len(a_words)

    input_words_per_query = avg_q_words + context_words
    input_tokens_per_query = estimate_tokens_from_words(input_words_per_query, args.tokens_per_word) + args.prompt_overhead_tokens

    if args.output_mode == "answer_based":
        output_tokens_per_query = estimate_tokens_from_words(avg_a_words, args.tokens_per_word) + 10
    else:
        output_tokens_per_query = args.fixed_output_tokens

    n = len(queries)
    total_input_tokens = input_tokens_per_query * n
    total_output_tokens = output_tokens_per_query * n

    input_cost = (total_input_tokens / 1_000_000) * args.input_price_per_1m
    output_cost = (total_output_tokens / 1_000_000) * args.output_price_per_1m

    result = {
        "assumptions": {
            "num_queries": n,
            "avg_question_words": round(avg_q_words, 3),
            "avg_reference_answer_words": round(avg_a_words, 3),
            "chunk_size": args.chunk_size,
            "max_contexts": args.max_contexts,
            "context_words_per_query": context_words,
            "tokens_per_word": args.tokens_per_word,
            "prompt_overhead_tokens": args.prompt_overhead_tokens,
            "output_mode": args.output_mode,
            "input_price_per_1m": args.input_price_per_1m,
            "output_price_per_1m": args.output_price_per_1m,
        },
        "estimates": {
            "input_tokens_per_query": input_tokens_per_query,
            "output_tokens_per_query": output_tokens_per_query,
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "input_cost_usd": round(input_cost, 6),
            "output_cost_usd": round(output_cost, 6),
            "total_cost_usd": round(input_cost + output_cost, 6),
            "batch_api_50pct_total_usd": round((input_cost + output_cost) * 0.5, 6),
        },
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
