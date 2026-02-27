# Models and API Keys

This project is designed to run fully local by default. API keys are optional unless you explicitly switch generation to OpenAI.

## 1) Embedding model (dense retrieval)

- Default model: `sentence-transformers/all-MiniLM-L6-v2`
- Used in: [indexing/dense_index.py](/Users/aditgarg/Desktop/ModularHybridRAG/indexing/dense_index.py)
- Purpose: encode chunks and queries for semantic retrieval.
- Key requirement: none (for public HuggingFace models).

Notes:
- First run downloads model weights.
- If your environment requires authentication to HuggingFace Hub, set `HUGGINGFACE_HUB_TOKEN` (optional).

## 2) BM25 model (sparse retrieval)

- Library: `rank_bm25` (`BM25Okapi`)
- Used in: [indexing/bm25_index.py](/Users/aditgarg/Desktop/ModularHybridRAG/indexing/bm25_index.py)
- Purpose: lexical retrieval baseline and hybrid component.
- Key requirement: none.

## 3) Reranker model

- Default model: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Used in: [reranker/cross_encoder.py](/Users/aditgarg/Desktop/ModularHybridRAG/reranker/cross_encoder.py)
- Purpose: rerank top retrieved candidates by query-document relevance.
- Key requirement: none (for public model).

Behavior:
- If the cross-encoder cannot be loaded, the code falls back to lexical reranking.

## 4) Generator model

### Default (no API key)

- Provider: `extractive`
- Used in: [generation/generator.py](/Users/aditgarg/Desktop/ModularHybridRAG/generation/generator.py)
- Behavior: returns top-ranked context as baseline answer.

### Optional OpenAI generation (API key required)

- Provider: `openai`
- Default model in code: `gpt-4.1-mini`
- Set in config (`generation.provider`) and optional `generation.model`.
- Required env var: `OPENAI_API_KEY`

Example:

```bash
export OPENAI_API_KEY="your_key_here"
```

Config snippet:

```yaml
generation:
  provider: openai
  model: gpt-4.1-mini
  max_contexts: 5
```

## 5) Optional FAISS acceleration

- Enable with dependency `faiss-cpu` and config `embeddings.use_faiss: true`.
- Purpose: faster dense nearest-neighbor retrieval.
- Key requirement: none.

## 6) Minimal environment matrix

- Fully local run (recommended for experiments): no API keys needed.
- OpenAI answer generation: requires `OPENAI_API_KEY`.
- Private HuggingFace model access (optional): `HUGGINGFACE_HUB_TOKEN`.

## 7) .env template

Create `.env` from `.env.example` and export values if needed.
