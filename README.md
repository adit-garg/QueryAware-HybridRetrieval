# QueryAware-HybridRetrieval

QueryAware-HybridRetrieval is a **research-first, non-deployment retrieval benchmark framework** for evaluating hybrid retrieval design choices across multiple real-world domains.

This repo is intentionally focused on:
- retrieval science
- ablation studies
- reproducible evaluation
- quantitative comparison across datasets and configurations

It is intentionally not a production chatbot app.
All benchmark commands in this README are local retrieval evaluations and do not require an OpenAI API key.

## Project scope

Pipeline tested:

`Query -> (optional) Query Expansion -> BM25 + Dense Retrieval -> Fusion -> (optional) Cross-Encoder Rerank -> (optional) Late Chunking -> Evaluation`

Core research knobs:
- Retrieval mode: `bm25`, `dense`, `hybrid`
- Fusion: weighted and RRF
- Reranking: on/off
- Chunking: fixed, sliding, late

## Benchmark metrics

The primary benchmark tools used in this project are:
- **MRR (Mean Reciprocal Rank)**: measures how early the first relevant result appears.
- **Recall@10**: fraction of relevant docs retrieved in top 10.
- **nDCG@10**: ranking-quality metric that rewards placing relevant docs higher in top 10.

These are computed per query and aggregated over each dataset split.

## Datasets used (real + multi-domain)

All final claims below are based on real BEIR datasets, capped for local reproducibility.

| Dataset | Domain Type | Corpus Size | Query Count | Test Qrels Rows |
| --- | --- | ---: | ---: | ---: |
| `fiqa_500` (`fiqa` in reports) | Finance / personal finance QA retrieval | 57,638 | 500 | 1,342 |
| `scifact_500` | Scientific claim retrieval | 5,183 | 300 | 339 |
| `nfcorpus_500` | Biomedical retrieval | 3,633 | 323 | 12,334 |
| `arguana_500` | Argument retrieval | 8,674 | 500 | 500 |

Notes:
- Synthetic data (`data/docs.jsonl`, `data/benchmark.jsonl`) is retained only for internal debugging.
- Real-data benchmarking should use BEIR folders only.
- ArguAna qrels integrity was fixed in this project by removing invalid qrels rows with missing corpus IDs.

## Ablation configurations (A-F)

| Config | Retrieval | Rerank | Chunking |
| --- | --- | --- | --- |
| A | BM25 | Off | Fixed |
| B | Dense | Off | Fixed |
| C | Hybrid | Off | Fixed |
| D | Hybrid | On | Fixed |
| E | Hybrid | On | Sliding |
| F | Hybrid | On | Late |

## Final comparison: all datasets x all configs

### MRR
| Dataset | A | B | C | D | E | F |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fiqa | 0.1495 | 0.4797 | 0.3402 | 0.4546 | 0.4594 | 0.4283 |
| scifact | 0.4593 | 0.5935 | 0.5760 | 0.6747 | 0.6798 | 0.6355 |
| nfcorpus | 0.3869 | 0.4850 | 0.4882 | 0.5632 | 0.5571 | 0.5303 |
| arguana | 0.1490 | 0.2195 | 0.1997 | 0.2188 | 0.2176 | 0.1867 |

### Recall@10
| Dataset | A | B | C | D | E | F |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fiqa | 0.1403 | 0.4462 | 0.3952 | 0.4375 | 0.4386 | 0.3457 |
| scifact | 0.6014 | 0.7818 | 0.7519 | 0.8044 | 0.8013 | 0.7319 |
| nfcorpus | 0.0883 | 0.1336 | 0.1290 | 0.1511 | 0.1431 | 0.1164 |
| arguana | 0.4870 | 0.6633 | 0.6373 | 0.6733 | 0.6593 | 0.4790 |

### nDCG@10
| Dataset | A | B | C | D | E | F |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fiqa | 0.1141 | 0.3929 | 0.2920 | 0.3761 | 0.3788 | 0.3255 |
| scifact | 0.4890 | 0.6364 | 0.6153 | 0.6989 | 0.7016 | 0.6525 |
| nfcorpus | 0.2061 | 0.2783 | 0.2743 | 0.3232 | 0.3116 | 0.2550 |
| arguana | 0.2299 | 0.3270 | 0.3051 | 0.3281 | 0.3243 | 0.2591 |

### Latency (ms/query)
| Dataset | A | B | C | D | E | F |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fiqa | 219.58 | 218.11 | 218.02 | 503.15 | 506.48 | 1063.07 |
| scifact | 36.88 | 31.43 | 35.45 | 437.69 | 603.81 | 1247.47 |
| nfcorpus | 16.34 | 14.43 | 14.68 | 540.49 | 581.54 | 1032.62 |
| arguana | 504.26 | 508.34 | 509.18 | 2080.81 | 1776.53 | 2588.20 |

## Quantified findings

### Best config by dataset (MRR)
| Dataset | Best Config | MRR | Recall@10 | nDCG@10 | Latency (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| fiqa | B | 0.4797 | 0.4462 | 0.3929 | 218.11 |
| scifact | E | 0.6798 | 0.8013 | 0.7016 | 603.81 |
| nfcorpus | D | 0.5632 | 0.1511 | 0.3232 | 540.49 |
| arguana | B | 0.2195 | 0.6633 | 0.3270 | 508.34 |

### Cross-domain averages (A-F)
| Config | Avg MRR | Avg Recall@10 | Avg nDCG@10 | Avg Latency (ms) |
| --- | ---: | ---: | ---: | ---: |
| A | 0.2862 | 0.3293 | 0.2598 | 194.27 |
| B | 0.4444 | 0.5062 | 0.4087 | 193.08 |
| C | 0.4010 | 0.4783 | 0.3717 | 194.33 |
| D | 0.4778 | 0.5166 | 0.4316 | 890.54 |
| E | 0.4785 | 0.5106 | 0.4291 | 867.09 |
| F | 0.4452 | 0.4182 | 0.3731 | 1482.84 |

Interpretation:
- `B` vs `A` (cross-domain): `+55.3%` MRR, `+53.8%` Recall@10, `+57.3%` nDCG@10, and `-0.6%` lower latency.
- `D/E` vs `B`: only `~7.5%` MRR gain on average, but `~3.5x to 3.6x` slower.
- `F` (late chunking) is most expensive (`~7.7x` slower than `B` on average) and does not win cross-domain quality.


## Why Results Look This Way

Understanding *why* certain configs win on certain domains is more useful than the numbers alone. This section explains the patterns visible in the results.

### Dense retrieval beats hybrid on FiQA

FiQA (personal finance QA) queries tend to be semantic and paraphrastic — the same financial concept gets phrased in many different ways. In this setting, embedding similarity captures intent better than lexical overlap, so BM25 often adds noise rather than signal. This is why dense-only config B (MRR 0.4797) outperforms hybrid config C (0.3402) on FiQA — fusion with a weak BM25 signal actively hurts retrieval unless the fusion weights are carefully tuned per domain.

### Reranking helps more on technical domains

Cross-encoder reranking (configs D/E) produces its biggest gains on SciFact and NFCorpus — both technically dense domains with specialized vocabulary. In these domains, first-stage retrieval often surfaces documents that are topically adjacent but not precisely relevant. The cross-encoder re-scores candidate pairs by reading query and document together, which is expensive but catches subtle relevance distinctions that embedding similarity misses. This is why D/E lift MRR by roughly 13% on SciFact and 16% on NFCorpus over config B, while the gain on FiQA and ArguAna is much smaller.

### ArguAna is a structurally different problem

ArguAna is argument retrieval — the task is to find a counter-argument to a given argument. This means the query and the relevant document are *semantically opposed* rather than similar, which breaks the core assumption of dense retrieval (similar vectors = relevant). This explains why all configs perform notably worse on ArguAna compared to other domains, and why the gap between configs is smaller — no retrieval strategy has a strong structural advantage here.

### Why reranking is expensive

It's worth understanding architecturally why D/E are 3.5x slower than B. First-stage retrieval (BM25 + dense) produces a candidate list cheaply using approximate nearest neighbor search and inverted indexes. The cross-encoder reranker then takes every (query, candidate) pair and runs a full transformer forward pass over the concatenated text — there's no shortcut. For a top-50 candidate list, that's 50 separate inference calls per query. The quality gain is real, but so is the cost, which is why B remains the practical default unless your domain is technically complex and latency tolerance is high.

### Late chunking doesn't win

Config F is the most expensive configuration (~7.7x slower than B on average) and doesn't win on any dataset. Late chunking — where chunk boundaries are decided after encoding rather than before — adds overhead in the encoding stage without consistently improving the quality of retrieved passages in these domains. It may benefit domains with very long documents where passage boundaries matter more, but none of the four datasets here fit that profile strongly enough to justify the cost.

----

## Query Difficulty Bucketing

### Motivation

Aggregated metrics like average MRR can be misleading — they treat a trivially easy query the same as a semantically complex one. A retrieval config that looks mediocre on average might actually be the best choice for hard queries, while a cheaper config is perfectly sufficient for easy ones. This section breaks down config performance by query difficulty to surface that distinction.

### How difficulty is defined

Difficulty is measured using **BM25 per-query MRR from config A** as a proxy. The intuition is simple: if BM25 alone retrieves the right document, the query has strong lexical signal and is considered easy. If BM25 fails, the query likely requires semantic understanding — it's hard.

Queries are ranked by this baseline score within each dataset and split into three equal terciles:

- `easy` — top third: queries where lexical matching works well
- `medium` — middle third
- `hard` — bottom third: queries where BM25 largely fails

All 6 configs are then evaluated separately within each bucket, and winners are aggregated across datasets (macro average).

### Results

| Bucket | Winner (macro MRR) | Macro MRR | Macro Recall@10 | Macro nDCG@10 |
| --- | --- | ---: | ---: | ---: |
| hard | E | 0.2951 | 0.3783 | 0.2724 |
| medium | E | 0.4454 | 0.4879 | 0.3994 |
| easy | C | 0.7233 | 0.6893 | 0.6347 |

### What this means

For **hard queries**, the full pipeline — hybrid retrieval with cross-encoder reranking and sliding window chunking (config E) — wins. These queries are semantically complex or paraphrastic, meaning BM25 contributes noise rather than signal. The dense encoder captures intent, and reranking recovers relevant documents that fusion alone would miss.

For **easy queries**, non-reranked hybrid (config C) is already enough. The lexical signal is strong, BM25 contributes positively, and the reranking stage adds latency without meaningful quality gain.

### Practical implication

This suggests a natural **adaptive retrieval policy**: classify incoming queries by predicted difficulty and route them to the appropriate config. Easy queries get the fast, cheap path (C, ~194ms). Hard queries get the expensive but accurate path (E, ~867ms). This avoids paying the 3.5x latency cost of reranking on queries that don't need it — a meaningful optimization in any latency-sensitive production setting.

---

## Reproducible workflow

### 1) Environment
```bash
cd /Users/aditgarg/Desktop/ModularHybridRAG
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[beir,rerank,faiss]"
```

### 2) Download BEIR datasets
```bash
python3 scripts/download_beir.py --dataset fiqa --beir-root data/beir
python3 scripts/download_beir.py --dataset scifact --beir-root data/beir
python3 scripts/download_beir.py --dataset nfcorpus --beir-root data/beir
python3 scripts/download_beir.py --dataset arguana --beir-root data/beir
```

### 3) Cap queries for local benchmarking
```bash
python3 scripts/cap_beir_queries.py --src data/beir/fiqa --dst data/beir/fiqa_500 --split test --max-queries 500
python3 scripts/cap_beir_queries.py --src data/beir/scifact --dst data/beir/scifact_500 --split test --max-queries 500
python3 scripts/cap_beir_queries.py --src data/beir/nfcorpus --dst data/beir/nfcorpus_500 --split test --max-queries 500
python3 scripts/cap_beir_queries.py --src data/beir/arguana --dst data/beir/arguana_500 --split test --max-queries 500
```

### 4) Run A-F ablations
```bash
python3 -m experiments.beir_ablation_runner --data-folder data/beir/fiqa_500 --split test --base-config configs/retrieval_beir.yaml --output-dir runs/beir_fiqa_ablations_500
python3 -m experiments.beir_ablation_runner --data-folder data/beir/scifact_500 --split test --base-config configs/retrieval_beir.yaml --output-dir runs/beir_scifact_ablations
python3 -m experiments.beir_ablation_runner --data-folder data/beir/nfcorpus_500 --split test --base-config configs/retrieval_beir.yaml --output-dir runs/beir_nfcorpus_ablations
python3 -m experiments.beir_ablation_runner --data-folder data/beir/arguana_500 --split test --base-config configs/retrieval_beir.yaml --output-dir runs/beir_arguana_ablations
```

ArguAna integrity fix (before running its ablations):
```bash
python3 scripts/fix_beir_qrels_integrity.py --data-folder data/beir/arguana --splits test --drop-non-positive
python3 scripts/fix_beir_qrels_integrity.py --data-folder data/beir/arguana_500 --splits test --drop-non-positive
```

### 5) Generate analysis
Per dataset:
```bash
python3 scripts/analyze_beir_ablations.py --run-dir runs/beir_fiqa_ablations_500
python3 scripts/analyze_beir_ablations.py --run-dir runs/beir_scifact_ablations
python3 scripts/analyze_beir_ablations.py --run-dir runs/beir_nfcorpus_ablations
python3 scripts/analyze_beir_ablations.py --run-dir runs/beir_arguana_ablations
```

Cross-domain:
```bash
python3 scripts/analyze_beir_multi_domain.py \
  --run-dirs runs/beir_fiqa_ablations_500 runs/beir_scifact_ablations runs/beir_nfcorpus_ablations runs/beir_arguana_ablations \
  --outdir runs/beir_multi_domain_analysis
```

Difficulty bucketing:
```bash
python3 scripts/analyze_query_difficulty.py \
  --run-dirs runs/beir_fiqa_ablations_500 runs/beir_scifact_ablations runs/beir_nfcorpus_ablations runs/beir_arguana_ablations \
  --outdir runs/difficulty_analysis
```

## Final output artifacts

Per dataset run:
- `runs/beir_<dataset>_ablations/A.json ... F.json`
- `runs/beir_<dataset>_ablations/comparison.csv`
- `runs/beir_<dataset>_ablations/analysis/REPORT.md`
- `runs/beir_<dataset>_ablations/analysis/plots/*.svg`

Cross-domain:
- `runs/beir_multi_domain_analysis/all_results.csv`
- `runs/beir_multi_domain_analysis/best_by_dataset.csv`
- `runs/beir_multi_domain_analysis/config_average.csv`
- `runs/beir_multi_domain_analysis/REPORT.md`

Difficulty analysis:
- `runs/difficulty_analysis/difficulty_by_config.csv`
- `runs/difficulty_analysis/difficulty_winners_by_dataset.csv`
- `runs/difficulty_analysis/difficulty_macro_winners.csv`
- `runs/difficulty_analysis/REPORT.md`

## Conclusion

This project outputs a **quantified, reproducible retrieval benchmark** across finance, science, biomedical, and argument domains.  
The final result is not a deployed service; it is a research artifact that answers:
- which retrieval strategy wins by domain,
- what reranking/chunking gains actually cost in latency,
- and which configuration gives the best cross-domain quality/latency balance.

For this benchmark:
- **Best quality (cross-domain average):** `E` (MRR `0.4785`), closely followed by `D` (`0.4778`).
- **Best practical tradeoff:** `B` (MRR `0.4444`) with the **lowest average latency** (`193.1 ms`).
- **Late chunking (`F`)** is highest latency and not the best quality winner in these domains.

This makes the project strong as a resume/research artifact because it provides domain-diverse evidence, ablation rigor, and measurable tradeoff analysis rather than demo-only output.
