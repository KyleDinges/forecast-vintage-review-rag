# BM25 tuning and hybrid retrieval evaluation

## Purpose

This experiment tests common production RAG retrieval patterns against the 17 exact-passage labels in `evaluations/cases.json`. It is a model-selection study, not evidence that any configuration will generalize: parameter selection and method comparison currently reuse the same small benchmark.

## Reproduction

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-experiments.txt
.\.venv\Scripts\python.exe -m evaluations.tune_bm25_parameters
$env:HF_HOME = "$PWD\artifacts\model-cache"
.\.venv\Scripts\python.exe -m evaluations.evaluate_hybrid_retrieval --output artifacts\hybrid_retrieval_results.json
```

The model experiment used `sentence-transformers==5.6.0` on CPU. Resolved model snapshots were:

- Dense retriever: `BAAI/bge-small-en-v1.5` at `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
- Cross-encoder: `cross-encoder/ms-marco-MiniLM-L6-v2` at `c5ee24cb16019beea0893ab7796b1df96625c6b8`

Every method applies the existing release and series metadata filters before ranking. BM25 receives the application's enriched lexical query. Learned models receive the original natural-language question; BGE also receives its documented short-query retrieval instruction. Reciprocal-rank fusion (RRF) combines complete filtered BM25 and dense rankings with `k=60`. The cross-encoder reranks up to the first 20 candidates. Metrics use the established top-five result window. Latencies below are warm-cache, end-to-end CPU measurements; model loading and one-time encoding are reported separately by the JSON output.

## BM25 parameter tuning

The grid covered `k1` values 0.3–2.5 and `b` values 0–1. A candidate had to preserve the default configuration's Recall@5 and hard-negative rejection, after which selection maximized MRR plus nDCG@5.

| Configuration | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 | Hard-negative rejection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Default (`k1=1.5`, `b=0.75`) | 0.3529 | 0.8235 | 0.9412 | 0.5784 | 0.6697 | 0.7647 |
| Full-grid winner (`k1=2.0`, `b=0.5`) | 0.4706 | 0.8235 | 0.9412 | 0.6314 | 0.7080 | 0.7647 |
| Leave-one-case-out selection | 0.1765 | 0.8235 | 0.9412 | 0.4843 | 0.5994 | 0.7059 |

The in-sample winner is materially better on top-rank metrics, but parameter selection is unstable out of sample. Twelve of 17 leave-one-out folds chose `k1=2.0, b=0.5`, yet held-out Recall@1 and ranking quality fell below the untouched default. The tuned values should therefore remain an experimental candidate until the label set is expanded or a separate test set is reserved.

## Hybrid results

| Method | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 | Hard-negative rejection | Mean latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default BM25 | 0.3529 | 0.8235 | 0.9412 | 0.5784 | 0.6697 | 0.7647 | 1.90 |
| Tuned BM25 (in-sample) | **0.4706** | 0.8235 | 0.9412 | **0.6314** | 0.7080 | 0.7647 | 1.74 |
| BGE dense | 0.4118 | 0.7059 | 0.9412 | 0.6147 | 0.6961 | **0.8235** | 36.87 |
| RRF: default BM25 + dense | 0.3529 | 0.8235 | **1.0000** | 0.5971 | 0.6976 | 0.7647 | 38.80 |
| RRF: tuned BM25 + dense | 0.4118 | **0.8824** | **1.0000** | 0.6216 | **0.7157** | **0.8235** | 38.62 |
| Default BM25 + cross-encoder | 0.3529 | 0.8235 | **1.0000** | 0.5931 | 0.6950 | 0.7059 | 571.46 |
| Default RRF + cross-encoder | 0.3529 | 0.8235 | **1.0000** | 0.5931 | 0.6950 | 0.7059 | 638.79 |

## Interpretation

The best observed candidate depends on the operating objective:

- Tuned BM25 has the strongest Recall@1 and MRR and remains extremely cheap, but its leave-one-out result is the clearest overfitting warning in the study.
- Dense retrieval improves hard-negative rejection and captures different cases from BM25, while losing Recall@3 and costing roughly 20 times more CPU latency on this tiny corpus.
- RRF is the strongest balanced hybrid. With tuned BM25 it retrieves every labeled passage by rank five, has the best nDCG@5, ties the best hard-negative result, and stays below 40 ms mean CPU latency. Its dependence on the in-sample BM25 tuning still makes the default-BM25 RRF variant the more conservative production candidate today.
- The tested MS MARCO cross-encoder is not justified here. It adds roughly 0.5–0.6 seconds on CPU, does not improve Recall@1 or MRR over its input rankings, and reduces hard-negative rejection. A different domain-adapted reranker or fine-tuning could behave differently, but this model should not be adopted from these results.

Default-parameter BM25 plus BGE RRF is promoted as the production retrieval strategy, with transparent BM25 fallback when the pinned local model artifact is unavailable. Promotion of the `k1=2.0, b=0.5` BM25 variant is explicitly deferred until the label corpus is large enough to reserve a representative held-out test set and assess the observed overfitting risk. The next statistically useful step is therefore to expand and stratify labels by series, release, and query type, then tune only on the development partition.
