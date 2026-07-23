# Retrieval evaluation

`cases.json` is a small, manually annotated retrieval benchmark over the committed EIA passage corpus. It contains specific passage relevance labels, broad-overview and wrong-series/release hard negatives, unsupported-scope cases, and a retrieval-only insufficient-evidence case.

The deterministic evaluator reports:

- **Recall@1, Recall@3, Recall@5:** whether at least one annotated relevant chunk appears in the first 1, 3, or 5 production retrieval results.
- **MRR:** reciprocal rank of the first relevant chunk.
- **nDCG@5:** rank-sensitive relevance quality through the first five chunks.
- **Metadata-filter correctness:** returned chunks honor the requested series and release filters.
- **Hard-negative rejection rate:** an annotated negative does not outrank the first relevant chunk.
- **Citation validity:** returned chunks retain an EIA URL and source-file checksum.
- **Evidence sufficiency:** normal context cases ground or qualify; the direct geothermal/uranium probe remains insufficient.
- **Numerical consistency:** per-series MAE, bias, forecast-horizon MAE, and target-month MAE are recomputed from complete error rows and compared with `error_metrics_by_series`.

`run_optional_ollama_evaluation.py` applies the same retrieval metrics to BM25 and optional local embedding reranking. It retains the reranker only when both MRR and nDCG@5 strictly improve over BM25; otherwise the integration should be removed. It is intentionally skipped unless a local Ollama server and a persisted embedding matrix are configured.

`evaluate_tokenizer_variants.py` compares the retired custom regex/stop-word baseline, raw spaCy tokens, spaCy English stop-word filtering, and LlamaIndex-style `bm25s` English stemming. Run it with `python -m evaluations.evaluate_tokenizer_variants`; the rationale and recorded comparison are in `docs/tokenizer-evaluation.md`.

`tune_bm25_parameters.py` evaluates a fixed `k1`/`b` grid and reports both the full-grid winner and leave-one-case-out selection behavior. `evaluate_hybrid_retrieval.py` compares BM25, dense retrieval, reciprocal-rank fusion, and cross-encoder reranking. The latter requires `requirements-experiments.txt` and downloads pinned model IDs; its methodology and recorded results are in `docs/retrieval-model-evaluation.md`.
