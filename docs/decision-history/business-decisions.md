# Business Decisions

Durable project decisions that affect business logic, product behavior, data interpretation, or implementation policy.

## Decision Log

### 2026-07-18 - Keep a Fixed Offline Corpus for the RAG System

- **Decision:** Expand the committed January-June 2024 EIA passage corpus and its evaluation instead of replacing the architecture with live PDF retrieval, a vector database, or a generic chat interface.
- **Context:** Six manually selected excerpts made metadata-filtered BM25 retrieval and reranking too trivial to support an AI-engineering portfolio claim.
- **Rationale:** The existing deterministic calculation, provenance, metadata-filtering, grounding, and fallback boundaries are valuable RAG controls. A repeatable offline ingestion pipeline and materially larger corpus make those controls demonstrable without weakening reproducibility.
- **Implications:** Runtime must continue to load only committed artifacts. Corpus refreshes must retain page/section metadata and source checksums, and retrieval evaluation must include hard negatives, rank metrics, citation checks, and insufficient-evidence cases.
- **Status:** Active.
- **References:** `scripts/build_passage_corpus.py`, `data/corpus/passages.json`, `evaluations/cases.json`, `evaluations/run_deterministic_evaluation.py`.

### 2026-07-18 - Report Forecast Error Metrics Per Series

- **Decision:** Report forecast-error counts, MAE, mean bias, and incomplete coverage separately for each requested series. Do not provide a pooled raw-error aggregate across WTI, Henry Hub natural gas, and regular gasoline.
- **Context:** The API previously averaged errors across series whose native units are dollars per barrel, dollars per million Btu, and dollars per gallon.
- **Rationale:** A combined raw-unit MAE or bias has no interpretable unit and can conceal different performance patterns by series.
- **Implications:** Consumers should use `error_metrics_by_series` for summary accuracy metrics. Any future cross-series aggregate must use an explicitly defined unitless normalization rather than raw errors.
- **Status:** Active.
- **References:** `forecast_vintage_review/schemas.py`, `forecast_vintage_review/services.py`, `evaluations/run_deterministic_evaluation.py`.
