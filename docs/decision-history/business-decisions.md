# Business Decisions

Durable project decisions that affect business logic, product behavior, data interpretation, or implementation policy.

## Decision Log

### 2026-07-24 - Remove the Optional Ollama Embedding Reranker

- **Decision:** Remove the Ollama embedding reranker and its public `rerank` option. Production retrieval remains metadata-filtered BM25 plus revision-pinned BGE with reciprocal-rank fusion and deterministic BM25 fallback.
- **Context:** Although the separate Nomic embedding model improved MRR and nDCG@5 on the fixed benchmark, shipping it required a large Ollama image, another runtime service, model and matrix initialization, extra memory, and fallback/configuration behavior.
- **Rationale:** The operational and maintenance cost is not justified by the incremental ranking gain. Re-ranking with the existing BGE encoder would duplicate the dense signal already used by RRF, while the evaluated cross-encoder did not improve retrieval enough to adopt.
- **Implications:** The API, UI, Compose stack, health output, tests, and documentation no longer expose Ollama or reranking controls. Future second-stage ranking work requires a distinct model and benchmark evidence strong enough to justify its deployment cost.
- **Status:** Active.
- **References:** `forecast_vintage_review/retrieval.py`, `forecast_vintage_review/workflow.py`, `docs/retrieval-model-evaluation.md`, `evaluations/run_deterministic_evaluation.py`.

### 2026-07-22 - Define Accuracy Breakdowns as Mean Absolute Error

- **Decision:** Within each price series, report accuracy by included forecast horizon and target month as mean absolute error (MAE), accompanied by the number of complete comparisons. Define forecast horizon as the whole-month distance from forecast release month to target month, where zero is the release month.
- **Context:** Raw forecast rows by month and vintage were less useful for interpreting performance than aggregate views, and "mean accuracy" needed an explicit statistical definition.
- **Rationale:** MAE has a direct interpretation in each series' native unit and avoids positive and negative errors canceling. Keeping the grouping per series prevents incompatible price units from being pooled.
- **Implications:** Lower grouped MAE indicates better accuracy. Missing forecasts, non-historical observations, already-historical source values, and unit mismatches must count as incomplete coverage and must not enter grouped MAE.
- **Status:** Active.
- **References:** `forecast_vintage_review/schemas.py`, `forecast_vintage_review/services.py`, `tests/test_services.py`.

### 2026-07-19 - Retain Ollama Only as an Evaluated Embedding Reranker

- **Decision:** Remove generative Ollama report composition. Retain the optional local Ollama integration solely for embedding reranking of the metadata-filtered BM25 candidates when `rerank=true`.
- **Context:** The system's deterministic report already derives its calculations, citations, and prose from a validated `EvidencePacket`; generative composition added operational complexity without adding a necessary capability.
- **Rationale:** Reranking has a measurable retrieval role on the fixed 17-case benchmark: MRR improved from 0.5157 to 0.6176 and nDCG@5 from 0.6208 to 0.6996, while Recall@5 remained 0.9412. The integration is retained only because both primary rank metrics strictly improved.
- **Implications:** All API narratives are deterministic. The optional reranker may only reorder already metadata-filtered BM25 candidates and must preserve BM25 order if its local service or persisted matrix is unavailable. Future model or corpus changes must rerun the comparison; remove the integration if it no longer strictly improves both MRR and nDCG@5.
- **Status:** Superseded by Remove the Optional Ollama Embedding Reranker (2026-07-24).
- **References:** `evaluations/cases.json`; superseded by the 2026-07-24 decision above.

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
