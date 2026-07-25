# Forecast Vintage Review

An evidence-bounded RAG system for reviewing historical EIA Short-Term Energy Outlook (STEO) forecast vintages. It combines deterministic forecast-error and revision calculations with offline document ingestion, metadata-filtered BM25+dense retrieval, reciprocal-rank fusion, and inspectable evaluation.

The system is deliberately not a generic chat interface, a live energy forecast, or a causal explanation engine. Retrieved EIA passages document what the report discussed at the time; they never prove why a forecast error occurred.

## Project decisions

Durable product and system-policy decisions, including the benchmark-gated retention of embedding reranking, are recorded in [the business decision log](docs/decision-history/business-decisions.md). The evidence-based selection of spaCy's sentence splitter over the former regex implementation and LlamaIndex is documented in [the chunking evaluation](docs/chunking-evaluation.md).

## What this demonstrates

- Repeatable offline ingestion of the January-June 2024 EIA STEO PDFs: page-aware text extraction, consistent chunking, section assignment, series tagging, checksums, and a committed corpus manifest.
- Retrieval that applies release and series metadata filters before independent default-parameter BM25 and revision-pinned BGE ranking, then combines them with reciprocal-rank fusion.
- A typed evidence packet and deterministic report renderer: runtime prose, calculations, facts, and citations are all derived from validated local artifacts.
- Retrieval evaluation with hard negatives, Recall@1/3/5, MRR, nDCG@5, metadata-filter checks, citation validity, and insufficient-evidence coverage.
- Typed FastAPI contracts, debug-level ranking observability, deterministic fallbacks, corpus verification, tests, and a Docker runtime.

## Non-negotiable runtime boundaries

- Runtime loads the committed corpus plus a locally cached, revision-pinned BGE model; it never fetches PDFs, calls a vector database, or makes a model/network call while handling a request.
- Forecast error, revision, and per-series error metrics remain deterministic services with source-cell provenance.
- Metadata filtering always occurs before ranking.
- A missing dense-model artifact degrades transparently to default BM25, preserving offline/test availability. The optional Ollama path may still rerank fused candidates when `rerank=true`.
- `observation_snapshot_value` is the value recorded in the December 2024 release, not permanent ground truth or final actuals.

## Corpus

The runtime corpus contains 252 numerical records derived from seven fixed EIA workbooks and 102 attributed report chunks from the six January-June PDFs. Every passage has a stable ID, release, source PDF page, section, supported-series tags, source URL, and source-file SHA-256 checksum.

The numerical scope remains intentionally fixed:

- Forecast vintages: January-June 2024
- Observation release: December 2024
- Series: WTI, Henry Hub natural gas, and U.S. regular gasoline

This is a fixed historical-review corpus, not a general STEO archive downloader. The ingestion builders intentionally support only those releases and series; extending the period or series set requires a deliberate corpus-version and provenance update.

## Run

```powershell
# Includes runtime dependencies plus test and corpus-ingestion tools.
python -m pip install -r requirements-dev.txt
python -m uvicorn forecast_vintage_review.app:app --reload --port 8000
```

Open `http://localhost:8000` for the focused UI or `http://localhost:8000/docs` for OpenAPI. For a runtime-only local install, use `python -m pip install -r requirements.txt`.

The dense retriever uses the Hugging Face model `BAAI/bge-small-en-v1.5`, pinned to revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`. The cache script downloads that exact snapshot from the Hugging Face Hub through the official `huggingface_hub` Python client:

```powershell
python -m scripts.cache_dense_model --cache artifacts\model-cache\hub
```

Request handling never downloads the model: it resolves only an already-cached copy and runs inference through CPU-only ONNX Runtime. The Docker build performs the cache step and stores the required model artifacts under `/app/model-cache` in the image; `DENSE_MODEL_CACHE=/app/model-cache` directs the running application to that copy. Consequently, Hugging Face must be reachable while building a fresh image, but it is not required when starting or serving from an image that built successfully. If the cached model cannot be loaded, retrieval remains available through the deterministic BM25 fallback. The runtime image does not include PyTorch or CUDA libraries.

```powershell
docker build --tag forecast-vintage-review .
docker run --rm --publish 8000:8000 forecast-vintage-review
```

## Offline corpus ingestion

These developer-only refresh commands rebuild the fixed v1 corpus above. They do not discover, download, or incorporate arbitrary STEO releases.

The six report PDFs are intentionally not committed: `data/raw/` is ignored and the runtime requires only the derived JSON. The builder pins each exact [EIA archive PDF URL](https://www.eia.gov/outlooks/steo/archives/jan24.pdf) and its expected SHA-256, so a fresh clone can retrieve and verify the inputs without manually moving files.

```powershell
python scripts/build_passage_corpus.py --source-dir data\raw\eia-steto-pdfs --download-missing --out data\corpus\passages.json
python -m scripts.verify_corpus
```

Omit `--download-missing` to rebuild strictly from an already populated local directory. A checksum mismatch fails the refresh rather than silently changing the committed data dependency. The ingestion command extracts narrative pages 3-16, removes repeated headers/footers, uses spaCy's deterministic rule-based English sentence boundaries, packs 280-word chunks with 40-word overlap, preserves PDF page and section metadata, assigns controlled supported-series tags, records each source checksum, and fails if it generates fewer than 75 or more than 150 tagged chunks. The selection was benchmarked against the former regex splitter and LlamaIndex; see [the chunking evaluation](docs/chunking-evaluation.md).

The numerical corpus uses seven EIA archive workbooks (January-June 2024 forecast vintages and the December 2024 observation snapshot). They are intentionally not committed: `data/raw/` is ignored and the runtime requires only the derived JSON. The builder pins each exact [EIA archive workbook URL](https://www.eia.gov/outlooks/steo/archives/jan24_base.xlsx) and its expected SHA-256, so a fresh clone can retrieve and verify the inputs without manually moving files.

```powershell
python scripts/build_fixed_corpus.py --source-dir data\raw\eia-steto-workbooks --download-missing --out data\corpus\values.json
python -m scripts.verify_corpus
```

Omit `--download-missing` to rebuild strictly from an already populated local directory. A checksum mismatch fails the refresh rather than silently changing the committed data dependency.

## Evaluation and observability

```powershell
# Deterministic benchmark: production retrieval, hard negatives, grounding, and numerical consistency.
python -m evaluations.run_deterministic_evaluation

# One annotated retrieval case.
python -m evaluations.run_deterministic_evaluation --case gasoline-apr-price-pressure

# Optional local reranker comparison. Keep this integration only if both MRR and nDCG@5 improve.
$env:OLLAMA_BASE_URL='http://localhost:11434'
python -m scripts.build_embedding_matrix
python -m evaluations.run_optional_ollama_evaluation
```

With `debug=true`, a review response exposes the active retrieval method, fallback reason, candidate counts, selected chunk metadata, BM25 and dense scores, optional reranker score, grounding decision, and any reranker fallback reason.

Runtime logs record application readiness, HTTP status and latency, correlation IDs,
review scope counts, workflow outcomes, retrieval mode/fallbacks, and optional Ollama
fallbacks. Request bodies, question text, passage text, and numerical corpus values are
not logged. Set the non-secret `LOG_LEVEL` environment variable to `DEBUG`, `INFO`,
`WARNING`, `ERROR`, or `CRITICAL`; missing, blank, and invalid values use `INFO`.
Clients may supply `X-Request-ID`, otherwise the API generates one and returns it in
the response header.

## Validation

Run these from the repository root before handing off changes:

```powershell
python -m scripts.verify_corpus
python -m pytest -q
python -m evaluations.run_deterministic_evaluation
python -m compileall -q forecast_vintage_review evaluations scripts tests
docker build --tag forecast-vintage-review:local .
```

## Data semantics

Every numerical source value retains release, target month, source cell, source unit, canonical unit, and one of `forecast`, `estimated`, or `historical`. The EIA Dates sheet supplies the historical flag; this v1 corpus does not invent estimated values. The December workbook changes regular-gasoline units, so the corpus preserves source values and explicitly normalizes earlier cents-per-gallon values to canonical dollars per gallon.

Forecast-error summaries are reported separately for each series in its native unit. The application does not pool raw errors across WTI, Henry Hub, and regular gasoline because dollars per barrel, dollars per million Btu, and dollars per gallon are not directly comparable.
