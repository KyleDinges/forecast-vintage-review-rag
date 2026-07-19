# Forecast Vintage Review

A Docker-first, source-grounded analytical workflow for comparing historical EIA Short-Term Energy Outlook forecast vintages with a fixed December 2024 observation snapshot. It reports forecast error, forecast revision, and documented contemporaneous context as separate outputs.

It is not a live forecast, investment tool, or causal explanation engine. `observation_snapshot_value` means the value recorded in the December 2024 release and may itself be revised later by EIA.

## Fixed scope

- Forecast vintages: January-June 2024
- Observation release: December 2024
- Series: WTI, Henry Hub natural gas, and U.S. regular gasoline
- Source data: EIA STEO Table 2 and attributed report excerpts
- Default runtime: deterministic metadata-filtered BM25 retrieval and reporting, with no model key or network call

The optional Ollama path reranks BM25 candidates with a developer-generated local embedding matrix and may improve prose. It cannot add evidence or calculations; failed validation falls back to deterministic output.

## Run

```powershell
# Includes the runtime dependencies from requirements.txt plus local test tools.
python -m pip install -r requirements-dev.txt
python -m uvicorn forecast_vintage_review.app:app --reload --port 8000
```

For a runtime-only local install, use `python -m pip install -r requirements.txt` instead.

Open `http://localhost:8000` for the focused UI or `http://localhost:8000/docs` for OpenAPI.

```powershell
docker build --tag forecast-vintage-review .
docker run --rm --publish 8000:8000 forecast-vintage-review
```

## Review and evaluation commands

```powershell
# One deterministic review
Invoke-RestMethod -Method Post -Uri http://localhost:8000/v1/reviews/accuracy -ContentType 'application/json' -Body '{"series":["wti"],"forecast_releases":["2024-01","2024-02"],"target_months":["2024-11"],"debug":true}'

# One graph-routing test
python -m pytest tests/test_workflow.py::test_graph_routes_insufficient_context_to_deterministic_report_with_debug_trace -q

# One annotated retrieval evaluation case
python -m evaluations.run_deterministic_evaluation --case error-wti-nov

# Complete deterministic validation
python -m pytest -q; python -m evaluations.run_deterministic_evaluation

# Optional local Ollama readiness/comparison suite
$env:OLLAMA_BASE_URL='http://localhost:11434'; python -m evaluations.run_optional_ollama_evaluation

# Build the one-time local passage matrix before semantic reranking
$env:OLLAMA_BASE_URL='http://localhost:11434'; python scripts/build_embedding_matrix.py
```

## Developer-only corpus maintenance

The committed corpus is the runtime input. The service does not fetch EIA workbooks, report PDFs, models, or embeddings at startup. After deliberately downloading the seven archive workbooks to a local working folder, regenerate and verify the numerical corpus with:

```powershell
python scripts/build_fixed_corpus.py --source-dir C:\work\eia-steo-2024 --out data\corpus\values.json
python -m scripts.verify_corpus
```

Refreshes are a reviewed source-data change: update the attributed passage corpus and its checksums in the same change, then run the deterministic suite.

## Data semantics

Every source value retains release, target month, source cell, source unit, canonical unit, and one of `forecast`, `estimated`, or `historical`. The EIA Dates sheet supplies the historical flag; this v1 corpus does not invent estimated values. The December workbook changes regular-gasoline units, so the corpus preserves source values and explicitly normalizes earlier cents-per-gallon values to canonical dollars per gallon.

Forecast-error summaries are reported separately for each series in its native unit. The application does not pool raw errors across WTI, Henry Hub, and regular gasoline because dollars per barrel, dollars per million Btu, and dollars per gallon are not directly comparable.

Revision pairs are strictly ordered. Adjacent forecast releases are compared by default; an explicit pair must be earlier-to-later. A pair with a historical source value is non-comparable as a revision.

## Review order

Read [the concrete workflow trace](docs/ARCHITECTURE.md), then `schemas.py`, `services.py`, `workflow.py`, `retrieval.py`, `data/corpus/values.json`, `data/corpus/passages.json`, `evaluations/README.md`, `evaluations/run_deterministic_evaluation.py`, and `tests/test_workflow.py`.
