# Forecast Vintage Review

A deterministic evidence-review application for historical U.S. Energy Information Administration (EIA) Short-Term Energy Outlook forecast vintages.

It combines provenance-aware calculations with evidence retrieved from a fixed, attributed report corpus. Metadata-filtered BM25 and BGE rankings are fused with reciprocal-rank fusion, grounding is checked against the original question, and reports are rendered from a typed `EvidencePacket`. The request path requires no generative model, live source retrieval, or vector database.

## Product tour

The focused UI supports both structured vintage reviews and constrained natural-language questions.

![Forecast Vintage Review interface](docs/assets/forecast-vintage-review-ui.png)

Responses return typed scope resolution, source-provenance-aware calculations, per-series metrics, attributed report context, and an optional debug trace.

![Forecast Vintage Review response](docs/assets/forecast-vintage-review-response.png)

## Why this project

Historical forecast review mixes three concerns that are easy to blur:

- **Forecast error:** how a published forecast compares with the December 2024 observation snapshot.
- **Forecast revision:** how the forecast changed between ordered publication vintages.
- **Documented context:** what the contemporaneous EIA report discussed—not proof of why an error occurred.

The application keeps those concerns separate and makes every calculation, citation, retrieval decision, and fallback inspectable.

## What it demonstrates

- Repeatable offline ingestion of January–June 2024 EIA STEO PDFs and workbooks with stable IDs, page/source-cell provenance, checksums, and corpus verification.
- Metadata filtering before ranking, followed by independent BM25 and revision-pinned BGE rankings combined with reciprocal-rank fusion (RRF).
- A typed evidence boundary: calculations, citations, grounding decisions, and deterministic narrative all derive from validated local artifacts.
- Practical RAG controls: query enrichment is isolated from grounding, citations remain source-attributed, unsupported topics are rejected, and missing dense artifacts fall back observably to BM25.
- LangGraph orchestration with explicit scope, calculation, retrieval, grounding, composition, and finalization stages while business rules remain in directly testable services.
- Retrieval evaluation with hard negatives, Recall@1/3/5, MRR, nDCG@5, metadata correctness, citation validity, and insufficient-evidence coverage.
- Operational safeguards including typed FastAPI contracts, debug observability, request correlation IDs, deterministic BM25 fallback, tests, and a reproducible Docker build.

## Architecture

```mermaid
flowchart LR
    A["Structured review or constrained question"] --> B["Validate fixed-corpus scope"]
    B --> C["Calculate forecast errors and revisions"]
    B --> D["Filter passages by series and release"]
    D --> E["BM25 ranking"]
    D --> F["Pinned BGE ranking"]
    E --> G["Reciprocal-rank fusion"]
    F --> G
    C --> H["Typed EvidencePacket"]
    G --> H
    H --> I["Deterministic report and citations"]
```

## Where RAG and LangGraph fit

The report corpus is used through a retrieval-augmented evidence path: metadata filtering constrains the search space, BM25 and BGE provide complementary rankings, RRF combines them, and a separate grounding check determines whether retrieved passages may be cited. Retrieval augments the deterministic report; it does not delegate calculations or claims to a language model.

LangGraph makes that request lifecycle explicit and inspectable. It owns routing and state transitions, including early termination for unsupported scope. The graph is intentionally thin: numerical, retrieval, grounding, and composition rules live in directly testable services rather than inside framework nodes. See [the detailed request trace](docs/ARCHITECTURE.md).

## Measured retrieval behavior

The committed benchmark contains 21 cases, including 17 retrieval cases with manually annotated relevant passages and hard negatives.

| Metric | Result |
|---|---:|
| Recall@1 | 0.3529 |
| Recall@3 | 0.8235 |
| Recall@5 | 1.0000 |
| MRR | 0.5971 |
| nDCG@5 | 0.6976 |
| Metadata-filter correctness | 1.0000 |
| Hard-negative rejection | 0.7647 |
| Citation validity | 1.0000 |

These figures describe this small, fixed historical corpus and its annotated benchmark; they are not claims of general retrieval performance. Run the evaluator locally to reproduce them.

## Quick start with Docker

Prerequisites: Docker Desktop and network access during the first image build so the pinned BGE artifact can be downloaded.

```powershell
git clone https://github.com/KyleDinges/forecast-vintage-review-rag.git
Set-Location forecast-vintage-review-rag
Copy-Item .env.example .env
docker compose up --build --detach
```

Open:

- UI: `http://localhost:8000`
- OpenAPI: `http://localhost:8000/docs`
- Health: `http://localhost:8000/healthz`

After the image is built, application startup and request handling use only local artifacts. If BGE cannot be loaded, retrieval remains available through deterministic BM25 fallback.

Stop the stack with:

```powershell
docker compose down
```

## Local development

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m scripts.cache_dense_model --cache artifacts\model-cache\hub
.\.venv\Scripts\python.exe -m uvicorn forecast_vintage_review.app:app --reload --port 8000
```

The cache command downloads exactly:

- Model: `BAAI/bge-small-en-v1.5`
- Revision: `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
- Runtime: CPU-only ONNX Runtime; no PyTorch or CUDA dependency

`LOG_LEVEL` is the only documented local setting. Accepted values are `DEBUG`, `INFO`, `WARNING`, `ERROR`, and `CRITICAL`; missing, blank, or invalid values use `INFO`.

## Fixed corpus and data semantics

The committed runtime corpus contains:

- 252 numerical records derived from seven fixed EIA workbooks.
- 102 attributed report chunks derived from the January–June 2024 STEO PDFs.
- Three supported series: WTI, Henry Hub natural gas, and U.S. regular gasoline.
- A December 2024 observation snapshot used for historical comparison.

Every numerical value retains release, target month, source cell, source unit, canonical unit, and forecast/estimated/historical status. The December workbook changes regular-gasoline units, so earlier cents-per-gallon values are explicitly normalized to dollars per gallon.

Error summaries remain separate by series because dollars per barrel, dollars per million Btu, and dollars per gallon cannot be meaningfully pooled. `observation_snapshot_value` means the value recorded in the December 2024 release—not permanent ground truth or a final actual.

## Intentional boundaries and limitations

- This is a fixed historical-review corpus, not a live energy forecast or general STEO archive.
- Request handling never downloads reports or models and never calls an external service.
- Retrieved passages provide documented context only; they do not establish causality.
- Dense retrieval is optional at runtime. Missing artifacts degrade transparently to BM25.
- The manually annotated evaluation set is intentionally inspectable but small.
- Extending releases, series, or observation semantics requires a deliberate corpus-version and provenance update.

The project records durable tradeoffs instead of hiding them:

- [Business decision history](docs/decision-history/business-decisions.md)
- [Retrieval model evaluation](docs/retrieval-model-evaluation.md)
- [Chunking evaluation](docs/chunking-evaluation.md)
- [Tokenizer evaluation](docs/tokenizer-evaluation.md)

## Evaluation and validation

Run the deterministic benchmark:

```powershell
.\.venv\Scripts\python.exe -m evaluations.run_deterministic_evaluation
```

Run one annotated case:

```powershell
.\.venv\Scripts\python.exe -m evaluations.run_deterministic_evaluation --case gasoline-apr-price-pressure
```

With `debug=true`, responses expose retrieval mode and fallback, candidate counts, selected passage metadata, BM25 and dense scores, grounding, and workflow branch decisions. Logs record request IDs, latency, workflow outcomes, and retrieval readiness without logging questions, passage text, request bodies, or corpus values.

Full validation from the repository root:

```powershell
.\.venv\Scripts\python.exe -m scripts.verify_corpus
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m evaluations.run_deterministic_evaluation
.\.venv\Scripts\python.exe -m compileall -q forecast_vintage_review evaluations scripts tests
docker build --tag forecast-vintage-review:local .
```

## Rebuilding the committed corpus

The raw PDFs and workbooks are intentionally ignored; the application runs from committed derived JSON. Builders pin exact EIA archive URLs and expected SHA-256 values, and fail on checksum drift.

Rebuild report passages:

```powershell
.\.venv\Scripts\python.exe scripts\build_passage_corpus.py `
  --source-dir data\raw\eia-steto-pdfs `
  --download-missing `
  --out data\corpus\passages.json
.\.venv\Scripts\python.exe -m scripts.verify_corpus
```

Rebuild numerical values:

```powershell
.\.venv\Scripts\python.exe scripts\build_fixed_corpus.py `
  --source-dir data\raw\eia-steto-workbooks `
  --download-missing `
  --out data\corpus\values.json
.\.venv\Scripts\python.exe -m scripts.verify_corpus
```

Omit `--download-missing` to rebuild strictly from already populated local source directories.

## Repository map

| Path | Purpose |
|---|---|
| `forecast_vintage_review/` | FastAPI transport, schemas, deterministic services, retrieval, and LangGraph workflow |
| `data/corpus/` | Committed numerical and passage artifacts with provenance |
| `scripts/` | Corpus builders, model caching, and verification |
| `evaluations/` | Annotated cases and deterministic/experimental retrieval evaluation |
| `tests/` | API, numerical, retrieval, logging, fallback, and workflow tests |
| `docs/` | Architecture, model/chunking/tokenizer evaluations, and decision history |
