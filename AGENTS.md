# Forecast Vintage Review contributor guidance

## Project boundaries

- Keep v1 limited to the committed January-June 2024 EIA forecast vintages, the December 2024 observation snapshot, and the three supported price series.
- Preserve the separation between forecast error, forecast revision, and documented report context. Do not present retrieved passages as causal proof.
- Keep LangGraph nodes thin. Put numerical, retrieval, grounding, and composition rules in directly testable service functions.
- Default behavior must stay deterministic: no model, network call, vector database, or ingestion is required to run the application or tests.
- Ollama remains an optional local enhancement. It may improve prose or rerank BM25 candidates, but it must not introduce calculations, facts, or citations outside the `EvidencePacket`.

## Data and source handling

- Treat `data/corpus/` as a committed fixed corpus. The application must never fetch EIA sources during startup or request handling.
- Use stable EIA series IDs and source-cell provenance when changing derived numerical corpus data; do not rely on positional spreadsheet rows without validation.
- `observation_snapshot_value` is a December 2024 snapshot, not permanent ground truth or final actuals.
- When changing source data or passages, update provenance/checksums and run corpus verification plus the deterministic evaluation suite.

## Secrets and local configuration

- **Never read, print, edit, or commit `.env` files if they exist.** Use `.env.example` only to document optional configuration.
- Do not read or modify `local.settings.json` or other local secret/configuration files.

## Validation

Run these from the repository root before handing off changes:

```powershell
python -m scripts.verify_corpus
python -m pytest -q
python -m evaluations.run_deterministic_evaluation
python -m compileall -q forecast_vintage_review evaluations scripts tests
docker build --tag forecast-vintage-review:local .
```

The optional Ollama evaluation is not part of deterministic validation. Run it only when a local Ollama server and persisted embedding matrix are intentionally configured.

## GIT
- Use codex/ prefix for codex-generated branches