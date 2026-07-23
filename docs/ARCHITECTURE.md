# Architecture and concrete request trace

Forecast Vintage Review is an evidence-bounded RAG system over a committed EIA report corpus and deterministic forecast-vintage calculations. It does not produce a live energy forecast or attribute forecast errors to a cause.

```mermaid
flowchart LR
    A["POST /v1/reviews/accuracy"] --> B["resolve scope"]
    B -->|"resolved"| C["load vintages"]
    B -->|"unsupported or ambiguous"| Z["finalize unresolved"]
    C --> D["calculate metrics"]
    D --> E["retrieve evidence: metadata filter + BM25/BGE RRF"]
    E --> F["assess evidence and build EvidencePacket"]
    F --> G["deterministic report composition"]
    G --> I["validate and finalize"]
```

## Example: structured WTI review

Input:

```json
{
  "series": ["wti"],
  "forecast_releases": ["2024-01", "2024-02", "2024-03"],
  "target_months": ["2024-11"],
  "intent": "combined",
  "debug": true
}
```

1. `resolve_scope_node` calls `validate_structured_scope`; the dates and series are inside the fixed corpus.
2. `load_vintages_node` records that January-March are forecast releases and December 2024 is the observation release.
3. `calculate_metrics_node` calls pure services. It compares each forecast value with the December historical `observation_snapshot_value`, then calculates adjacent January-to-February and February-to-March revision pairs. Values classified historical in either side of a revision pair are reported non-comparable.
4. `retrieve_evidence_node` preserves the question wording, filters the fixed passages to the selected WTI releases, independently ranks with default BM25 and revision-pinned BGE, combines complete rankings with RRF (`k=60`), and records method, fallback, candidate counts, metadata, and scores in debug output.
5. `assess_evidence_node` constructs `EvidencePacket`; it contains the errors, revisions, per-series MAE/bias, citations, and grounding decision. Passages describe what EIA discussed and never prove why any error occurred.
6. The deterministic report renderer produces the narrative from that packet. With `rerank=true`, an optional local embedding reranker may reorder the already metadata-filtered BM25 candidates; it never generates prose, calculations, facts, or citations. An unavailable local service retains BM25 order and records a fallback reason.
7. The API returns typed numerical rows, evidence citations, narrative, public stage names, and, only with `debug=true`, candidate counts, selected passage metadata, BM25/reranker scores, grounding, branch decisions, and any reranker fallback reason.

## Conditional routes

- **Scope route:** unsupported/ambiguous requests finalize before source access.
- **Evidence route:** insufficient evidence is metrics-only and deterministic.
- **Retrieval route:** locally cached BGE artifacts enable the promoted default-BM25+dense RRF path.
- **Reranking route:** only requests with `rerank=true` additionally attempt the legacy local Ollama reranker.
- **Fallback route:** missing BGE artifacts retain default BM25 ordering; a missing embedding matrix or unavailable Ollama service retains the fused ordering.
