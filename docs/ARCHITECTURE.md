# Architecture and concrete request trace

Forecast Vintage Review is a deterministic evidence-review system over a committed EIA report corpus and provenance-aware forecast-vintage calculations. It does not produce a live energy forecast or attribute forecast errors to a cause.

RAG supplies attributed report context through metadata-filtered hybrid retrieval; it does not generate the answer or perform the numerical analysis. LangGraph orchestrates the request lifecycle and exposes its branch decisions, while testable service functions own the application rules. This keeps both capabilities visible without making either framework the product claim.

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
4. `retrieve_evidence_node` preserves the original question separately from its enriched lexical query, filters the fixed passages to the selected WTI releases, independently ranks with default BM25 and revision-pinned BGE, combines complete rankings with RRF (`k=60`), and records method, fallback, candidate counts, metadata, and scores in debug output.
5. `assess_evidence_node` checks evidence coverage against substantive terms from the original question, then constructs `EvidencePacket`; it contains the errors, revisions, per-series MAE/bias, citations, and grounding decision. Query-enrichment terms cannot independently justify grounding. Passages describe what EIA discussed and never prove why any error occurred.
6. The deterministic report renderer produces the narrative from that packet.
7. The API returns typed numerical rows, evidence citations, narrative, public stage names, and, only with `debug=true`, candidate counts, selected passage metadata, BM25/dense scores, grounding, branch decisions, and retrieval fallback details.

## Conditional routes

- **Scope route:** unsupported/ambiguous requests finalize before source access.
- **Evidence route:** insufficient evidence is metrics-only and deterministic.
- **Retrieval route:** locally cached BGE artifacts enable the promoted default-BM25+dense RRF path.
- **Fallback route:** missing BGE artifacts retain default BM25 ordering.
