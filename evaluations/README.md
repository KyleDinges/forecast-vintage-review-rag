# Annotated evaluation fixture

`error-wti-nov` is the model case for this suite. Its JSON fixture asserts the complete resolved scope (`series`, fixed forecast-release range, target month, and intent), rather than only checking that parsing succeeded.

- **Expected scope:** the alias `WTI` resolves to `wti`; `2024-11` becomes the target month; omitted releases expand to the fixed January-June forecast-vintage window.
- **Relevant passage:** `steo-2024-03-p003-oil-revision` is acceptable because it is a March forecast-vintage passage tagged for `wti`, and discusses the oil-market context that accompanied the release. It is not treated as proof of forecast-error causation.
- **Recall@k:** one when that acceptable ID appears in the selected top-k citation IDs; zero otherwise.
- **MRR:** reciprocal rank of the first acceptable ID, or zero when none is selected.
- **Grounding:** `grounded` requires two positive-score passages under the current deterministic rule. It describes source-context availability, not causal certainty.
- **Numerical consistency:** the evaluator recomputes MAE and mean bias from returned complete error rows for each series, then compares them to `error_metrics_by_series`.

Some fixtures deliberately have no required passage. They still exercise scope and numerical behavior without turning the suite into a claim that every accurate calculation requires prose evidence.
