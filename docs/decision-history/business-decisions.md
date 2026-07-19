# Business Decisions

Durable project decisions that affect business logic, product behavior, data interpretation, or implementation policy.

## Decision Log

### 2026-07-18 - Report Forecast Error Metrics Per Series

- **Decision:** Report forecast-error counts, MAE, mean bias, and incomplete coverage separately for each requested series. Do not provide a pooled raw-error aggregate across WTI, Henry Hub natural gas, and regular gasoline.
- **Context:** The API previously averaged errors across series whose native units are dollars per barrel, dollars per million Btu, and dollars per gallon.
- **Rationale:** A combined raw-unit MAE or bias has no interpretable unit and can conceal different performance patterns by series.
- **Implications:** Consumers should use `error_metrics_by_series` for summary accuracy metrics. Any future cross-series aggregate must use an explicitly defined unitless normalization rather than raw errors.
- **Status:** Active.
- **References:** `forecast_vintage_review/schemas.py`, `forecast_vintage_review/services.py`, `evaluations/run_deterministic_evaluation.py`.
