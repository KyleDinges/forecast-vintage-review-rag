"""Run the fixed labeled retrieval and response-consistency evaluation without a local model."""

from __future__ import annotations

import json
import argparse
from pathlib import Path

from forecast_vintage_review.schemas import QuestionRequest
from forecast_vintage_review.services import resolve_question_scope
from forecast_vintage_review.workflow import run_review


def error_metrics_are_consistent(packet) -> bool:
    """Verify per-series metrics without pooling errors from incompatible units."""
    errors_by_series = {}
    for item in packet.forecast_errors:
        errors_by_series.setdefault(item.series, []).append(item)
    metrics_by_series = {metric.series: metric for metric in packet.error_metrics_by_series}
    if set(metrics_by_series) != set(errors_by_series):
        return False
    for series, series_errors in errors_by_series.items():
        complete = [item for item in series_errors if item.coverage == "complete"]
        metric = metrics_by_series[series]
        expected_mae = sum(item.absolute_error or 0 for item in complete) / len(complete) if complete else None
        expected_mean_bias = sum(item.signed_error or 0 for item in complete) / len(complete) if complete else None
        if (
            metric.complete_error_count != len(complete)
            or metric.incomplete_coverage_count != len(series_errors) - len(complete)
            or metric.mae != expected_mae
            or metric.mean_bias != expected_mean_bias
        ):
            return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", help="Run one labeled case by ID.")
    args = parser.parse_args()
    cases = json.loads((Path(__file__).parent / "cases.json").read_text(encoding="utf-8"))
    if args.case:
        cases = [case for case in cases if case["id"] == args.case]
        if not cases:
            raise SystemExit(f"Unknown evaluation case: {args.case}")
    scores = {"recall": [], "mrr": [], "metadata_correct": [], "citation_valid": [], "scope_correct": [], "grounding_correct": [], "numeric_consistent": []}
    for case in cases:
        resolution = resolve_question_scope(QuestionRequest(question=case["question"]))
        scope_is_correct = resolution.status.value == case["expected_status"]
        expected_scope = case.get("expected_scope")
        if expected_scope and resolution.request is not None:
            actual_scope = resolution.request.model_dump(mode="json")
            scope_is_correct = scope_is_correct and all(
                actual_scope[field] == expected_value
                for field, expected_value in expected_scope.items()
            )
        scores["scope_correct"].append(scope_is_correct)
        if resolution.request is None:
            continue
        response = run_review(resolution.request)
        packet = response.packet
        assert packet is not None
        ids = [citation.id for citation in packet.citations]
        expected = case["expected_passages"]
        first_rank = next((index + 1 for index, identifier in enumerate(ids) if identifier in expected), None)
        if expected:
            scores["recall"].append(float(first_rank is not None))
            scores["mrr"].append(1 / first_rank if first_rank else 0.0)
        scores["metadata_correct"].append(all(citation.release in resolution.request.forecast_releases for citation in packet.citations))
        scores["citation_valid"].append(all(citation.source_url.startswith("https://www.eia.gov/") for citation in packet.citations))
        if case["grounding"]:
            scores["grounding_correct"].append(packet.grounding.value == case["grounding"])
        scores["numeric_consistent"].append(error_metrics_are_consistent(packet))
    mean = lambda values: round(sum(values) / len(values), 4) if values else None
    print(json.dumps({"case_count": len(cases), "Recall@k": mean(scores["recall"]), "MRR": mean(scores["mrr"]), "metadata_filter_correctness": mean(scores["metadata_correct"]), "citation_validity": mean(scores["citation_valid"]), "unsupported_scope_classification_accuracy": mean(scores["scope_correct"]), "evidence_sufficiency_classification_accuracy": mean(scores["grounding_correct"]), "numerical_consistency": mean(scores["numeric_consistent"])}, indent=2))


if __name__ == "__main__":
    main()
