"""Run fixed-corpus retrieval, grounding, and numerical-consistency evaluation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from forecast_vintage_review.schemas import QuestionRequest, ReviewRequest, Series
from forecast_vintage_review.services import assess_grounding, build_retrieval_query, resolve_question_scope
from forecast_vintage_review.workflow import RETRIEVER, run_review


def error_metrics_are_consistent(packet) -> bool:
    """Verify per-series metrics without pooling errors from incompatible units."""
    def month_distance(earlier_month: str, later_month: str) -> int:
        earlier_year, earlier_number = map(int, earlier_month.split("-"))
        later_year, later_number = map(int, later_month.split("-"))
        return (later_year - earlier_year) * 12 + later_number - earlier_number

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
        expected_by_horizon = {}
        expected_by_target_month = {}
        for item in complete:
            expected_by_horizon.setdefault(month_distance(item.forecast_release, item.target_month), []).append(item.absolute_error)
            expected_by_target_month.setdefault(item.target_month, []).append(item.absolute_error)
        actual_by_horizon = {
            item.forecast_horizon_months: (item.complete_error_count, item.mean_absolute_error)
            for item in metric.mean_absolute_error_by_forecast_horizon
        }
        actual_by_target_month = {
            item.target_month: (item.complete_error_count, item.mean_absolute_error)
            for item in metric.mean_absolute_error_by_target_month
        }
        expected_by_horizon = {
            key: (len(values), sum(values) / len(values)) for key, values in expected_by_horizon.items()
        }
        expected_by_target_month = {
            key: (len(values), sum(values) / len(values)) for key, values in expected_by_target_month.items()
        }
        if (
            metric.complete_error_count != len(complete)
            or metric.incomplete_coverage_count != len(series_errors) - len(complete)
            or metric.mae != expected_mae
            or metric.mean_bias != expected_mean_bias
            or actual_by_horizon != expected_by_horizon
            or actual_by_target_month != expected_by_target_month
        ):
            return False
    return True


def ranking_metrics(rankings: list[tuple[list[str], set[str]]]) -> dict:
    """Compute binary-relevance ranking metrics at the fixed portfolio benchmark cutoffs."""
    if not rankings:
        return {"Recall@1": None, "Recall@3": None, "Recall@5": None, "MRR": None, "nDCG@5": None}

    def recall_at(k: int) -> float:
        return sum(bool(set(ids[:k]).intersection(relevant)) for ids, relevant in rankings) / len(rankings)

    def reciprocal_rank(ids: list[str], relevant: set[str]) -> float:
        return next((1 / rank for rank, identifier in enumerate(ids, start=1) if identifier in relevant), 0.0)

    def ndcg_at_5(ids: list[str], relevant: set[str]) -> float:
        dcg = sum(1 / math.log2(rank + 1) for rank, identifier in enumerate(ids[:5], start=1) if identifier in relevant)
        ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(relevant), 5) + 1))
        return dcg / ideal if ideal else 0.0

    return {
        "Recall@1": round(recall_at(1), 4),
        "Recall@3": round(recall_at(3), 4),
        "Recall@5": round(recall_at(5), 4),
        "MRR": round(sum(reciprocal_rank(ids, relevant) for ids, relevant in rankings) / len(rankings), 4),
        "nDCG@5": round(sum(ndcg_at_5(ids, relevant) for ids, relevant in rankings) / len(rankings), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", help="Run one labeled case by ID.")
    args = parser.parse_args()
    cases = json.loads((Path(__file__).parent / "cases.json").read_text(encoding="utf-8"))
    if args.case:
        cases = [case for case in cases if case["id"] == args.case]
        if not cases:
            raise SystemExit(f"Unknown evaluation case: {args.case}")

    rankings: list[tuple[list[str], set[str]]] = []
    scores = {"metadata_correct": [], "citation_valid": [], "scope_correct": [], "grounding_correct": [], "numeric_consistent": [], "hard_negative_rejected": []}
    for case in cases:
        if "retrieval_query" in case:
            request = ReviewRequest(
                series=[Series(series) for series in case["series"]],
                forecast_releases=case["forecast_releases"],
                target_months=["2024-11"],
                retrieval_text=case["retrieval_query"],
            )
            search = RETRIEVER.search(
                case["retrieval_query"],
                request.series,
                request.forecast_releases,
                semantic_query=case["retrieval_query"],
            )
            scores["grounding_correct"].append(assess_grounding(search.ranked)[0].value == case["expected_grounding"])
            continue

        resolution = resolve_question_scope(QuestionRequest(question=case["question"]))
        scores["scope_correct"].append(resolution.status.value == case["expected_status"])
        if resolution.request is None:
            continue
        request = resolution.request
        search = RETRIEVER.search(
            build_retrieval_query(request),
            request.series,
            request.forecast_releases,
            semantic_query=case["question"],
        )
        ids = [item.passage.citation.id for item in search.ranked]
        relevant = set(case["relevant_passages"])
        rankings.append((ids, relevant))
        scores["metadata_correct"].append(
            all(
                item.passage.citation.release in request.forecast_releases
                and bool(set(item.passage.series).intersection(request.series))
                for item in search.ranked
            )
        )
        scores["citation_valid"].append(all(item.passage.citation.source_url.startswith("https://www.eia.gov/") for item in search.ranked))
        hard_negatives = set(case.get("hard_negative_passages", []))
        first_relevant = next((rank for rank, identifier in enumerate(ids, start=1) if identifier in relevant), None)
        first_negative = next((rank for rank, identifier in enumerate(ids, start=1) if identifier in hard_negatives), None)
        scores["hard_negative_rejected"].append(first_negative is None or (first_relevant is not None and first_relevant < first_negative))
        response = run_review(request)
        assert response.packet is not None
        scores["grounding_correct"].append(response.packet.grounding.value in {"grounded", "qualified"})
        scores["numeric_consistent"].append(error_metrics_are_consistent(response.packet))

    mean = lambda values: round(sum(values) / len(values), 4) if values else None
    output = {
        "case_count": len(cases),
        "retrieval_case_count": len(rankings),
        "retrieval": ranking_metrics(rankings),
        "metadata_filter_correctness": mean(scores["metadata_correct"]),
        "hard_negative_rejection_rate": mean(scores["hard_negative_rejected"]),
        "citation_validity": mean(scores["citation_valid"]),
        "scope_classification_accuracy": mean(scores["scope_correct"]),
        "evidence_sufficiency_classification_accuracy": mean(scores["grounding_correct"]),
        "numerical_consistency": mean(scores["numeric_consistent"]),
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
