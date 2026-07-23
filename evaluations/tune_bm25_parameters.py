"""Tune BM25 k1 and b on the exact-ID benchmark with leave-one-case-out checks."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from forecast_vintage_review.corpus import Corpus
from forecast_vintage_review.retrieval import BM25EvidenceRetriever
from forecast_vintage_review.schemas import QuestionRequest
from forecast_vintage_review.services import build_retrieval_query, resolve_question_scope


CASES_PATH = Path(__file__).with_name("cases.json")
K1_VALUES = (0.3, 0.5, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 2.5)
B_VALUES = (0.0, 0.25, 0.5, 0.75, 1.0)
DEFAULT_PARAMETERS = (1.5, 0.75)


@dataclass(frozen=True)
class CaseRanking:
    identifiers: tuple[str, ...]
    relevant: frozenset[str]
    hard_negatives: frozenset[str]


def load_retrieval_cases() -> list[dict]:
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    return [case for case in cases if case.get("relevant_passages")]


def rank_cases(cases: list[dict], k1: float, b: float) -> list[CaseRanking]:
    retriever = BM25EvidenceRetriever(Corpus().passages, k1=k1, b=b)
    rankings = []
    for case in cases:
        resolution = resolve_question_scope(QuestionRequest(question=case["question"]))
        if resolution.request is None:
            raise ValueError(f"Expected resolved scope for {case['id']}")
        request = resolution.request
        ranked = retriever.search(
            build_retrieval_query(request),
            request.series,
            request.forecast_releases,
        ).ranked
        rankings.append(
            CaseRanking(
                identifiers=tuple(item.passage.citation.id for item in ranked),
                relevant=frozenset(case["relevant_passages"]),
                hard_negatives=frozenset(case.get("hard_negative_passages", [])),
            )
        )
    return rankings


def summarize(rankings: list[CaseRanking], indices: list[int] | None = None) -> dict[str, float]:
    selected = rankings if indices is None else [rankings[index] for index in indices]

    def first_rank(row: CaseRanking, labels: frozenset[str]) -> int | None:
        return next((rank for rank, identifier in enumerate(row.identifiers, 1) if identifier in labels), None)

    reciprocal_ranks = []
    ndcg_scores = []
    hard_negative_rejections = []
    recalls = {1: [], 3: [], 5: []}
    for row in selected:
        relevant_rank = first_rank(row, row.relevant)
        negative_rank = first_rank(row, row.hard_negatives)
        reciprocal_ranks.append(1 / relevant_rank if relevant_rank else 0.0)
        dcg = sum(
            1 / math.log2(rank + 1)
            for rank, identifier in enumerate(row.identifiers[:5], 1)
            if identifier in row.relevant
        )
        ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(row.relevant), 5) + 1))
        ndcg_scores.append(dcg / ideal if ideal else 0.0)
        hard_negative_rejections.append(
            negative_rank is None or (relevant_rank is not None and relevant_rank < negative_rank)
        )
        for cutoff in recalls:
            recalls[cutoff].append(bool(set(row.identifiers[:cutoff]).intersection(row.relevant)))

    count = len(selected)
    return {
        "Recall@1": round(sum(recalls[1]) / count, 4),
        "Recall@3": round(sum(recalls[3]) / count, 4),
        "Recall@5": round(sum(recalls[5]) / count, 4),
        "MRR": round(sum(reciprocal_ranks) / count, 4),
        "nDCG@5": round(sum(ndcg_scores) / count, 4),
        "hard_negative_rejection_rate": round(sum(hard_negative_rejections) / count, 4),
    }


def selection_key(metrics: dict[str, float], k1: float, b: float) -> tuple[float, ...]:
    return (
        metrics["MRR"] + metrics["nDCG@5"],
        metrics["MRR"],
        metrics["nDCG@5"],
        -abs(k1 - DEFAULT_PARAMETERS[0]) - abs(b - DEFAULT_PARAMETERS[1]),
    )


def eligible_parameters(
    metrics_by_parameter: dict[tuple[float, float], dict[str, float]],
    default_metrics: dict[str, float],
) -> list[tuple[float, float]]:
    return [
        parameters
        for parameters, metrics in metrics_by_parameter.items()
        if metrics["Recall@5"] >= default_metrics["Recall@5"]
        and metrics["hard_negative_rejection_rate"] >= default_metrics["hard_negative_rejection_rate"]
    ]


def main() -> None:
    cases = load_retrieval_cases()
    parameter_grid = [(k1, b) for k1 in K1_VALUES for b in B_VALUES]
    rankings_by_parameter = {
        parameters: rank_cases(cases, *parameters) for parameters in parameter_grid
    }
    metrics_by_parameter = {
        parameters: summarize(rankings) for parameters, rankings in rankings_by_parameter.items()
    }
    default_metrics = metrics_by_parameter[DEFAULT_PARAMETERS]
    eligible = eligible_parameters(metrics_by_parameter, default_metrics)
    selected = max(
        eligible,
        key=lambda parameters: selection_key(metrics_by_parameter[parameters], *parameters),
    )
    ordered = sorted(
        eligible,
        key=lambda parameters: selection_key(metrics_by_parameter[parameters], *parameters),
        reverse=True,
    )

    held_out_rankings = []
    fold_selections = []
    all_indices = list(range(len(cases)))
    for held_out_index in all_indices:
        training_indices = [index for index in all_indices if index != held_out_index]
        training_metrics = {
            parameters: summarize(rankings, training_indices)
            for parameters, rankings in rankings_by_parameter.items()
        }
        training_default = training_metrics[DEFAULT_PARAMETERS]
        training_eligible = eligible_parameters(training_metrics, training_default)
        fold_selection = max(
            training_eligible,
            key=lambda parameters: selection_key(training_metrics[parameters], *parameters),
        )
        fold_selections.append(fold_selection)
        held_out_rankings.append(rankings_by_parameter[fold_selection][held_out_index])

    selection_counts = Counter(fold_selections)
    output = {
        "case_count": len(cases),
        "selection_rule": (
            "Require Recall@5 and hard-negative rejection no worse than k1=1.5/b=0.75; "
            "maximize MRR+nDCG@5, then prefer the default-nearest configuration."
        ),
        "default": {"k1": 1.5, "b": 0.75, "metrics": default_metrics},
        "selected_full_grid": {
            "k1": selected[0],
            "b": selected[1],
            "metrics": metrics_by_parameter[selected],
        },
        "top_eligible_configurations": [
            {"k1": k1, "b": b, "metrics": metrics_by_parameter[(k1, b)]}
            for k1, b in ordered[:10]
        ],
        "leave_one_case_out": {
            "metrics": summarize(held_out_rankings),
            "selection_frequency": [
                {"k1": k1, "b": b, "fold_count": count}
                for (k1, b), count in selection_counts.most_common()
            ],
        },
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
