from forecast_vintage_review.schemas import ReviewRequest, Series
from forecast_vintage_review.retrieval import RetrievalResult
from forecast_vintage_review.workflow import run_review
from unittest.mock import patch


def test_graph_routes_insufficient_context_to_deterministic_report_with_debug_trace():
    request = ReviewRequest(series=[Series.REGULAR_GASOLINE], forecast_releases=["2024-04", "2024-05", "2024-06"], target_months=["2024-11"], debug=True)
    with patch("forecast_vintage_review.workflow.RETRIEVER.search", return_value=RetrievalResult(102, 0, [])):
        response = run_review(request)
    assert response.packet is not None
    assert response.debug is not None
    assert "retrieve_evidence" in response.debug
    assert response.packet.grounding.value == "insufficient"


def test_retrieval_debug_includes_filter_and_ranking_observability():
    response = run_review(ReviewRequest(series=[Series.WTI], forecast_releases=["2024-06"], target_months=["2024-11"], debug=True))

    assert response.debug is not None
    retrieval = response.debug["retrieve_evidence"]
    assert retrieval["candidate_count_before_filter"] == 102
    assert 0 < retrieval["candidate_count_after_filter"] < retrieval["candidate_count_before_filter"]
    assert retrieval["selected"]
    assert {"id", "release", "section", "page", "series", "bm25_score", "reranker_score", "matched_terms"} <= retrieval["selected"][0].keys()


def test_graph_returns_unsupported_scope_before_retrieval():
    response = run_review(ReviewRequest(series=[Series.WTI], forecast_releases=["2024-01"], target_months=["2023-12"], debug=True))
    assert response.resolution.status.value == "unsupported"
    assert response.packet is None


def test_reranker_failure_preserves_bm25_results_and_records_reason():
    request = ReviewRequest(series=[Series.WTI], forecast_releases=["2024-01", "2024-02"], target_months=["2024-11"], rerank=True, debug=True)
    with patch("forecast_vintage_review.workflow.rerank_with_ollama", side_effect=lambda query, candidates, settings: (candidates, "Fake local reranker unavailable.")):
        response = run_review(request)
    assert response.debug is not None
    assert response.debug["retrieve_evidence"]["reranker_fallback_reason"] == "Fake local reranker unavailable."
    assert "compose_deterministic" in response.stages
    assert response.narrative is not None
