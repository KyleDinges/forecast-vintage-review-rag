"""Thin LangGraph routing over independently testable review services."""

from __future__ import annotations

import logging
import time
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .config import Settings
from .corpus import Corpus
from .dense_retrieval import build_hybrid_retriever
from .retrieval import BM25EvidenceRetriever
from .schemas import EvidencePacket, QueryStatus, ReviewRequest, ReviewResponse, ScopeResolution
from .services import (
    calculate_forecast_errors,
    calculate_forecast_revisions,
    build_retrieval_query,
    compose_deterministic_report,
    make_evidence_packet,
    rerank_with_ollama,
    retrieve_context,
    validate_structured_scope,
)

LOGGER = logging.getLogger(__name__)


class ReviewState(TypedDict, total=False):
    """Small graph state; business objects remain owned by schemas and services."""

    request: ReviewRequest
    resolution: ScopeResolution
    errors: list
    revisions: list
    retrieved: list
    packet: EvidencePacket
    narrative: str
    response: ReviewResponse
    stages: list[str]
    debug: dict


def _record(state: ReviewState, stage: str, **details: object) -> dict:
    stages = [*state.get("stages", []), stage]
    debug = {**state.get("debug", {}), stage: details}
    return {"stages": stages, "debug": debug}


def resolve_scope_node(state: ReviewState) -> dict:
    """Validate fixed-corpus request bounds and record a typed scope outcome."""
    resolution = validate_structured_scope(state["request"])
    destination = "load_vintages" if resolution.status == QueryStatus.RESOLVED else "finalize_unresolved"
    return {"resolution": resolution, **_record(state, "resolve_scope", status=resolution.status.value, next=destination)}


def route_scope(state: ReviewState) -> str:
    """Route unsupported or ambiguous scopes directly to finalization."""
    return "load_vintages" if state["resolution"].status == QueryStatus.RESOLVED else "finalize_unresolved"


def load_vintages_node(state: ReviewState) -> dict:
    """Mark fixed forecast and observation vintages as loaded; corpus access is read-only."""
    return _record(state, "load_vintages", observation_release="2024-12", forecast_releases=state["request"].forecast_releases)


def calculate_metrics_node(state: ReviewState) -> dict:
    """Calculate forecast-error and ordered forecast-revision outputs through pure services."""
    errors = calculate_forecast_errors(CORPUS, state["request"])
    revisions = calculate_forecast_revisions(CORPUS, state["request"])
    return {"errors": errors, "revisions": revisions, **_record(state, "calculate_metrics", errors=len(errors), revisions=len(revisions))}


def retrieve_evidence_node(state: ReviewState) -> dict:
    """Run metadata-filtered retrieval and expose candidate/ranking diagnostics in debug output."""
    query = build_retrieval_query(state["request"])
    semantic_query = state["request"].retrieval_text or f"{state['request'].intent.value} forecast"
    retrieval = RETRIEVER.search(
        query,
        state["request"].series,
        state["request"].forecast_releases,
        semantic_query=semantic_query,
    )
    retrieved = retrieval.ranked
    rerank_reason = None
    if state["request"].rerank:
        retrieved, rerank_reason = rerank_with_ollama(query, retrieved, SETTINGS)
    return {
        "retrieved": retrieved,
        **_record(
            state,
            "retrieve_evidence",
            query=query,
            candidate_count_before_filter=retrieval.candidate_count_before_filter,
            candidate_count_after_filter=retrieval.candidate_count_after_filter,
            selected=[
                {
                    "id": item.passage.citation.id,
                    "release": item.passage.citation.release,
                    "section": item.passage.citation.section,
                    "page": item.passage.citation.page,
                    "series": [series.value for series in item.passage.series],
                    "bm25_score": round(item.bm25_score, 4),
                    "dense_score": round(item.dense_score, 4) if item.dense_score is not None else None,
                    "reranker_score": round(item.reranker_score, 4) if item.reranker_score is not None else None,
                    "matched_terms": item.matched_terms,
                }
                for item in retrieved
            ],
            reranker_fallback_reason=rerank_reason,
            retrieval_method=retrieval.retrieval_method,
            retrieval_fallback_reason=retrieval.fallback_reason,
        ),
    }


def assess_evidence_node(state: ReviewState) -> dict:
    """Create the shared evidence packet and retain its grounding decision for routing."""
    packet = make_evidence_packet(state["request"], state["errors"], state["revisions"], state["retrieved"])
    return {"packet": packet, **_record(state, "assess_evidence", grounding=packet.grounding.value, qualification=packet.qualification, next="compose_deterministic")}


def compose_deterministic_node(state: ReviewState) -> dict:
    """Render a complete model-free report from the evidence packet."""
    return {"narrative": compose_deterministic_report(state["packet"]), **_record(state, "compose_deterministic")}


def finalize_node(state: ReviewState) -> dict:
    """Validate the final public response and include debug data only when requested."""
    recorded = _record(state, "validate_and_finalize")
    response = ReviewResponse(
        resolution=state["resolution"].model_copy(update={"request": None}),
        packet=state.get("packet"),
        narrative=state.get("narrative"),
        stages=recorded["stages"],
        debug=recorded["debug"] if state["request"].debug else None,
    )
    return {"response": response, **recorded}


def finalize_unresolved_node(state: ReviewState) -> dict:
    """Return unresolved scope outcomes without loading data, invoking retrieval, or composing text."""
    recorded = _record(state, "finalize_unresolved")
    response = ReviewResponse(
        resolution=state["resolution"], stages=recorded["stages"],
        debug=recorded["debug"] if state["request"].debug else None,
    )
    return {"response": response, **recorded}


CORPUS = Corpus()
SETTINGS = Settings.from_environment()
BM25_RETRIEVER = BM25EvidenceRetriever(CORPUS.passages)
RETRIEVER = build_hybrid_retriever(BM25_RETRIEVER, SETTINGS.dense_model_cache)


def build_review_graph():
    """Build the explicit controlled graph once; application logic stays in services.py."""
    graph = StateGraph(ReviewState)
    graph.add_node("resolve_scope", resolve_scope_node)
    graph.add_node("load_vintages", load_vintages_node)
    graph.add_node("calculate_metrics", calculate_metrics_node)
    graph.add_node("retrieve_evidence", retrieve_evidence_node)
    graph.add_node("assess_evidence", assess_evidence_node)
    graph.add_node("compose_deterministic", compose_deterministic_node)
    graph.add_node("finalize", finalize_node)
    graph.add_node("finalize_unresolved", finalize_unresolved_node)
    graph.add_edge(START, "resolve_scope")
    graph.add_conditional_edges("resolve_scope", route_scope, {"load_vintages": "load_vintages", "finalize_unresolved": "finalize_unresolved"})
    graph.add_edge("load_vintages", "calculate_metrics")
    graph.add_edge("calculate_metrics", "retrieve_evidence")
    graph.add_edge("retrieve_evidence", "assess_evidence")
    graph.add_edge("assess_evidence", "compose_deterministic")
    graph.add_edge("compose_deterministic", "finalize")
    graph.add_edge("finalize", END)
    graph.add_edge("finalize_unresolved", END)
    return graph.compile()


GRAPH = build_review_graph()


def run_review(request: ReviewRequest, request_id: str = "internal") -> ReviewResponse:
    """Execute one public review through the LangGraph workflow."""
    started = time.perf_counter()
    LOGGER.info(
        "Review started request_id=%s series_count=%s release_count=%s target_month_count=%s intent=%s rerank=%s",
        request_id,
        len(request.series),
        len(request.forecast_releases),
        len(request.target_months),
        request.intent.value,
        request.rerank,
    )
    try:
        state = GRAPH.invoke({"request": request, "stages": [], "debug": {}})
    except Exception as exc:
        # The HTTP boundary owns traceback logging. Keep this event concise so
        # direct workflow callers retain context without duplicate stack traces.
        LOGGER.error(
            "Review failed request_id=%s intent=%s error_type=%s duration_ms=%s",
            request_id,
            request.intent.value,
            type(exc).__name__,
            round((time.perf_counter() - started) * 1000),
        )
        raise
    response = state["response"]
    packet = response.packet
    retrieval = state.get("debug", {}).get("retrieve_evidence", {})
    LOGGER.info(
        "Review completed request_id=%s status=%s stages=%s error_count=%s revision_count=%s "
        "citation_count=%s grounding=%s retrieval_method=%s retrieval_fallback=%s "
        "reranker_fallback=%s duration_ms=%s",
        request_id,
        response.resolution.status.value,
        len(response.stages),
        len(packet.forecast_errors) if packet else 0,
        len(packet.forecast_revisions) if packet else 0,
        len(packet.citations) if packet else 0,
        packet.grounding.value if packet else "not_assessed",
        retrieval.get("retrieval_method", "not_run"),
        bool(retrieval.get("retrieval_fallback_reason")),
        bool(retrieval.get("reranker_fallback_reason")),
        round((time.perf_counter() - started) * 1000),
    )
    return response
