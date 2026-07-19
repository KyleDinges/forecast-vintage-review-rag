"""Thin LangGraph routing over independently testable review services."""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .config import Settings
from .corpus import Corpus
from .retrieval import BM25EvidenceRetriever
from .schemas import EvidencePacket, QueryStatus, ReviewRequest, ReviewResponse, ScopeResolution
from .services import (
    calculate_forecast_errors,
    calculate_forecast_revisions,
    build_retrieval_query,
    compose_deterministic_report,
    compose_with_ollama,
    make_evidence_packet,
    rerank_with_ollama,
    retrieve_context,
    validate_structured_scope,
)


class ReviewState(TypedDict, total=False):
    """Small graph state; business objects remain owned by schemas and services."""

    request: ReviewRequest
    resolution: ScopeResolution
    errors: list
    revisions: list
    retrieved: list
    packet: EvidencePacket
    narrative: str
    composer: str
    fallback_reason: str | None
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
    retrieval = RETRIEVER.search(
        query,
        state["request"].series,
        state["request"].forecast_releases,
    )
    retrieved = retrieval.ranked
    rerank_reason = None
    if state["request"].enhanced:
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
                    "reranker_score": round(item.reranker_score, 4) if item.reranker_score is not None else None,
                    "matched_terms": item.matched_terms,
                }
                for item in retrieved
            ],
            reranker_fallback_reason=rerank_reason,
        ),
    }


def assess_evidence_node(state: ReviewState) -> dict:
    """Create the shared evidence packet and retain its grounding decision for routing."""
    packet = make_evidence_packet(state["request"], state["errors"], state["revisions"], state["retrieved"])
    destination = "compose_ollama" if state["request"].enhanced and packet.grounding.value != "insufficient" else "compose_deterministic"
    return {"packet": packet, **_record(state, "assess_evidence", grounding=packet.grounding.value, qualification=packet.qualification, next=destination)}


def route_composer(state: ReviewState) -> str:
    """Use deterministic composition for insufficient evidence or disabled enhancement."""
    packet = state["packet"]
    return "compose_ollama" if state["request"].enhanced and packet.grounding.value != "insufficient" else "compose_deterministic"


def compose_deterministic_node(state: ReviewState) -> dict:
    """Render a complete model-free report from the evidence packet."""
    return {"narrative": compose_deterministic_report(state["packet"]), "composer": "deterministic", **_record(state, "compose_deterministic")}


def compose_ollama_node(state: ReviewState) -> dict:
    """Attempt optional local synthesis and record a safe deterministic fallback reason."""
    narrative, fallback_reason = compose_with_ollama(state["packet"], SETTINGS)
    if fallback_reason:
        return {"narrative": compose_deterministic_report(state["packet"]), "composer": "fallback", "fallback_reason": fallback_reason, **_record(state, "compose_ollama", result="fallback", reason=fallback_reason)}
    return {"narrative": narrative, "composer": "ollama", **_record(state, "compose_ollama", result="ollama")}


def finalize_node(state: ReviewState) -> dict:
    """Validate the final public response and include debug data only when requested."""
    recorded = _record(state, "validate_and_finalize")
    response = ReviewResponse(
        resolution=state["resolution"].model_copy(update={"request": None}),
        packet=state.get("packet"),
        narrative=state.get("narrative"),
        composer=state.get("composer"), stages=recorded["stages"],
        debug=({**recorded["debug"], "fallback_reason": state.get("fallback_reason")} if state["request"].debug else None),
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
RETRIEVER = BM25EvidenceRetriever(CORPUS.passages)
SETTINGS = Settings.from_environment()


def build_review_graph():
    """Build the explicit controlled graph once; application logic stays in services.py."""
    graph = StateGraph(ReviewState)
    graph.add_node("resolve_scope", resolve_scope_node)
    graph.add_node("load_vintages", load_vintages_node)
    graph.add_node("calculate_metrics", calculate_metrics_node)
    graph.add_node("retrieve_evidence", retrieve_evidence_node)
    graph.add_node("assess_evidence", assess_evidence_node)
    graph.add_node("compose_deterministic", compose_deterministic_node)
    graph.add_node("compose_ollama", compose_ollama_node)
    graph.add_node("finalize", finalize_node)
    graph.add_node("finalize_unresolved", finalize_unresolved_node)
    graph.add_edge(START, "resolve_scope")
    graph.add_conditional_edges("resolve_scope", route_scope, {"load_vintages": "load_vintages", "finalize_unresolved": "finalize_unresolved"})
    graph.add_edge("load_vintages", "calculate_metrics")
    graph.add_edge("calculate_metrics", "retrieve_evidence")
    graph.add_edge("retrieve_evidence", "assess_evidence")
    graph.add_conditional_edges("assess_evidence", route_composer, {"compose_deterministic": "compose_deterministic", "compose_ollama": "compose_ollama"})
    graph.add_edge("compose_deterministic", "finalize")
    graph.add_edge("compose_ollama", "finalize")
    graph.add_edge("finalize", END)
    graph.add_edge("finalize_unresolved", END)
    return graph.compile()


GRAPH = build_review_graph()


def run_review(request: ReviewRequest) -> ReviewResponse:
    """Execute one public review through the LangGraph workflow."""
    return GRAPH.invoke({"request": request, "stages": [], "debug": {}})["response"]
