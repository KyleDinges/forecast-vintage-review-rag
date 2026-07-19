"""Business rules for scope validation, numerical analysis, grounding, and composition."""

from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.request
from dataclasses import dataclass

from .config import Settings
from .corpus import Corpus, FORECAST_RELEASES, OBSERVATION_RELEASE
from .embedding_matrix import load_persisted_embeddings
from .retrieval import BM25EvidenceRetriever, RetrievedPassage
from .schemas import (
    Citation,
    EvidencePacket,
    ForecastError,
    ForecastRevision,
    GroundingStatus,
    QueryStatus,
    QuestionRequest,
    ReviewIntent,
    ReviewRequest,
    ScopeResolution,
    Series,
    SeriesErrorMetrics,
    ValueStatus,
)


DEFAULT_TARGET_MONTHS = [f"2024-{month:02d}" for month in range(6, 12)]
SERIES_ALIASES = {
    Series.WTI: ("wti", "west texas intermediate", "crude oil"),
    Series.HENRY_HUB: ("henry hub", "natural gas"),
    Series.REGULAR_GASOLINE: ("regular gasoline", "gasoline", "retail gas"),
}


def validate_structured_scope(request: ReviewRequest) -> ScopeResolution:
    """Validate that a typed request remains inside the fixed corpus boundary."""
    invalid_releases = set(request.forecast_releases) - set(FORECAST_RELEASES)
    invalid_months = [month for month in request.target_months if not re.fullmatch(r"2024-(0[1-9]|1[0-2])", month)]
    if invalid_releases or invalid_months:
        return ScopeResolution(
            status=QueryStatus.UNSUPPORTED,
            message="The fixed corpus supports January-June 2024 forecast releases and 2024 target months only.",
        )
    return ScopeResolution(status=QueryStatus.RESOLVED, message="Structured scope resolved.", request=request)


def resolve_question_scope(question_request: QuestionRequest) -> ScopeResolution:
    """Resolve supported aliases and date terms without attempting unrestricted question answering."""
    question = question_request.question.lower()
    requested_years = set(re.findall(r"20\d{2}", question))
    if requested_years - {"2024"}:
        return ScopeResolution(
            status=QueryStatus.UNSUPPORTED,
            message="This historical corpus is limited to 2024 target months and does not provide live forecasts.",
        )
    matches = [series for series, aliases in SERIES_ALIASES.items() if any(alias in question for alias in aliases)]
    if not matches and ("all" in question or "supported series" in question) and ("compare" in question or "series" in question):
        matches = list(Series)
    if not matches:
        return ScopeResolution(
            status=QueryStatus.UNSUPPORTED,
            message="Name WTI, Henry Hub natural gas, or regular gasoline to query this fixed corpus.",
        )
    if len(matches) > 1 and "all" not in question and "compare" not in question:
        return ScopeResolution(
            status=QueryStatus.AMBIGUOUS,
            message="The question matches multiple supported series. Name one series or ask to compare all.",
        )
    series = list(Series) if "all" in question or "compare" in question else matches
    mentioned_months = sorted(set(re.findall(r"2024-(?:0[1-9]|1[0-2])", question)))
    refers_to_release = "release" in question or "vintage" in question
    releases = [month for month in mentioned_months if month in FORECAST_RELEASES] if refers_to_release else list(FORECAST_RELEASES)
    months = DEFAULT_TARGET_MONTHS if refers_to_release else (mentioned_months or DEFAULT_TARGET_MONTHS)
    intent = ReviewIntent.COMBINED
    if "revision" in question or "change between" in question:
        intent = ReviewIntent.REVISION
    elif "error" in question or "accurate" in question or "accuracy" in question:
        intent = ReviewIntent.ERROR
    elif "context" in question or "discuss" in question or "say" in question or "said" in question:
        intent = ReviewIntent.CONTEXT
    return ScopeResolution(
        status=QueryStatus.RESOLVED,
        message="Question resolved against the supported historical corpus.",
        request=ReviewRequest(
            series=series,
            forecast_releases=releases,
            target_months=months,
            intent=intent,
            retrieval_text=question_request.question,
            enhanced=question_request.enhanced,
            debug=question_request.debug,
        ),
    )


def calculate_forecast_errors(corpus: Corpus, request: ReviewRequest) -> list[ForecastError]:
    """Compare eligible forecast/estimated values to December historical snapshot values."""
    errors: list[ForecastError] = []
    for series in request.series:
        for release in request.forecast_releases:
            for target_month in request.target_months:
                forecast = corpus.value(series, release, target_month)
                observation = corpus.value(series, OBSERVATION_RELEASE, target_month)
                if forecast is None:
                    continue
                if forecast.value_status == ValueStatus.HISTORICAL:
                    errors.append(ForecastError(series=series, target_month=target_month, forecast_release=release, forecast_value=forecast.value, forecast_status=forecast.value_status, unit=forecast.unit, coverage="source_value_not_forecast"))
                elif observation is None or observation.value_status != ValueStatus.HISTORICAL:
                    errors.append(ForecastError(series=series, target_month=target_month, forecast_release=release, forecast_value=forecast.value, forecast_status=forecast.value_status, observation_snapshot_value=observation.value if observation else None, observation_status=observation.value_status if observation else None, unit=forecast.unit, coverage="observation_not_historical"))
                else:
                    signed_error = forecast.value - observation.value
                    errors.append(ForecastError(series=series, target_month=target_month, forecast_release=release, forecast_value=forecast.value, forecast_status=forecast.value_status, observation_snapshot_value=observation.value, observation_status=observation.value_status, unit=forecast.unit, signed_error=signed_error, absolute_error=abs(signed_error), coverage="complete"))
    return errors


def _revision_pairs(request: ReviewRequest) -> list[tuple[str, str]]:
    if request.revision_pair:
        return [(request.revision_pair.earlier_release, request.revision_pair.later_release)]
    return list(zip(request.forecast_releases, request.forecast_releases[1:]))


def calculate_forecast_revisions(corpus: Corpus, request: ReviewRequest) -> list[ForecastRevision]:
    """Calculate only ordered comparable forecast-vintage revisions for the requested scope."""
    revisions: list[ForecastRevision] = []
    for earlier_release, later_release in _revision_pairs(request):
        for series in request.series:
            for target_month in request.target_months:
                earlier = corpus.value(series, earlier_release, target_month)
                later = corpus.value(series, later_release, target_month)
                if earlier is None or later is None:
                    revisions.append(ForecastRevision(series=series, target_month=target_month, earlier_release=earlier_release, later_release=later_release, comparable=False, reason="Missing source value in one release."))
                    continue
                if earlier.value_status == ValueStatus.HISTORICAL or later.value_status == ValueStatus.HISTORICAL:
                    revisions.append(ForecastRevision(series=series, target_month=target_month, earlier_release=earlier_release, later_release=later_release, earlier_value=earlier.value, later_value=later.value, earlier_status=earlier.value_status, later_status=later.value_status, comparable=False, reason="A revision requires forecast or estimated values in both releases."))
                    continue
                revision = later.value - earlier.value
                revisions.append(ForecastRevision(series=series, target_month=target_month, earlier_release=earlier_release, later_release=later_release, earlier_value=earlier.value, later_value=later.value, earlier_status=earlier.value_status, later_status=later.value_status, absolute_revision=revision, percent_revision=(revision / earlier.value * 100) if earlier.value else None, comparable=True))
    return revisions


def summarize_error_metrics_by_series(errors: list[ForecastError]) -> list[SeriesErrorMetrics]:
    """Summarize forecast errors separately because series have incompatible native units."""
    by_series: dict[Series, list[ForecastError]] = {}
    for error in errors:
        by_series.setdefault(error.series, []).append(error)

    summaries = []
    for series, series_errors in by_series.items():
        complete = [error for error in series_errors if error.coverage == "complete"]
        summaries.append(
            SeriesErrorMetrics(
                series=series,
                unit=series_errors[0].unit,
                complete_error_count=len(complete),
                mae=(sum(error.absolute_error or 0 for error in complete) / len(complete)) if complete else None,
                mean_bias=(sum(error.signed_error or 0 for error in complete) / len(complete)) if complete else None,
                incomplete_coverage_count=len(series_errors) - len(complete),
            )
        )
    return summaries


def retrieve_context(retriever: BM25EvidenceRetriever, request: ReviewRequest) -> list[RetrievedPassage]:
    """Retrieve contemporaneous passages for the selected series and forecast releases."""
    return retriever.retrieve(build_retrieval_query(request), request.series, request.forecast_releases)


def build_retrieval_query(request: ReviewRequest) -> str:
    """Preserve user wording while adding stable source vocabulary for lexical retrieval."""
    source_terms = {
        Series.WTI: "wti crude oil brent price inventory production",
        Series.HENRY_HUB: "henry hub natural gas price weather production",
        Series.REGULAR_GASOLINE: "regular retail gasoline price forecast",
    }
    question_text = request.retrieval_text or f"{request.intent.value} forecast"
    return question_text + " " + " ".join(source_terms[series] for series in request.series)


def rerank_with_ollama(query: str, candidates: list[RetrievedPassage], settings: Settings) -> tuple[list[RetrievedPassage], str | None]:
    """Rerank BM25 candidates with one local query embedding and persisted passage vectors."""
    if not settings.ollama_base_url or not candidates:
        return candidates, "Ollama embeddings are not configured."
    persisted = load_persisted_embeddings(settings.ollama_embedding_model)
    if persisted is None:
        return candidates, "Persisted embedding matrix is unavailable for the configured model."
    if any(item.passage.citation.id not in persisted for item in candidates):
        return candidates, "Persisted embedding matrix does not cover every BM25 candidate."
    payload = json.dumps({"model": settings.ollama_embedding_model, "input": [query]}).encode()
    try:
        request = urllib.request.Request(settings.ollama_base_url.rstrip("/") + "/api/embed", data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=20) as response:  # noqa: S310 - caller controls optional local URL
            embeddings = json.loads(response.read().decode())["embeddings"]
        query_embedding = embeddings[0]
        def cosine(left: list[float], right: list[float]) -> float:
            denominator = math.sqrt(sum(value * value for value in left)) * math.sqrt(sum(value * value for value in right))
            return sum(a * b for a, b in zip(left, right, strict=True)) / denominator if denominator else 0.0
        reranked = [
            RetrievedPassage(
                passage=item.passage,
                bm25_score=item.bm25_score,
                matched_terms=item.matched_terms,
                reranker_score=cosine(query_embedding, persisted[item.passage.citation.id]),
            )
            for item in candidates
        ]
        return sorted(reranked, key=lambda item: item.reranker_score or 0, reverse=True), None
    except (OSError, KeyError, ValueError, TypeError, urllib.error.URLError) as exc:
        return candidates, f"Ollama reranking failed: {type(exc).__name__}."


def assess_grounding(retrieved: list[RetrievedPassage]) -> tuple[GroundingStatus, str]:
    """Classify evidence coverage without using passages to infer causal explanations."""
    matched = [item for item in retrieved if item.matched_terms]
    if len(matched) >= 2:
        return GroundingStatus.GROUNDED, "Retrieved multiple contemporaneous passages; they provide documented context only."
    if matched:
        return GroundingStatus.QUALIFIED, "Retrieved limited contemporaneous context; do not infer a cause from this evidence."
    return GroundingStatus.INSUFFICIENT, "No relevant source passage was retrieved; the report is metrics-only."


def make_evidence_packet(request: ReviewRequest, errors: list[ForecastError], revisions: list[ForecastRevision], retrieved: list[RetrievedPassage]) -> EvidencePacket:
    """Create the single validated packet consumed by deterministic and optional Ollama composers."""
    grounding, qualification = assess_grounding(retrieved)
    return EvidencePacket(
        scope=request,
        forecast_errors=errors,
        forecast_revisions=revisions,
        error_metrics_by_series=summarize_error_metrics_by_series(errors),
        citations=[item.passage.citation for item in retrieved if item.matched_terms],
        grounding=grounding,
        qualification=qualification,
    )


def compose_deterministic_report(packet: EvidencePacket) -> str:
    """Render a complete evidence-bounded report without an LLM or external service."""
    metric_text = "No complete historical observation comparisons were available."
    if packet.error_metrics_by_series:
        metric_text = " ".join(
            f"{metrics.series.value}: {metrics.complete_error_count} complete comparisons, "
            + (
                f"MAE was {metrics.mae:.4f} {metrics.unit} and mean bias was {metrics.mean_bias:.4f} {metrics.unit}."
                if metrics.complete_error_count
                else "no complete historical observation comparisons were available."
            )
            for metrics in packet.error_metrics_by_series
        )
    revision_count = sum(revision.comparable for revision in packet.forecast_revisions)
    evidence_text = "No cited contextual passage was selected." if not packet.citations else "Selected contextual passages: " + ", ".join(citation.id for citation in packet.citations) + "."
    return f"Forecast error: {metric_text} Forecast revision: {revision_count} ordered comparisons were comparable. Documented context: {packet.qualification} {evidence_text}"


def compose_with_ollama(packet: EvidencePacket, settings: Settings) -> tuple[str | None, str | None]:
    """Ask an optional local model for prose and return a fallback reason on any invalid result."""
    if not settings.ollama_base_url:
        return None, "Ollama is not configured."
    prompt = (
        "Write a concise historical forecast-review narrative from this evidence packet. Do not add facts, citations, "
        "or numerical claims not present in the packet. Return JSON with summary and citation_ids only.\n"
        + packet.model_dump_json()
    )
    payload = json.dumps({"model": settings.ollama_chat_model, "prompt": prompt, "stream": False}).encode()
    try:
        request = urllib.request.Request(settings.ollama_base_url.rstrip("/") + "/api/generate", data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=20) as response:  # noqa: S310 - caller controls optional local URL
            result = json.loads(response.read().decode())
        candidate = json.loads(result["response"])
        allowed_ids = {citation.id for citation in packet.citations}
        summary = candidate.get("summary")
        if not isinstance(summary, str) or not set(candidate.get("citation_ids", [])).issubset(allowed_ids):
            return None, "Ollama response failed citation validation."
        if re.search(r"\d", summary):
            return None, "Ollama numerical claims are rejected; computed metrics remain deterministic."
        return summary, None
    except (OSError, KeyError, ValueError, TypeError, urllib.error.URLError) as exc:
        return None, f"Ollama enhancement failed: {type(exc).__name__}."
