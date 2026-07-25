"""Business rules for scope validation, numerical analysis, grounding, and composition."""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime

import httpx
import numpy as np
from dateparser import DateDataParser
from dateparser.search import search_dates

from .config import Settings
from .corpus import Corpus, FORECAST_RELEASES, OBSERVATION_RELEASE
from .embedding_matrix import load_persisted_embeddings
from .retrieval import BM25EvidenceRetriever, RetrievedPassage
from .similarity import cosine_similarity
from .schemas import (
    Citation,
    EvidencePacket,
    ForecastError,
    ForecastHorizonErrorMetrics,
    ForecastRevision,
    GroundingStatus,
    QueryStatus,
    QuestionRequest,
    ReviewIntent,
    ReviewRequest,
    ScopeResolution,
    Series,
    SeriesErrorMetrics,
    TargetMonthErrorMetrics,
    ValueStatus,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_TARGET_MONTHS = [f"2024-{month:02d}" for month in range(6, 12)]
DATE_PARSER_SETTINGS = {
    "PREFER_DATES_FROM": "past",
    "RELATIVE_BASE": datetime(2024, 12, 31),
}
SERIES_ALIASES = {
    Series.WTI: ("wti", "west texas intermediate", "crude oil"),
    Series.HENRY_HUB: ("henry hub", "natural gas"),
    Series.REGULAR_GASOLINE: ("regular gasoline", "gasoline", "retail gas"),
}
ALL_SERIES_PHRASES = ("all series", "all supported series")
COMPARISON_PHRASES = ("compare", "comparison", "versus", "vs")
RELEASE_SCOPE_PHRASES = ("release", "releases", "vintage", "vintages", "forecast report", "forecast reports")
INTENT_PHRASES = {
    ReviewIntent.REVISION: ("revision", "revisions", "change between", "changed between", "revised"),
    ReviewIntent.ERROR: ("error", "errors", "accurate", "accuracy", "forecast performance", "bias"),
    ReviewIntent.CONTEXT: ("context", "documented context", "what did eia say", "eia said", "according to eia",
                           "discuss", "discussed"),
}


def _normalize_phrase(text: str) -> str:
    """Normalize user and alias text for deterministic token-aware phrase matching."""
    return " ".join(re.sub(r"[^\w]+", " ", text.casefold()).split())


def _contains_alias(question: str, alias: str) -> bool:
    """Match an alias as complete tokens after normalizing punctuation and spacing."""
    normalized_alias = _normalize_phrase(alias)
    return bool(re.search(rf"(?<!\w){re.escape(normalized_alias)}(?!\w)", question))


def _matches_any_phrase(question: str, phrases: tuple[str, ...]) -> bool:
    """Check a normalized question against a declarative set of complete phrases."""
    return any(_contains_alias(question, phrase) for phrase in phrases)


def _resolve_intent(question: str) -> ReviewIntent:
    """Return a specific intent only when exactly one intent vocabulary is present."""
    matched_intents = [intent for intent, phrases in INTENT_PHRASES.items() if _matches_any_phrase(question, phrases)]
    return matched_intents[0] if len(matched_intents) == 1 else ReviewIntent.COMBINED


def _extract_mentioned_months(question: str) -> list[str]:
    """Extract complete 2024 months from natural-language date expressions."""
    parser = DateDataParser(languages=["en"], settings=DATE_PARSER_SETTINGS)
    parsed_dates = search_dates(question, languages=["en"], settings=DATE_PARSER_SETTINGS) or []
    months = {
        parsed_date.strftime("%Y-%m")
        for matched_text, parsed_date in parsed_dates
        if parser.get_date_data(matched_text).period == "month" and parsed_date.year == 2024
    }
    return sorted(months)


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
    question = _normalize_phrase(question_request.question)
    requested_years = set(re.findall(r"20\d{2}", question))
    if requested_years - {"2024"}:
        return ScopeResolution(
            status=QueryStatus.UNSUPPORTED,
            message="This historical corpus is limited to 2024 target months and does not provide live forecasts.",
        )
    matches = [series for series, aliases in SERIES_ALIASES.items() if
               any(_contains_alias(question, alias) for alias in aliases)]
    requests_all_series = _matches_any_phrase(question, ALL_SERIES_PHRASES)
    requests_comparison = _matches_any_phrase(question, COMPARISON_PHRASES)
    if matches:
        series = matches
    elif requests_all_series:
        series = list(Series)
    elif requests_comparison:
        return ScopeResolution(
            status=QueryStatus.AMBIGUOUS,
            message="Name one or more supported series to compare, or ask to compare all supported series.",
        )
    else:
        return ScopeResolution(
            status=QueryStatus.UNSUPPORTED,
            message="Name WTI, Henry Hub natural gas, or regular gasoline to query this fixed corpus.",
        )
    mentioned_months = _extract_mentioned_months(question_request.question)
    refers_to_release = _matches_any_phrase(question, RELEASE_SCOPE_PHRASES)
    releases = [month for month in mentioned_months if month in FORECAST_RELEASES] if refers_to_release else list(
        FORECAST_RELEASES)
    months = DEFAULT_TARGET_MONTHS if refers_to_release else (mentioned_months or DEFAULT_TARGET_MONTHS)
    intent = _resolve_intent(question)
    return ScopeResolution(
        status=QueryStatus.RESOLVED,
        message="Question resolved against the supported historical corpus.",
        request=ReviewRequest(
            series=series,
            forecast_releases=releases,
            target_months=months,
            intent=intent,
            retrieval_text=question_request.question,
            rerank=question_request.rerank,
            debug=question_request.debug,
        ),
    )


def calculate_forecast_errors(corpus: Corpus, request: ReviewRequest) -> list[ForecastError]:
    """Compare eligible forecast/estimated values to December historical snapshot values."""
    errors: list[ForecastError] = []
    for series in request.series:
        for target_month in request.target_months:
            observation = corpus.value(series, OBSERVATION_RELEASE, target_month)
            for release in request.forecast_releases:
                forecast = corpus.value(series, release, target_month)
                if forecast is None:
                    errors.append(
                        ForecastError(
                            series=series,
                            target_month=target_month,
                            forecast_release=release,
                            observation_snapshot_value=observation.value if observation else None,
                            observation_status=observation.value_status if observation else None,
                            unit=observation.unit if observation else None,
                            coverage="forecast_missing",
                        )
                    )
                    continue
                if forecast.value_status == ValueStatus.HISTORICAL:
                    errors.append(ForecastError(series=series, target_month=target_month, forecast_release=release,
                                                forecast_value=forecast.value, forecast_status=forecast.value_status,
                                                unit=forecast.unit, coverage="source_value_not_forecast"))
                elif observation is None or observation.value_status != ValueStatus.HISTORICAL:
                    errors.append(ForecastError(series=series, target_month=target_month, forecast_release=release,
                                                forecast_value=forecast.value, forecast_status=forecast.value_status,
                                                observation_snapshot_value=observation.value if observation else None,
                                                observation_status=observation.value_status if observation else None,
                                                unit=forecast.unit, coverage="observation_not_historical"))
                elif forecast.unit != observation.unit:
                    errors.append(ForecastError(series=series, target_month=target_month, forecast_release=release,
                                                forecast_value=forecast.value, forecast_status=forecast.value_status,
                                                observation_snapshot_value=observation.value,
                                                observation_status=observation.value_status, unit=forecast.unit,
                                                coverage="unit_mismatch"))
                else:
                    signed_error = forecast.value - observation.value
                    errors.append(ForecastError(series=series, target_month=target_month, forecast_release=release,
                                                forecast_value=forecast.value, forecast_status=forecast.value_status,
                                                observation_snapshot_value=observation.value,
                                                observation_status=observation.value_status, unit=forecast.unit,
                                                signed_error=signed_error, absolute_error=abs(signed_error),
                                                coverage="complete"))
    return errors


def _month_distance(earlier_month: str, later_month: str) -> int:
    """Return the whole-month distance between canonical YYYY-MM values."""
    earlier_year, earlier_number = map(int, earlier_month.split("-"))
    later_year, later_number = map(int, later_month.split("-"))
    return (later_year - earlier_year) * 12 + later_number - earlier_number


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
                    revisions.append(
                        ForecastRevision(series=series, target_month=target_month, earlier_release=earlier_release,
                                         later_release=later_release, comparable=False,
                                         reason="Missing source value in one release."))
                    continue
                if earlier.value_status == ValueStatus.HISTORICAL or later.value_status == ValueStatus.HISTORICAL:
                    revisions.append(
                        ForecastRevision(series=series, target_month=target_month, earlier_release=earlier_release,
                                         later_release=later_release, earlier_value=earlier.value,
                                         later_value=later.value, earlier_status=earlier.value_status,
                                         later_status=later.value_status, comparable=False,
                                         reason="A revision requires forecast or estimated values in both releases."))
                    continue
                revision = later.value - earlier.value
                revisions.append(
                    ForecastRevision(series=series, target_month=target_month, earlier_release=earlier_release,
                                     later_release=later_release, earlier_value=earlier.value, later_value=later.value,
                                     earlier_status=earlier.value_status, later_status=later.value_status,
                                     absolute_revision=revision,
                                     percent_revision=(revision / earlier.value * 100) if earlier.value else None,
                                     comparable=True))
    return revisions


def summarize_error_metrics_by_series(errors: list[ForecastError]) -> list[SeriesErrorMetrics]:
    """Summarize forecast errors separately because series have incompatible native units."""
    by_series: dict[Series, list[ForecastError]] = defaultdict(list)
    for error in errors:
        by_series[error.series].append(error)

    summaries = []
    for series, series_errors in by_series.items():
        complete = [error for error in series_errors if error.coverage == "complete"]
        absolute_errors = np.fromiter((error.absolute_error for error in complete), dtype=float)
        signed_errors = np.fromiter((error.signed_error for error in complete), dtype=float)
        by_horizon: dict[int, list[float]] = defaultdict(list)
        by_target_month: dict[str, list[float]] = defaultdict(list)
        for error in complete:
            by_horizon[_month_distance(error.forecast_release, error.target_month)].append(error.absolute_error)
            by_target_month[error.target_month].append(error.absolute_error)
        unit = next(
            (error.unit for error in complete if error.unit is not None),
            next((error.unit for error in series_errors if error.unit is not None), None),
        )
        if unit is None:
            continue
        summaries.append(
            SeriesErrorMetrics(
                series=series,
                unit=unit,
                complete_error_count=len(complete),
                mae=float(np.mean(absolute_errors)) if complete else None,
                mean_bias=float(np.mean(signed_errors)) if complete else None,
                incomplete_coverage_count=len(series_errors) - len(complete),
                mean_absolute_error_by_forecast_horizon=[
                    ForecastHorizonErrorMetrics(
                        forecast_horizon_months=horizon,
                        complete_error_count=len(values),
                        mean_absolute_error=float(np.mean(values)),
                    )
                    for horizon, values in sorted(by_horizon.items())
                ],
                mean_absolute_error_by_target_month=[
                    TargetMonthErrorMetrics(
                        target_month=target_month,
                        complete_error_count=len(values),
                        mean_absolute_error=float(np.mean(values)),
                    )
                    for target_month, values in sorted(by_target_month.items())
                ],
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


def rerank_with_ollama(query: str, candidates: list[RetrievedPassage], settings: Settings) -> tuple[
    list[RetrievedPassage], str | None]:
    """Rerank BM25 candidates with one local query embedding and persisted passage vectors."""
    if not settings.ollama_base_url or not candidates:
        LOGGER.info(
            "Ollama reranking skipped configured=%s candidate_count=%s",
            bool(settings.ollama_base_url),
            len(candidates),
        )
        return candidates, "Ollama embeddings are not configured."
    persisted = load_persisted_embeddings(settings.ollama_embedding_model)
    if persisted is None:
        LOGGER.warning(
            "Ollama reranking fallback reason=embedding_matrix_unavailable model=%s",
            settings.ollama_embedding_model,
        )
        return candidates, "Persisted embedding matrix is unavailable for the configured model."
    if any(item.passage.citation.id not in persisted for item in candidates):
        LOGGER.warning(
            "Ollama reranking fallback reason=embedding_coverage candidate_count=%s model=%s",
            len(candidates),
            settings.ollama_embedding_model,
        )
        return candidates, "Persisted embedding matrix does not cover every BM25 candidate."
    try:
        response = httpx.post(
            settings.ollama_base_url.rstrip("/") + "/api/embed",
            json={"model": settings.ollama_embedding_model, "input": [query]},
            timeout=20,
        )
        response.raise_for_status()
        embeddings = response.json()["embeddings"]
        query_embedding = embeddings[0]

        reranked = [
            RetrievedPassage(
                passage=item.passage,
                bm25_score=item.bm25_score,
                matched_terms=item.matched_terms,
                dense_score=item.dense_score,
                reranker_score=cosine_similarity(
                    query_embedding,
                    persisted[item.passage.citation.id],
                ),
            )
            for item in candidates
        ]
        LOGGER.info(
            "Ollama reranking completed candidate_count=%s model=%s",
            len(reranked),
            settings.ollama_embedding_model,
        )
        return sorted(reranked, key=lambda item: item.reranker_score or 0, reverse=True), None
    except (httpx.HTTPError, IndexError, KeyError, TypeError, ValueError) as exc:
        LOGGER.warning(
            "Ollama reranking failed candidate_count=%s model=%s error_type=%s",
            len(candidates),
            settings.ollama_embedding_model,
            type(exc).__name__,
            exc_info=True,
        )
        return candidates, f"Ollama reranking failed: {type(exc).__name__}."


def assess_grounding(retrieved: list[RetrievedPassage]) -> tuple[GroundingStatus, str]:
    """Classify evidence coverage without using passages to infer causal explanations."""
    matched = [item for item in retrieved if item.matched_terms]
    if len(matched) >= 2:
        return GroundingStatus.GROUNDED, "Retrieved multiple contemporaneous passages; they provide documented context only."
    if matched:
        return GroundingStatus.QUALIFIED, "Retrieved limited contemporaneous context; do not infer a cause from this evidence."
    return GroundingStatus.INSUFFICIENT, "No relevant source passage was retrieved; the report is metrics-only."


def make_evidence_packet(request: ReviewRequest, errors: list[ForecastError], revisions: list[ForecastRevision],
                         retrieved: list[RetrievedPassage]) -> EvidencePacket:
    """Create the single validated packet consumed by deterministic reporting."""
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
    evidence_text = "No cited contextual passage was selected." if not packet.citations else "Selected contextual passages: " + ", ".join(
        citation.id for citation in packet.citations) + "."
    return f"Forecast error: {metric_text} Forecast revision: {revision_count} ordered comparisons were comparable. Documented context: {packet.qualification} {evidence_text}"
