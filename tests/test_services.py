from forecast_vintage_review.corpus import Corpus
import pytest

from forecast_vintage_review.schemas import ForecastError, RevisionPair, ReviewRequest, Series, ValueStatus
from forecast_vintage_review.services import calculate_forecast_errors, calculate_forecast_revisions, resolve_question_scope, summarize_error_metrics_by_series, validate_structured_scope


CORPUS = Corpus()


def request(**overrides):
    defaults = {
        "series": [Series.WTI],
        "forecast_releases": ["2024-01", "2024-02"],
        "target_months": ["2024-11"],
    }
    defaults.update(overrides)
    return ReviewRequest(**defaults)


def test_regular_gasoline_source_unit_is_normalized_without_losing_provenance():
    january = CORPUS.value(Series.REGULAR_GASOLINE, "2024-01", "2024-11")
    december = CORPUS.value(Series.REGULAR_GASOLINE, "2024-12", "2024-11")
    assert january.value == 3.22055
    assert january.source_value == 322.055
    assert january.normalization
    assert december.value == december.source_value == 3.05275


def test_forecast_error_uses_december_historical_observation_snapshot():
    error = calculate_forecast_errors(CORPUS, request())[0]
    assert error.observation_release == "2024-12"
    assert error.coverage == "complete"
    assert error.forecast_value == 76.5
    assert error.observation_snapshot_value == 69.95
    assert round(error.signed_error or 0, 2) == 6.55


def test_error_metrics_are_separate_for_each_series_and_unit():
    errors = calculate_forecast_errors(CORPUS, request(series=[Series.WTI, Series.HENRY_HUB]))
    metrics = summarize_error_metrics_by_series(errors)

    assert [metric.series for metric in metrics] == [Series.WTI, Series.HENRY_HUB]
    assert [metric.unit for metric in metrics] == ["dollars per barrel", "dollars per million Btu"]
    assert [metric.complete_error_count for metric in metrics] == [2, 2]


def test_error_metrics_report_mae_by_horizon_and_target_month():
    errors = calculate_forecast_errors(
        CORPUS,
        request(
            forecast_releases=["2024-01", "2024-02"],
            target_months=["2024-10", "2024-11"],
        ),
    )

    metrics = summarize_error_metrics_by_series(errors)[0]

    assert [item.forecast_horizon_months for item in metrics.mean_absolute_error_by_forecast_horizon] == [8, 9, 10]
    assert [item.complete_error_count for item in metrics.mean_absolute_error_by_forecast_horizon] == [1, 2, 1]
    assert [item.target_month for item in metrics.mean_absolute_error_by_target_month] == ["2024-10", "2024-11"]
    assert [item.complete_error_count for item in metrics.mean_absolute_error_by_target_month] == [2, 2]


def test_missing_forecast_is_reported_as_incomplete_coverage():
    class MissingForecastCorpus:
        def value(self, series, release, target_month):
            if release == "2024-12":
                return CORPUS.value(series, release, target_month)
            return None

    errors = calculate_forecast_errors(MissingForecastCorpus(), request(forecast_releases=["2024-01"]))

    assert len(errors) == 1
    assert errors[0].coverage == "forecast_missing"
    assert summarize_error_metrics_by_series(errors)[0].incomplete_coverage_count == 1


def test_unit_mismatch_is_not_subtracted():
    class UnitMismatchCorpus:
        def value(self, series, release, target_month):
            value = CORPUS.value(series, release, target_month)
            if release == "2024-12":
                return value.model_copy(update={"unit": "incompatible unit"})
            return value

    error = calculate_forecast_errors(UnitMismatchCorpus(), request(forecast_releases=["2024-01"]))[0]

    assert error.coverage == "unit_mismatch"
    assert error.signed_error is None


def test_complete_error_requires_calculated_error_values():
    with pytest.raises(ValueError, match="complete coverage requires"):
        ForecastError(
            series=Series.WTI,
            target_month="2024-11",
            forecast_release="2024-01",
            coverage="complete",
        )


def test_summary_uses_complete_error_unit_over_incomplete_error_unit():
    complete = calculate_forecast_errors(CORPUS, request(forecast_releases=["2024-01"]))[0]
    mismatch = ForecastError(
        series=Series.WTI,
        target_month="2024-11",
        forecast_release="2024-02",
        forecast_value=70,
        forecast_status=ValueStatus.FORECAST,
        observation_snapshot_value=69.95,
        observation_status=ValueStatus.HISTORICAL,
        unit="incompatible unit",
        coverage="unit_mismatch",
    )

    metrics = summarize_error_metrics_by_series([mismatch, complete])

    assert metrics[0].unit == "dollars per barrel"


def test_revision_requires_ordered_forecast_values():
    revisions = calculate_forecast_revisions(CORPUS, request(revision_pair=RevisionPair(earlier_release="2024-01", later_release="2024-02")))
    assert revisions[0].comparable
    assert revisions[0].absolute_revision == 0


def test_revision_pair_rejects_reverse_or_equal_release_order():
    with pytest.raises(ValueError, match="must precede"):
        RevisionPair(earlier_release="2024-02", later_release="2024-01")


def test_structured_scope_rejects_revision_pair_outside_fixed_corpus():
    resolution = validate_structured_scope(
        request(
            revision_pair=RevisionPair(
                earlier_release="2023-01",
                later_release="2023-02",
            )
        )
    )

    assert resolution.status.value == "unsupported"


def test_historical_value_is_not_treated_as_a_forecast_error():
    errors = calculate_forecast_errors(CORPUS, request(forecast_releases=["2024-06"], target_months=["2024-05"]))
    assert errors[0].coverage == "source_value_not_forecast"


def test_question_resolution_rejects_unrestricted_energy_questions():
    resolution = resolve_question_scope(type("Question", (), {"question": "What will oil prices be next year?", "debug": False})())
    assert resolution.status.value == "unsupported"


def test_question_resolution_treats_eia_say_as_documented_context():
    resolution = resolve_question_scope(type("Question", (), {"question": "What did EIA say about Henry Hub natural gas?", "debug": False})())
    assert resolution.request is not None
    assert resolution.request.intent.value == "context"
    assert resolution.request.retrieval_text == "What did EIA say about Henry Hub natural gas?"


def test_question_resolution_normalizes_punctuation_while_matching_aliases():
    resolution = resolve_question_scope(type("Question", (), {"question": "What did EIA say about Henry-Hub natural gas?", "debug": False})())
    assert resolution.request is not None
    assert resolution.request.series == [Series.HENRY_HUB]


def test_question_resolution_does_not_match_alias_inside_a_larger_word():
    resolution = resolve_question_scope(type("Question", (), {"question": "What happened to gasolines in 2024?", "debug": False})())
    assert resolution.status.value == "unsupported"


def test_question_resolution_compares_only_the_two_named_series():
    resolution = resolve_question_scope(type("Question", (), {"question": "Compare WTI and gasoline forecasts.", "debug": False})())
    assert resolution.request is not None
    assert resolution.request.series == [Series.WTI, Series.REGULAR_GASOLINE]


def test_question_resolution_requires_series_for_an_unqualified_comparison():
    resolution = resolve_question_scope(type("Question", (), {"question": "Compare the forecasts.", "debug": False})())
    assert resolution.status.value == "ambiguous"


def test_question_resolution_expands_an_explicit_all_series_request():
    resolution = resolve_question_scope(type("Question", (), {"question": "Compare all supported series.", "debug": False})())
    assert resolution.request is not None
    assert resolution.request.series == list(Series)


def test_question_resolution_keeps_named_series_when_all_refers_to_their_forecasts():
    resolution = resolve_question_scope(type("Question", (), {"question": "Compare all WTI and gasoline forecasts.", "debug": False})())
    assert resolution.request is not None
    assert resolution.request.series == [Series.WTI, Series.REGULAR_GASOLINE]


def test_question_resolution_extracts_natural_language_target_months():
    resolution = resolve_question_scope(type("Question", (), {"question": "How accurate was WTI in June 2024?", "debug": False})())
    assert resolution.request is not None
    assert resolution.request.target_months == ["2024-06"]


def test_question_resolution_uses_fixed_reference_date_for_unqualified_months():
    resolution = resolve_question_scope(type("Question", (), {"question": "How accurate was WTI in June?", "debug": False})())
    assert resolution.request is not None
    assert resolution.request.target_months == ["2024-06"]


def test_question_resolution_does_not_infer_a_month_from_a_bare_year():
    resolution = resolve_question_scope(type("Question", (), {"question": "How accurate was WTI in 2024?", "debug": False})())
    assert resolution.request is not None
    assert resolution.request.target_months == ["2024-06", "2024-07", "2024-08", "2024-09", "2024-10", "2024-11"]


def test_question_resolution_uses_boundary_aware_intent_phrases():
    resolution = resolve_question_scope(type("Question", (), {"question": "What is the WTI revisionist context?", "debug": False})())
    assert resolution.request is not None
    assert resolution.request.intent.value == "context"


def test_question_resolution_combines_multiple_explicit_intents():
    resolution = resolve_question_scope(type("Question", (), {"question": "What did EIA say about WTI forecast errors and revisions?", "debug": False})())
    assert resolution.request is not None
    assert resolution.request.intent.value == "combined"


def test_question_resolution_recognizes_plural_release_scope_phrases():
    resolution = resolve_question_scope(type("Question", (), {"question": "Compare WTI across the June vintages.", "debug": False})())
    assert resolution.request is not None
    assert resolution.request.forecast_releases == ["2024-06"]
    assert resolution.request.target_months == ["2024-06", "2024-07", "2024-08", "2024-09", "2024-10", "2024-11"]
