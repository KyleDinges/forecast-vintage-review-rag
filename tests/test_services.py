from forecast_vintage_review.corpus import Corpus
import pytest

from forecast_vintage_review.schemas import RevisionPair, ReviewRequest, Series
from forecast_vintage_review.services import calculate_forecast_errors, calculate_forecast_revisions, resolve_question_scope, summarize_error_metrics_by_series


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


def test_revision_requires_ordered_forecast_values():
    revisions = calculate_forecast_revisions(CORPUS, request(revision_pair=RevisionPair(earlier_release="2024-01", later_release="2024-02")))
    assert revisions[0].comparable
    assert revisions[0].absolute_revision == 0


def test_revision_pair_rejects_reverse_or_equal_release_order():
    with pytest.raises(ValueError, match="must precede"):
        RevisionPair(earlier_release="2024-02", later_release="2024-01")


def test_historical_value_is_not_treated_as_a_forecast_error():
    errors = calculate_forecast_errors(CORPUS, request(forecast_releases=["2024-06"], target_months=["2024-05"]))
    assert errors[0].coverage == "source_value_not_forecast"


def test_question_resolution_rejects_unrestricted_energy_questions():
    resolution = resolve_question_scope(type("Question", (), {"question": "What will oil prices be next year?", "enhanced": False, "debug": False})())
    assert resolution.status.value == "unsupported"


def test_question_resolution_treats_eia_say_as_documented_context():
    resolution = resolve_question_scope(type("Question", (), {"question": "What did EIA say about Henry Hub natural gas?", "enhanced": False, "debug": False})())
    assert resolution.request is not None
    assert resolution.request.intent.value == "context"
