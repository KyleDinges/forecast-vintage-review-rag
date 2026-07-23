from fastapi.testclient import TestClient
import pytest

from forecast_vintage_review.app import app


CLIENT = TestClient(app)


def test_structured_review_api_returns_errors_revisions_and_context():
    response = CLIENT.post("/v1/reviews/accuracy", json={"series": ["wti"], "forecast_releases": ["2024-01", "2024-02"], "target_months": ["2024-11"], "debug": True})
    assert response.status_code == 200
    body = response.json()
    assert body["packet"]["forecast_errors"]
    assert body["packet"]["forecast_revisions"]
    assert "request" not in body["resolution"]
    assert body["packet"]["scope"]["series"] == ["wti"]
    assert "aggregate_metrics" not in body["packet"]
    metrics = body["packet"]["error_metrics_by_series"]
    assert len(metrics) == 1
    assert metrics[0]["series"] == "wti"
    assert metrics[0]["unit"] == "dollars per barrel"
    assert metrics[0]["complete_error_count"] == 2
    assert metrics[0]["mae"] == pytest.approx(6.55)
    assert metrics[0]["mean_bias"] == pytest.approx(6.55)
    assert metrics[0]["incomplete_coverage_count"] == 0
    assert metrics[0]["mean_absolute_error_by_forecast_horizon"] == [
        {"forecast_horizon_months": 9, "complete_error_count": 1, "mean_absolute_error": pytest.approx(6.55)},
        {"forecast_horizon_months": 10, "complete_error_count": 1, "mean_absolute_error": pytest.approx(6.55)},
    ]
    assert metrics[0]["mean_absolute_error_by_target_month"] == [
        {"target_month": "2024-11", "complete_error_count": 2, "mean_absolute_error": pytest.approx(6.55)}
    ]
    assert body["debug"]["retrieve_evidence"]["selected"]


def test_question_api_returns_typed_unsupported_scope():
    response = CLIENT.post("/v1/reviews/question", json={"question": "What will oil prices be next year?"})
    assert response.status_code == 200
    assert response.json()["resolution"]["status"] == "unsupported"
