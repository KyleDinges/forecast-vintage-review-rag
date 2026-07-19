from fastapi.testclient import TestClient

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
    assert body["debug"]["retrieve_evidence"]["selected"]


def test_question_api_returns_typed_unsupported_scope():
    response = CLIENT.post("/v1/reviews/question", json={"question": "What will oil prices be next year?"})
    assert response.status_code == 200
    assert response.json()["resolution"]["status"] == "unsupported"
