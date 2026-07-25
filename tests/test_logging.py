import logging
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest

from forecast_vintage_review.app import app
from forecast_vintage_review.logging_config import configure_logging
from forecast_vintage_review.schemas import ReviewRequest, Series
from forecast_vintage_review.workflow import run_review


def test_configure_logging_defaults_to_info_for_missing_blank_or_invalid_level(monkeypatch):
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    assert configure_logging() == "INFO"
    assert logging.getLogger().level == logging.INFO

    monkeypatch.setenv("LOG_LEVEL", "  ")
    assert configure_logging() == "INFO"

    monkeypatch.setenv("LOG_LEVEL", "verbose")
    assert configure_logging() == "INFO"


def test_configure_logging_accepts_valid_level(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "debug")
    assert configure_logging() == "DEBUG"
    assert logging.getLogger().level == logging.DEBUG


def test_http_and_review_logs_share_request_id(caplog):
    request_id = "test-correlation-id"
    with TestClient(app) as client, caplog.at_level(logging.INFO):
        response = client.post(
            "/v1/reviews/accuracy",
            headers={"X-Request-ID": request_id},
            json={
                "series": ["wti"],
                "forecast_releases": ["2024-01"],
                "target_months": ["2024-11"],
            },
        )

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == request_id
    assert f"Review started request_id={request_id}" in caplog.text
    assert f"Review completed request_id={request_id}" in caplog.text
    assert f"HTTP request completed request_id={request_id}" in caplog.text
    assert "What will" not in caplog.text


def test_unsafe_request_id_is_replaced():
    with TestClient(app) as client:
        response = client.get("/healthz", headers={"X-Request-ID": "bad\nforged-log"})

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] != "bad\nforged-log"
    assert len(response.headers["X-Request-ID"]) == 32


def test_workflow_failure_log_is_concise_without_traceback(caplog):
    request = ReviewRequest(
        series=[Series.WTI],
        forecast_releases=["2024-01"],
        target_months=["2024-11"],
    )
    with (
        patch(
            "forecast_vintage_review.workflow.GRAPH.invoke",
            side_effect=RuntimeError("synthetic failure"),
        ),
        caplog.at_level(logging.ERROR),
        pytest.raises(RuntimeError, match="synthetic failure"),
    ):
        run_review(request, request_id="test-failure")

    record = next(record for record in caplog.records if record.message.startswith("Review failed"))
    assert "error_type=RuntimeError" in record.message
    assert record.exc_info is None
