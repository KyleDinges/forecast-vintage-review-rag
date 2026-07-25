"""FastAPI transport for the fixed-corpus Forecast Vintage Review workflow."""

from __future__ import annotations

import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse

from .config import Settings
from .logging_config import configure_logging

# Configure logging before importing the workflow, whose fixed-corpus retriever is
# initialized at module load and may emit an observable dense-retrieval fallback.
CONFIGURED_LOG_LEVEL = configure_logging()

from .schemas import QuestionRequest, ReviewRequest, ReviewResponse, ScopeResolution
from .services import resolve_question_scope
from .workflow import CORPUS, RETRIEVER, run_review


LOGGER = logging.getLogger(__name__)
REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def _request_id(request: Request) -> str:
    """Accept only log-safe caller correlation IDs; otherwise create one."""
    supplied = request.headers.get("X-Request-ID", "")
    return supplied if REQUEST_ID_PATTERN.fullmatch(supplied) else uuid.uuid4().hex


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Log application readiness without changing fixed-corpus initialization."""
    LOGGER.info(
        "Application started log_level=%s retrieval_mode=%s corpus_values=%s corpus_passages=%s",
        CONFIGURED_LOG_LEVEL,
        "bm25_dense_rrf" if RETRIEVER.hybrid_available else "bm25_fallback",
        len(CORPUS.values),
        len(CORPUS.passages),
    )
    yield
    LOGGER.info("Application stopped")


app = FastAPI(
    title="Forecast Vintage Review",
    version="1.0.0",
    description="A fixed-corpus, source-grounded review of historical EIA forecast vintages. Not a live forecast service.",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_logging(request: Request, call_next):
    """Attach a correlation ID and record one safe completion event per request."""
    request_id = _request_id(request)
    request.state.request_id = request_id
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        LOGGER.exception(
            "HTTP request failed request_id=%s method=%s path=%s duration_ms=%s",
            request_id,
            request.method,
            request.url.path,
            round((time.perf_counter() - started) * 1000),
        )
        raise
    response.headers["X-Request-ID"] = request_id
    level = logging.DEBUG if request.url.path == "/healthz" else logging.INFO
    LOGGER.log(
        level,
        "HTTP request completed request_id=%s method=%s path=%s status_code=%s duration_ms=%s",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        round((time.perf_counter() - started) * 1000),
    )
    return response


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """Serve the focused review UI."""
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/healthz")
def healthz() -> dict:
    """Report retrieval readiness and optional local reranker configuration."""
    settings = Settings.from_environment()
    return {
        "status": "ok",
        "retrieval_mode": "bm25_dense_rrf" if RETRIEVER.hybrid_available else "bm25_fallback",
        "reranker_configured": bool(settings.ollama_base_url),
    }


@app.get("/v1/corpus/metadata")
def corpus_metadata() -> dict:
    """Expose fixed corpus coverage without exposing source workbook contents."""
    return CORPUS.metadata()


@app.post("/v1/reviews/accuracy", response_model=ReviewResponse)
def review_accuracy(review_request: ReviewRequest, request: Request) -> ReviewResponse:
    """Run a typed fixed-corpus error, revision, and context review."""
    return run_review(review_request, request_id=request.state.request_id)


@app.post("/v1/reviews/question", response_model=ReviewResponse)
def review_question(question_request: QuestionRequest, request: Request) -> ReviewResponse:
    """Resolve a constrained supported question before routing a review through the graph."""
    resolution = resolve_question_scope(question_request)
    if resolution.request is None:
        LOGGER.info(
            "Question scope unresolved request_id=%s status=%s",
            request.state.request_id,
            resolution.status.value,
        )
        return ReviewResponse(resolution=resolution, stages=["resolve_scope"])
    return run_review(resolution.request, request_id=request.state.request_id)
