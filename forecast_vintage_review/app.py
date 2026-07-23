"""FastAPI transport for the fixed-corpus Forecast Vintage Review workflow."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from .config import Settings
from .schemas import QuestionRequest, ReviewRequest, ReviewResponse, ScopeResolution
from .services import resolve_question_scope
from .workflow import CORPUS, RETRIEVER, run_review


app = FastAPI(
    title="Forecast Vintage Review",
    version="1.0.0",
    description="A fixed-corpus, source-grounded review of historical EIA forecast vintages. Not a live forecast service.",
)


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
def review_accuracy(request: ReviewRequest) -> ReviewResponse:
    """Run a typed fixed-corpus error, revision, and context review."""
    return run_review(request)


@app.post("/v1/reviews/question", response_model=ReviewResponse)
def review_question(question_request: QuestionRequest) -> ReviewResponse:
    """Resolve a constrained supported question before routing a review through the graph."""
    resolution = resolve_question_scope(question_request)
    if resolution.request is None:
        return ReviewResponse(resolution=resolution, stages=["resolve_scope"])
    return run_review(resolution.request)
