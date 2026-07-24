from unittest.mock import patch

import numpy as np

from forecast_vintage_review.corpus import Corpus
from forecast_vintage_review.dense_retrieval import build_hybrid_retriever
from forecast_vintage_review.retrieval import BM25EvidenceRetriever
from forecast_vintage_review.schemas import Series


class _FakeDenseEncoder:
    def __init__(self, model_directory):
        self.model_directory = model_directory

    def encode(self, sentences, **kwargs):
        return np.ones((len(sentences), 3))


def _bm25() -> BM25EvidenceRetriever:
    return BM25EvidenceRetriever(Corpus().passages)


def test_build_hybrid_retriever_retains_initialization_failure_reason(caplog, tmp_path):
    with patch(
        "forecast_vintage_review.dense_retrieval.resolve_local_model",
        side_effect=FileNotFoundError("pinned snapshot is absent"),
    ):
        retriever = build_hybrid_retriever(_bm25(), tmp_path)

    result = retriever.search("inventory", [Series.WTI], ["2024-04"])

    assert not retriever.hybrid_available
    assert result.retrieval_method == "bm25"
    assert result.fallback_reason == (
        "Dense retrieval initialization failed (FileNotFoundError); used BM25."
    )
    assert "pinned snapshot is absent" in caplog.text


def test_build_hybrid_retriever_rejects_invalid_embedding_matrix(caplog, tmp_path):
    class _InvalidDenseEncoder(_FakeDenseEncoder):
        def encode(self, sentences, **kwargs):
            return np.ones((len(sentences) - 1, 3))

    with (
        patch(
            "forecast_vintage_review.dense_retrieval.resolve_local_model",
            return_value=tmp_path,
        ),
        patch(
            "forecast_vintage_review.dense_retrieval.OnnxDenseEncoder",
            _InvalidDenseEncoder,
        ),
    ):
        retriever = build_hybrid_retriever(_bm25(), tmp_path)

    assert not retriever.hybrid_available
    assert "invalid passage embedding matrix" in caplog.text


def test_build_hybrid_retriever_enables_dense_retrieval_for_valid_matrix(tmp_path):
    with (
        patch(
            "forecast_vintage_review.dense_retrieval.resolve_local_model",
            return_value=tmp_path,
        ),
        patch(
            "forecast_vintage_review.dense_retrieval.OnnxDenseEncoder",
            _FakeDenseEncoder,
        ),
    ):
        retriever = build_hybrid_retriever(_bm25(), tmp_path)

    assert retriever.hybrid_available
