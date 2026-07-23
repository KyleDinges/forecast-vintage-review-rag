"""Compare lexical, dense, fused, and cross-encoder retrieval on fixed labels."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from forecast_vintage_review.corpus import Corpus, Passage
from forecast_vintage_review.retrieval import BM25EvidenceRetriever, reciprocal_rank_fusion
from forecast_vintage_review.schemas import QuestionRequest
from forecast_vintage_review.services import build_retrieval_query, resolve_question_scope

from .tune_bm25_parameters import CaseRanking, load_retrieval_cases, summarize


DENSE_MODEL = "BAAI/bge-small-en-v1.5"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
RRF_K = 60
RERANK_CANDIDATES = 20


def percentile(values: list[float], percentage: float) -> float:
    """Return a linearly interpolated percentile in milliseconds."""
    return float(np.percentile(np.asarray(values), percentage))


def latency_summary(values: list[float]) -> dict[str, float]:
    return {
        "mean_ms": round(statistics.mean(values), 2),
        "p50_ms": round(percentile(values, 50), 2),
        "p95_ms": round(percentile(values, 95), 2),
    }


def model_revision(model: object) -> str | None:
    """Best-effort capture of the resolved Hugging Face snapshot commit."""
    candidates = [
        getattr(model, "model", None),
        getattr(model, "_first_module", lambda: None)(),
    ]
    for candidate in candidates:
        auto_model = getattr(candidate, "auto_model", candidate)
        config = getattr(auto_model, "config", None)
        revision = getattr(config, "_commit_hash", None)
        if revision:
            return str(revision)
    return None


def filtered_passages(passages: list[Passage], request) -> list[Passage]:
    releases = set(request.forecast_releases)
    series = set(request.series)
    return [
        passage
        for passage in passages
        if passage.citation.release in releases and series.intersection(passage.series)
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", help="Sentence Transformers device (default: cpu).")
    parser.add_argument("--output", type=Path, help="Optionally persist the JSON results.")
    args = parser.parse_args()

    try:
        from sentence_transformers import CrossEncoder, SentenceTransformer
    except ImportError as exc:
        raise SystemExit(
            "Install model-backed evaluation dependencies with "
            "`python -m pip install -r requirements-experiments.txt`."
        ) from exc

    cases = load_retrieval_cases()
    corpus_passages = Corpus().passages
    passage_by_id = {passage.citation.id: passage for passage in corpus_passages}
    bm25_default = BM25EvidenceRetriever(corpus_passages)
    bm25_tuned = BM25EvidenceRetriever(corpus_passages, k1=2.0, b=0.5)

    load_start = time.perf_counter()
    dense_model = SentenceTransformer(DENSE_MODEL, device=args.device)
    cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL, device=args.device)
    model_load_seconds = time.perf_counter() - load_start

    encode_start = time.perf_counter()
    passage_embeddings = dense_model.encode(
        [passage.text for passage in corpus_passages],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    passage_embedding_by_id = {
        passage.citation.id: embedding
        for passage, embedding in zip(corpus_passages, passage_embeddings, strict=True)
    }
    passage_encoding_seconds = time.perf_counter() - encode_start

    names = [
        "bm25_default",
        "bm25_tuned_in_sample",
        "dense_bge",
        "rrf_bm25_default_dense",
        "rrf_bm25_tuned_dense",
        "bm25_default_cross_encoder",
        "rrf_default_dense_cross_encoder",
    ]
    rankings: dict[str, list[CaseRanking]] = {name: [] for name in names}
    latencies: dict[str, list[float]] = {name: [] for name in names}

    for case in cases:
        resolution = resolve_question_scope(QuestionRequest(question=case["question"]))
        if resolution.request is None:
            raise ValueError(f"Expected resolved scope for {case['id']}")
        request = resolution.request
        lexical_query = build_retrieval_query(request)
        candidates = filtered_passages(corpus_passages, request)
        candidate_ids = [passage.citation.id for passage in candidates]

        start = time.perf_counter()
        default_ids = [
            item.passage.citation.id
            for item in bm25_default.search(lexical_query, request.series, request.forecast_releases, limit=102).ranked
        ]
        default_ms = (time.perf_counter() - start) * 1000
        latencies["bm25_default"].append(default_ms)

        start = time.perf_counter()
        tuned_ids = [
            item.passage.citation.id
            for item in bm25_tuned.search(lexical_query, request.series, request.forecast_releases, limit=102).ranked
        ]
        tuned_ms = (time.perf_counter() - start) * 1000
        latencies["bm25_tuned_in_sample"].append(tuned_ms)

        start = time.perf_counter()
        query_embedding = dense_model.encode(
            QUERY_INSTRUCTION + case["question"],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        dense_scores = [float(query_embedding @ passage_embedding_by_id[identifier]) for identifier in candidate_ids]
        dense_ids = [
            identifier
            for identifier, _ in sorted(
                zip(candidate_ids, dense_scores, strict=True), key=lambda item: (-item[1], item[0])
            )
        ]
        dense_ms = (time.perf_counter() - start) * 1000
        latencies["dense_bge"].append(dense_ms)

        start = time.perf_counter()
        default_rrf_ids = reciprocal_rank_fusion([default_ids, dense_ids])
        default_fusion_ms = (time.perf_counter() - start) * 1000
        latencies["rrf_bm25_default_dense"].append(default_ms + dense_ms + default_fusion_ms)

        start = time.perf_counter()
        tuned_rrf_ids = reciprocal_rank_fusion([tuned_ids, dense_ids])
        tuned_fusion_ms = (time.perf_counter() - start) * 1000
        latencies["rrf_bm25_tuned_dense"].append(tuned_ms + dense_ms + tuned_fusion_ms)

        def cross_rerank(identifiers: list[str]) -> list[str]:
            head = identifiers[:RERANK_CANDIDATES]
            scores = cross_encoder.predict(
                [(case["question"], passage_by_id[identifier].text) for identifier in head],
                show_progress_bar=False,
            )
            reranked = [
                identifier
                for identifier, _ in sorted(
                    zip(head, scores, strict=True), key=lambda item: (-float(item[1]), item[0])
                )
            ]
            return reranked + identifiers[RERANK_CANDIDATES:]

        start = time.perf_counter()
        default_cross_ids = cross_rerank(default_ids)
        default_cross_ms = (time.perf_counter() - start) * 1000
        latencies["bm25_default_cross_encoder"].append(default_ms + default_cross_ms)

        start = time.perf_counter()
        default_rrf_cross_ids = cross_rerank(default_rrf_ids)
        rrf_cross_ms = (time.perf_counter() - start) * 1000
        latencies["rrf_default_dense_cross_encoder"].append(
            default_ms + dense_ms + default_fusion_ms + rrf_cross_ms
        )

        ids_by_name = {
            "bm25_default": default_ids,
            "bm25_tuned_in_sample": tuned_ids,
            "dense_bge": dense_ids,
            "rrf_bm25_default_dense": default_rrf_ids,
            "rrf_bm25_tuned_dense": tuned_rrf_ids,
            "bm25_default_cross_encoder": default_cross_ids,
            "rrf_default_dense_cross_encoder": default_rrf_cross_ids,
        }
        for name, identifiers in ids_by_name.items():
            rankings[name].append(
                CaseRanking(
                    identifiers=tuple(identifiers[:5]),
                    relevant=frozenset(case["relevant_passages"]),
                    hard_negatives=frozenset(case.get("hard_negative_passages", [])),
                )
            )

    output = {
        "methodology": {
            "case_count": len(cases),
            "metadata_filter_before_ranking": True,
            "bm25_query": "existing enriched lexical query",
            "model_query": "natural-language question",
            "dense_query_instruction": QUERY_INSTRUCTION,
            "rrf_k": RRF_K,
            "cross_encoder_candidate_count": RERANK_CANDIDATES,
            "warning": "All model and parameter choices are evaluated on the same 17 labels; metrics are in-sample.",
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "sentence_transformers": version("sentence-transformers"),
            "device": args.device,
            "dense_model": DENSE_MODEL,
            "dense_model_revision": model_revision(dense_model),
            "cross_encoder_model": CROSS_ENCODER_MODEL,
            "cross_encoder_model_revision": model_revision(cross_encoder),
            "model_load_seconds": round(model_load_seconds, 2),
            "passage_encoding_seconds": round(passage_encoding_seconds, 2),
        },
        "results": {
            name: {
                "metrics": summarize(rankings[name]),
                "latency": latency_summary(latencies[name]),
            }
            for name in names
        },
    }
    rendered = json.dumps(output, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
