"""Transparent BM25 retrieval over the fixed, attributed EIA passage corpus."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock
from typing import Callable, Protocol

import numpy as np

from rank_bm25 import BM25Okapi
from spacy.lang.en import English

from .corpus import Passage
from .schemas import Series
from .similarity import normalized_dot_product


ENGLISH = English()

def _tokenize(text: str) -> list[str]:
    """Use spaCy's maintained English rules for deterministic BM25 terms."""
    return [
        token.lower_
        for token in ENGLISH.make_doc(text)
        if (token.is_alpha or token.like_num) and not token.is_stop
    ]


Tokenizer = Callable[[str], list[str]]
FilterKey = tuple[frozenset[Series], frozenset[str]]


@dataclass(frozen=True)
class RetrievedPassage:
    """A corpus passage selected by BM25 with inspectable score and provenance."""

    passage: Passage
    bm25_score: float
    matched_terms: tuple[str, ...]
    dense_score: float | None = None
    reranker_score: float | None = None


@dataclass(frozen=True)
class RetrievalResult:
    """Ranked candidates plus counts that make metadata filtering inspectable."""

    candidate_count_before_filter: int
    candidate_count_after_filter: int
    ranked: list[RetrievedPassage]
    retrieval_method: str = "bm25"
    fallback_reason: str | None = None


@dataclass(frozen=True)
class _FilteredIndex:
    passages: tuple[Passage, ...]
    tokenized_passages: tuple[tuple[str, ...], ...]
    bm25: BM25Okapi | None


class BM25EvidenceRetriever:
    """Filter passages by fixed metadata before ranking them with BM25."""

    def __init__(
        self,
        passages: list[Passage],
        tokenizer: Tokenizer = _tokenize,
        max_cached_indexes: int = 128,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if max_cached_indexes < 1:
            raise ValueError("max_cached_indexes must be at least 1")
        self.passages = tuple(passages)
        self.tokenizer = tokenizer
        self._tokenized_passages = tuple(tuple(tokenizer(passage.text)) for passage in self.passages)
        self._index_cache: OrderedDict[FilterKey, _FilteredIndex] = OrderedDict()
        self._max_cached_indexes = max_cached_indexes
        self._cache_lock = Lock()
        self.k1 = k1
        self.b = b

    def _filtered_index(self, series: list[Series], releases: list[str]) -> _FilteredIndex:
        """Build each metadata-filtered BM25 index once and retain recent combinations."""
        key = (frozenset(series), frozenset(releases))
        with self._cache_lock:
            cached = self._index_cache.pop(key, None)
            if cached is not None:
                self._index_cache[key] = cached
                return cached

            allowed_series, allowed_releases = key
            selected = [
                (passage, tokens)
                for passage, tokens in zip(self.passages, self._tokenized_passages, strict=True)
                if passage.citation.release in allowed_releases and allowed_series.intersection(passage.series)
            ]
            passages = tuple(passage for passage, _ in selected)
            tokenized_passages = tuple(tokens for _, tokens in selected)
            filtered = _FilteredIndex(
                passages=passages,
                tokenized_passages=tokenized_passages,
                bm25=(
                    BM25Okapi(
                        [list(tokens) for tokens in tokenized_passages],
                        k1=self.k1,
                        b=self.b,
                    )
                    if tokenized_passages
                    else None
                ),
            )
            self._index_cache[key] = filtered
            if len(self._index_cache) > self._max_cached_indexes:
                self._index_cache.popitem(last=False)
            return filtered

    def search(self, query: str, series: list[Series], releases: list[str], limit: int = 5) -> RetrievalResult:
        """Return top matching passages after mandatory series and release filtering."""
        filtered = self._filtered_index(series, releases)
        if filtered.bm25 is None:
            return RetrievalResult(len(self.passages), 0, [])
        query_tokens = self.tokenizer(query)
        matched_query_terms = set(query_tokens)
        scores = filtered.bm25.get_scores(query_tokens)
        ranked = sorted(
            (
                RetrievedPassage(
                    passage=candidate,
                    bm25_score=float(score),
                    matched_terms=tuple(sorted(matched_query_terms.intersection(tokens))),
                )
                for candidate, tokens, score in zip(
                    filtered.passages,
                    filtered.tokenized_passages,
                    scores,
                    strict=True,
                )
            ),
            key=lambda result: result.bm25_score,
            reverse=True,
        )
        return RetrievalResult(len(self.passages), len(filtered.passages), ranked[:limit])

    def retrieve(self, query: str, series: list[Series], releases: list[str], limit: int = 5) -> list[RetrievedPassage]:
        """Compatibility helper for callers that need only the ranked passages."""
        return self.search(query, series, releases, limit).ranked


class DenseEncoder(Protocol):
    """Minimal interface needed from a local sentence embedding model."""

    def encode(self, sentences, **kwargs): ...


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Fuse complete rankings without comparing incompatible score scales."""
    scores: dict[str, float] = {}
    first_seen: dict[str, tuple[int, int]] = {}
    for ranking_index, ranking in enumerate(rankings):
        seen_in_ranking: set[str] = set()
        for rank, identifier in enumerate(ranking, 1):
            if identifier in seen_in_ranking:
                continue
            seen_in_ranking.add(identifier)
            scores[identifier] = scores.get(identifier, 0.0) + 1 / (k + rank)
            first_seen.setdefault(identifier, (ranking_index, rank))
    return sorted(scores, key=lambda identifier: (-scores[identifier], first_seen[identifier], identifier))


class HybridEvidenceRetriever:
    """Default BM25 retrieval fused with a revision-pinned local dense model."""

    QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

    def __init__(
        self,
        bm25: BM25EvidenceRetriever,
        dense_encoder: DenseEncoder | None = None,
        passage_embeddings: np.ndarray | None = None,
        rrf_k: int = 60,
        dense_fallback_reason: str | None = None,
    ) -> None:
        self.bm25 = bm25
        self.passages = bm25.passages
        self._dense_encoder = dense_encoder
        self._passage_embeddings = passage_embeddings
        self.rrf_k = rrf_k
        self._dense_fallback_reason = dense_fallback_reason

    @property
    def hybrid_available(self) -> bool:
        """Report whether both locally loaded dense components are ready."""
        return self._dense_encoder is not None and self._passage_embeddings is not None

    def search(
        self,
        lexical_query: str,
        series: list[Series],
        releases: list[str],
        limit: int = 5,
        semantic_query: str | None = None,
    ) -> RetrievalResult:
        """Metadata-filter, independently rank, then fuse BM25 and dense results."""
        lexical = self.bm25.search(lexical_query, series, releases, limit=len(self.passages))
        if self._dense_encoder is None or self._passage_embeddings is None:
            return RetrievalResult(
                lexical.candidate_count_before_filter,
                lexical.candidate_count_after_filter,
                lexical.ranked[:limit],
                fallback_reason=(
                    self._dense_fallback_reason
                    or "Local dense retrieval artifacts are unavailable; used BM25."
                ),
            )

        allowed_releases = set(releases)
        allowed_series = set(series)
        selected_indices = [
            index
            for index, passage in enumerate(self.passages)
            if passage.citation.release in allowed_releases
            and allowed_series.intersection(passage.series)
        ]
        query_embedding = np.asarray(
            self._dense_encoder.encode(
                self.QUERY_INSTRUCTION + (semantic_query or lexical_query),
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        )
        dense_scores = {
            self.passages[index].citation.id: normalized_dot_product(
                query_embedding,
                self._passage_embeddings[index],
            )
            for index in selected_indices
        }
        dense_ids = sorted(dense_scores, key=lambda identifier: (-dense_scores[identifier], identifier))
        lexical_by_id = {item.passage.citation.id: item for item in lexical.ranked}
        fused_ids = reciprocal_rank_fusion([list(lexical_by_id), dense_ids], self.rrf_k)
        ranked = [
            RetrievedPassage(
                passage=lexical_by_id[identifier].passage,
                bm25_score=lexical_by_id[identifier].bm25_score,
                matched_terms=lexical_by_id[identifier].matched_terms,
                dense_score=dense_scores[identifier],
            )
            for identifier in fused_ids[:limit]
        ]
        return RetrievalResult(
            lexical.candidate_count_before_filter,
            lexical.candidate_count_after_filter,
            ranked,
            retrieval_method="bm25_dense_rrf",
        )
