"""Transparent BM25 retrieval over the fixed, attributed EIA passage corpus."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock
from typing import Callable

from rank_bm25 import BM25Okapi
from spacy.lang.en import English

from .corpus import Passage
from .schemas import Series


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
    reranker_score: float | None = None


@dataclass(frozen=True)
class RetrievalResult:
    """Ranked candidates plus counts that make metadata filtering inspectable."""

    candidate_count_before_filter: int
    candidate_count_after_filter: int
    ranked: list[RetrievedPassage]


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
    ) -> None:
        if max_cached_indexes < 1:
            raise ValueError("max_cached_indexes must be at least 1")
        self.passages = tuple(passages)
        self.tokenizer = tokenizer
        self._tokenized_passages = tuple(tuple(tokenizer(passage.text)) for passage in self.passages)
        self._index_cache: OrderedDict[FilterKey, _FilteredIndex] = OrderedDict()
        self._max_cached_indexes = max_cached_indexes
        self._cache_lock = Lock()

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
                bm25=BM25Okapi([list(tokens) for tokens in tokenized_passages]) if tokenized_passages else None,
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
