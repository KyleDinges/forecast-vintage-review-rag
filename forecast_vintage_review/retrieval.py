"""Transparent BM25 retrieval over the fixed, attributed EIA passage corpus."""

from __future__ import annotations

from dataclasses import dataclass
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


class BM25EvidenceRetriever:
    """Filter passages by fixed metadata before ranking them with BM25."""

    def __init__(self, passages: list[Passage], tokenizer: Tokenizer = _tokenize) -> None:
        self.passages = passages
        self.tokenizer = tokenizer

    def search(self, query: str, series: list[Series], releases: list[str], limit: int = 5) -> RetrievalResult:
        """Return top matching passages after mandatory series and release filtering."""
        allowed_series = set(series)
        allowed_releases = set(releases)
        candidates = [
            passage for passage in self.passages
            if passage.citation.release in allowed_releases and allowed_series.intersection(passage.series)
        ]
        if not candidates:
            return RetrievalResult(len(self.passages), 0, [])
        tokenized_candidates = [self.tokenizer(candidate.text) for candidate in candidates]
        matched_query_terms = set(self.tokenizer(query))
        scores = BM25Okapi(tokenized_candidates).get_scores(list(matched_query_terms))
        ranked = sorted(
            (
                RetrievedPassage(
                    passage=candidate,
                    bm25_score=float(score),
                    matched_terms=tuple(sorted(matched_query_terms.intersection(tokens))),
                )
                for candidate, tokens, score in zip(candidates, tokenized_candidates, scores, strict=True)
            ),
            key=lambda result: result.bm25_score,
            reverse=True,
        )
        return RetrievalResult(len(self.passages), len(candidates), ranked[:limit])

    def retrieve(self, query: str, series: list[Series], releases: list[str], limit: int = 5) -> list[RetrievedPassage]:
        """Compatibility helper for callers that need only the ranked passages."""
        return self.search(query, series, releases, limit).ranked
