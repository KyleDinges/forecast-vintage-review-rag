"""Transparent BM25 retrieval over the fixed, attributed EIA passage corpus."""

from __future__ import annotations

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from .corpus import Passage
from .schemas import Series


def _tokenize(text: str) -> list[str]:
    """Normalize text into simple lexical tokens for deterministic BM25 scoring."""
    return re.findall(r"[a-z0-9]+", text.lower())


@dataclass(frozen=True)
class RetrievedPassage:
    """A corpus passage selected by BM25 with inspectable score and provenance."""

    passage: Passage
    score: float
    matched_terms: tuple[str, ...]


class BM25EvidenceRetriever:
    """Filter passages by fixed metadata before ranking them with BM25."""

    def __init__(self, passages: list[Passage]) -> None:
        self.passages = passages

    def retrieve(self, query: str, series: list[Series], releases: list[str], limit: int = 4) -> list[RetrievedPassage]:
        """Return top matching passages after series and release filters are applied."""
        allowed_series = set(series)
        allowed_releases = set(releases)
        candidates = [
            passage for passage in self.passages
            if passage.citation.release in allowed_releases and allowed_series.intersection(passage.series)
        ]
        if not candidates:
            return []
        tokenized_candidates = [_tokenize(candidate.text) for candidate in candidates]
        query_tokens = set(_tokenize(query))
        scores = BM25Okapi(tokenized_candidates).get_scores(list(query_tokens))
        ranked = sorted(
            (
                RetrievedPassage(
                    passage=candidate,
                    score=float(score),
                    matched_terms=tuple(sorted(query_tokens.intersection(tokens))),
                )
                for candidate, tokens, score in zip(candidates, tokenized_candidates, scores, strict=True)
            ),
            key=lambda result: result.score,
            reverse=True,
        )
        return ranked[:limit]
