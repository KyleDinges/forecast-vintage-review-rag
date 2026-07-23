"""Compare deterministic BM25 tokenizers on the annotated retrieval benchmark."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

import bm25s
import Stemmer
from spacy.lang.en import English

from forecast_vintage_review.corpus import Corpus
from forecast_vintage_review.retrieval import BM25EvidenceRetriever
from forecast_vintage_review.schemas import QuestionRequest
from forecast_vintage_review.services import build_retrieval_query, resolve_question_scope

from .run_deterministic_evaluation import ranking_metrics


CASES_PATH = Path(__file__).with_name("cases.json")
LEGACY_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "eia", "for", "from", "how", "in",
    "is", "it", "of", "on", "or", "our", "say", "said", "that", "the", "this", "to", "was", "we", "what", "will", "with",
}
LEGACY_PATTERN = re.compile(r"[a-z0-9]+")
SPACY_ENGLISH = English()
ENGLISH_STEMMER = Stemmer.Stemmer("english")


def legacy_tokenizer(text: str) -> list[str]:
    return [token for token in LEGACY_PATTERN.findall(text.lower()) if token not in LEGACY_STOP_WORDS]


def spacy_tokenizer(text: str) -> list[str]:
    return [token.lower_ for token in SPACY_ENGLISH.make_doc(text) if not token.is_space and not token.is_punct]


def spacy_stopword_tokenizer(text: str) -> list[str]:
    return [
        token.lower_
        for token in SPACY_ENGLISH.make_doc(text)
        if not token.is_space and not token.is_punct and not token.is_stop
    ]


def spacy_lexical_stopword_tokenizer(text: str) -> list[str]:
    return [
        token.lower_
        for token in SPACY_ENGLISH.make_doc(text)
        if (token.is_alpha or token.like_num) and not token.is_stop
    ]


def llamaindex_style_tokenizer(text: str) -> list[str]:
    """Approximate LlamaIndex's maintained bm25s English preprocessing stack."""
    return bm25s.tokenize(
        [text],
        stopwords="en",
        stemmer=ENGLISH_STEMMER,
        token_pattern=r"(?u)\b\w\w+\b",
        return_ids=False,
        show_progress=False,
    )[0]


def evaluate(tokenizer: Callable[[str], list[str]], cases: list[dict]) -> dict:
    corpus = Corpus()
    retriever = BM25EvidenceRetriever(corpus.passages, tokenizer=tokenizer)
    rankings: list[tuple[list[str], set[str]]] = []
    hard_negative_rejections: list[bool] = []

    for case in cases:
        relevant = set(case.get("relevant_passages", []))
        if not relevant:
            continue
        resolution = resolve_question_scope(QuestionRequest(question=case["question"]))
        if resolution.request is None:
            raise ValueError(f"Expected a resolved scope for {case['id']}")
        request = resolution.request
        ranked = retriever.search(
            build_retrieval_query(request),
            request.series,
            request.forecast_releases,
        ).ranked
        identifiers = [item.passage.citation.id for item in ranked]
        rankings.append((identifiers, relevant))

        hard_negatives = set(case.get("hard_negative_passages", []))
        first_relevant = next((rank for rank, identifier in enumerate(identifiers, 1) if identifier in relevant), None)
        first_negative = next((rank for rank, identifier in enumerate(identifiers, 1) if identifier in hard_negatives), None)
        hard_negative_rejections.append(
            first_negative is None or (first_relevant is not None and first_relevant < first_negative)
        )

    return {
        "retrieval_case_count": len(rankings),
        "bm25": ranking_metrics(rankings),
        "hard_negative_rejection_rate": round(
            sum(hard_negative_rejections) / len(hard_negative_rejections), 4
        ),
    }


def main() -> None:
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    variants = {
        "legacy_custom": legacy_tokenizer,
        "spacy_tokens": spacy_tokenizer,
        "spacy_stopwords": spacy_stopword_tokenizer,
        "spacy_lexical_stopwords": spacy_lexical_stopword_tokenizer,
        "llamaindex_style_bm25s": llamaindex_style_tokenizer,
    }
    sample = "What did EIA say about WTI prices of $76.50 and Henry-Hub natural gas?"
    results = {
        name: {"sample_tokens": tokenizer(sample), **evaluate(tokenizer, cases)}
        for name, tokenizer in variants.items()
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
