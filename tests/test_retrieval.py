import pytest

from forecast_vintage_review.schemas import QuestionRequest, Series
from forecast_vintage_review.services import build_retrieval_query, resolve_question_scope
from forecast_vintage_review.workflow import RETRIEVER
from forecast_vintage_review.corpus import Corpus
from forecast_vintage_review.retrieval import BM25EvidenceRetriever, _tokenize


def test_metadata_filter_removes_wrong_series_and_release_before_ranking():
    result = RETRIEVER.search("regular gasoline price", [Series.REGULAR_GASOLINE], ["2024-04"], limit=200)

    ids = {item.passage.citation.id for item in result.ranked}
    assert 75 <= result.candidate_count_before_filter <= 150
    assert result.candidate_count_after_filter == len(result.ranked)
    assert all(item.passage.citation.release == "2024-04" for item in result.ranked)
    assert all(Series.REGULAR_GASOLINE in item.passage.series for item in result.ranked)
    assert "steo-2024-04-p005-c01" not in ids


def test_question_wording_is_retained_in_the_internal_retrieval_query():
    resolution = resolve_question_scope(QuestionRequest(question="What did EIA say about WTI inventory draws in the 2024-04 release?"))

    assert resolution.request is not None
    assert "inventory draws" in build_retrieval_query(resolution.request)


def test_retriever_accepts_an_injected_tokenizer():
    calls = []

    def tokenizer(text: str) -> list[str]:
        calls.append(text)
        return text.lower().split()

    corpus = Corpus()
    retriever = BM25EvidenceRetriever(corpus.passages, tokenizer=tokenizer)
    assert len(calls) == len(corpus.passages)

    retriever.search("WTI price", [Series.WTI], ["2024-01"])
    retriever.search("WTI inventory", [Series.WTI], ["2024-01"])

    assert "WTI price" in calls
    assert len(calls) == len(corpus.passages) + 2
    assert len(retriever._index_cache) == 1


def test_repeated_query_terms_contribute_to_bm25_score():
    retriever = BM25EvidenceRetriever(Corpus().passages)

    single = retriever.search("inventory", [Series.WTI], ["2024-01"])
    repeated = retriever.search("inventory inventory", [Series.WTI], ["2024-01"])

    assert repeated.ranked[0].passage == single.ranked[0].passage
    assert repeated.ranked[0].bm25_score == pytest.approx(single.ranked[0].bm25_score * 2)


def test_filtered_index_cache_is_bounded():
    retriever = BM25EvidenceRetriever(Corpus().passages, max_cached_indexes=1)

    retriever.search("inventory", [Series.WTI], ["2024-01"])
    retriever.search("inventory", [Series.WTI], ["2024-02"])

    assert len(retriever._index_cache) == 1


def test_spacy_retrieval_tokenizer_uses_maintained_english_rules():
    tokens = _tokenize("What did EIA say about WTI at $76.50 and Henry-Hub natural gas?")

    assert tokens == ["eia", "wti", "76.50", "henry", "hub", "natural", "gas"]
