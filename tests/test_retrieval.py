from forecast_vintage_review.schemas import QuestionRequest, Series
from forecast_vintage_review.services import build_retrieval_query, resolve_question_scope
from forecast_vintage_review.workflow import RETRIEVER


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
