"""Verify required fixed-corpus coverage before tests or a release build."""

from forecast_vintage_review.corpus import Corpus, FORECAST_RELEASES, OBSERVATION_RELEASE
from forecast_vintage_review.schemas import Series


def main() -> None:
    corpus = Corpus()
    assert corpus.version == "2024.1"
    assert corpus.passage_version == corpus.version
    assert len(corpus.sources) == 7
    assert 75 <= len(corpus.passages) <= 150
    assert {source["release"] for source in corpus.passage_sources} == set(FORECAST_RELEASES)
    sources_by_checksum = {source["sha256"]: source for source in corpus.passage_sources}
    assert len(sources_by_checksum) == len(corpus.passage_sources)
    assert {series for passage in corpus.passages for series in passage.series} == set(Series)
    assert {
        (passage.citation.release, series)
        for passage in corpus.passages
        for series in passage.series
    } == {(release, series) for release in FORECAST_RELEASES for series in Series}
    assert len({passage.citation.id for passage in corpus.passages}) == len(corpus.passages)
    for passage in corpus.passages:
        source = sources_by_checksum[passage.citation.source_checksum]
        assert passage.citation.source_url == source["url"]
        assert passage.citation.page and passage.citation.page > 0
        assert passage.citation.page <= source["page_count"]
        assert passage.citation.section
        assert passage.text
    for series in Series:
        for release in (*FORECAST_RELEASES, OBSERVATION_RELEASE):
            assert corpus.value(series, release, "2024-11") is not None
    print("Fixed corpus verification passed.")


if __name__ == "__main__":
    main()
