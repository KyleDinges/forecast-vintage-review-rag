"""Verify required fixed-corpus coverage before tests or a release build."""

from forecast_vintage_review.corpus import Corpus, FORECAST_RELEASES, OBSERVATION_RELEASE
from forecast_vintage_review.schemas import Series


def main() -> None:
    corpus = Corpus()
    assert corpus.version == "2024.1"
    assert len(corpus.sources) == 7
    assert corpus.passages
    for series in Series:
        for release in (*FORECAST_RELEASES, OBSERVATION_RELEASE):
            assert corpus.value(series, release, "2024-11") is not None
    print("Fixed corpus verification passed.")


if __name__ == "__main__":
    main()
