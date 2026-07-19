from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .schemas import Citation, Series, ValueRecord


ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "data" / "corpus"
FORECAST_RELEASES = ("2024-01", "2024-02", "2024-03", "2024-04", "2024-05", "2024-06")
OBSERVATION_RELEASE = "2024-12"


@dataclass(frozen=True)
class Passage:
    citation: Citation
    series: tuple[Series, ...]
    text: str


class Corpus:
    def __init__(self) -> None:
        values_payload = json.loads((CORPUS_DIR / "values.json").read_text(encoding="utf-8"))
        passages_payload = json.loads((CORPUS_DIR / "passages.json").read_text(encoding="utf-8"))
        self.version = values_payload["corpus_version"]
        self.passage_version = passages_payload["corpus_version"]
        self.sources = values_payload["sources"]
        self.passage_sources = passages_payload.get("sources", [])
        self.values = [ValueRecord.model_validate(value) for value in values_payload["values"]]
        self._value_index = {(value.series, value.release, value.target_month): value for value in self.values}
        self.passages = [
            Passage(
                citation=Citation(
                    id=item["id"], release=item["release"], section=item["section"], page=item.get("page"),
                    excerpt=item["text"], source_url=item["source_url"], source_checksum=item["source_checksum"],
                ),
                series=tuple(Series(series) for series in item["series"]),
                text=item["text"],
            )
            for item in passages_payload["passages"]
        ]

    def value(self, series: Series, release: str, target_month: str) -> ValueRecord | None:
        return self._value_index.get((series, release, target_month))

    def metadata(self) -> dict:
        """Summarize committed source coverage and manifest verification for the public API."""
        return {
            "corpus_version": self.version,
            "passage_corpus_version": self.passage_version,
            "source_manifest_status": "committed-fixed-corpus",
            "forecast_releases": list(FORECAST_RELEASES),
            "observation_release": OBSERVATION_RELEASE,
            "series": [series.value for series in Series],
            "source_count": len(self.sources),
            "value_record_count": len(self.values),
            "passage_count": len(self.passages),
            "passage_source_count": len(self.passage_sources),
            "passage_releases": sorted({passage.citation.release for passage in self.passages}),
        }
