"""Build the fixed v1, attributed passage corpus from local EIA STEO PDFs.

This developer-only ingestion command reads PDFs that were deliberately downloaded
to a local directory. The application never downloads or parses PDFs at startup.
It is intentionally limited to the January-June 2024 releases in ``RELEASES``;
it is not a general STEO archive ingestion tool.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from pypdf import PdfReader


RELEASES = {
    "2024-01": "jan24",
    "2024-02": "feb24",
    "2024-03": "mar24",
    "2024-04": "apr24",
    "2024-05": "may24",
    "2024-06": "jun24",
}
SOURCE_URL = "https://www.eia.gov/outlooks/steo/archives/{stem}.pdf"
SERIES_PATTERNS = {
    "wti": re.compile(r"\b(wti|brent|crude oil|oil prices?|petroleum markets?)\b", re.IGNORECASE),
    "henry_hub": re.compile(r"\b(henry hub|natural gas|mmbtu|billion cubic feet|bcf)\b", re.IGNORECASE),
    "regular_gasoline": re.compile(r"\b(retail gasoline|gasoline prices?|motor gasoline)\b", re.IGNORECASE),
}
SECTION_PATTERNS = (
    ("Overview", re.compile(r"\bOverview\b", re.IGNORECASE)),
    ("Global Oil Markets", re.compile(r"\bGlobal Oil Markets\b", re.IGNORECASE)),
    ("Petroleum and Other Liquids", re.compile(r"\bPetroleum and Other Liquids\b", re.IGNORECASE)),
    ("Natural Gas", re.compile(r"\bNatural Gas\b", re.IGNORECASE)),
    ("Electricity, Coal, and Renewables", re.compile(r"\bElectricity, Coal, and Renewables\b", re.IGNORECASE)),
    ("Macroeconomic Assumptions", re.compile(r"\bMacroeconomic Assumptions\b", re.IGNORECASE)),
    ("Weather", re.compile(r"\bWeather\b", re.IGNORECASE)),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean_text(text: str) -> str:
    """Remove repeated PDF headers/footers while preserving narrative text."""
    lines = []
    for line in text.splitlines():
        normalized = re.sub(r"\s+", " ", line).strip()
        if not normalized or "U.S. Energy Information Administration | Short-Term Energy Outlook" in normalized:
            continue
        if normalized.startswith("www.eia.gov | U.S. Energy Information Administration"):
            continue
        lines.append(normalized)
    return " ".join(lines)


def section_for(raw_text: str) -> str | None:
    """Return a section only when the PDF extractor emitted it as its own heading line."""
    heading_lines = {re.sub(r"\s+", " ", line).strip() for line in raw_text.splitlines() if line.strip()}
    for section, pattern in SECTION_PATTERNS:
        if any(pattern.fullmatch(line) for line in heading_lines):
            return section
    return None


def series_for(text: str) -> list[str]:
    """Attach only supported series whose source vocabulary appears in the chunk."""
    return [series for series, pattern in SERIES_PATTERNS.items() if pattern.search(text)]


def chunk_text(text: str, max_words: int, overlap_words: int) -> list[str]:
    """Split extracted narrative consistently, preferring sentence boundaries."""
    sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", text) if sentence.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_words = 0
    for sentence in sentences:
        sentence_words = sentence.split()
        if current and current_words + len(sentence_words) > max_words:
            chunks.append(" ".join(current))
            overlap = " ".join(current).split()[-overlap_words:]
            current = [" ".join(overlap)] if overlap else []
            current_words = len(overlap)
        current.append(sentence)
        current_words += len(sentence_words)
    if current:
        chunks.append(" ".join(current))
    return chunks


def build_passages(source_dir: Path, min_page: int, max_page: int, max_words: int, overlap_words: int) -> tuple[list[dict], list[dict]]:
    """Extract, tag, and chunk the narrative pages of each committed release."""
    passages: list[dict] = []
    sources: list[dict] = []
    for release, stem in RELEASES.items():
        path = source_dir / f"{stem}.pdf"
        if not path.exists():
            raise FileNotFoundError(f"Missing local PDF: {path}")
        checksum = sha256(path)
        reader = PdfReader(path)
        sources.append({
            "release": release,
            "file": path.name,
            "url": SOURCE_URL.format(stem=stem),
            "sha256": checksum,
            "page_count": len(reader.pages),
        })
        current_section = "Report narrative"
        for page_number in range(min_page, min(max_page, len(reader.pages)) + 1):
            raw_text = reader.pages[page_number - 1].extract_text() or ""
            current_section = section_for(raw_text) or current_section
            page_text = clean_text(raw_text)
            if not page_text:
                continue
            for chunk_number, chunk in enumerate(chunk_text(page_text, max_words, overlap_words), start=1):
                series = series_for(chunk)
                if not series:
                    continue
                passages.append({
                    "id": f"steo-{release}-p{page_number:03d}-c{chunk_number:02d}",
                    "release": release,
                    "section": current_section,
                    "page": page_number,
                    "series": series,
                    "source_url": SOURCE_URL.format(stem=stem),
                    "source_checksum": checksum,
                    "text": chunk,
                })
    return passages, sources


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the fixed v1 January-June 2024 EIA report-passage corpus from local PDFs.")
    parser.add_argument("--source-dir", type=Path, required=True, help="Directory containing jan24.pdf through jun24.pdf.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--corpus-version", default="2024.1")
    parser.add_argument("--min-page", type=int, default=3)
    parser.add_argument("--max-page", type=int, default=16)
    parser.add_argument("--max-words", type=int, default=280)
    parser.add_argument("--overlap-words", type=int, default=40)
    parser.add_argument("--min-chunks", type=int, default=75)
    parser.add_argument("--max-chunks", type=int, default=150)
    args = parser.parse_args()

    passages, sources = build_passages(args.source_dir, args.min_page, args.max_page, args.max_words, args.overlap_words)
    if not args.min_chunks <= len(passages) <= args.max_chunks:
        raise ValueError(f"Expected {args.min_chunks}-{args.max_chunks} tagged chunks, generated {len(passages)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "corpus_version": args.corpus_version,
                "chunking": {"min_page": args.min_page, "max_page": args.max_page, "max_words": args.max_words, "overlap_words": args.overlap_words},
                "sources": sources,
                "passages": passages,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(passages)} tagged passages from {len(sources)} local PDFs to {args.out}")


if __name__ == "__main__":
    main()
