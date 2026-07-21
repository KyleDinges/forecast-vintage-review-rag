"""Build the fixed v1, attributed passage corpus from pinned EIA STEO PDFs.

This developer-only ingestion command reads local PDFs and can download missing
ones only when explicitly requested. The application never downloads or parses PDFs at startup.
It is intentionally limited to the January-June 2024 releases in ``RELEASES``;
it is not a general STEO archive ingestion tool.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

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
# Archive contents are pinned so a refresh cannot silently accept a revised EIA
# report. These checksums match the committed passage-corpus provenance.
PDF_SHA256 = {
    "2024-01": "9e40e79da9b3c9940d016331cfac5e616ead2f6010f932dade7db4fd256070f9",
    "2024-02": "ccd489d996d6f1242902d86e8e2542dc3c97d617012fb36ce7e4b6a9db5d1dff",
    "2024-03": "491253850bb0d29d70ab57cae69c2a5ad3ad3806ee49909f6839009da625997f",
    "2024-04": "65ed34fd94518cd2c9a181ce60c2050ea519c118028faec466490af0d49105fc",
    "2024-05": "49db6a63d54bf144f8a6a273b8ce8f7b7d78b3141556b88e8f3a385614ec5df2",
    "2024-06": "c5d5fa5314be8dc614f590ad74f17ff30ed6f43b1d2021b0ca94c636e00625a1",
}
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


def archive_url(release: str) -> str:
    return SOURCE_URL.format(stem=RELEASES[release])


def verify_pdf_checksum(release: str, path: Path) -> None:
    """Fail unless a PDF matches the source artifact pinned for its release."""
    actual_sha256 = sha256(path)
    expected_sha256 = PDF_SHA256[release]
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"PDF {path.name} did not match the pinned SHA-256: "
            f"expected {expected_sha256}, got {actual_sha256}"
        )


def download_pdf(release: str, path: Path) -> None:
    """Download one pinned report PDF atomically to a developer-supplied directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(archive_url(release), headers={"User-Agent": "forecast-vintage-review-corpus-builder"})
    temporary_path: Path | None = None
    try:
        with urlopen(request, timeout=60) as response, NamedTemporaryFile("wb", delete=False, dir=path.parent) as temporary:
            temporary_path = Path(temporary.name)
            while block := response.read(1024 * 1024):
                temporary.write(block)
        verify_pdf_checksum(release, temporary_path)
        temporary_path.replace(path)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def require_pdf(release: str, path: Path, download_missing: bool) -> None:
    if not path.exists():
        if not download_missing:
            raise FileNotFoundError(
                f"Missing source PDF: {path}. Re-run with --download-missing "
                "or download the pinned EIA archive PDF yourself."
            )
        download_pdf(release, path)
    verify_pdf_checksum(release, path)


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


def pack_sentences(sentences: list[str], max_words: int, overlap_words: int) -> list[str]:
    """Pack a sentence sequence into overlapping chunks using the fixed word budget."""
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


@lru_cache(maxsize=1)
def spacy_sentencizer():
    """Create the lightweight, deterministic English rule-based sentence pipeline once."""
    from spacy.lang.en import English

    nlp = English()
    nlp.add_pipe("sentencizer")
    return nlp


def chunk_text(text: str, max_words: int, overlap_words: int) -> list[str]:
    """Use spaCy's rule-based English sentencizer with the fixed word packing."""
    document = spacy_sentencizer()(text)
    return pack_sentences([sentence.text.strip() for sentence in document.sents if sentence.text.strip()], max_words, overlap_words)


def build_passages(
    source_dir: Path,
    min_page: int,
    max_page: int,
    max_words: int,
    overlap_words: int,
    download_missing: bool,
) -> tuple[list[dict], list[dict]]:
    """Extract, tag, and chunk the narrative pages of each committed release."""
    passages: list[dict] = []
    sources: list[dict] = []
    for release, stem in RELEASES.items():
        path = source_dir / f"{stem}.pdf"
        require_pdf(release, path, download_missing)
        checksum = sha256(path)
        reader = PdfReader(path)
        sources.append({
            "release": release,
            "file": path.name,
            "url": archive_url(release),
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
            for chunk_number, chunk in enumerate(
                chunk_text(page_text, max_words, overlap_words),
                start=1,
            ):
                series = series_for(chunk)
                if not series:
                    continue
                passages.append({
                    "id": f"steo-{release}-p{page_number:03d}-c{chunk_number:02d}",
                    "release": release,
                    "section": current_section,
                    "page": page_number,
                    "series": series,
                    "source_url": archive_url(release),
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
    parser.add_argument(
        "--download-missing",
        action="store_true",
        help="Download missing EIA archive PDFs and verify their pinned SHA-256 checksums.",
    )
    args = parser.parse_args()

    passages, sources = build_passages(
        args.source_dir,
        args.min_page,
        args.max_page,
        args.max_words,
        args.overlap_words,
        args.download_missing,
    )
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
