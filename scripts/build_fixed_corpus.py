"""Build the fixed v1 EIA Table 2 corpus from seven pinned archive workbooks.

This is a developer-only refresh tool. The application never downloads source data
at startup; it loads the versioned output under data/corpus instead. It is not a
general STEO downloader: the January-June 2024 forecast vintages, December 2024
observation snapshot, and three supported price series are intentional v1 scope.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

import pandas as pd


RELEASES = {
    "2024-01": "jan24",
    "2024-02": "feb24",
    "2024-03": "mar24",
    "2024-04": "apr24",
    "2024-05": "may24",
    "2024-06": "jun24",
    "2024-12": "dec24",
}
SERIES = {
    "wti": (("WTIPUUS",), "WTI spot price", "dollars per barrel", "WTIPUUS"),
    "henry_hub": (("NGHHUUS",), "Henry Hub natural-gas price", "dollars per million Btu", "NGHHUUS"),
    # EIA added a source-system suffix in the December workbook. Preserve a
    # stable public series code while recognizing the release-specific alias.
    "regular_gasoline": (("MGRARUS", "MGRARUS_$"), "U.S. regular gasoline price", "dollars per gallon", "MGRARUS"),
}
BASE_URL = "https://www.eia.gov/outlooks/steo/archives/{stem}_base.xlsx"
# Archive contents are pinned so a refresh cannot silently accept a revised EIA
# workbook. These checksums match the committed numerical corpus provenance.
WORKBOOK_SHA256 = {
    "2024-01": "663ee3c648d2e88dad48dd1efd2557df99c811afe4afcc2094ed92c988fb53a9",
    "2024-02": "dc3742fe43299f5288533d328c86c8435bc8223d92e26ad418ee276b2890aae3",
    "2024-03": "0f168cec985f5511c93b6238cfc27cacf4df1f2dd890ce01d23fd1e81c30b513",
    "2024-04": "144ffbf52092468b4bccdd58b94dfacf4b603351ec7dba54fafb1d4b8b6a9095",
    "2024-05": "b26d58c911a0878fd615aedd164a2d4796927146c45654d90edcb457ca57f8ea",
    "2024-06": "12cd939ba0d9d6b559d56d40cc0650e99c57d249fff1ecc691af601a2e0de636",
    "2024-12": "b650cb965a38a67e8b5e2f4d8df794b8ddfab6a429fca551cc1c7ff404ffb396",
}


def normalized_month(value: object) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).replace(".0", "")
    if len(text) == 6 and text.isdigit():
        return f"{text[:4]}-{text[4:]}"
    return None


def status(value: object) -> str:
    # EIA's Dates sheet provides a historical flag. This corpus never invents
    # an estimated state: it appears only if a source-specific marker is added.
    return "historical" if int(value or 0) == 1 else "forecast"


def workbook_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive_url(release: str) -> str:
    return BASE_URL.format(stem=RELEASES[release])


def verify_workbook_checksum(release: str, path: Path) -> None:
    """Fail unless a workbook matches the source artifact pinned for its release."""
    actual_sha256 = workbook_sha256(path)
    expected_sha256 = WORKBOOK_SHA256[release]
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"Workbook {path.name} did not match the pinned SHA-256: "
            f"expected {expected_sha256}, got {actual_sha256}"
        )


def download_workbook(release: str, path: Path) -> None:
    """Download one pinned archive workbook atomically to a developer-supplied directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(archive_url(release), headers={"User-Agent": "forecast-vintage-review-corpus-builder"})
    temporary_path: Path | None = None
    try:
        with urlopen(request, timeout=60) as response, NamedTemporaryFile("wb", delete=False, dir=path.parent) as temporary:
            temporary_path = Path(temporary.name)
            while block := response.read(1024 * 1024):
                temporary.write(block)
        verify_workbook_checksum(release, temporary_path)
        temporary_path.replace(path)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def require_workbook(release: str, path: Path, download_missing: bool) -> None:
    if not path.exists():
        if not download_missing:
            raise FileNotFoundError(
                f"Missing source workbook: {path}. Re-run with --download-missing "
                "or download the pinned EIA archive workbook yourself."
            )
        download_workbook(release, path)
    verify_workbook_checksum(release, path)


def normalize_value(series_id: str, raw_value: float) -> tuple[float, str, str | None]:
    """Return canonical value, source unit, and explicit normalization note."""
    if series_id == "regular_gasoline":
        if raw_value >= 20:
            return raw_value / 100, "cents per gallon", "converted cents per gallon to dollars per gallon"
        return raw_value, "dollars per gallon", None
    return raw_value, SERIES[series_id][2], None


def extract_release(release: str, path: Path) -> tuple[list[dict], dict]:
    dates = pd.read_excel(path, sheet_name="Dates", header=None)
    table = pd.read_excel(path, sheet_name="2tab", header=None)
    date_map = {
        column: (month, status(dates.iloc[12, column]))
        for column in range(2, dates.shape[1])
        if (month := normalized_month(dates.iloc[10, column])) and month.startswith("2024-")
    }
    records: list[dict] = []
    for series_id, (eia_codes, label, unit, canonical_code) in SERIES.items():
        rows = table.index[table.iloc[:, 0].astype(str).str.strip().isin(eia_codes)].tolist()
        if len(rows) != 1:
            raise ValueError(f"Expected exactly one {canonical_code} row in {path.name}; found {len(rows)}")
        row = rows[0]
        for column, (target_month, value_status) in date_map.items():
            value = table.iloc[row, column]
            if pd.isna(value):
                continue
            raw_value = float(value)
            canonical_value, source_unit, normalization = normalize_value(series_id, raw_value)
            records.append(
                {
                    "series": series_id,
                    "series_label": label,
                    "eia_series_code": canonical_code,
                    "release": release,
                    "target_month": target_month,
                    "value": round(canonical_value, 6),
                    "source_value": round(raw_value, 6),
                    "source_unit": source_unit,
                    "normalization": normalization,
                    "value_status": value_status,
                    "unit": unit,
                    "source": {"workbook": path.name, "sheet": "2tab", "row": int(row) + 1, "column": int(column) + 1},
                }
            )
    return records, {"release": release, "url": archive_url(release), "sha256": workbook_sha256(path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild the fixed v1 January-June/December 2024 EIA numerical corpus.")
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--download-missing",
        action="store_true",
        help="Download missing EIA archive workbooks and verify their pinned SHA-256 checksums.",
    )
    args = parser.parse_args()
    values: list[dict] = []
    sources: list[dict] = []
    for release, stem in RELEASES.items():
        path = args.source_dir / f"{stem}_base.xlsx"
        require_workbook(release, path, args.download_missing)
        release_values, source = extract_release(release, path)
        values.extend(release_values)
        sources.append(source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"corpus_version": "2024.1", "values": values, "sources": sources}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
