"""Build the committed derived EIA Table 2 corpus from downloaded archive workbooks.

This is a developer-only refresh tool. The application never downloads source data
at startup; it loads the versioned output under data/corpus instead.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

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
    return records, {"release": release, "url": BASE_URL.format(stem=RELEASES[release]), "sha256": workbook_sha256(path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    values: list[dict] = []
    sources: list[dict] = []
    for release, stem in RELEASES.items():
        path = args.source_dir / f"{stem}_base.xlsx"
        release_values, source = extract_release(release, path)
        values.extend(release_values)
        sources.append(source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"corpus_version": "2024.1", "values": values, "sources": sources}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
