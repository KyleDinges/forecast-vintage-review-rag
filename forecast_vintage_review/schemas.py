from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator


class ValueStatus(str, Enum):
    HISTORICAL = "historical"
    FORECAST = "forecast"
    ESTIMATED = "estimated"


class QueryStatus(str, Enum):
    RESOLVED = "resolved"
    AMBIGUOUS = "ambiguous"
    UNSUPPORTED = "unsupported"


class GroundingStatus(str, Enum):
    GROUNDED = "grounded"
    QUALIFIED = "qualified"
    INSUFFICIENT = "insufficient"


class Series(str, Enum):
    WTI = "wti"
    HENRY_HUB = "henry_hub"
    REGULAR_GASOLINE = "regular_gasoline"


class ReviewIntent(str, Enum):
    ERROR = "error"
    REVISION = "revision"
    CONTEXT = "context"
    COMBINED = "combined"


class RevisionPair(BaseModel):
    earlier_release: str
    later_release: str

    @model_validator(mode="after")
    def ordered(self) -> "RevisionPair":
        if self.earlier_release >= self.later_release:
            raise ValueError("earlier_release must precede later_release")
        return self


class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    series: list[Series] = Field(min_length=1, max_length=3)
    forecast_releases: list[str] = Field(min_length=1, max_length=6)
    target_months: list[str] = Field(min_length=1, max_length=12)
    intent: ReviewIntent = ReviewIntent.COMBINED
    revision_pair: RevisionPair | None = None
    debug: bool = False
    _retrieval_text: str | None = PrivateAttr(default=None)

    @property
    def retrieval_text(self) -> str | None:
        """Return question wording attached internally after scope resolution."""
        return self._retrieval_text

    def attach_retrieval_text(self, text: str) -> None:
        """Attach internal retrieval wording without exposing an API input field."""
        self._retrieval_text = text

    @model_validator(mode="after")
    def unique_values(self) -> "ReviewRequest":
        if len(set(self.series)) != len(self.series):
            raise ValueError("series values must be unique")
        if sorted(self.forecast_releases) != self.forecast_releases or len(set(self.forecast_releases)) != len(self.forecast_releases):
            raise ValueError("forecast_releases must be unique and chronological")
        if len(set(self.target_months)) != len(self.target_months):
            raise ValueError("target_months must be unique")
        return self


class QuestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=3, max_length=500)
    debug: bool = False


class ScopeResolution(BaseModel):
    status: QueryStatus
    message: str
    request: ReviewRequest | None = Field(default=None, exclude=True)


class ValueProvenance(BaseModel):
    workbook: str
    sheet: str
    row: int
    column: int


class ValueRecord(BaseModel):
    series: Series
    series_label: str
    eia_series_code: str
    release: str
    target_month: str
    value: float
    source_value: float
    source_unit: str
    normalization: str | None = None
    value_status: ValueStatus
    unit: str
    source: ValueProvenance


class Citation(BaseModel):
    id: str
    release: str
    section: str
    page: int | None = None
    excerpt: str
    source_url: str
    source_checksum: str


class ForecastError(BaseModel):
    series: Series
    target_month: str
    forecast_release: str
    observation_release: Literal["2024-12"] = "2024-12"
    forecast_value: float | None = None
    forecast_status: ValueStatus | None = None
    observation_snapshot_value: float | None = None
    observation_status: ValueStatus | None = None
    unit: str | None = None
    signed_error: float | None = None
    absolute_error: float | None = None
    coverage: Literal[
        "complete",
        "forecast_missing",
        "observation_not_historical",
        "source_value_not_forecast",
        "unit_mismatch",
    ]

    @model_validator(mode="after")
    def complete_error_has_calculated_values(self) -> "ForecastError":
        """Prevent complete rows from reaching metric aggregation without errors."""
        if self.coverage == "complete" and (
            self.signed_error is None or self.absolute_error is None
        ):
            raise ValueError(
                "complete coverage requires signed_error and absolute_error"
            )
        return self


class ForecastRevision(BaseModel):
    series: Series
    target_month: str
    earlier_release: str
    later_release: str
    earlier_value: float | None = None
    later_value: float | None = None
    earlier_status: ValueStatus | None = None
    later_status: ValueStatus | None = None
    absolute_revision: float | None = None
    percent_revision: float | None = None
    comparable: bool
    reason: str | None = None


class ForecastHorizonErrorMetrics(BaseModel):
    forecast_horizon_months: int
    complete_error_count: int
    mean_absolute_error: float


class TargetMonthErrorMetrics(BaseModel):
    target_month: str
    complete_error_count: int
    mean_absolute_error: float


class SeriesErrorMetrics(BaseModel):
    series: Series
    unit: str
    complete_error_count: int
    mae: float | None = None
    mean_bias: float | None = None
    incomplete_coverage_count: int
    mean_absolute_error_by_forecast_horizon: list[ForecastHorizonErrorMetrics]
    mean_absolute_error_by_target_month: list[TargetMonthErrorMetrics]


class EvidencePacket(BaseModel):
    scope: ReviewRequest
    forecast_errors: list[ForecastError]
    forecast_revisions: list[ForecastRevision]
    error_metrics_by_series: list[SeriesErrorMetrics]
    citations: list[Citation]
    grounding: GroundingStatus
    qualification: str


class ReviewResponse(BaseModel):
    resolution: ScopeResolution
    packet: EvidencePacket | None = None
    narrative: str | None = None
    stages: list[str] = []
    debug: dict | None = None
