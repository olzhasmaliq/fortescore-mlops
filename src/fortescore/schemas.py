"""Strict Pydantic v2 schemas for applications, features, scoring, SHAP, and drift."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

RegionKZ = Literal[
    "Almaty",
    "Astana",
    "Shymkent",
    "Karaganda",
    "Aktobe",
    "Atyrau",
    "East_KZ",
    "Other",
]
ChannelType = Literal["mobile_app", "branch", "partner_pos", "web"]
DecisionBand = Literal["approve", "manual_review", "decline"]
DriftStatus = Literal["OK", "WARNING", "CRITICAL"]
DirectionType = Literal["increases_risk", "decreases_risk"]
FeatureSource = Literal["raw_history", "underwriter_summary"]

NUMERIC_FEATURES: tuple[str, ...] = (
    "loan_amount_kzt",
    "annuity_kzt",
    "income_kzt",
    "tenure_months",
    "pti_ratio",
    "loan_to_income",
    "active_loans",
    "total_debt_kzt",
    "dti_ratio",
    "credit_utilization",
    "utilization_trend_90d",
    "bureau_max_dpd_30d",
    "bureau_max_dpd_180d",
    "missed_payments_30d",
    "missed_payments_90d",
    "missed_payments_180d",
    "max_dpd_90d",
    "max_dpd_180d",
    "prior_app_count",
    "prior_app_velocity_90d",
    "prior_approval_ratio",
    "days_since_prev_app",
)
CATEGORICAL_FEATURES: tuple[str, ...] = ("region_kz", "channel")
ALL_FEATURES: tuple[str, ...] = NUMERIC_FEATURES + CATEGORICAL_FEATURES


class BureauRecord(BaseModel):
    """Single credit bureau snapshot for a customer."""

    model_config = ConfigDict(extra="forbid")

    report_date: date
    active_loans: int = Field(ge=0)
    total_debt_kzt: float = Field(ge=0.0)
    max_dpd_30d: int = Field(ge=0)
    max_dpd_180d: int = Field(ge=0)
    credit_utilization: float = Field(ge=0.0, le=2.0)


class PaymentTxnRecord(BaseModel):
    """Single historical payment transaction for a customer."""

    model_config = ConfigDict(extra="forbid")

    txn_date: date
    amount_kzt: float = Field(ge=0.0)
    days_past_due: int = Field(ge=0)
    is_missed: int = Field(ge=0, le=1)


class PriorApplicationRecord(BaseModel):
    """Historical application submitted by the same customer."""

    model_config = ConfigDict(extra="forbid")

    date_decision: date
    was_approved: int = Field(ge=0, le=1)


class ApplicationPayload(BaseModel):
    """Core credit application fields."""

    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(min_length=1, max_length=64)
    date_decision: date
    loan_amount_kzt: float = Field(gt=0.0, le=50_000_000.0)
    annuity_kzt: float = Field(gt=0.0, le=10_000_000.0)
    income_kzt: float = Field(gt=0.0, le=50_000_000.0)
    tenure_months: int = Field(ge=3, le=120)
    region_kz: RegionKZ
    channel: ChannelType


class FeatureVector(BaseModel):
    """Canonical feature contract shared identically by offline SQL and online scoring."""

    model_config = ConfigDict(extra="forbid")

    loan_amount_kzt: float
    annuity_kzt: float
    income_kzt: float
    tenure_months: float
    pti_ratio: float
    loan_to_income: float
    active_loans: float
    total_debt_kzt: float
    dti_ratio: float
    credit_utilization: float
    utilization_trend_90d: float
    bureau_max_dpd_30d: float
    bureau_max_dpd_180d: float
    missed_payments_30d: float
    missed_payments_90d: float
    missed_payments_180d: float
    max_dpd_90d: float
    max_dpd_180d: float
    prior_app_count: float
    prior_app_velocity_90d: float
    prior_approval_ratio: float
    days_since_prev_app: float
    region_kz: RegionKZ
    channel: ChannelType


class ScoreRequest(BaseModel):
    """Online scoring request.

    Supports either raw point-in-time history lists (bureau_history, payment_transactions,
    prior_applications) OR direct underwriter summary overrides when simulating a borrower
    in the Underwriter Console.
    """

    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(default="walk-in-applicant", min_length=1, max_length=64)
    date_decision: date = Field(default_factory=date.today)
    loan_amount_kzt: float = Field(gt=0.0, le=50_000_000.0)
    annuity_kzt: float = Field(gt=0.0, le=10_000_000.0)
    income_kzt: float = Field(gt=0.0, le=50_000_000.0)
    tenure_months: int = Field(ge=3, le=120)
    region_kz: RegionKZ
    channel: ChannelType

    # Explicit input provenance & feature freshness metadata
    feature_source: FeatureSource | None = None
    snapshot_timestamp: datetime | None = None

    # Optional raw point-in-time history (takes precedence when provided)
    bureau_history: list[BureauRecord] | None = None
    payment_transactions: list[PaymentTxnRecord] | None = None
    prior_applications: list[PriorApplicationRecord] | None = None

    # Summary fields used when raw history arrays are not provided (e.g., interactive console)
    active_loans: int = Field(default=0, ge=0, le=30)
    total_debt_kzt: float = Field(default=0.0, ge=0.0, le=100_000_000.0)
    credit_utilization: float = Field(default=0.0, ge=0.0, le=2.0)
    utilization_trend_90d: float = Field(default=0.0, ge=-2.0, le=2.0)
    bureau_max_dpd_30d: int = Field(default=0, ge=0, le=365)
    bureau_max_dpd_180d: int = Field(default=0, ge=0, le=365)
    missed_payments_30d: int = Field(default=0, ge=0, le=30)
    missed_payments_90d: int = Field(default=0, ge=0, le=90)
    missed_payments_180d: int = Field(default=0, ge=0, le=180)
    max_dpd_90d: int = Field(default=0, ge=0, le=365)
    max_dpd_180d: int = Field(default=0, ge=0, le=365)
    prior_app_count: int = Field(default=0, ge=0, le=100)
    prior_app_velocity_90d: int = Field(default=0, ge=0, le=100)
    prior_approval_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    days_since_prev_app: float = Field(default=999.0, ge=0.0, le=3650.0)

    @model_validator(mode="after")
    def _validate_provenance_and_timestamp(self) -> ScoreRequest:
        has_raw = (
            self.bureau_history is not None
            or self.payment_transactions is not None
            or self.prior_applications is not None
        )
        if self.feature_source is None:
            self.feature_source = "raw_history" if has_raw else "underwriter_summary"
        elif self.feature_source == "raw_history" and not has_raw:
            raise ValueError(
                "feature_source='raw_history' requires at least one of "
                "bureau_history, payment_transactions, or prior_applications."
            )
        elif self.feature_source == "underwriter_summary" and has_raw:
            raise ValueError(
                "feature_source='underwriter_summary' cannot be combined with raw history arrays."
            )

        if self.snapshot_timestamp is None:
            self.snapshot_timestamp = datetime.now(UTC)
        elif self.snapshot_timestamp.tzinfo is None:
            self.snapshot_timestamp = self.snapshot_timestamp.replace(tzinfo=UTC)
        return self


class ShapReason(BaseModel):
    """Single plain-language TreeSHAP attribution reason in EN and RU."""

    model_config = ConfigDict(extra="forbid")

    feature: str
    feature_value: float | str
    shap_value: float
    direction: DirectionType
    explanation_en: str
    explanation_ru: str


class ScoreResponse(BaseModel):
    """Low-latency credit scoring response with KZT expected loss and TreeSHAP reasons."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    model_name: str
    model_version: str
    run_id: str
    feature_source: FeatureSource
    snapshot_timestamp: datetime
    raw_pd: float = Field(ge=0.0, le=1.0)
    calibrated_pd: float = Field(ge=0.0, le=1.0)
    decision_band: DecisionBand
    expected_loss_kzt: float = Field(ge=0.0)
    recommended_limit_kzt: float = Field(ge=0.0)
    latency_ms: float = Field(ge=0.0)
    top_reasons: list[ShapReason]


class HealthResponse(BaseModel):
    """Service liveness and model registry readiness report."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_name: str | None = None
    model_version: str | None = None
    run_id: str | None = None
    challenger_loaded: bool = False
    challenger_version: str | None = None
    db_status: Literal["ok", "error"]


class RollbackRequest(BaseModel):
    """Request to roll back the MLflow @champion alias to a prior validated version."""

    model_config = ConfigDict(extra="forbid")

    target_version: str = Field(min_length=1, max_length=32)
    reason: str = Field(min_length=3, max_length=256)


class RollbackResponse(BaseModel):
    """Audit confirmation returned after rolling back @champion."""

    model_config = ConfigDict(extra="forbid")

    model_name: str
    previous_version: str | None
    active_version: str
    active_run_id: str
    active_model_family: str
    rolled_back_at: datetime
    reason: str


class ModelInfoResponse(BaseModel):
    """Metadata for the currently served Champion model."""

    model_config = ConfigDict(extra="forbid")

    model_name: str
    model_version: str
    model_alias: str
    model_family: str
    run_id: str
    calibration_method: str
    t_approve: float
    t_decline: float
    holdout_metrics: dict[str, float]
    feature_schema: list[str]


class DriftFeatureMetric(BaseModel):
    """Per-feature covariate drift statistics."""

    model_config = ConfigDict(extra="forbid")

    feature: str
    psi: float
    ks_statistic: float
    ks_pvalue: float
    status: DriftStatus


class DriftSummaryResponse(BaseModel):
    """Structured drift report persisted as JSON and returned by /drift endpoints."""

    model_config = ConfigDict(extra="forbid")

    run_timestamp: datetime
    reference_size: int
    current_size: int
    overall_status: DriftStatus
    prediction_psi: float
    prediction_ks_stat: float
    prediction_ks_pvalue: float
    prediction_drift_detected: bool
    drifted_feature_count: int
    critical_feature_count: int
    weekly_gini_decay: float | None = None
    feature_metrics: list[DriftFeatureMetric]
    html_report_path: str | None = None
    json_report_path: str | None = None
