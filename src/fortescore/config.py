"""Application settings loaded from environment variables with strict validation."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for ForteScore-MLOps."""

    model_config = SettingsConfigDict(
        env_prefix="FORTESCORE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = Field(
        default="sqlite:///./fortescore.db",
        description="SQLAlchemy database URL (PostgreSQL 16 or SQLite).",
    )
    mlflow_tracking_uri: str = Field(
        default="sqlite:///./mlflow.db",
        description="MLflow tracking store URI supporting Model Registry aliases.",
    )
    mlflow_artifact_root: str = Field(
        default="./mlartifacts",
        description="Artifact root directory for MLflow runs.",
    )
    mlflow_model_name: str = Field(
        default="fortescore-credit",
        description="Registered model name in MLflow Model Registry.",
    )
    mlflow_champion_alias: str = Field(
        default="champion",
        description="MLflow alias for the production-serving model.",
    )
    mlflow_challenger_alias: str = Field(
        default="challenger",
        description="MLflow alias for the runner-up model.",
    )

    # Kazakhstan KZT Expected-Loss business policy parameters
    lgd: float = Field(default=0.65, gt=0.0, le=1.0, description="Loss Given Default.")
    net_interest_margin: float = Field(
        default=0.18,
        gt=0.0,
        le=1.0,
        description="Annualized net interest margin on performing loans.",
    )
    manual_review_cost_kzt: float = Field(
        default=15_000.0,
        ge=0.0,
        description="Operational underwriting cost per manual-review application (KZT).",
    )

    # Temporal split boundaries (WEEK_NUM 0..51) & label maturity censoring
    train_end_week: int = Field(default=31, ge=1)
    calibration_end_week: int = Field(default=39, ge=2)
    holdout_end_week: int = Field(default=47, ge=3)
    label_maturity_days: int = Field(
        default=90,
        ge=0,
        le=180,
        description="Days excluded from training tail to enforce 90-day DPD label maturity.",
    )

    # Serving authentication & feature freshness guardrails
    api_key: str | None = Field(
        default=None,
        description="Optional Bearer token protecting scoring/lifecycle endpoints.",
    )
    dev_mode: bool = Field(
        default=False,
        description="Bypass Bearer token auth when FORTESCORE_DEV_MODE=1.",
    )
    max_snapshot_age_hours: float = Field(
        default=168.0,
        gt=0.0,
        description="Maximum allowed age (hours) of incoming feature snapshot_timestamp.",
    )

    # Promotion gate thresholds
    min_holdout_gini: float = Field(default=0.45, ge=0.0, le=1.0)
    min_stability_slope: float = Field(default=-0.02)
    max_brier_degradation: float = Field(default=0.002, ge=0.0)

    # Drift monitoring thresholds
    drift_psi_warning: float = Field(default=0.10, gt=0.0)
    drift_psi_critical: float = Field(default=0.20, gt=0.0)
    drift_ks_alpha: float = Field(default=0.01, gt=0.0, lt=1.0)

    random_seed: int = Field(default=42)
    reports_dir: str = Field(default="reports")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()
