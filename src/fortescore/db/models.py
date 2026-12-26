"""SQLAlchemy 2.0 ORM models for ForteScore-MLOps (PostgreSQL 16 & SQLite compatible)."""

from __future__ import annotations

from datetime import UTC, date, datetime

from sqlalchemy import Date, DateTime, Float, Index, Integer, String, Text, create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Base declarative class for ForteScore relational tables."""


class Application(Base):
    """Loan application events with chronological week_num and binary default target."""

    __tablename__ = "applications"

    case_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    customer_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    date_decision: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    week_num: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    loan_amount_kzt: Mapped[float] = mapped_column(Float, nullable=False)
    annuity_kzt: Mapped[float] = mapped_column(Float, nullable=False)
    income_kzt: Mapped[float] = mapped_column(Float, nullable=False)
    tenure_months: Mapped[int] = mapped_column(Integer, nullable=False)
    region_kz: Mapped[str] = mapped_column(String(32), nullable=False)
    channel: Mapped[str] = mapped_column(String(32), nullable=False)
    was_approved: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    target: Mapped[int] = mapped_column(Integer, nullable=False)

    __table_args__ = (
        Index("ix_applications_customer_date", "customer_id", "date_decision"),
    )


class CreditBureauHistory(Base):
    """Point-in-time credit bureau snapshots."""

    __tablename__ = "credit_bureau_history"

    bureau_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    customer_id: Mapped[str] = mapped_column(String(64), nullable=False)
    report_date: Mapped[date] = mapped_column(Date, nullable=False)
    active_loans: Mapped[int] = mapped_column(Integer, nullable=False)
    total_debt_kzt: Mapped[float] = mapped_column(Float, nullable=False)
    max_dpd_30d: Mapped[int] = mapped_column(Integer, nullable=False)
    max_dpd_180d: Mapped[int] = mapped_column(Integer, nullable=False)
    credit_utilization: Mapped[float] = mapped_column(Float, nullable=False)

    __table_args__ = (
        Index("ix_bureau_customer_date", "customer_id", "report_date"),
    )


class PaymentTransaction(Base):
    """Historical customer repayment transactions."""

    __tablename__ = "payment_transactions"

    txn_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    customer_id: Mapped[str] = mapped_column(String(64), nullable=False)
    txn_date: Mapped[date] = mapped_column(Date, nullable=False)
    amount_kzt: Mapped[float] = mapped_column(Float, nullable=False)
    days_past_due: Mapped[int] = mapped_column(Integer, nullable=False)
    is_missed: Mapped[int] = mapped_column(Integer, nullable=False)

    __table_args__ = (
        Index("ix_txns_customer_date", "customer_id", "txn_date"),
    )


class InferenceLog(Base):
    """Audit log of online /score predictions, features, and serving latency."""

    __tablename__ = "inference_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
        index=True,
    )
    customer_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    feature_source: Mapped[str] = mapped_column(
        String(32), nullable=False, default="underwriter_summary"
    )
    snapshot_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
    )
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    model_version: Mapped[str] = mapped_column(String(32), nullable=False)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    raw_pd: Mapped[float] = mapped_column(Float, nullable=False)
    calibrated_pd: Mapped[float] = mapped_column(Float, nullable=False)
    decision_band: Mapped[str] = mapped_column(String(32), nullable=False)
    expected_loss_kzt: Mapped[float] = mapped_column(Float, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    features_json: Mapped[str] = mapped_column(Text, nullable=False)


class DriftRun(Base):
    """Historical record of automated & on-demand drift monitoring runs."""

    __tablename__ = "drift_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
        index=True,
    )
    reference_size: Mapped[int] = mapped_column(Integer, nullable=False)
    current_size: Mapped[int] = mapped_column(Integer, nullable=False)
    overall_status: Mapped[str] = mapped_column(String(16), nullable=False)
    prediction_psi: Mapped[float] = mapped_column(Float, nullable=False)
    prediction_ks_pvalue: Mapped[float] = mapped_column(Float, nullable=False)
    drifted_feature_count: Mapped[int] = mapped_column(Integer, nullable=False)
    summary_json: Mapped[str] = mapped_column(Text, nullable=False)


class ShadowPrediction(Base):
    """Asynchronous shadow-scoring deltas comparing @challenger against @champion."""

    __tablename__ = "shadow_predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
        index=True,
    )
    champion_version: Mapped[str] = mapped_column(String(32), nullable=False)
    challenger_version: Mapped[str] = mapped_column(String(32), nullable=False)
    champion_pd: Mapped[float] = mapped_column(Float, nullable=False)
    challenger_pd: Mapped[float] = mapped_column(Float, nullable=False)
    pd_delta: Mapped[float] = mapped_column(Float, nullable=False)
    champion_band: Mapped[str] = mapped_column(String(32), nullable=False)
    challenger_band: Mapped[str] = mapped_column(String(32), nullable=False)
    band_disagreement: Mapped[int] = mapped_column(Integer, nullable=False)


class ModelRollbackAudit(Base):
    """Audit trail of MLflow Model Registry @champion rollbacks."""

    __tablename__ = "model_rollbacks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    rolled_back_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
        index=True,
    )
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    previous_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    target_version: Mapped[str] = mapped_column(String(32), nullable=False)
    target_run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    reason: Mapped[str] = mapped_column(String(256), nullable=False)


def normalize_database_url(database_url: str) -> str:
    """Route bare postgresql:// URLs to pg8000 (BSD-licensed pure-Python driver)."""
    if database_url.startswith("postgresql://"):
        return database_url.replace("postgresql://", "postgresql+pg8000://", 1)
    if database_url.startswith("postgres://"):
        return database_url.replace("postgres://", "postgresql+pg8000://", 1)
    return database_url


def create_db_engine(database_url: str) -> Engine:
    """Create a configured SQLAlchemy Engine for PostgreSQL 16 or SQLite."""
    normalized = normalize_database_url(database_url)
    connect_args: dict[str, object] = {}
    is_sqlite = normalized.startswith("sqlite")
    if is_sqlite:
        connect_args["check_same_thread"] = False
        connect_args["timeout"] = 15.0
    engine = create_engine(normalized, future=True, pool_pre_ping=True, connect_args=connect_args)
    if is_sqlite:

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_conn: object, _record: object) -> None:
            cursor = dbapi_conn.cursor()  # type: ignore[attr-defined]
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA busy_timeout=10000")
            cursor.close()

    return engine


def init_db(engine: Engine) -> None:
    """Create all ForteScore tables if they do not exist."""
    Base.metadata.create_all(bind=engine)
