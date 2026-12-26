"""Point-in-time feature extraction (PostgreSQL 16 / SQLite) and online parity builder.

Both offline batch extraction (`extract_training_frame`) and real-time online scoring
(`compute_online_features`) enforce the exact same temporal cutoff (`history.date < date_decision`)
and identical numerical formulas, verified by `tests/test_leakage_and_parity.py`.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from fortescore.schemas import (
    ALL_FEATURES,
    ApplicationPayload,
    BureauRecord,
    FeatureVector,
    PaymentTxnRecord,
    PriorApplicationRecord,
    ScoreRequest,
)

SQL_FEATURES_PATH = Path(__file__).resolve().parents[3] / "sql" / "features.sql"

SQLITE_POINT_IN_TIME_QUERY = """
SELECT
    a.case_id,
    a.customer_id,
    a.date_decision,
    a.week_num,
    a.target,
    CAST(a.loan_amount_kzt AS REAL) AS loan_amount_kzt,
    CAST(a.annuity_kzt AS REAL) AS annuity_kzt,
    CAST(a.income_kzt AS REAL) AS income_kzt,
    CAST(a.tenure_months AS REAL) AS tenure_months,
    CAST(a.annuity_kzt AS REAL) / MAX(CAST(a.income_kzt AS REAL), 1.0) AS pti_ratio,
    CAST(a.loan_amount_kzt AS REAL) / MAX(CAST(a.income_kzt AS REAL), 1.0) AS loan_to_income,
    CAST(COALESCE((
        SELECT b.active_loans
        FROM credit_bureau_history b
        WHERE b.customer_id = a.customer_id AND b.report_date < a.date_decision
        ORDER BY b.report_date DESC, b.bureau_id DESC
        LIMIT 1
    ), 0) AS REAL) AS active_loans,
    CAST(COALESCE((
        SELECT b.total_debt_kzt
        FROM credit_bureau_history b
        WHERE b.customer_id = a.customer_id AND b.report_date < a.date_decision
        ORDER BY b.report_date DESC, b.bureau_id DESC
        LIMIT 1
    ), 0.0) AS REAL) AS total_debt_kzt,
    (
        CAST(COALESCE((
            SELECT b.total_debt_kzt
            FROM credit_bureau_history b
            WHERE b.customer_id = a.customer_id AND b.report_date < a.date_decision
            ORDER BY b.report_date DESC, b.bureau_id DESC
            LIMIT 1
        ), 0.0) AS REAL) + CAST(a.loan_amount_kzt AS REAL)
    ) / MAX(CAST(a.income_kzt AS REAL) * 12.0, 1.0) AS dti_ratio,
    CAST(COALESCE((
        SELECT b.credit_utilization
        FROM credit_bureau_history b
        WHERE b.customer_id = a.customer_id AND b.report_date < a.date_decision
        ORDER BY b.report_date DESC, b.bureau_id DESC
        LIMIT 1
    ), 0.0) AS REAL) AS credit_utilization,
    CAST(COALESCE(
        (
            SELECT b.credit_utilization
            FROM credit_bureau_history b
            WHERE b.customer_id = a.customer_id AND b.report_date < a.date_decision
            ORDER BY b.report_date DESC, b.bureau_id DESC
            LIMIT 1
        ) - (
            SELECT AVG(b2.credit_utilization)
            FROM credit_bureau_history b2
            WHERE b2.customer_id = a.customer_id
              AND b2.report_date < a.date_decision
              AND b2.report_date >= date(a.date_decision, '-90 days')
        ),
        0.0
    ) AS REAL) AS utilization_trend_90d,
    CAST(COALESCE((
        SELECT b.max_dpd_30d
        FROM credit_bureau_history b
        WHERE b.customer_id = a.customer_id AND b.report_date < a.date_decision
        ORDER BY b.report_date DESC, b.bureau_id DESC
        LIMIT 1
    ), 0) AS REAL) AS bureau_max_dpd_30d,
    CAST(COALESCE((
        SELECT b.max_dpd_180d
        FROM credit_bureau_history b
        WHERE b.customer_id = a.customer_id AND b.report_date < a.date_decision
        ORDER BY b.report_date DESC, b.bureau_id DESC
        LIMIT 1
    ), 0) AS REAL) AS bureau_max_dpd_180d,
    CAST(COALESCE((
        SELECT SUM(
            CASE WHEN t.txn_date >= date(a.date_decision, '-30 days')
                 THEN t.is_missed ELSE 0 END
        )
        FROM payment_transactions t
        WHERE t.customer_id = a.customer_id
          AND t.txn_date < a.date_decision
          AND t.txn_date >= date(a.date_decision, '-180 days')
    ), 0) AS REAL) AS missed_payments_30d,
    CAST(COALESCE((
        SELECT SUM(
            CASE WHEN t.txn_date >= date(a.date_decision, '-90 days')
                 THEN t.is_missed ELSE 0 END
        )
        FROM payment_transactions t
        WHERE t.customer_id = a.customer_id
          AND t.txn_date < a.date_decision
          AND t.txn_date >= date(a.date_decision, '-180 days')
    ), 0) AS REAL) AS missed_payments_90d,
    CAST(COALESCE((
        SELECT SUM(t.is_missed)
        FROM payment_transactions t
        WHERE t.customer_id = a.customer_id
          AND t.txn_date < a.date_decision
          AND t.txn_date >= date(a.date_decision, '-180 days')
    ), 0) AS REAL) AS missed_payments_180d,
    CAST(COALESCE((
        SELECT MAX(
            CASE WHEN t.txn_date >= date(a.date_decision, '-90 days')
                 THEN t.days_past_due ELSE 0 END
        )
        FROM payment_transactions t
        WHERE t.customer_id = a.customer_id
          AND t.txn_date < a.date_decision
          AND t.txn_date >= date(a.date_decision, '-180 days')
    ), 0) AS REAL) AS max_dpd_90d,
    CAST(COALESCE((
        SELECT MAX(t.days_past_due)
        FROM payment_transactions t
        WHERE t.customer_id = a.customer_id
          AND t.txn_date < a.date_decision
          AND t.txn_date >= date(a.date_decision, '-180 days')
    ), 0) AS REAL) AS max_dpd_180d,
    CAST(COALESCE((
        SELECT COUNT(*)
        FROM applications p
        WHERE p.customer_id = a.customer_id AND p.date_decision < a.date_decision
    ), 0) AS REAL) AS prior_app_count,
    CAST(COALESCE((
        SELECT COUNT(*)
        FROM applications p
        WHERE p.customer_id = a.customer_id
          AND p.date_decision < a.date_decision
          AND p.date_decision >= date(a.date_decision, '-90 days')
    ), 0) AS REAL) AS prior_app_velocity_90d,
    CAST(COALESCE((
        SELECT CAST(SUM(p.was_approved) AS REAL) / COUNT(*)
        FROM applications p
        WHERE p.customer_id = a.customer_id AND p.date_decision < a.date_decision
        HAVING COUNT(*) > 0
    ), 1.0) AS REAL) AS prior_approval_ratio,
    CAST(COALESCE((
        SELECT julianday(a.date_decision) - julianday(MAX(p.date_decision))
        FROM applications p
        WHERE p.customer_id = a.customer_id AND p.date_decision < a.date_decision
    ), 999.0) AS REAL) AS days_since_prev_app,
    a.region_kz,
    a.channel
FROM applications a
ORDER BY a.date_decision ASC, a.case_id ASC
"""


def _build_derived_vector(
    *,
    loan_amount_kzt: float,
    annuity_kzt: float,
    income_kzt: float,
    tenure_months: int,
    active_loans: int,
    total_debt_kzt: float,
    credit_utilization: float,
    utilization_trend_90d: float,
    bureau_max_dpd_30d: int,
    bureau_max_dpd_180d: int,
    missed_payments_30d: int,
    missed_payments_90d: int,
    missed_payments_180d: int,
    max_dpd_90d: int,
    max_dpd_180d: int,
    prior_app_count: int,
    prior_app_velocity_90d: int,
    prior_approval_ratio: float,
    days_since_prev_app: float,
    region_kz: Any,
    channel: Any,
) -> FeatureVector:
    """Shared deterministic feature derivation used by all online scoring paths."""
    safe_income = max(float(income_kzt), 1.0)
    safe_annual_income = max(float(income_kzt) * 12.0, 1.0)
    return FeatureVector(
        loan_amount_kzt=float(loan_amount_kzt),
        annuity_kzt=float(annuity_kzt),
        income_kzt=float(income_kzt),
        tenure_months=float(tenure_months),
        pti_ratio=float(annuity_kzt) / safe_income,
        loan_to_income=float(loan_amount_kzt) / safe_income,
        active_loans=float(active_loans),
        total_debt_kzt=float(total_debt_kzt),
        dti_ratio=(float(total_debt_kzt) + float(loan_amount_kzt)) / safe_annual_income,
        credit_utilization=float(credit_utilization),
        utilization_trend_90d=float(utilization_trend_90d),
        bureau_max_dpd_30d=float(bureau_max_dpd_30d),
        bureau_max_dpd_180d=float(bureau_max_dpd_180d),
        missed_payments_30d=float(missed_payments_30d),
        missed_payments_90d=float(missed_payments_90d),
        missed_payments_180d=float(missed_payments_180d),
        max_dpd_90d=float(max_dpd_90d),
        max_dpd_180d=float(max_dpd_180d),
        prior_app_count=float(prior_app_count),
        prior_app_velocity_90d=float(prior_app_velocity_90d),
        prior_approval_ratio=float(prior_approval_ratio),
        days_since_prev_app=float(days_since_prev_app),
        region_kz=region_kz,
        channel=channel,
    )


def compute_online_features(
    application: ApplicationPayload,
    bureau_history: list[BureauRecord],
    payment_transactions: list[PaymentTxnRecord],
    prior_applications: list[PriorApplicationRecord],
) -> FeatureVector:
    """Compute exact point-in-time features strictly using records < application.date_decision."""
    cutoff: date = application.date_decision
    cut_30 = cutoff - timedelta(days=30)
    cut_90 = cutoff - timedelta(days=90)
    cut_180 = cutoff - timedelta(days=180)

    # Strictly point-in-time bureau snapshots (< cutoff)
    valid_bureau = [b for b in bureau_history if b.report_date < cutoff]
    if valid_bureau:
        # Preserve tie-break order by latest report_date (last element on equal dates)
        latest_b = max(enumerate(valid_bureau), key=lambda pair: (pair[1].report_date, pair[0]))[1]
        active_loans = latest_b.active_loans
        total_debt_kzt = latest_b.total_debt_kzt
        credit_utilization = latest_b.credit_utilization
        bureau_max_dpd_30d = latest_b.max_dpd_30d
        bureau_max_dpd_180d = latest_b.max_dpd_180d

        b_90 = [b.credit_utilization for b in valid_bureau if b.report_date >= cut_90]
        utilization_trend_90d = (
            credit_utilization - (sum(b_90) / len(b_90)) if b_90 else 0.0
        )
    else:
        active_loans = 0
        total_debt_kzt = 0.0
        credit_utilization = 0.0
        utilization_trend_90d = 0.0
        bureau_max_dpd_30d = 0
        bureau_max_dpd_180d = 0

    # Strictly point-in-time payment transactions in [cutoff - 180d, cutoff)
    valid_txns_180 = [t for t in payment_transactions if cut_180 <= t.txn_date < cutoff]
    if valid_txns_180:
        missed_payments_30d = sum(t.is_missed for t in valid_txns_180 if t.txn_date >= cut_30)
        missed_payments_90d = sum(t.is_missed for t in valid_txns_180 if t.txn_date >= cut_90)
        missed_payments_180d = sum(t.is_missed for t in valid_txns_180)
        dpd_90_vals = [t.days_past_due for t in valid_txns_180 if t.txn_date >= cut_90]
        max_dpd_90d = max(dpd_90_vals) if dpd_90_vals else 0
        max_dpd_180d = max(t.days_past_due for t in valid_txns_180)
    else:
        missed_payments_30d = 0
        missed_payments_90d = 0
        missed_payments_180d = 0
        max_dpd_90d = 0
        max_dpd_180d = 0

    # Strictly point-in-time prior applications (< cutoff)
    valid_priors = [p for p in prior_applications if p.date_decision < cutoff]
    prior_app_count = len(valid_priors)
    prior_app_velocity_90d = sum(1 for p in valid_priors if p.date_decision >= cut_90)
    if prior_app_count > 0:
        prior_approval_ratio = sum(p.was_approved for p in valid_priors) / prior_app_count
        latest_prior_date = max(p.date_decision for p in valid_priors)
        days_since_prev_app = float((cutoff - latest_prior_date).days)
    else:
        prior_approval_ratio = 1.0
        days_since_prev_app = 999.0

    return _build_derived_vector(
        loan_amount_kzt=application.loan_amount_kzt,
        annuity_kzt=application.annuity_kzt,
        income_kzt=application.income_kzt,
        tenure_months=application.tenure_months,
        active_loans=active_loans,
        total_debt_kzt=total_debt_kzt,
        credit_utilization=credit_utilization,
        utilization_trend_90d=utilization_trend_90d,
        bureau_max_dpd_30d=bureau_max_dpd_30d,
        bureau_max_dpd_180d=bureau_max_dpd_180d,
        missed_payments_30d=missed_payments_30d,
        missed_payments_90d=missed_payments_90d,
        missed_payments_180d=missed_payments_180d,
        max_dpd_90d=max_dpd_90d,
        max_dpd_180d=max_dpd_180d,
        prior_app_count=prior_app_count,
        prior_app_velocity_90d=prior_app_velocity_90d,
        prior_approval_ratio=prior_approval_ratio,
        days_since_prev_app=days_since_prev_app,
        region_kz=application.region_kz,
        channel=application.channel,
    )


def build_features_from_score_request(req: ScoreRequest) -> FeatureVector:
    """Convert an API ScoreRequest into a canonical FeatureVector.

    When raw point-in-time history arrays are supplied, runs `compute_online_features`.
    Otherwise applies the exact same derived formulas to underwriter summary fields.
    """
    has_raw_history = (
        req.bureau_history is not None
        or req.payment_transactions is not None
        or req.prior_applications is not None
    )
    if has_raw_history:
        app = ApplicationPayload(
            customer_id=req.customer_id,
            date_decision=req.date_decision,
            loan_amount_kzt=req.loan_amount_kzt,
            annuity_kzt=req.annuity_kzt,
            income_kzt=req.income_kzt,
            tenure_months=req.tenure_months,
            region_kz=req.region_kz,
            channel=req.channel,
        )
        return compute_online_features(
            application=app,
            bureau_history=req.bureau_history or [],
            payment_transactions=req.payment_transactions or [],
            prior_applications=req.prior_applications or [],
        )

    return _build_derived_vector(
        loan_amount_kzt=req.loan_amount_kzt,
        annuity_kzt=req.annuity_kzt,
        income_kzt=req.income_kzt,
        tenure_months=req.tenure_months,
        active_loans=req.active_loans,
        total_debt_kzt=req.total_debt_kzt,
        credit_utilization=req.credit_utilization,
        utilization_trend_90d=req.utilization_trend_90d,
        bureau_max_dpd_30d=req.bureau_max_dpd_30d,
        bureau_max_dpd_180d=req.bureau_max_dpd_180d,
        missed_payments_30d=req.missed_payments_30d,
        missed_payments_90d=req.missed_payments_90d,
        missed_payments_180d=req.missed_payments_180d,
        max_dpd_90d=req.max_dpd_90d,
        max_dpd_180d=req.max_dpd_180d,
        prior_app_count=req.prior_app_count,
        prior_app_velocity_90d=req.prior_app_velocity_90d,
        prior_approval_ratio=req.prior_approval_ratio,
        days_since_prev_app=req.days_since_prev_app,
        region_kz=req.region_kz,
        channel=req.channel,
    )


def ensure_postgres_feature_view(engine: Engine) -> None:
    """Create or replace the PostgreSQL 16 point-in-time feature view from sql/features.sql."""
    ddl = SQL_FEATURES_PATH.read_text(encoding="utf-8")
    with engine.begin() as conn:
        conn.execute(text(ddl))


def extract_training_frame(engine: Engine) -> pd.DataFrame:
    """Extract the full point-in-time feature DataFrame from PostgreSQL 16 or SQLite."""
    if engine.dialect.name == "postgresql":
        ensure_postgres_feature_view(engine)
        query = "SELECT * FROM v_credit_features ORDER BY date_decision ASC, case_id ASC"
    else:
        query = SQLITE_POINT_IN_TIME_QUERY

    with engine.connect() as conn:
        df = pd.read_sql_query(text(query), conn)

    # Normalize date column & numeric dtypes
    df["date_decision"] = pd.to_datetime(df["date_decision"]).dt.date
    for col in ALL_FEATURES:
        if col not in ("region_kz", "channel"):
            df[col] = df[col].astype(float)
        else:
            df[col] = df[col].astype(str)
    df["week_num"] = df["week_num"].astype(int)
    df["target"] = df["target"].astype(int)
    return df
