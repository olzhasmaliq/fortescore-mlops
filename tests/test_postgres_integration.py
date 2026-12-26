"""Real PostgreSQL 16 E2E integration test (executed in CI Job 2 or when PG URL is set)."""

from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import insert

from fortescore.config import Settings
from fortescore.data.synthetic import generate_synthetic_credit_data
from fortescore.db.loader import load_dataset
from fortescore.db.models import (
    Application,
    CreditBureauHistory,
    PaymentTransaction,
    create_db_engine,
)
from fortescore.features.store import compute_online_features, extract_training_frame
from fortescore.schemas import (
    NUMERIC_FEATURES,
    ApplicationPayload,
    BureauRecord,
    PaymentTxnRecord,
    PriorApplicationRecord,
)
from fortescore.serving.main import create_app
from fortescore.training.pipeline import run_training_pipeline

PG_TEST_URL = os.environ.get("FORTESCORE_PG_TEST_URL")


@pytest.mark.skipif(
    not PG_TEST_URL,
    reason="Set FORTESCORE_PG_TEST_URL to run real PostgreSQL 16 integration tests.",
)
def test_postgres16_feature_view_parity_and_scoring(tmp_path: Path) -> None:
    """Verify sql/features.sql window view on real Postgres 16 + parity + MLflow + /score."""
    assert PG_TEST_URL is not None
    engine = create_db_engine(PG_TEST_URL)
    ds = generate_synthetic_credit_data(n_applications=6_500, n_weeks=52, seed=42)
    load_dataset(engine, ds, force_reload=True)

    # Extract via PostgreSQL 16 v_credit_features (sql/features.sql)
    pg_frame = extract_training_frame(engine)
    assert len(pg_frame) == 6_500

    # Verify point-in-time parity on Postgres 16 against compute_online_features
    offline_idx = pg_frame.set_index("case_id")
    sample_apps = ds.applications.iloc[::250].head(20)
    for row in sample_apps.itertuples(index=False):
        cid = row.customer_id
        b_df = ds.credit_bureau_history[ds.credit_bureau_history["customer_id"] == cid]
        t_df = ds.payment_transactions[ds.payment_transactions["customer_id"] == cid]
        p_df = ds.applications[
            (ds.applications["customer_id"] == cid) & (ds.applications["case_id"] != row.case_id)
        ]

        online = compute_online_features(
            ApplicationPayload(
                customer_id=cid,
                date_decision=row.date_decision,
                loan_amount_kzt=float(row.loan_amount_kzt),
                annuity_kzt=float(row.annuity_kzt),
                income_kzt=float(row.income_kzt),
                tenure_months=int(row.tenure_months),
                region_kz=row.region_kz,
                channel=row.channel,
            ),
            [
                BureauRecord(
                    report_date=b.report_date,
                    active_loans=int(b.active_loans),
                    total_debt_kzt=float(b.total_debt_kzt),
                    max_dpd_30d=int(b.max_dpd_30d),
                    max_dpd_180d=int(b.max_dpd_180d),
                    credit_utilization=float(b.credit_utilization),
                )
                for b in b_df.sort_values(["report_date", "bureau_id"]).itertuples(index=False)
            ],
            [
                PaymentTxnRecord(
                    txn_date=t.txn_date,
                    amount_kzt=float(t.amount_kzt),
                    days_past_due=int(t.days_past_due),
                    is_missed=int(t.is_missed),
                )
                for t in t_df.itertuples(index=False)
            ],
            [
                PriorApplicationRecord(
                    date_decision=p.date_decision,
                    was_approved=int(p.was_approved),
                )
                for p in p_df.itertuples(index=False)
            ],
        ).model_dump()

        for col in NUMERIC_FEATURES:
            assert abs(float(offline_idx.loc[row.case_id, col]) - float(online[col])) < 1e-9

    # Inject future records into Postgres 16 and verify zero leakage
    latest_row = ds.applications.sort_values("date_decision").iloc[-1]
    before_vec = offline_idx.loc[latest_row["case_id"], list(NUMERIC_FEATURES)].to_numpy(float)
    with engine.begin() as conn:
        conn.execute(
            insert(CreditBureauHistory.__table__),
            {
                "bureau_id": int(ds.credit_bureau_history["bureau_id"].max()) + 999,
                "customer_id": str(latest_row["customer_id"]),
                "report_date": latest_row["date_decision"] + timedelta(days=5),
                "active_loans": 15,
                "total_debt_kzt": 30_000_000.0,
                "max_dpd_30d": 180,
                "max_dpd_180d": 360,
                "credit_utilization": 1.9,
            },
        )
        conn.execute(
            insert(PaymentTransaction.__table__),
            {
                "txn_id": int(ds.payment_transactions["txn_id"].max()) + 999,
                "customer_id": str(latest_row["customer_id"]),
                "txn_date": latest_row["date_decision"],
                "amount_kzt": 500_000.0,
                "days_past_due": 200,
                "is_missed": 1,
            },
        )
    after_frame = extract_training_frame(engine).set_index("case_id")
    after_vec = after_frame.loc[latest_row["case_id"], list(NUMERIC_FEATURES)].to_numpy(float)
    np.testing.assert_allclose(before_vec, after_vec, atol=1e-12)

    # Verify PostgreSQL 16 RANGE window excludes intra-day sibling applications
    same_day = latest_row["date_decision"] + timedelta(days=7)
    sd_cid = "CUST-PG-SAMEDAY"
    with engine.begin() as conn:
        conn.execute(
            insert(Application.__table__),
            [
                {
                    "case_id": 990001,
                    "customer_id": sd_cid,
                    "date_decision": same_day,
                    "week_num": 51,
                    "loan_amount_kzt": 1_000_000.0,
                    "annuity_kzt": 70_000.0,
                    "income_kzt": 450_000.0,
                    "tenure_months": 18,
                    "region_kz": "Astana",
                    "channel": "mobile_app",
                    "was_approved": 0,
                    "target": 1,
                },
                {
                    "case_id": 990002,
                    "customer_id": sd_cid,
                    "date_decision": same_day,
                    "week_num": 51,
                    "loan_amount_kzt": 1_200_000.0,
                    "annuity_kzt": 80_000.0,
                    "income_kzt": 450_000.0,
                    "tenure_months": 18,
                    "region_kz": "Astana",
                    "channel": "web",
                    "was_approved": 1,
                    "target": 0,
                },
            ],
        )
    sd_frame = extract_training_frame(engine).set_index("case_id")
    assert float(sd_frame.loc[990001, "prior_app_count"]) == 0.0
    assert float(sd_frame.loc[990002, "prior_app_count"]) == 0.0
    engine.dispose()

    # Train + promote @champion + score live via FastAPI backed by Postgres 16
    cfg = Settings(
        database_url=PG_TEST_URL,
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'pg_mlflow.db'}",
        mlflow_artifact_root=str(tmp_path / "pg_artifacts"),
        mlflow_model_name="fortescore-pg-ci",
        reports_dir=str(tmp_path / "pg_reports"),
        random_seed=42,
    )
    summary = run_training_pipeline(df=pg_frame, settings=cfg, experiment_name="pg16-ci-exp")
    assert summary.champion is not None

    app = create_app(settings=cfg)
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        res = client.post(
            "/score",
            json={
                "loan_amount_kzt": 1_500_000,
                "annuity_kzt": 95_000,
                "income_kzt": 520_000,
                "tenure_months": 24,
                "region_kz": "Almaty",
                "channel": "mobile_app",
                "active_loans": 2,
                "total_debt_kzt": 600_000,
                "credit_utilization": 0.42,
                "utilization_trend_90d": 0.03,
                "max_dpd_90d": 0,
                "bureau_max_dpd_180d": 5,
                "missed_payments_30d": 0,
                "missed_payments_90d": 0,
            },
        )
        assert res.status_code == 200
        assert len(res.json()["top_reasons"]) == 5
