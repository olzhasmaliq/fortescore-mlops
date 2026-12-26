"""Phase 1 Gate: Zero look-ahead leakage and exact online/offline feature parity tests."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import insert

from fortescore.data.synthetic import generate_synthetic_credit_data
from fortescore.db.loader import load_dataset, load_synthetic_data
from fortescore.db.models import (
    Application,
    CreditBureauHistory,
    PaymentTransaction,
    create_db_engine,
)
from fortescore.features.store import compute_online_features, extract_training_frame
from fortescore.schemas import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    ApplicationPayload,
    BureauRecord,
    PaymentTxnRecord,
    PriorApplicationRecord,
)


@pytest.fixture()
def seeded_db(tmp_path: Path):
    """Create a temporary SQLite DB loaded with deterministic multi-week credit history."""
    db_url = f"sqlite:///{tmp_path / 'phase1_test.db'}"
    engine = create_db_engine(db_url)
    dataset = generate_synthetic_credit_data(n_applications=1_200, n_weeks=52, seed=42)
    load_dataset(engine, dataset, force_reload=True)
    yield engine, dataset
    engine.dispose()


def test_zero_lookahead_leakage_offline_sql(seeded_db) -> None:
    """Inserting same-day or future bureau/txn/application events must not alter prior features."""
    engine, dataset = seeded_db
    before_df = extract_training_frame(engine).set_index("case_id").sort_index()
    original_case_ids = list(before_df.index)

    # Pick the latest application of 25 distinct customers and inject same-day & future events
    # strictly >= that customer's latest date_decision so NO existing row may ever see them.
    latest_per_customer = (
        dataset.applications.sort_values("date_decision")
        .groupby("customer_id", as_index=False)
        .tail(1)
    )
    sample_apps = latest_per_customer.iloc[::30].head(25)
    next_bureau_id = int(dataset.credit_bureau_history["bureau_id"].max()) + 100
    next_txn_id = int(dataset.payment_transactions["txn_id"].max()) + 100
    next_case_id = int(dataset.applications["case_id"].max()) + 100

    future_bureau = []
    future_txns = []
    future_apps = []

    for row in sample_apps.itertuples(index=False):
        for delta_days in (0, 1, 14):
            event_date = row.date_decision + timedelta(days=delta_days)
            future_bureau.append(
                {
                    "bureau_id": next_bureau_id,
                    "customer_id": row.customer_id,
                    "report_date": event_date,
                    "active_loans": 19,
                    "total_debt_kzt": 45_000_000.0,
                    "max_dpd_30d": 250,
                    "max_dpd_180d": 360,
                    "credit_utilization": 1.95,
                }
            )
            next_bureau_id += 1

            future_txns.append(
                {
                    "txn_id": next_txn_id,
                    "customer_id": row.customer_id,
                    "txn_date": event_date,
                    "amount_kzt": 999_000.0,
                    "days_past_due": 299,
                    "is_missed": 1,
                }
            )
            next_txn_id += 1

        # Also inject a same-day and next-day rejected application for the same customer
        for delta_days in (0, 2):
            future_apps.append(
                {
                    "case_id": next_case_id,
                    "customer_id": row.customer_id,
                    "date_decision": row.date_decision + timedelta(days=delta_days),
                    "week_num": int(row.week_num),
                    "loan_amount_kzt": 5_000_000.0,
                    "annuity_kzt": 300_000.0,
                    "income_kzt": 400_000.0,
                    "tenure_months": 24,
                    "region_kz": row.region_kz,
                    "channel": row.channel,
                    "was_approved": 0,
                    "target": 1,
                }
            )
            next_case_id += 1

    with engine.begin() as conn:
        conn.execute(insert(CreditBureauHistory.__table__), future_bureau)
        conn.execute(insert(PaymentTransaction.__table__), future_txns)
        conn.execute(insert(Application.__table__), future_apps)

    after_df = (
        extract_training_frame(engine)
        .set_index("case_id")
        .loc[original_case_ids]
        .sort_index()
    )

    for col in NUMERIC_FEATURES:
        np.testing.assert_allclose(
            before_df[col].to_numpy(),
            after_df[col].to_numpy(),
            rtol=0.0,
            atol=1e-12,
            err_msg=f"Look-ahead leakage detected in offline SQL feature '{col}'",
        )


def test_zero_lookahead_leakage_online() -> None:
    """Online feature builder must strictly ignore records on or after date_decision."""
    from datetime import date

    decision = date(2025, 6, 15)
    app = ApplicationPayload(
        customer_id="CUST-LEAK-01",
        date_decision=decision,
        loan_amount_kzt=1_200_000.0,
        annuity_kzt=85_000.0,
        income_kzt=420_000.0,
        tenure_months=18,
        region_kz="Astana",
        channel="mobile_app",
    )
    past_bureau = [
        BureauRecord(
            report_date=decision - timedelta(days=60),
            active_loans=1,
            total_debt_kzt=300_000.0,
            max_dpd_30d=0,
            max_dpd_180d=0,
            credit_utilization=0.25,
        ),
        BureauRecord(
            report_date=decision - timedelta(days=10),
            active_loans=1,
            total_debt_kzt=320_000.0,
            max_dpd_30d=0,
            max_dpd_180d=5,
            credit_utilization=0.35,
        ),
    ]
    past_txns = [
        PaymentTxnRecord(
            txn_date=decision - timedelta(days=20),
            amount_kzt=45_000.0,
            days_past_due=0,
            is_missed=0,
        ),
    ]
    past_priors = [
        PriorApplicationRecord(date_decision=decision - timedelta(days=45), was_approved=1)
    ]

    clean_vec = compute_online_features(app, past_bureau, past_txns, past_priors)

    poisoned_bureau = [
        *past_bureau,
        BureauRecord(
            report_date=decision,
            active_loans=9,
            total_debt_kzt=20_000_000.0,
            max_dpd_30d=90,
            max_dpd_180d=180,
            credit_utilization=1.8,
        ),
        BureauRecord(
            report_date=decision + timedelta(days=5),
            active_loans=10,
            total_debt_kzt=25_000_000.0,
            max_dpd_30d=120,
            max_dpd_180d=240,
            credit_utilization=1.9,
        ),
    ]
    poisoned_txns = [
        *past_txns,
        PaymentTxnRecord(txn_date=decision, amount_kzt=50_000.0, days_past_due=90, is_missed=1),
        PaymentTxnRecord(
            txn_date=decision + timedelta(days=3),
            amount_kzt=50_000.0,
            days_past_due=120,
            is_missed=1,
        ),
    ]
    poisoned_priors = [
        *past_priors,
        PriorApplicationRecord(date_decision=decision, was_approved=0),
        PriorApplicationRecord(date_decision=decision + timedelta(days=10), was_approved=0),
    ]

    poisoned_vec = compute_online_features(app, poisoned_bureau, poisoned_txns, poisoned_priors)
    assert clean_vec.model_dump() == poisoned_vec.model_dump()


def test_online_offline_feature_parity(seeded_db) -> None:
    """Offline SQL feature frame and online feature builder must agree within 1e-9."""
    engine, dataset = seeded_db
    offline_df = extract_training_frame(engine).set_index("case_id")

    bureau_by_cust = {
        cid: grp.sort_values(["report_date", "bureau_id"])
        for cid, grp in dataset.credit_bureau_history.groupby("customer_id")
    }
    txns_by_cust = {
        cid: grp for cid, grp in dataset.payment_transactions.groupby("customer_id")
    }
    apps_by_cust = {
        cid: grp for cid, grp in dataset.applications.groupby("customer_id")
    }

    # Include repeat customers and customers across early/mid/late weeks
    repeat_cids = set(
        dataset.applications["customer_id"]
        .value_counts()
        .loc[lambda s: s > 1]
        .index
    )
    repeat_sample = dataset.applications[
        dataset.applications["customer_id"].isin(repeat_cids)
    ].head(30)
    general_sample = dataset.applications.iloc[::30].head(30)
    test_apps = pd.concat([repeat_sample, general_sample]).drop_duplicates(subset=["case_id"])

    assert len(test_apps) >= 35

    for row in test_apps.itertuples(index=False):
        cid = row.customer_id
        app_payload = ApplicationPayload(
            customer_id=cid,
            date_decision=row.date_decision,
            loan_amount_kzt=float(row.loan_amount_kzt),
            annuity_kzt=float(row.annuity_kzt),
            income_kzt=float(row.income_kzt),
            tenure_months=int(row.tenure_months),
            region_kz=row.region_kz,
            channel=row.channel,
        )

        b_df = bureau_by_cust.get(cid)
        b_records = (
            [
                BureauRecord(
                    report_date=b.report_date,
                    active_loans=int(b.active_loans),
                    total_debt_kzt=float(b.total_debt_kzt),
                    max_dpd_30d=int(b.max_dpd_30d),
                    max_dpd_180d=int(b.max_dpd_180d),
                    credit_utilization=float(b.credit_utilization),
                )
                for b in b_df.itertuples(index=False)
            ]
            if b_df is not None
            else []
        )

        t_df = txns_by_cust.get(cid)
        t_records = (
            [
                PaymentTxnRecord(
                    txn_date=t.txn_date,
                    amount_kzt=float(t.amount_kzt),
                    days_past_due=int(t.days_past_due),
                    is_missed=int(t.is_missed),
                )
                for t in t_df.itertuples(index=False)
            ]
            if t_df is not None
            else []
        )

        p_df = apps_by_cust.get(cid)
        p_records = (
            [
                PriorApplicationRecord(
                    date_decision=p.date_decision,
                    was_approved=int(p.was_approved),
                )
                for p in p_df.itertuples(index=False)
                if p.case_id != row.case_id
            ]
            if p_df is not None
            else []
        )

        online_vec = compute_online_features(app_payload, b_records, t_records, p_records)
        online_dict = online_vec.model_dump()
        offline_row = offline_df.loc[row.case_id]

        for col in NUMERIC_FEATURES:
            diff = abs(float(offline_row[col]) - float(online_dict[col]))
            assert diff < 1e-9, (
                f"Parity breach on case_id={row.case_id}, feature={col}: "
                f"offline={offline_row[col]} vs online={online_dict[col]} (diff={diff})"
            )
        for col in CATEGORICAL_FEATURES:
            assert str(offline_row[col]) == str(online_dict[col])


def test_synthetic_determinism_and_macro_drift() -> None:
    """Generator must be deterministic and inject realistic macro shift in weeks >= 48."""
    ds1 = generate_synthetic_credit_data(n_applications=2_600, n_weeks=52, seed=42)
    ds2 = generate_synthetic_credit_data(n_applications=2_600, n_weeks=52, seed=42)

    pd.testing.assert_frame_equal(ds1.applications, ds2.applications)
    pd.testing.assert_frame_equal(ds1.credit_bureau_history, ds2.credit_bureau_history)
    pd.testing.assert_frame_equal(ds1.payment_transactions, ds2.payment_transactions)

    assert set(ds1.applications["week_num"].unique()) == set(range(52))

    # Verify late-week macro shift increases loan amounts relative to baseline weeks
    early_loan = ds1.applications.loc[ds1.applications["week_num"] <= 31, "loan_amount_kzt"].mean()
    prod_loan = ds1.applications.loc[ds1.applications["week_num"] >= 48, "loan_amount_kzt"].mean()
    assert prod_loan > early_loan * 1.15


def test_idempotent_loader(tmp_path: Path) -> None:
    """Running load_synthetic_data twice must not duplicate rows."""
    engine = create_db_engine(f"sqlite:///{tmp_path / 'idempotent.db'}")
    counts_first = load_synthetic_data(engine, n_applications=520, n_weeks=52, seed=7)
    counts_second = load_synthetic_data(engine, n_applications=520, n_weeks=52, seed=7)
    assert counts_first == counts_second
    assert counts_first["applications"] == 520
    engine.dispose()


def test_same_day_multi_application_parity_zero_intraday_leakage(tmp_path: Path) -> None:
    """Same-day applications by one customer must never leak into each other."""
    from datetime import date

    engine = create_db_engine(f"sqlite:///{tmp_path / 'same_day.db'}")
    from fortescore.db.models import init_db

    init_db(engine)
    cid = "CUST-SAMEDAY-01"
    prior_day = date(2025, 5, 1)
    same_day = date(2025, 6, 15)

    with engine.begin() as conn:
        conn.execute(
            insert(Application.__table__),
            [
                {
                    "case_id": 90000,
                    "customer_id": cid,
                    "date_decision": prior_day,
                    "week_num": 16,
                    "loan_amount_kzt": 800_000.0,
                    "annuity_kzt": 55_000.0,
                    "income_kzt": 450_000.0,
                    "tenure_months": 18,
                    "region_kz": "Astana",
                    "channel": "mobile_app",
                    "was_approved": 1,
                    "target": 0,
                },
                {
                    "case_id": 90001,
                    "customer_id": cid,
                    "date_decision": same_day,
                    "week_num": 22,
                    "loan_amount_kzt": 1_200_000.0,
                    "annuity_kzt": 80_000.0,
                    "income_kzt": 450_000.0,
                    "tenure_months": 24,
                    "region_kz": "Astana",
                    "channel": "mobile_app",
                    "was_approved": 0,
                    "target": 1,
                },
                {
                    "case_id": 90002,
                    "customer_id": cid,
                    "date_decision": same_day,
                    "week_num": 22,
                    "loan_amount_kzt": 1_500_000.0,
                    "annuity_kzt": 95_000.0,
                    "income_kzt": 450_000.0,
                    "tenure_months": 24,
                    "region_kz": "Astana",
                    "channel": "web",
                    "was_approved": 1,
                    "target": 0,
                },
            ],
        )
        conn.execute(
            insert(CreditBureauHistory.__table__),
            [
                {
                    "bureau_id": 91001,
                    "customer_id": cid,
                    "report_date": same_day - timedelta(days=20),
                    "active_loans": 2,
                    "total_debt_kzt": 600_000.0,
                    "max_dpd_30d": 0,
                    "max_dpd_180d": 5,
                    "credit_utilization": 0.42,
                },
                {
                    "bureau_id": 91002,
                    "customer_id": cid,
                    "report_date": same_day,
                    "active_loans": 9,
                    "total_debt_kzt": 9_000_000.0,
                    "max_dpd_30d": 90,
                    "max_dpd_180d": 180,
                    "credit_utilization": 1.85,
                },
            ],
        )
        conn.execute(
            insert(PaymentTransaction.__table__),
            [
                {
                    "txn_id": 92001,
                    "customer_id": cid,
                    "txn_date": same_day - timedelta(days=15),
                    "amount_kzt": 55_000.0,
                    "days_past_due": 4,
                    "is_missed": 0,
                },
                {
                    "txn_id": 92002,
                    "customer_id": cid,
                    "txn_date": same_day,
                    "amount_kzt": 55_000.0,
                    "days_past_due": 120,
                    "is_missed": 1,
                },
            ],
        )

    offline = extract_training_frame(engine).set_index("case_id")
    engine.dispose()

    bureau_recs = [
        BureauRecord(
            report_date=same_day - timedelta(days=20),
            active_loans=2,
            total_debt_kzt=600_000.0,
            max_dpd_30d=0,
            max_dpd_180d=5,
            credit_utilization=0.42,
        ),
        BureauRecord(
            report_date=same_day,
            active_loans=9,
            total_debt_kzt=9_000_000.0,
            max_dpd_30d=90,
            max_dpd_180d=180,
            credit_utilization=1.85,
        ),
    ]
    txn_recs = [
        PaymentTxnRecord(
            txn_date=same_day - timedelta(days=15),
            amount_kzt=55_000.0,
            days_past_due=4,
            is_missed=0,
        ),
        PaymentTxnRecord(
            txn_date=same_day,
            amount_kzt=55_000.0,
            days_past_due=120,
            is_missed=1,
        ),
    ]
    all_apps = [
        (90001, 1_200_000.0, 80_000.0, "mobile_app", 0),
        (90002, 1_500_000.0, 95_000.0, "web", 1),
    ]

    for case_id, amt, ann, ch, _approved in all_apps:
        # Include the OTHER same-day application in prior_applications to prove strict < cutoff
        other_priors = [
            PriorApplicationRecord(date_decision=prior_day, was_approved=1),
            *[
                PriorApplicationRecord(date_decision=same_day, was_approved=o_app)
                for o_cid, _, _, _, o_app in all_apps
                if o_cid != case_id
            ],
        ]
        online = compute_online_features(
            ApplicationPayload(
                customer_id=cid,
                date_decision=same_day,
                loan_amount_kzt=amt,
                annuity_kzt=ann,
                income_kzt=450_000.0,
                tenure_months=24,
                region_kz="Astana",
                channel=ch,
            ),
            bureau_recs,
            txn_recs,
            other_priors,
        ).model_dump()

        row = offline.loc[case_id]
        # Neither same-day application may see the other (strictly 1 prior app from May 1)
        assert float(row["prior_app_count"]) == 1.0
        assert float(row["prior_approval_ratio"]) == 1.0
        assert float(row["days_since_prev_app"]) == float((same_day - prior_day).days)
        for col in NUMERIC_FEATURES:
            assert abs(float(row[col]) - float(online[col])) < 1e-9, (
                f"Same-day parity breach on case_id={case_id}, feature={col}"
            )
