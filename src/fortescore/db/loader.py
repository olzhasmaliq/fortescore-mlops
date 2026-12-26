"""Idempotent bulk loader populating PostgreSQL 16 or SQLite with synthetic credit data."""

from __future__ import annotations

import pandas as pd
from sqlalchemy import func, insert, select, text
from sqlalchemy.engine import Engine

from fortescore.data.synthetic import SyntheticDataset, generate_synthetic_credit_data
from fortescore.db.models import (
    Application,
    CreditBureauHistory,
    PaymentTransaction,
    init_db,
)


def _bulk_insert_df(
    engine: Engine,
    table: object,
    df: pd.DataFrame,
    chunk_size: int = 5000,
) -> None:
    records = df.to_dict(orient="records")
    with engine.begin() as conn:
        for start in range(0, len(records), chunk_size):
            batch = records[start : start + chunk_size]
            if batch:
                conn.execute(insert(table), batch)  # type: ignore[arg-type]


def load_dataset(
    engine: Engine,
    dataset: SyntheticDataset,
    force_reload: bool = False,
) -> dict[str, int]:
    """Idempotently load a SyntheticDataset into the database."""
    init_db(engine)

    with engine.connect() as conn:
        existing_apps = conn.execute(select(func.count()).select_from(Application)).scalar_one()

    if existing_apps > 0 and not force_reload:
        with engine.connect() as conn:
            existing_bureau = conn.execute(
                select(func.count()).select_from(CreditBureauHistory)
            ).scalar_one()
            existing_txns = conn.execute(
                select(func.count()).select_from(PaymentTransaction)
            ).scalar_one()
        return {
            "applications": int(existing_apps),
            "credit_bureau_history": int(existing_bureau),
            "payment_transactions": int(existing_txns),
        }

    if force_reload:
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM payment_transactions"))
            conn.execute(text("DELETE FROM credit_bureau_history"))
            conn.execute(text("DELETE FROM applications"))

    _bulk_insert_df(engine, Application.__table__, dataset.applications)
    _bulk_insert_df(engine, CreditBureauHistory.__table__, dataset.credit_bureau_history)
    _bulk_insert_df(engine, PaymentTransaction.__table__, dataset.payment_transactions)

    return {
        "applications": len(dataset.applications),
        "credit_bureau_history": len(dataset.credit_bureau_history),
        "payment_transactions": len(dataset.payment_transactions),
    }


def load_synthetic_data(
    engine: Engine,
    n_applications: int = 26_000,
    n_weeks: int = 52,
    seed: int = 42,
    force_reload: bool = False,
) -> dict[str, int]:
    """Generate and idempotently load synthetic credit tables into the target database."""
    init_db(engine)
    if not force_reload:
        with engine.connect() as conn:
            existing = conn.execute(select(func.count()).select_from(Application)).scalar_one()
        if existing > 0:
            return load_dataset(
                engine,
                SyntheticDataset(
                    applications=pd.DataFrame(),
                    credit_bureau_history=pd.DataFrame(),
                    payment_transactions=pd.DataFrame(),
                ),
                force_reload=False,
            )

    dataset = generate_synthetic_credit_data(
        n_applications=n_applications,
        n_weeks=n_weeks,
        seed=seed,
    )
    return load_dataset(engine, dataset, force_reload=force_reload)
