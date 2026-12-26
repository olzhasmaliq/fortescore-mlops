"""Reproducible full-scale (26,000 rows, 52 weeks) ForteScore-MLOps evaluation & benchmark.

Measures:
- Chronological holdout ROC-AUC, Gini (+95% bootstrap CI), PR-AUC, KS, Weekly Stability
  under 90-day label-maturity censoring
- Feature-group ablation (Application-only -> +Bureau -> +Transactions -> Full 24 features)
- Raw vs. calibrated Brier score and 10-bin ECE
- Kazakhstan KZT Expected-Loss business profit lift & default capture rate
- Concurrent async FastAPI /score load test (50 concurrent workers, 500 total requests)
- Clean vs. shifted production_stream drift detection (PSI, KS, Evidently HTML/JSON)
- Real non-synthetic public benchmark check: UCI Default of Credit Card Clients (30,000 rows)
- Honest subgroup & calibration-bin error analysis for evals/ERROR_ANALYSIS.md
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fortescore.config import Settings, get_settings
from fortescore.db.loader import load_synthetic_data
from fortescore.db.models import create_db_engine
from fortescore.features.store import extract_training_frame
from fortescore.monitoring.drift import run_drift_analysis
from fortescore.schemas import ALL_FEATURES
from fortescore.serving.main import create_app
from fortescore.training.calibration import select_and_fit_calibrator
from fortescore.training.metrics import (
    bootstrap_metric_ci,
    compute_binary_metrics,
    compute_weekly_stability,
)
from fortescore.training.pipeline import (
    TemporalSplits,
    TreeFeatureEncoder,
    run_training_pipeline,
    split_temporal_frame,
)

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

APP_FEATURES: tuple[str, ...] = (
    "loan_amount_kzt",
    "annuity_kzt",
    "income_kzt",
    "tenure_months",
    "pti_ratio",
    "loan_to_income",
    "region_kz",
    "channel",
)
BUREAU_FEATURES: tuple[str, ...] = (
    "active_loans",
    "total_debt_kzt",
    "dti_ratio",
    "credit_utilization",
    "utilization_trend_90d",
    "bureau_max_dpd_30d",
    "bureau_max_dpd_180d",
)
TXN_FEATURES: tuple[str, ...] = (
    "missed_payments_30d",
    "missed_payments_90d",
    "missed_payments_180d",
    "max_dpd_90d",
    "max_dpd_180d",
)
VELOCITY_FEATURES: tuple[str, ...] = (
    "prior_app_count",
    "prior_app_velocity_90d",
    "prior_approval_ratio",
    "days_since_prev_app",
)


def _compute_calibration_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> list[dict[str, Any]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    for idx in range(n_bins):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        mask = (y_prob >= lo) & (y_prob <= hi) if idx == n_bins - 1 else (
            (y_prob >= lo) & (y_prob < hi)
        )
        cnt = int(np.sum(mask))
        bins.append(
            {
                "bin": f"[{lo:.1f}, {hi:.1f}{']' if idx == n_bins - 1 else ')'}",
                "count": cnt,
                "mean_pred_pd": round(float(np.mean(y_prob[mask])), 4) if cnt > 0 else None,
                "empirical_default_rate": round(float(np.mean(y_true[mask])), 4)
                if cnt > 0
                else None,
                "abs_gap": round(
                    abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask]))), 4
                )
                if cnt > 0
                else None,
            }
        )
    return bins


def _compute_subgroup_metrics(
    holdout_df: Any,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    col: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for val, grp_idx in holdout_df.groupby(col).groups.items():
        pos = holdout_df.index.get_indexer(grp_idx)
        yt = y_true[pos]
        yp = y_prob[pos]
        if len(np.unique(yt)) < 2:
            continue
        m = compute_binary_metrics(yt, yp)
        rows.append(
            {
                "segment": str(val),
                "count": int(len(yt)),
                "default_rate": round(float(np.mean(yt)), 4),
                "mean_pred_pd": round(float(np.mean(yp)), 4),
                "gini": round(m.gini, 4),
                "brier": round(m.brier_score, 4),
                "ece": round(m.ece_10bin, 4),
            }
        )
    rows.sort(key=lambda r: r["gini"])
    return rows


def _run_feature_ablation(splits: TemporalSplits, seed: int) -> list[dict[str, Any]]:
    """Quantify incremental holdout lift across feature groups using identical LightGBM params."""
    encoder = TreeFeatureEncoder().fit(splits.train)
    x_tr_all = encoder.transform_numpy(splits.train)
    x_cal_all = encoder.transform_numpy(splits.calibration)
    x_ho_all = encoder.transform_numpy(splits.holdout)

    y_tr = splits.train["target"].to_numpy(dtype=np.int64)
    y_cal = splits.calibration["target"].to_numpy(dtype=np.int64)
    y_ho = splits.holdout["target"].to_numpy(dtype=np.int64)
    weeks_ho = splits.holdout["week_num"].to_numpy(dtype=np.int64)

    feature_idx = {name: i for i, name in enumerate(ALL_FEATURES)}
    blocks: list[tuple[str, tuple[str, ...]]] = [
        ("Application-only (8)", APP_FEATURES),
        ("+ Credit Bureau (15)", APP_FEATURES + BUREAU_FEATURES),
        ("+ Payment Transactions (20)", APP_FEATURES + BUREAU_FEATURES + TXN_FEATURES),
        (
            "Full 24 features (+ Velocity)",
            APP_FEATURES + BUREAU_FEATURES + TXN_FEATURES + VELOCITY_FEATURES,
        ),
    ]

    results: list[dict[str, Any]] = []
    prev_gini: float | None = None
    prev_pr: float | None = None
    for label, cols in blocks:
        idxs = [feature_idx[c] for c in cols]
        cat_local = [i for i, c in enumerate(cols) if c in ("region_kz", "channel")]
        model = lgb.LGBMClassifier(
            n_estimators=260,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=35,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )
        model.fit(x_tr_all[:, idxs], y_tr, categorical_feature=cat_local)
        cal_raw = np.asarray(model.predict_proba(x_cal_all[:, idxs])[:, 1], dtype=np.float64)
        ho_raw = np.asarray(model.predict_proba(x_ho_all[:, idxs])[:, 1], dtype=np.float64)
        calibrator, _ = select_and_fit_calibrator(cal_raw, y_cal, seed=seed)
        ho_cal = calibrator.predict(ho_raw)

        m = compute_binary_metrics(y_ho, ho_cal)
        stab = compute_weekly_stability(y_ho, ho_cal, weeks_ho)
        results.append(
            {
                "block": label,
                "feature_count": len(cols),
                "holdout_roc_auc": round(m.roc_auc, 4),
                "holdout_gini": round(m.gini, 4),
                "delta_gini": round(m.gini - prev_gini, 4) if prev_gini is not None else 0.0,
                "holdout_pr_auc": round(m.pr_auc, 4),
                "delta_pr_auc": round(m.pr_auc - prev_pr, 4) if prev_pr is not None else 0.0,
                "stability_score": round(stab.stability_score, 4),
                "cal_brier": round(m.brier_score, 5),
                "cal_ece": round(m.ece_10bin, 5),
            }
        )
        prev_gini = m.gini
        prev_pr = m.pr_auc
    return results


async def _run_concurrent_load_test(
    cfg: Settings,
    sample_hold: pd.DataFrame,
    *,
    total_requests: int = 500,
    concurrency: int = 50,
) -> dict[str, Any]:
    """Run a 50-worker concurrent async load test (500 /score requests) against FastAPI."""
    app = create_app(settings=cfg)
    payloads: list[dict[str, Any]] = []
    rows_list = list(sample_hold.itertuples(index=False))
    for idx in range(total_requests):
        row = rows_list[idx % len(rows_list)]
        payloads.append(
            {
                "customer_id": f"{row.customer_id}-L{idx}",
                "feature_source": "underwriter_summary",
                "loan_amount_kzt": float(row.loan_amount_kzt),
                "annuity_kzt": float(row.annuity_kzt),
                "income_kzt": float(row.income_kzt),
                "tenure_months": int(row.tenure_months),
                "region_kz": str(row.region_kz),
                "channel": str(row.channel),
                "active_loans": int(row.active_loans),
                "total_debt_kzt": float(row.total_debt_kzt),
                "credit_utilization": float(row.credit_utilization),
                "utilization_trend_90d": float(row.utilization_trend_90d),
                "bureau_max_dpd_30d": int(row.bureau_max_dpd_30d),
                "bureau_max_dpd_180d": int(row.bureau_max_dpd_180d),
                "missed_payments_30d": int(row.missed_payments_30d),
                "missed_payments_90d": int(row.missed_payments_90d),
                "missed_payments_180d": int(row.missed_payments_180d),
                "max_dpd_90d": int(row.max_dpd_90d),
                "max_dpd_180d": int(row.max_dpd_180d),
                "prior_app_count": int(row.prior_app_count),
                "prior_app_velocity_90d": int(row.prior_app_velocity_90d),
                "prior_approval_ratio": float(row.prior_approval_ratio),
                "days_since_prev_app": float(row.days_since_prev_app),
            }
        )

    app.state.runtime.startup()
    sem = asyncio.Semaphore(concurrency)
    server_latencies_ms: list[float] = []
    e2e_latencies_ms: list[float] = []
    errors = 0

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Warmup 5 requests before timed load measurement
            for i in range(5):
                await client.post("/score", json=payloads[i])

            async def _worker(body: dict[str, Any]) -> None:
                nonlocal errors
                async with sem:
                    t_req = time.perf_counter()
                    resp = await client.post("/score", json=body)
                    e2e_ms = (time.perf_counter() - t_req) * 1000.0
                    if resp.status_code != 200:
                        errors += 1
                    else:
                        e2e_latencies_ms.append(e2e_ms)
                        server_latencies_ms.append(float(resp.json()["latency_ms"]))

            t_start = time.perf_counter()
            await asyncio.gather(*(_worker(p) for p in payloads))
            wall_s = time.perf_counter() - t_start
    finally:
        app.state.runtime.shutdown()

    return {
        "total_requests": total_requests,
        "concurrency": concurrency,
        "errors": errors,
        "wall_seconds": round(wall_s, 3),
        "rps": round(total_requests / max(wall_s, 1e-6), 1),
        "server_latency_ms": {
            "p50": round(float(np.percentile(server_latencies_ms, 50)), 2),
            "p95": round(float(np.percentile(server_latencies_ms, 95)), 2),
            "p99": round(float(np.percentile(server_latencies_ms, 99)), 2),
            "max": round(float(np.max(server_latencies_ms)), 2),
        },
        "e2e_concurrent_ms": {
            "p50": round(float(np.percentile(e2e_latencies_ms, 50)), 2),
            "p95": round(float(np.percentile(e2e_latencies_ms, 95)), 2),
            "p99": round(float(np.percentile(e2e_latencies_ms, 99)), 2),
            "max": round(float(np.max(e2e_latencies_ms)), 2),
        },
    }


def _run_uci_real_credit_benchmark(seed: int = 42) -> dict[str, Any]:
    """Validate modeling & calibration pipeline on real UCI Default of Credit Card Clients (30k)."""
    try:
        ds = fetch_openml(data_id=42477, as_frame=True, parser="auto")
    except Exception as exc:
        return {"available": False, "reason": str(exc)}

    X = ds.data.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    y = pd.to_numeric(ds.target, errors="coerce").to_numpy(dtype=np.int64)

    # Strict ordered out-of-sample split (60% train / 20% cal / 20% holdout; zero random leakage)
    n = len(y)
    n_tr = int(n * 0.60)
    n_cal = int(n * 0.80)
    X_tr, y_tr = X[:n_tr], y[:n_tr]
    X_cal, y_cal = X[n_tr:n_cal], y[n_tr:n_cal]
    X_ho, y_ho = X[n_cal:], y[n_cal:]

    logreg = Pipeline(
        steps=[
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]
    ).fit(X_tr, y_tr)

    lgbm = lgb.LGBMClassifier(
        n_estimators=220,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    ).fit(X_tr, y_tr)

    cb = CatBoostClassifier(
        iterations=300,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=5.0,
        random_seed=seed,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    ).fit(X_tr, y_tr)

    models_out: list[dict[str, Any]] = []
    for name, mdl in (("logistic_regression", logreg), ("lightgbm", lgbm), ("catboost", cb)):
        cal_raw = np.asarray(mdl.predict_proba(X_cal)[:, 1], dtype=np.float64)
        ho_raw = np.asarray(mdl.predict_proba(X_ho)[:, 1], dtype=np.float64)
        calibrator, _ = select_and_fit_calibrator(cal_raw, y_cal, seed=seed)
        ho_cal = calibrator.predict(ho_raw)
        raw_m = compute_binary_metrics(y_ho, ho_raw)
        cal_m = compute_binary_metrics(y_ho, ho_cal)
        models_out.append(
            {
                "model_family": name,
                "calibration_method": calibrator.method,
                "holdout_roc_auc": round(cal_m.roc_auc, 4),
                "holdout_gini": round(cal_m.gini, 4),
                "holdout_pr_auc": round(cal_m.pr_auc, 4),
                "holdout_ks": round(cal_m.ks_statistic, 4),
                "raw_brier": round(raw_m.brier_score, 5),
                "cal_brier": round(cal_m.brier_score, 5),
                "raw_ece": round(raw_m.ece_10bin, 5),
                "cal_ece": round(cal_m.ece_10bin, 5),
            }
        )

    return {
        "available": True,
        "dataset": "UCI Default of Credit Card Clients (OpenML ID 42477)",
        "rows": {"total": n, "train": len(y_tr), "calibration": len(y_cal), "holdout": len(y_ho)},
        "holdout_default_rate": round(float(np.mean(y_ho)), 4),
        "models": models_out,
    }


def run_benchmark(settings: Settings | None = None) -> dict[str, Any]:
    """Execute the end-to-end 26k-row reproducible benchmark and write reports/benchmark_latest."""
    cfg = settings or get_settings()
    reports_dir = Path(cfg.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    engine = create_db_engine(cfg.database_url)
    counts = load_synthetic_data(
        engine,
        n_applications=26_000,
        n_weeks=52,
        seed=cfg.random_seed,
        force_reload=True,
    )
    frame = extract_training_frame(engine)

    summary = run_training_pipeline(df=frame, settings=cfg)
    assert summary.champion is not None, "Expected a promoted @champion model."

    splits = split_temporal_frame(
        frame,
        train_end_week=cfg.train_end_week,
        calibration_end_week=cfg.calibration_end_week,
        holdout_end_week=cfg.holdout_end_week,
        label_maturity_days=cfg.label_maturity_days,
    )

    y_hold = splits.holdout["target"].to_numpy(dtype=np.int64)
    champ = summary.champion
    _, hold_cal_pd = champ.pyfunc_model.predict_both(splits.holdout[list(ALL_FEATURES)])

    gini_ci = bootstrap_metric_ci(
        y_hold,
        hold_cal_pd,
        lambda yt, yp: 2.0 * float(roc_auc_score(yt, yp)) - 1.0,
        n_bootstrap=300,
        seed=cfg.random_seed,
    )

    # Feature-group ablation table
    ablation_table = _run_feature_ablation(splits, seed=cfg.random_seed)

    # Drift evaluation: clean in-distribution check vs shifted production_stream (weeks 48..51)
    cal_df = splits.calibration.copy()
    prod_df = splits.production_stream.copy()
    _, cal_pd = champ.pyfunc_model.predict_both(cal_df[list(ALL_FEATURES)])
    _, prod_pd = champ.pyfunc_model.predict_both(prod_df[list(ALL_FEATURES)])
    cal_df["calibrated_pd"] = cal_pd
    prod_df["calibrated_pd"] = prod_pd

    mid = len(cal_df) // 2
    clean_drift = run_drift_analysis(
        reference_df=cal_df.iloc[:mid].reset_index(drop=True),
        current_df=cal_df.iloc[mid:].reset_index(drop=True),
        settings=cfg,
        reports_dir=reports_dir / "clean_check",
        generate_evidently_html=False,
    )
    prod_drift = run_drift_analysis(
        reference_df=cal_df,
        current_df=prod_df,
        settings=cfg,
        target_col="target",
        reference_gini=champ.calibrated_holdout.gini,
        reports_dir=reports_dir,
        engine=engine,
        generate_evidently_html=True,
    )
    engine.dispose()

    # Concurrent async FastAPI /score load test (50 concurrent workers, 500 total requests)
    load_test_stats = asyncio.run(
        _run_concurrent_load_test(
            cfg,
            splits.holdout.head(250),
            total_requests=500,
            concurrency=50,
        )
    )

    # Real non-synthetic public benchmark check (UCI Default of Credit Card Clients)
    uci_benchmark = _run_uci_real_credit_benchmark(seed=cfg.random_seed)

    models_table: list[dict[str, Any]] = []
    for c in summary.candidates:
        models_table.append(
            {
                "model_family": c.model_family,
                "run_id": c.run_id,
                "calibration_method": c.calibration_method,
                "holdout_roc_auc": round(c.calibrated_holdout.roc_auc, 4),
                "holdout_gini": round(c.calibrated_holdout.gini, 4),
                "holdout_pr_auc": round(c.calibrated_holdout.pr_auc, 4),
                "holdout_ks": round(c.calibrated_holdout.ks_statistic, 4),
                "raw_brier": round(c.raw_holdout.brier_score, 5),
                "cal_brier": round(c.calibrated_holdout.brier_score, 5),
                "raw_ece": round(c.raw_holdout.ece_10bin, 5),
                "cal_ece": round(c.calibrated_holdout.ece_10bin, 5),
                "mean_weekly_gini": round(c.stability.mean_weekly_gini, 4),
                "weekly_gini_slope": round(c.stability.slope, 5),
                "weekly_gini_resid_std": round(c.stability.residual_std, 4),
                "stability_score": round(c.stability.stability_score, 4),
                "t_approve": c.policy_holdout.t_approve,
                "t_decline": c.policy_holdout.t_decline,
                "portfolio_net_profit_kzt": round(c.policy_holdout.portfolio_net_profit_kzt, 0),
                "baseline_profit_kzt": round(c.policy_holdout.baseline_approve_all_profit_kzt, 0),
                "profit_lift_kzt": round(c.policy_holdout.net_profit_lift_kzt, 0),
                "default_capture_rate": round(c.policy_holdout.default_capture_rate, 4),
                "approve_rate": round(c.policy_holdout.approve_rate, 4),
                "manual_review_rate": round(c.policy_holdout.manual_review_rate, 4),
                "decline_rate": round(c.policy_holdout.decline_rate, 4),
                "gate_passed": c.gate.passed,
                "gate_reasons": c.gate.reasons,
            }
        )

    result: dict[str, Any] = {
        "dataset_counts": counts,
        "split_sizes": summary.split_sizes,
        "label_maturity": {
            "maturity_days": cfg.label_maturity_days,
            "train_cutoff_date": str(splits.train_cutoff_date),
            "maturity_cutoff_date": str(splits.maturity_cutoff_date),
            "censored_immature_rows": splits.censored_immature_rows,
        },
        "default_rates": {
            "train": round(float(splits.train["target"].mean()), 4),
            "calibration": round(float(splits.calibration["target"].mean()), 4),
            "holdout": round(float(splits.holdout["target"].mean()), 4),
            "production_stream": round(float(splits.production_stream["target"].mean()), 4),
        },
        "champion": {
            "model_family": champ.model_family,
            "version": summary.champion_version,
            "run_id": champ.run_id,
            "gini_ci_95": {
                "estimate": round(gini_ci.estimate, 4),
                "low": round(gini_ci.ci_low, 4),
                "high": round(gini_ci.ci_high, 4),
            },
            "weekly_gini": {str(k): round(v, 4) for k, v in champ.stability.weekly_gini.items()},
        },
        "challenger": {
            "model_family": summary.challenger.model_family if summary.challenger else None,
            "version": summary.challenger_version,
        },
        "models": models_table,
        "feature_ablation": ablation_table,
        "concurrent_load_test": load_test_stats,
        "uci_real_credit_benchmark": uci_benchmark,
        "drift": {
            "clean_calibration_check": {
                "overall_status": clean_drift.overall_status,
                "prediction_psi": clean_drift.prediction_psi,
                "prediction_ks_pvalue": clean_drift.prediction_ks_pvalue,
                "critical_feature_count": clean_drift.critical_feature_count,
            },
            "production_stream_check": {
                "overall_status": prod_drift.overall_status,
                "prediction_psi": prod_drift.prediction_psi,
                "prediction_ks_stat": prod_drift.prediction_ks_stat,
                "prediction_ks_pvalue": prod_drift.prediction_ks_pvalue,
                "drifted_feature_count": prod_drift.drifted_feature_count,
                "critical_feature_count": prod_drift.critical_feature_count,
                "weekly_gini_decay": prod_drift.weekly_gini_decay,
                "top_drifted_features": [
                    m.model_dump() for m in prod_drift.feature_metrics[:5]
                ],
            },
        },
        "error_analysis": {
            "calibration_bins": _compute_calibration_bins(y_hold, hold_cal_pd),
            "by_region": _compute_subgroup_metrics(
                splits.holdout, y_hold, hold_cal_pd, "region_kz"
            ),
            "by_channel": _compute_subgroup_metrics(
                splits.holdout, y_hold, hold_cal_pd, "channel"
            ),
        },
    }

    out_path = reports_dir / "benchmark_latest.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    report = run_benchmark()
    print(json.dumps(report, indent=2))
