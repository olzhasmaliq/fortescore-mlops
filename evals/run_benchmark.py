"""Reproducible full-scale (26,000 rows, 52 weeks) ForteScore-MLOps evaluation & benchmark.

Measures:
- Chronological holdout ROC-AUC, Gini (+95% bootstrap CI), PR-AUC, KS, Weekly Stability
- Raw vs. calibrated Brier score and 10-bin ECE
- Kazakhstan KZT Expected-Loss business profit lift & default capture rate
- Live /score CPU latency (p50, p95, p99 across 200 requests incl. TreeSHAP + DB audit logging)
- Clean vs. shifted production_stream drift detection (PSI, KS, Evidently HTML/JSON)
- Honest subgroup & calibration-bin error analysis for evals/ERROR_ANALYSIS.md
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient
from sklearn.metrics import roc_auc_score

from fortescore.config import Settings, get_settings
from fortescore.db.loader import load_synthetic_data
from fortescore.db.models import create_db_engine
from fortescore.features.store import extract_training_frame
from fortescore.monitoring.drift import run_drift_analysis
from fortescore.schemas import ALL_FEATURES
from fortescore.serving.main import create_app
from fortescore.training.metrics import bootstrap_metric_ci, compute_binary_metrics
from fortescore.training.pipeline import run_training_pipeline, split_temporal_frame

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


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

    # Live FastAPI /score latency benchmark (200 real requests from holdout)
    app = create_app(settings=cfg)
    latencies_ms: list[float] = []
    sample_hold = splits.holdout.head(200)
    with TestClient(app) as client:
        for row in sample_hold.itertuples(index=False):
            payload = {
                "customer_id": str(row.customer_id),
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
            resp = client.post("/score", json=payload)
            assert resp.status_code == 200
            latencies_ms.append(float(resp.json()["latency_ms"]))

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
        "latency_ms_200_calls": {
            "p50": round(float(np.percentile(latencies_ms, 50)), 2),
            "p95": round(float(np.percentile(latencies_ms, 95)), 2),
            "p99": round(float(np.percentile(latencies_ms, 99)), 2),
            "max": round(float(np.max(latencies_ms)), 2),
        },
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
