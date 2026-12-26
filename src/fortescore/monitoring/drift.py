"""Deterministic PSI/KS + Evidently HTML/JSON drift monitoring for credit scoring.

Computes:
- Covariate PSI & two-sample KS per numeric feature (PSI > 0.20 CRITICAL, 0.10-0.20 WARNING)
- Prediction score distribution drift (PSI + KS test at alpha = 0.01)
- Optional weekly Gini decay check when ground-truth labels arrive
- Persists both `reports/drift_latest.json` and `reports/drift_latest.html` (Evidently)
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score
from sqlalchemy import insert
from sqlalchemy.engine import Engine

from fortescore.config import Settings, get_settings
from fortescore.db.models import DriftRun, init_db
from fortescore.schemas import (
    NUMERIC_FEATURES,
    DriftFeatureMetric,
    DriftStatus,
    DriftSummaryResponse,
)

MONITORED_FEATURES: tuple[str, ...] = (
    "loan_amount_kzt",
    "income_kzt",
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
)


def compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-4,
) -> float:
    """Compute Population Stability Index (PSI) using quantile bins fitted on reference."""
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    # Quantile edges from reference distribution (deduplicated for discrete/zero-inflated features)
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        # Fallback for nearly-constant / sparse integer features (e.g., missed_payments_30d)
        lo = min(float(np.min(ref)), float(np.min(cur)))
        hi = max(float(np.max(ref)), float(np.max(cur)))
        if hi <= lo:
            return 0.0
        edges = np.linspace(lo, hi, min(n_bins, 5) + 1)

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = np.clip(ref_counts / max(len(ref), 1), eps, 1.0)
    cur_pct = np.clip(cur_counts / max(len(cur), 1), eps, 1.0)
    ref_pct = ref_pct / np.sum(ref_pct)
    cur_pct = cur_pct / np.sum(cur_pct)

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return max(0.0, psi)


def _classify_psi(psi: float, warn: float, crit: float) -> DriftStatus:
    if psi >= crit:
        return "CRITICAL"
    if psi >= warn:
        return "WARNING"
    return "OK"


def run_drift_analysis(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    *,
    settings: Settings | None = None,
    pred_col: str = "calibrated_pd",
    target_col: str | None = None,
    reference_gini: float | None = None,
    reports_dir: Path | str | None = None,
    engine: Engine | None = None,
    generate_evidently_html: bool = True,
) -> DriftSummaryResponse:
    """Run deterministic PSI/KS + Evidently drift check and persist JSON + HTML reports."""
    cfg = settings or get_settings()
    out_dir = Path(reports_dir or cfg.reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_cols = [
        c for c in MONITORED_FEATURES if c in reference_df.columns and c in current_df.columns
    ]
    if not feature_cols:
        feature_cols = [
            c for c in NUMERIC_FEATURES if c in reference_df.columns and c in current_df.columns
        ]

    feature_metrics: list[DriftFeatureMetric] = []
    for col in feature_cols:
        ref_vals = pd.to_numeric(reference_df[col], errors="coerce").dropna().to_numpy()
        cur_vals = pd.to_numeric(current_df[col], errors="coerce").dropna().to_numpy()
        psi = compute_psi(ref_vals, cur_vals)
        if len(ref_vals) > 1 and len(cur_vals) > 1:
            ks_res = ks_2samp(ref_vals, cur_vals, method="asymp")
            ks_stat = float(ks_res.statistic)
            ks_pval = float(ks_res.pvalue)
        else:
            ks_stat, ks_pval = 0.0, 1.0

        status = _classify_psi(psi, cfg.drift_psi_warning, cfg.drift_psi_critical)
        feature_metrics.append(
            DriftFeatureMetric(
                feature=col,
                psi=round(psi, 6),
                ks_statistic=round(ks_stat, 6),
                ks_pvalue=round(ks_pval, 8),
                status=status,
            )
        )

    feature_metrics.sort(key=lambda m: m.psi, reverse=True)

    # Prediction score drift
    if pred_col in reference_df.columns and pred_col in current_df.columns:
        ref_pred = pd.to_numeric(reference_df[pred_col], errors="coerce").dropna().to_numpy()
        cur_pred = pd.to_numeric(current_df[pred_col], errors="coerce").dropna().to_numpy()
        pred_psi = compute_psi(ref_pred, cur_pred)
        ks_pred = (
            ks_2samp(ref_pred, cur_pred, method="asymp")
            if len(ref_pred) > 1 and len(cur_pred) > 1
            else None
        )
        pred_ks_stat = float(ks_pred.statistic) if ks_pred is not None else 0.0
        pred_ks_pval = float(ks_pred.pvalue) if ks_pred is not None else 1.0
    else:
        pred_psi, pred_ks_stat, pred_ks_pval = 0.0, 0.0, 1.0

    pred_drift_detected = bool(
        pred_ks_pval < cfg.drift_ks_alpha or pred_psi >= cfg.drift_psi_warning
    )

    # Optional weekly Gini decay when delayed ground-truth labels arrive
    weekly_gini_decay: float | None = None
    if (
        target_col is not None
        and target_col in current_df.columns
        and pred_col in current_df.columns
        and reference_gini is not None
    ):
        y_cur = current_df[target_col].to_numpy(dtype=np.int64)
        p_cur = current_df[pred_col].to_numpy(dtype=np.float64)
        if len(np.unique(y_cur)) >= 2:
            cur_gini = 2.0 * float(roc_auc_score(y_cur, p_cur)) - 1.0
            weekly_gini_decay = round(cur_gini - reference_gini, 6)

    critical_count = sum(1 for m in feature_metrics if m.status == "CRITICAL")
    drifted_count = sum(1 for m in feature_metrics if m.status in ("WARNING", "CRITICAL"))

    if critical_count > 0 or pred_psi >= cfg.drift_psi_critical:
        overall_status: DriftStatus = "CRITICAL"
    elif drifted_count > 0 or pred_drift_detected:
        overall_status = "WARNING"
    else:
        overall_status = "OK"

    json_path = out_dir / "drift_latest.json"
    html_path = out_dir / "drift_latest.html"

    # Generate Evidently HTML report over monitored numeric features + calibrated_pd
    saved_html_path: str | None = None
    if generate_evidently_html and len(reference_df) >= 10 and len(current_df) >= 10:
        from evidently import Report
        from evidently.presets import DataDriftPreset

        ev_cols = list(feature_cols)
        if pred_col in reference_df.columns and pred_col in current_df.columns:
            ev_cols.append(pred_col)
        ref_ev = reference_df[ev_cols].reset_index(drop=True)
        cur_ev = current_df[ev_cols].reset_index(drop=True)
        report = Report([DataDriftPreset()])
        snapshot = report.run(current_data=cur_ev, reference_data=ref_ev)
        snapshot.save_html(str(html_path))
        saved_html_path = str(html_path)

    summary = DriftSummaryResponse(
        run_timestamp=datetime.now(UTC),
        reference_size=len(reference_df),
        current_size=len(current_df),
        overall_status=overall_status,
        prediction_psi=round(pred_psi, 6),
        prediction_ks_stat=round(pred_ks_stat, 6),
        prediction_ks_pvalue=round(pred_ks_pval, 8),
        prediction_drift_detected=pred_drift_detected,
        drifted_feature_count=drifted_count,
        critical_feature_count=critical_count,
        weekly_gini_decay=weekly_gini_decay,
        feature_metrics=feature_metrics,
        html_report_path=saved_html_path,
        json_report_path=str(json_path),
    )

    json_payload = summary.model_dump_json(indent=2)
    json_path.write_text(json_payload, encoding="utf-8")

    if engine is not None:
        init_db(engine)
        with engine.begin() as conn:
            conn.execute(
                insert(DriftRun.__table__),
                {
                    "run_timestamp": summary.run_timestamp,
                    "reference_size": summary.reference_size,
                    "current_size": summary.current_size,
                    "overall_status": summary.overall_status,
                    "prediction_psi": summary.prediction_psi,
                    "prediction_ks_pvalue": summary.prediction_ks_pvalue,
                    "drifted_feature_count": summary.drifted_feature_count,
                    "summary_json": json.dumps(summary.model_dump(mode="json")),
                },
            )

    return summary
