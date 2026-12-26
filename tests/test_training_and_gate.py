"""Phase 2 Gate: Temporal split order, stability formula, calibration, KZT policy & MLflow gate."""

from __future__ import annotations

from pathlib import Path

import mlflow.pyfunc
import numpy as np
from mlflow.tracking import MlflowClient

from fortescore.config import Settings
from fortescore.data.synthetic import generate_synthetic_credit_data
from fortescore.db.loader import load_dataset
from fortescore.db.models import create_db_engine
from fortescore.features.store import extract_training_frame
from fortescore.schemas import ALL_FEATURES
from fortescore.training.metrics import (
    BinaryMetrics,
    StabilityMetrics,
    bootstrap_metric_ci,
    compute_weekly_stability,
)
from fortescore.training.pipeline import (
    evaluate_promotion_gate,
    run_training_pipeline,
    split_temporal_frame,
)


def test_weekly_stability_formula_exact() -> None:
    """Home Credit weekly stability penalizes negative Gini trend and residual jitter."""
    rng = np.random.default_rng(7)
    y_list, p_list, w_list = [], [], []
    # Construct 6 weeks where discrimination degrades over time
    for idx, week in enumerate(range(40, 46)):
        n = 400
        y_w = rng.binomial(1, 0.25, size=n)
        signal = 2.4 - 0.35 * idx
        p_w = np.clip(0.2 + signal * 0.18 * y_w + rng.normal(0.0, 0.25, size=n), 0.01, 0.99)
        y_list.append(y_w)
        p_list.append(p_w)
        w_list.append(np.full(n, week))

    stab = compute_weekly_stability(
        np.concatenate(y_list),
        np.concatenate(p_list),
        np.concatenate(w_list),
    )
    assert len(stab.weekly_gini) == 6
    assert stab.slope < 0.0
    expected = stab.mean_weekly_gini + 88.0 * min(0.0, stab.slope) - 0.5 * stab.residual_std
    assert abs(stab.stability_score - expected) < 1e-12


def test_bootstrap_ci_brackets_estimate() -> None:
    """Bootstrap 95% CI must bracket the point estimate."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(12)
    y = rng.binomial(1, 0.15, size=800)
    p = np.clip(0.1 + 0.5 * y + rng.normal(0.0, 0.25, size=800), 0.01, 0.99)
    ci = bootstrap_metric_ci(
        y,
        p,
        lambda yt, yp: 2.0 * float(roc_auc_score(yt, yp)) - 1.0,
        n_bootstrap=100,
        seed=12,
    )
    assert ci.ci_low <= ci.estimate <= ci.ci_high


def test_promotion_gate_rejects_failing_candidate() -> None:
    """Promotion gate must reject candidates failing Gini, baseline lift, Brier, or slope."""
    cfg = Settings()
    raw = BinaryMetrics(0.75, 0.50, 0.30, 0.40, brier_score=0.080, ece_10bin=0.03)
    bad_cal = BinaryMetrics(0.70, 0.40, 0.24, 0.32, brier_score=0.095, ece_10bin=0.06)
    bad_stab = StabilityMetrics(
        mean_weekly_gini=0.40,
        slope=-0.04,
        residual_std=0.05,
        stability_score=-3.145,
        weekly_gini={40: 0.48, 41: 0.44, 42: 0.40},
    )
    res = evaluate_promotion_gate(
        model_family="lightgbm",
        raw_holdout=raw,
        calibrated_holdout=bad_cal,
        stability=bad_stab,
        baseline_gini=0.46,
        baseline_pr_auc=0.28,
        settings=cfg,
    )
    assert not res.passed
    assert len(res.reasons) == 5


def test_end_to_end_temporal_training_and_mlflow_promotion(tmp_path: Path) -> None:
    """Full pipeline trains 3 models chronologically, passes gates, and promotes @champion."""
    db_url = f"sqlite:///{tmp_path / 'train_test.db'}"
    mlflow_uri = f"sqlite:///{tmp_path / 'mlflow_test.db'}"
    artifacts_dir = tmp_path / "mlartifacts"

    cfg = Settings(
        database_url=db_url,
        mlflow_tracking_uri=mlflow_uri,
        mlflow_artifact_root=str(artifacts_dir),
        mlflow_model_name="fortescore-credit-test",
        random_seed=42,
    )

    engine = create_db_engine(db_url)
    dataset = generate_synthetic_credit_data(n_applications=7_800, n_weeks=52, seed=42)
    load_dataset(engine, dataset, force_reload=True)
    frame = extract_training_frame(engine)
    engine.dispose()

    # Verify strict chronological split order and 90-day label-maturity censoring
    splits = split_temporal_frame(frame, label_maturity_days=90)
    assert splits.censored_immature_rows > 0
    assert splits.train_cutoff_date is not None
    assert splits.maturity_cutoff_date is not None
    assert (splits.train_cutoff_date - splits.maturity_cutoff_date).days == 90
    assert splits.train["date_decision"].max() <= splits.maturity_cutoff_date
    assert splits.train["week_num"].max() <= 19
    assert splits.calibration["week_num"].min() == 32
    assert splits.calibration["week_num"].max() == 39
    assert splits.holdout["week_num"].min() == 40
    assert splits.holdout["week_num"].max() == 47
    assert splits.production_stream["week_num"].min() == 48

    summary = run_training_pipeline(
        df=frame,
        settings=cfg,
        experiment_name="fortescore-test-exp",
    )

    families = [c.model_family for c in summary.candidates]
    assert families == ["logistic_regression", "lightgbm", "catboost"]
    assert summary.champion is not None
    assert summary.champion_version is not None
    assert summary.champion.model_family in ("lightgbm", "catboost")
    assert summary.champion.gate.passed
    assert summary.champion.calibrated_holdout.gini >= cfg.min_holdout_gini
    assert summary.champion.policy_holdout.net_profit_lift_kzt > 0.0

    # Verify MLflow Model Registry alias @champion loads cleanly and scores rows
    mlflow.set_tracking_uri(mlflow_uri)
    client = MlflowClient(tracking_uri=mlflow_uri)
    mv = client.get_model_version_by_alias(cfg.mlflow_model_name, cfg.mlflow_champion_alias)
    assert str(mv.version) == summary.champion_version

    loaded = mlflow.pyfunc.load_model(
        f"models:/{cfg.mlflow_model_name}@{cfg.mlflow_champion_alias}"
    )
    sample_x = splits.holdout[list(ALL_FEATURES)].head(10)
    preds = loaded.predict(sample_x)
    assert len(preds) == 10
    assert np.all((preds >= 0.0) & (preds <= 1.0))
