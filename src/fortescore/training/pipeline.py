"""Chronological MLflow training pipeline with automated Model Registry promotion gate.

Strictly splits data by WEEK_NUM (train -> calibration -> holdout -> production_stream),
fits all encoders/imputers/models strictly on train, calibrators & KZT thresholds strictly
on calibration, evaluates on untouched holdout, and promotes only gated candidates to
MLflow Model Registry aliases (`@champion` and `@challenger`).
"""

from __future__ import annotations

import inspect
import json
import os
import tempfile
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import lightgbm as lgb
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fortescore.config import Settings, get_settings
from fortescore.data.synthetic import CHANNELS, REGIONS
from fortescore.db.loader import load_synthetic_data
from fortescore.db.models import create_db_engine
from fortescore.features.store import extract_training_frame
from fortescore.schemas import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES
from fortescore.training.calibration import (
    BusinessPolicyResult,
    ProbabilityCalibrator,
    evaluate_kzt_policy,
    optimize_kzt_thresholds,
    select_and_fit_calibrator,
)
from fortescore.training.metrics import (
    BinaryMetrics,
    StabilityMetrics,
    compute_binary_metrics,
    compute_weekly_stability,
)

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


@dataclass(frozen=True)
class TemporalSplits:
    """Strictly chronological non-overlapping splits by WEEK_NUM with 90-day maturity censoring."""

    train: pd.DataFrame
    calibration: pd.DataFrame
    holdout: pd.DataFrame
    production_stream: pd.DataFrame
    censored_immature_rows: int = 0
    train_cutoff_date: date | None = None
    maturity_cutoff_date: date | None = None


def split_temporal_frame(
    df: pd.DataFrame,
    *,
    train_end_week: int = 31,
    calibration_end_week: int = 39,
    holdout_end_week: int = 47,
    label_maturity_days: int = 90,
) -> TemporalSplits:
    """Split feature DataFrame strictly chronologically by week_num (zero random splitting).

    Enforces label-maturity censoring by excluding applications within the last
    `label_maturity_days` (default 90 days) prior to the training cutoff date so immature
    repayment windows never leak into training labels.
    """
    raw_train = df[df["week_num"] <= train_end_week].copy()
    calibration = df[
        (df["week_num"] > train_end_week) & (df["week_num"] <= calibration_end_week)
    ].copy()
    holdout = df[
        (df["week_num"] > calibration_end_week) & (df["week_num"] <= holdout_end_week)
    ].copy()
    production_stream = df[df["week_num"] > holdout_end_week].copy()

    if raw_train.empty or calibration.empty or holdout.empty:
        raise ValueError(
            "Temporal splits must all be non-empty: "
            f"train={len(raw_train)}, cal={len(calibration)}, holdout={len(holdout)}"
        )

    raw_dates = pd.to_datetime(raw_train["date_decision"]).dt.date
    train_cutoff_date = raw_dates.max()
    if label_maturity_days > 0:
        maturity_cutoff_date = train_cutoff_date - timedelta(days=label_maturity_days)
        train = raw_train[raw_dates <= maturity_cutoff_date].copy()
        censored_immature_rows = len(raw_train) - len(train)
    else:
        maturity_cutoff_date = train_cutoff_date
        train = raw_train
        censored_immature_rows = 0

    if train.empty:
        raise ValueError(
            f"No matured training rows remained after {label_maturity_days}-day censoring."
        )

    assert int(train["week_num"].max()) < int(calibration["week_num"].min())
    assert int(calibration["week_num"].max()) < int(holdout["week_num"].min())
    if not production_stream.empty:
        assert int(holdout["week_num"].max()) < int(production_stream["week_num"].min())

    return TemporalSplits(
        train=train,
        calibration=calibration,
        holdout=holdout,
        production_stream=production_stream,
        censored_immature_rows=censored_immature_rows,
        train_cutoff_date=train_cutoff_date,
        maturity_cutoff_date=maturity_cutoff_date,
    )


class TreeFeatureEncoder:
    """Leak-free encoder aligning all 24 features 1-to-1 for LightGBM, CatBoost, and TreeSHAP.

    Fits numeric medians strictly on train; maps categoricals deterministically to integer IDs.
    """

    def __init__(self) -> None:
        self.feature_names: list[str] = list(ALL_FEATURES)
        self.cat_indices: list[int] = [
            self.feature_names.index(col) for col in CATEGORICAL_FEATURES
        ]
        self.region_map: dict[str, int] = {r: idx for idx, r in enumerate(REGIONS)}
        self.channel_map: dict[str, int] = {c: idx for idx, c in enumerate(CHANNELS)}
        self.numeric_medians: dict[str, float] = {}

    def fit(self, X: pd.DataFrame) -> TreeFeatureEncoder:
        """Compute numeric imputation medians strictly on training data."""
        self.numeric_medians = {
            col: float(pd.to_numeric(X[col], errors="coerce").median())
            for col in NUMERIC_FEATURES
        }
        return self

    def transform_numpy(self, X: pd.DataFrame) -> np.ndarray:
        """Transform DataFrame into a float64 (N, 24) array aligned with ALL_FEATURES."""
        out = np.empty((len(X), len(self.feature_names)), dtype=np.float64)
        for idx, col in enumerate(self.feature_names):
            if col == "region_kz":
                out[:, idx] = [
                    float(self.region_map.get(str(v), len(self.region_map)))
                    for v in X[col].tolist()
                ]
            elif col == "channel":
                out[:, idx] = [
                    float(self.channel_map.get(str(v), len(self.channel_map)))
                    for v in X[col].tolist()
                ]
            else:
                vals = pd.to_numeric(X[col], errors="coerce").to_numpy(dtype=np.float64)
                med = self.numeric_medians.get(col, 0.0)
                if np.isnan(vals).any():
                    vals = np.where(np.isnan(vals), med, vals)
                out[:, idx] = vals
        return out

    def transform_catboost_df(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform DataFrame preserving integer categorical columns for CatBoost."""
        data: dict[str, Any] = {}
        for col in self.feature_names:
            if col == "region_kz":
                data[col] = [
                    int(self.region_map.get(str(v), len(self.region_map)))
                    for v in X[col].tolist()
                ]
            elif col == "channel":
                data[col] = [
                    int(self.channel_map.get(str(v), len(self.channel_map)))
                    for v in X[col].tolist()
                ]
            else:
                vals = pd.to_numeric(X[col], errors="coerce").to_numpy(dtype=np.float64)
                med = self.numeric_medians.get(col, 0.0)
                if np.isnan(vals).any():
                    vals = np.where(np.isnan(vals), med, vals)
                data[col] = vals
        return pd.DataFrame(data, columns=self.feature_names)


class ForteScorePyFuncModel(mlflow.pyfunc.PythonModel):
    """Self-contained MLflow PyFunc wrapper bundling model, encoder, calibrator, and KZT policy."""

    def __init__(
        self,
        *,
        model_family: str,
        raw_model: Any,
        feature_encoder: TreeFeatureEncoder | None,
        calibrator: ProbabilityCalibrator,
        t_approve: float,
        t_decline: float,
        lgd: float,
        net_interest_margin: float,
        holdout_metrics: dict[str, float],
        feature_names: list[str],
    ) -> None:
        self.model_family = model_family
        self.raw_model = raw_model
        self.feature_encoder = feature_encoder
        self.calibrator = calibrator
        self.t_approve = float(t_approve)
        self.t_decline = float(t_decline)
        self.lgd = float(lgd)
        self.net_interest_margin = float(net_interest_margin)
        self.holdout_metrics = dict(holdout_metrics)
        self.feature_names = list(feature_names)

    def predict_raw_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Predict uncalibrated default probabilities P(target=1)."""
        X = df[self.feature_names]
        if self.model_family == "lightgbm":
            assert self.feature_encoder is not None
            arr = self.feature_encoder.transform_numpy(X)
            return np.asarray(self.raw_model.predict_proba(arr)[:, 1], dtype=np.float64)
        if self.model_family == "catboost":
            assert self.feature_encoder is not None
            cb_df = self.feature_encoder.transform_catboost_df(X)
            return np.asarray(self.raw_model.predict_proba(cb_df)[:, 1], dtype=np.float64)
        return np.asarray(self.raw_model.predict_proba(X)[:, 1], dtype=np.float64)

    def predict_both(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return (raw_pd, calibrated_pd) arrays."""
        raw_pd = self.predict_raw_proba(df)
        cal_pd = self.calibrator.predict(raw_pd)
        return raw_pd, cal_pd

    def predict(
        self,
        context: Any,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """MLflow PyFunc inference contract returning calibrated PD probabilities."""
        _, cal_pd = self.predict_both(model_input)
        return cal_pd


@dataclass(frozen=True)
class GateEvaluation:
    """Result of evaluating a candidate model against the MLflow promotion gate."""

    passed: bool
    reasons: list[str]


@dataclass(frozen=True)
class CandidateResult:
    """Complete evaluation & MLflow lineage for a trained candidate model."""

    model_family: str
    run_id: str
    model_uri: str
    calibration_method: str
    raw_holdout: BinaryMetrics
    calibrated_holdout: BinaryMetrics
    stability: StabilityMetrics
    policy_holdout: BusinessPolicyResult
    gate: GateEvaluation
    pyfunc_model: ForteScorePyFuncModel


@dataclass(frozen=True)
class TrainingPipelineSummary:
    """Summary of a full training + MLflow Model Registry promotion run."""

    candidates: list[CandidateResult]
    champion: CandidateResult | None
    champion_version: str | None
    challenger: CandidateResult | None
    challenger_version: str | None
    split_sizes: dict[str, int]


def evaluate_promotion_gate(
    *,
    model_family: str,
    raw_holdout: BinaryMetrics,
    calibrated_holdout: BinaryMetrics,
    stability: StabilityMetrics,
    baseline_gini: float,
    baseline_pr_auc: float,
    settings: Settings,
) -> GateEvaluation:
    """Verify every non-negotiable promotion gate before registering a model."""
    reasons: list[str] = []

    if calibrated_holdout.gini < settings.min_holdout_gini:
        reasons.append(
            f"Holdout Gini {calibrated_holdout.gini:.4f} < floor {settings.min_holdout_gini:.4f}"
        )

    if model_family != "logistic_regression":
        if calibrated_holdout.gini <= baseline_gini:
            reasons.append(
                f"Holdout Gini {calibrated_holdout.gini:.4f} did not beat baseline "
                f"LogReg {baseline_gini:.4f}"
            )
        if calibrated_holdout.pr_auc <= baseline_pr_auc:
            reasons.append(
                f"Holdout PR-AUC {calibrated_holdout.pr_auc:.4f} did not beat baseline "
                f"LogReg {baseline_pr_auc:.4f}"
            )

    if calibrated_holdout.brier_score > raw_holdout.brier_score + settings.max_brier_degradation:
        reasons.append(
            f"Calibrated Brier {calibrated_holdout.brier_score:.5f} degraded beyond "
            f"raw Brier {raw_holdout.brier_score:.5f}"
        )

    if stability.slope < settings.min_stability_slope:
        reasons.append(
            f"Weekly Gini slope {stability.slope:.5f} < floor {settings.min_stability_slope:.5f}"
        )

    return GateEvaluation(passed=len(reasons) == 0, reasons=reasons)


def _train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    seed: int,
) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                list(NUMERIC_FEATURES),
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_FEATURES),
            ),
        ]
    )
    lr_kwargs: dict[str, Any] = {"max_iter": 1000, "random_state": seed}
    if "alpha" in inspect.signature(LogisticRegression.__init__).parameters:
        lr_kwargs["alpha"] = 1.25
    else:
        lr_kwargs["C"] = 0.8
    pipe = Pipeline(
        steps=[
            ("pre", pre),
            ("clf", LogisticRegression(**lr_kwargs)),
        ]
    )
    pipe.fit(X_train[list(ALL_FEATURES)], y_train)
    return pipe


def _train_lightgbm(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    encoder: TreeFeatureEncoder,
    seed: int,
) -> lgb.LGBMClassifier:
    X_arr = encoder.transform_numpy(X_train)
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
    model.fit(X_arr, y_train, categorical_feature=encoder.cat_indices)
    return model


def _train_catboost(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    encoder: TreeFeatureEncoder,
    seed: int,
) -> CatBoostClassifier:
    X_cb = encoder.transform_catboost_df(X_train)
    model = CatBoostClassifier(
        iterations=350,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=5.0,
        loss_function="Logloss",
        random_seed=seed,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(X_cb, y_train, cat_features=encoder.cat_indices)
    return model


def _predict_candidate_raw(
    model_family: str,
    raw_model: Any,
    encoder: TreeFeatureEncoder | None,
    df: pd.DataFrame,
) -> np.ndarray:
    X = df[list(ALL_FEATURES)]
    if model_family == "lightgbm":
        assert encoder is not None
        return np.asarray(
            raw_model.predict_proba(encoder.transform_numpy(X))[:, 1],
            dtype=np.float64,
        )
    if model_family == "catboost":
        assert encoder is not None
        return np.asarray(
            raw_model.predict_proba(encoder.transform_catboost_df(X))[:, 1],
            dtype=np.float64,
        )
    return np.asarray(raw_model.predict_proba(X)[:, 1], dtype=np.float64)


def run_training_pipeline(
    df: pd.DataFrame | None = None,
    settings: Settings | None = None,
    experiment_name: str = "fortescore-temporal-credit",
) -> TrainingPipelineSummary:
    """Execute full chronological training, calibration, MLflow logging, and promotion gate."""
    cfg = settings or get_settings()

    if df is None:
        engine = create_db_engine(cfg.database_url)
        try:
            load_synthetic_data(engine, seed=cfg.random_seed)
            df = extract_training_frame(engine)
        finally:
            engine.dispose()

    splits = split_temporal_frame(
        df,
        train_end_week=cfg.train_end_week,
        calibration_end_week=cfg.calibration_end_week,
        holdout_end_week=cfg.holdout_end_week,
        label_maturity_days=cfg.label_maturity_days,
    )

    y_train = splits.train["target"].to_numpy(dtype=np.int64)
    y_cal = splits.calibration["target"].to_numpy(dtype=np.int64)
    y_hold = splits.holdout["target"].to_numpy(dtype=np.int64)
    weeks_hold = splits.holdout["week_num"].to_numpy(dtype=np.int64)

    # Fit shared tree encoder strictly on train
    tree_encoder = TreeFeatureEncoder().fit(splits.train)

    mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
    artifact_root = Path(cfg.mlflow_artifact_root).resolve()
    artifact_root.mkdir(parents=True, exist_ok=True)

    client = MlflowClient(tracking_uri=cfg.mlflow_tracking_uri)
    existing_exp = client.get_experiment_by_name(experiment_name)
    if existing_exp is None:
        experiment_id = client.create_experiment(
            name=experiment_name,
            artifact_location=artifact_root.as_uri(),
        )
    else:
        experiment_id = existing_exp.experiment_id

    # Train 3 required model families strictly on train split
    trained_specs: list[tuple[str, Any, TreeFeatureEncoder | None]] = [
        (
            "logistic_regression",
            _train_logistic_regression(splits.train, y_train, cfg.random_seed),
            None,
        ),
        (
            "lightgbm",
            _train_lightgbm(splits.train, y_train, tree_encoder, cfg.random_seed),
            tree_encoder,
        ),
        (
            "catboost",
            _train_catboost(splits.train, y_train, tree_encoder, cfg.random_seed),
            tree_encoder,
        ),
    ]

    candidates: list[CandidateResult] = []
    baseline_gini = 0.0
    baseline_pr_auc = 0.0

    for family, raw_model, enc in trained_specs:
        cal_raw = _predict_candidate_raw(family, raw_model, enc, splits.calibration)
        hold_raw = _predict_candidate_raw(family, raw_model, enc, splits.holdout)

        # Leak-free calibration fitted strictly on calibration split
        calibrator, cal_cv_scores = select_and_fit_calibrator(
            cal_raw, y_cal, seed=cfg.random_seed
        )
        cal_calibrated = calibrator.predict(cal_raw)
        hold_calibrated = calibrator.predict(hold_raw)

        # Optimize KZT decision thresholds strictly on calibration split
        t_approve, t_decline = optimize_kzt_thresholds(
            cal_y=y_cal,
            cal_calibrated_pd=cal_calibrated,
            cal_loan_amount_kzt=splits.calibration["loan_amount_kzt"].to_numpy(),
            cal_tenure_months=splits.calibration["tenure_months"].to_numpy(),
            lgd=cfg.lgd,
            net_interest_margin=cfg.net_interest_margin,
            manual_review_cost_kzt=cfg.manual_review_cost_kzt,
        )

        # Untouched holdout evaluation
        raw_hold_m = compute_binary_metrics(y_hold, hold_raw)
        cal_hold_m = compute_binary_metrics(y_hold, hold_calibrated)
        stab_m = compute_weekly_stability(y_hold, hold_calibrated, weeks_hold)
        policy_hold = evaluate_kzt_policy(
            y_true=y_hold,
            calibrated_pd=hold_calibrated,
            loan_amount_kzt=splits.holdout["loan_amount_kzt"].to_numpy(),
            tenure_months=splits.holdout["tenure_months"].to_numpy(),
            t_approve=t_approve,
            t_decline=t_decline,
            lgd=cfg.lgd,
            net_interest_margin=cfg.net_interest_margin,
            manual_review_cost_kzt=cfg.manual_review_cost_kzt,
        )

        if family == "logistic_regression":
            baseline_gini = cal_hold_m.gini
            baseline_pr_auc = cal_hold_m.pr_auc

        gate = evaluate_promotion_gate(
            model_family=family,
            raw_holdout=raw_hold_m,
            calibrated_holdout=cal_hold_m,
            stability=stab_m,
            baseline_gini=baseline_gini,
            baseline_pr_auc=baseline_pr_auc,
            settings=cfg,
        )

        holdout_metrics_dict = {
            "holdout_roc_auc": cal_hold_m.roc_auc,
            "holdout_gini": cal_hold_m.gini,
            "holdout_pr_auc": cal_hold_m.pr_auc,
            "holdout_ks": cal_hold_m.ks_statistic,
            "holdout_raw_brier": raw_hold_m.brier_score,
            "holdout_cal_brier": cal_hold_m.brier_score,
            "holdout_raw_ece": raw_hold_m.ece_10bin,
            "holdout_cal_ece": cal_hold_m.ece_10bin,
            "holdout_mean_weekly_gini": stab_m.mean_weekly_gini,
            "holdout_weekly_gini_slope": stab_m.slope,
            "holdout_weekly_gini_resid_std": stab_m.residual_std,
            "holdout_stability_score": stab_m.stability_score,
            "holdout_net_profit_kzt": policy_hold.portfolio_net_profit_kzt,
            "holdout_baseline_profit_kzt": policy_hold.baseline_approve_all_profit_kzt,
            "holdout_profit_lift_kzt": policy_hold.net_profit_lift_kzt,
            "holdout_default_capture_rate": policy_hold.default_capture_rate,
            "holdout_approve_rate": policy_hold.approve_rate,
            "holdout_manual_review_rate": policy_hold.manual_review_rate,
            "holdout_decline_rate": policy_hold.decline_rate,
        }

        pyfunc_model = ForteScorePyFuncModel(
            model_family=family,
            raw_model=raw_model,
            feature_encoder=enc,
            calibrator=calibrator,
            t_approve=t_approve,
            t_decline=t_decline,
            lgd=cfg.lgd,
            net_interest_margin=cfg.net_interest_margin,
            holdout_metrics=holdout_metrics_dict,
            feature_names=list(ALL_FEATURES),
        )

        with mlflow.start_run(experiment_id=experiment_id, run_name=f"train-{family}") as run:
            mlflow.log_params(
                {
                    "model_family": family,
                    "calibration_method": calibrator.method,
                    "train_rows": len(splits.train),
                    "censored_immature_rows": splits.censored_immature_rows,
                    "label_maturity_days": cfg.label_maturity_days,
                    "calibration_rows": len(splits.calibration),
                    "holdout_rows": len(splits.holdout),
                    "t_approve": t_approve,
                    "t_decline": t_decline,
                    "lgd": cfg.lgd,
                    "net_interest_margin": cfg.net_interest_margin,
                    "random_seed": cfg.random_seed,
                    "gate_passed": gate.passed,
                }
            )
            mlflow.log_metrics({**holdout_metrics_dict, **cal_cv_scores})

            model_info = mlflow.pyfunc.log_model(
                name="model",
                python_model=pyfunc_model,
                pip_requirements=[],
            )

            # Log reference calibration sample + predictions for drift monitoring
            with tempfile.TemporaryDirectory() as tmpdir:
                ref_path = Path(tmpdir) / "reference_sample.json"
                ref_df = splits.calibration[list(ALL_FEATURES)].copy()
                ref_df["calibrated_pd"] = cal_calibrated
                ref_df.to_json(ref_path, orient="records")
                mlflow.log_artifact(str(ref_path), artifact_path="monitoring")

                gate_path = Path(tmpdir) / "gate_report.json"
                gate_path.write_text(
                    json.dumps(
                        {
                            "model_family": family,
                            "passed": gate.passed,
                            "reasons": gate.reasons,
                            "weekly_gini": {str(k): v for k, v in stab_m.weekly_gini.items()},
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                mlflow.log_artifact(str(gate_path), artifact_path="governance")

            candidates.append(
                CandidateResult(
                    model_family=family,
                    run_id=run.info.run_id,
                    model_uri=model_info.model_uri,
                    calibration_method=calibrator.method,
                    raw_holdout=raw_hold_m,
                    calibrated_holdout=cal_hold_m,
                    stability=stab_m,
                    policy_holdout=policy_hold,
                    gate=gate,
                    pyfunc_model=pyfunc_model,
                )
            )

    # Promote ONLY non-baseline candidates that pass ALL gates (fallback to baseline only if
    # explicitly needed? No: non-negotiable gate requires beating linear baseline!).
    eligible = [
        c for c in candidates if c.gate.passed and c.model_family != "logistic_regression"
    ]
    eligible.sort(
        key=lambda c: (c.stability.stability_score, c.calibrated_holdout.gini),
        reverse=True,
    )

    champion: CandidateResult | None = None
    champion_version: str | None = None
    challenger: CandidateResult | None = None
    challenger_version: str | None = None

    if eligible:
        champion = eligible[0]
        mv_champ = mlflow.register_model(
            model_uri=champion.model_uri,
            name=cfg.mlflow_model_name,
        )
        champion_version = str(mv_champ.version)
        client.set_registered_model_alias(
            name=cfg.mlflow_model_name,
            alias=cfg.mlflow_champion_alias,
            version=champion_version,
        )

    if len(eligible) >= 2:
        challenger = eligible[1]
        mv_chall = mlflow.register_model(
            model_uri=challenger.model_uri,
            name=cfg.mlflow_model_name,
        )
        challenger_version = str(mv_chall.version)
        client.set_registered_model_alias(
            name=cfg.mlflow_model_name,
            alias=cfg.mlflow_challenger_alias,
            version=challenger_version,
        )

    return TrainingPipelineSummary(
        candidates=candidates,
        champion=champion,
        champion_version=champion_version,
        challenger=challenger,
        challenger_version=challenger_version,
        split_sizes={
            "train": len(splits.train),
            "censored_immature_train": splits.censored_immature_rows,
            "calibration": len(splits.calibration),
            "holdout": len(splits.holdout),
            "production_stream": len(splits.production_stream),
        },
    )


if __name__ == "__main__":
    summary = run_training_pipeline()
    print("=== ForteScore-MLOps Training & Promotion Summary ===")
    print("Split sizes:", summary.split_sizes)
    for c in summary.candidates:
        print(
            f"  [{c.model_family:19s}] Gini={c.calibrated_holdout.gini:.4f} | "
            f"PR-AUC={c.calibrated_holdout.pr_auc:.4f} | "
            f"Stability={c.stability.stability_score:.4f} (slope={c.stability.slope:+.5f}) | "
            f"Brier={c.raw_holdout.brier_score:.4f}->{c.calibrated_holdout.brier_score:.4f} "
            f"({c.calibration_method}) | "
            f"ProfitLift={c.policy_holdout.net_profit_lift_kzt:+,.0f} KZT | "
            f"Gate={'PASS' if c.gate.passed else 'FAIL'}"
        )
    if summary.champion is not None:
        print(
            f"Promoted @champion: {summary.champion.model_family} "
            f"(v{summary.champion_version}, run_id={summary.champion.run_id})"
        )
    if summary.challenger is not None:
        print(
            f"Promoted @challenger: {summary.challenger.model_family} "
            f"(v{summary.challenger_version}, run_id={summary.challenger.run_id})"
        )
