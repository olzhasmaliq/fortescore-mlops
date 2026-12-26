"""Phase 4 Gate: Drift monitoring passes on clean batch and alerts on shifted production batch."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from fortescore.config import Settings
from fortescore.data.synthetic import generate_synthetic_credit_data
from fortescore.db.loader import load_dataset
from fortescore.db.models import create_db_engine
from fortescore.features.store import extract_training_frame
from fortescore.monitoring.drift import run_drift_analysis
from fortescore.schemas import ALL_FEATURES
from fortescore.serving.main import create_app
from fortescore.training.pipeline import run_training_pipeline, split_temporal_frame


def test_drift_clean_passes_and_shifted_alerts(tmp_path: Path) -> None:
    """Clean in-distribution batch passes (OK); macro-shifted production_stream fires CRITICAL."""
    cfg = Settings(
        database_url=f"sqlite:///{tmp_path / 'drift.db'}",
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'drift_mlflow.db'}",
        mlflow_artifact_root=str(tmp_path / "mlartifacts"),
        mlflow_model_name="fortescore-drift-test",
        reports_dir=str(tmp_path / "reports"),
        random_seed=42,
    )

    engine = create_db_engine(cfg.database_url)
    ds = generate_synthetic_credit_data(n_applications=7_800, n_weeks=52, seed=42)
    load_dataset(engine, ds, force_reload=True)
    frame = extract_training_frame(engine)

    summary = run_training_pipeline(df=frame, settings=cfg, experiment_name="drift-test-exp")
    assert summary.champion is not None
    champ_model = summary.champion.pyfunc_model

    splits = split_temporal_frame(frame)
    cal = splits.calibration.copy()
    prod = splits.production_stream.copy()

    _, cal_pd = champ_model.predict_both(cal[list(ALL_FEATURES)])
    _, prod_pd = champ_model.predict_both(prod[list(ALL_FEATURES)])
    cal["calibrated_pd"] = cal_pd
    prod["calibrated_pd"] = prod_pd

    # Split calibration into two clean halves -> must report OK with zero critical drift
    mid = len(cal) // 2
    ref_half = cal.iloc[:mid].reset_index(drop=True)
    clean_half = cal.iloc[mid:].reset_index(drop=True)

    clean_report = run_drift_analysis(
        reference_df=ref_half,
        current_df=clean_half,
        settings=cfg,
        reports_dir=tmp_path / "clean_reports",
        generate_evidently_html=False,
    )
    assert clean_report.overall_status == "OK"
    assert clean_report.critical_feature_count == 0
    assert clean_report.prediction_drift_detected is False

    # Compare calibration reference vs shifted production_stream -> must trigger CRITICAL + HTML
    shifted_report = run_drift_analysis(
        reference_df=cal,
        current_df=prod,
        settings=cfg,
        target_col="target",
        reference_gini=summary.champion.calibrated_holdout.gini,
        reports_dir=tmp_path / "shifted_reports",
        engine=engine,
        generate_evidently_html=True,
    )
    engine.dispose()

    assert shifted_report.overall_status == "CRITICAL"
    assert shifted_report.critical_feature_count >= 1
    assert shifted_report.prediction_drift_detected is True
    assert shifted_report.prediction_ks_pvalue < cfg.drift_ks_alpha
    assert shifted_report.weekly_gini_decay is not None
    assert shifted_report.json_report_path is not None
    assert shifted_report.html_report_path is not None
    assert Path(shifted_report.json_report_path).exists()
    assert Path(shifted_report.html_report_path).exists()

    # Verify FastAPI /drift/run and /drift/latest endpoints work cleanly
    app = create_app(settings=cfg)
    with TestClient(app) as client:
        run_resp = client.post("/drift/run")
        assert run_resp.status_code == 200
        run_body = run_resp.json()
        assert run_body["overall_status"] == "CRITICAL"

        latest_resp = client.get("/drift/latest")
        assert latest_resp.status_code == 200
        assert latest_resp.json()["overall_status"] == "CRITICAL"
