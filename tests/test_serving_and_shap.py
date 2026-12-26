"""Phase 3 Gate: FastAPI /score, TreeSHAP additivity, <50ms p95 latency, fail-closed 503 & UI."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from fortescore.config import Settings
from fortescore.data.synthetic import generate_synthetic_credit_data
from fortescore.db.loader import load_dataset
from fortescore.db.models import (
    InferenceLog,
    ModelRollbackAudit,
    ShadowPrediction,
    create_db_engine,
)
from fortescore.features.store import build_features_from_score_request, extract_training_frame
from fortescore.schemas import ScoreRequest
from fortescore.serving.main import create_app
from fortescore.training.pipeline import run_training_pipeline


@pytest.fixture(scope="module")
def trained_env(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    """Train a Champion model once per test module in an isolated temp DB + MLflow store."""
    root: Path = tmp_path_factory.mktemp("serving_env")
    cfg = Settings(
        database_url=f"sqlite:///{root / 'serving.db'}",
        mlflow_tracking_uri=f"sqlite:///{root / 'mlflow.db'}",
        mlflow_artifact_root=str(root / "mlartifacts"),
        mlflow_model_name="fortescore-serving-test",
        reports_dir=str(root / "reports"),
        random_seed=42,
    )
    engine = create_db_engine(cfg.database_url)
    ds = generate_synthetic_credit_data(n_applications=7_800, n_weeks=52, seed=42)
    load_dataset(engine, ds, force_reload=True)
    frame = extract_training_frame(engine)
    engine.dispose()

    summary = run_training_pipeline(df=frame, settings=cfg, experiment_name="serving-test-exp")
    assert summary.champion is not None
    return cfg


def test_fail_closed_503_without_champion(tmp_path: Path) -> None:
    """Service must fail closed with HTTP 503 when no @champion model is registered."""
    cfg = Settings(
        database_url=f"sqlite:///{tmp_path / 'empty.db'}",
        mlflow_tracking_uri=f"sqlite:///{tmp_path / 'empty_mlflow.db'}",
        mlflow_artifact_root=str(tmp_path / "empty_artifacts"),
        mlflow_model_name="nonexistent-model",
        reports_dir=str(tmp_path / "reports"),
    )
    app = create_app(settings=cfg)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        h_body = health.json()
        assert h_body["status"] == "degraded"
        assert h_body["model_loaded"] is False

        info = client.get("/model/info")
        assert info.status_code == 503

        score = client.post(
            "/score",
            json={
                "loan_amount_kzt": 1_000_000,
                "annuity_kzt": 70_000,
                "income_kzt": 450_000,
                "tenure_months": 18,
                "region_kz": "Astana",
                "channel": "mobile_app",
            },
        )
        assert score.status_code == 503


def test_console_ui_zero_inline_handlers_and_disclaimer(trained_env: Settings) -> None:
    """GET / must serve dark-crimson Underwriter UI with zero inline onclick= and disclaimer."""
    app = create_app(settings=trained_env)
    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        html = resp.text
        lowered = html.lower()
        assert "onclick=" not in lowered
        assert "onchange=" not in lowered
        assert "onsubmit=" not in lowered
        assert "not financial or underwriting advice" in lowered
        assert "prime borrower" in lowered
        assert "treeshap" in lowered


def test_score_shap_additivity_persistence_and_latency(trained_env: Settings) -> None:
    """Verify /health, /model/info, /score, TreeSHAP additivity, DB audit logs & <50ms p95."""
    app = create_app(settings=trained_env)
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["status"] == "ok"
        assert health["model_loaded"] is True
        assert health["db_status"] == "ok"

        info = client.get("/model/info").json()
        assert info["model_family"] in ("lightgbm", "catboost")
        assert 0.0 < info["t_approve"] < info["t_decline"] < 1.0
        assert len(info["feature_schema"]) == 24

        prime_payload = {
            "customer_id": "TEST-PRIME",
            "loan_amount_kzt": 1_000_000,
            "annuity_kzt": 60_000,
            "income_kzt": 750_000,
            "tenure_months": 24,
            "region_kz": "Astana",
            "channel": "mobile_app",
            "active_loans": 1,
            "total_debt_kzt": 250_000,
            "credit_utilization": 0.18,
            "utilization_trend_90d": -0.05,
            "max_dpd_90d": 0,
            "bureau_max_dpd_180d": 0,
            "missed_payments_30d": 0,
            "missed_payments_90d": 0,
        }
        highrisk_payload = {
            "customer_id": "TEST-HIGHRISK",
            "loan_amount_kzt": 3_800_000,
            "annuity_kzt": 280_000,
            "income_kzt": 300_000,
            "tenure_months": 18,
            "region_kz": "Shymkent",
            "channel": "partner_pos",
            "active_loans": 6,
            "total_debt_kzt": 3_400_000,
            "credit_utilization": 0.96,
            "utilization_trend_90d": 0.28,
            "max_dpd_90d": 52,
            "bureau_max_dpd_180d": 95,
            "missed_payments_30d": 1,
            "missed_payments_90d": 3,
        }

        prime_res = client.post("/score", json=prime_payload)
        assert prime_res.status_code == 200
        prime_data = prime_res.json()

        high_res = client.post("/score", json=highrisk_payload)
        assert high_res.status_code == 200
        high_data = high_res.json()

        assert prime_data["calibrated_pd"] < high_data["calibrated_pd"]
        assert len(high_data["top_reasons"]) == 5
        for reason in high_data["top_reasons"]:
            assert reason["explanation_en"]
            assert reason["explanation_ru"]
            assert reason["direction"] in ("increases_risk", "decreases_risk")

        # Verify Expected Loss formula EL = PD * LGD * EAD
        expected_el = (
            high_data["calibrated_pd"]
            * trained_env.lgd
            * highrisk_payload["loan_amount_kzt"]
        )
        assert abs(high_data["expected_loss_kzt"] - expected_el) < 10.0

        # Verify exact TreeSHAP additivity: base_value + sum(shap_values) == raw_margin
        champ = app.state.runtime.champion
        assert champ is not None
        vec = build_features_from_score_request(ScoreRequest(**highrisk_payload))
        attr = champ.explainer.explain_single(vec, top_k=5)
        reconstructed = attr.base_value + sum(attr.shap_values.values())
        assert abs(reconstructed - attr.raw_margin) < 1e-4

        # Verify <50ms p95 latency across 200 live scoring calls
        latencies: list[float] = []
        for idx in range(200):
            payload = prime_payload if idx % 2 == 0 else highrisk_payload
            resp = client.post("/score", json=payload)
            assert resp.status_code == 200
            latencies.append(float(resp.json()["latency_ms"]))

        p95_ms = float(np.percentile(latencies, 95))
        assert p95_ms < 50.0, f"p95 scoring latency {p95_ms:.2f} ms exceeded 50 ms budget"

        # Verify inference_logs and shadow_predictions persisted requests
        with app.state.runtime.engine.connect() as conn:
            log_count = conn.execute(select(func.count()).select_from(InferenceLog)).scalar_one()
            shadow_count = conn.execute(
                select(func.count()).select_from(ShadowPrediction)
            ).scalar_one()
        assert log_count >= 202
        if health["challenger_loaded"]:
            assert shadow_count >= 202


def test_provenance_freshness_bearer_auth_and_model_rollback(trained_env: Settings) -> None:
    """Verify feature_source/snapshot_timestamp guards, Bearer auth, and POST /model/rollback."""
    secured_cfg = trained_env.model_copy(
        update={"api_key": "test-secret-token-42", "dev_mode": False}
    )
    app = create_app(settings=secured_cfg)
    base_payload = {
        "customer_id": "AUTH-TEST-01",
        "loan_amount_kzt": 1_200_000,
        "annuity_kzt": 75_000,
        "income_kzt": 550_000,
        "tenure_months": 24,
        "region_kz": "Astana",
        "channel": "mobile_app",
    }

    with TestClient(app) as client:
        # 1. Bearer auth blocks unauthenticated and invalid-token calls
        assert client.get("/model/info").status_code == 401
        assert client.post("/score", json=base_payload).status_code == 401
        assert (
            client.get("/model/info", headers={"Authorization": "Bearer wrong"}).status_code == 401
        )

        auth_headers = {"Authorization": "Bearer test-secret-token-42"}
        info = client.get("/model/info", headers=auth_headers)
        assert info.status_code == 200
        initial_version = info.json()["model_version"]

        # 2. Input provenance validation & snapshot freshness guards
        bad_source = {**base_payload, "feature_source": "raw_history"}
        assert client.post("/score", json=bad_source, headers=auth_headers).status_code == 422

        stale_snap = {
            **base_payload,
            "snapshot_timestamp": (datetime.now(UTC) - timedelta(days=30)).isoformat(),
        }
        assert client.post("/score", json=stale_snap, headers=auth_headers).status_code == 422

        future_snap = {
            **base_payload,
            "snapshot_timestamp": (datetime.now(UTC) + timedelta(hours=2)).isoformat(),
        }
        assert client.post("/score", json=future_snap, headers=auth_headers).status_code == 422

        good_res = client.post("/score", json=base_payload, headers=auth_headers)
        assert good_res.status_code == 200
        assert good_res.json()["feature_source"] == "underwriter_summary"

        # 3. Model rollback switches @champion to another validated Registry version + audits in DB
        health = client.get("/health").json()
        target_ver = health["challenger_version"] or initial_version

        assert (
            client.post(
                "/model/rollback",
                json={"target_version": "999", "reason": "nonexistent check"},
                headers=auth_headers,
            ).status_code
            == 404
        )

        rb = client.post(
            "/model/rollback",
            json={"target_version": target_ver, "reason": "Emergency rollback drill"},
            headers=auth_headers,
        )
        assert rb.status_code == 200
        rb_data = rb.json()
        assert rb_data["previous_version"] == initial_version
        assert rb_data["active_version"] == target_ver

        # Roll back to original champion to leave fixture clean
        rb_back = client.post(
            "/model/rollback",
            json={"target_version": initial_version, "reason": "Restore primary champion"},
            headers=auth_headers,
        )
        assert rb_back.status_code == 200

        with app.state.runtime.engine.connect() as conn:
            audit_cnt = conn.execute(
                select(func.count()).select_from(ModelRollbackAudit)
            ).scalar_one()
        assert audit_cnt >= 2

    # 4. FORTESCORE_DEV_MODE=1 bypasses Bearer auth cleanly
    dev_cfg = secured_cfg.model_copy(update={"dev_mode": True})
    dev_app = create_app(settings=dev_cfg)
    with TestClient(dev_app) as client:
        assert client.get("/model/info").status_code == 200
