"""FastAPI low-latency credit scoring service loading @champion from MLflow Model Registry."""

from __future__ import annotations

import json
import os
import secrets
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import mlflow
import mlflow.pyfunc
import pandas as pd
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from mlflow.tracking import MlflowClient
from sqlalchemy import desc, insert, select, text
from sqlalchemy.engine import Engine

from fortescore.config import Settings, get_settings
from fortescore.db.models import (
    DriftRun,
    InferenceLog,
    ModelRollbackAudit,
    ShadowPrediction,
    create_db_engine,
    init_db,
)
from fortescore.features.store import build_features_from_score_request, extract_training_frame
from fortescore.monitoring.drift import run_drift_analysis
from fortescore.schemas import (
    ALL_FEATURES,
    DriftSummaryResponse,
    HealthResponse,
    ModelInfoResponse,
    RollbackRequest,
    RollbackResponse,
    ScoreRequest,
    ScoreResponse,
)
from fortescore.serving.explainer import CreditTreeShapExplainer
from fortescore.training.calibration import compute_expected_loss_kzt, decide_band_and_limit
from fortescore.training.pipeline import ForteScorePyFuncModel

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

CONSOLE_HTML_PATH = Path(__file__).resolve().parent / "console.html"


@dataclass
class LoadedChampion:
    """In-memory handle to the pinned MLflow Model Registry @champion artifact."""

    model_name: str
    model_version: str
    model_alias: str
    run_id: str
    pyfunc_model: ForteScorePyFuncModel
    explainer: CreditTreeShapExplainer
    reference_df: pd.DataFrame | None


class ModelRuntime:
    """Manages DB engine and MLflow @champion / @challenger lifecycle for FastAPI."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.engine: Engine = create_db_engine(settings.database_url)
        self.champion: LoadedChampion | None = None
        self.challenger: LoadedChampion | None = None

    def startup(self) -> None:
        """Initialize database tables and load @champion + optional @challenger from MLflow."""
        init_db(self.engine)
        self.load_champion()
        self.load_challenger()

    def shutdown(self) -> None:
        """Dispose SQLAlchemy connection pool cleanly."""
        self.engine.dispose()

    def _load_alias(self, alias: str, *, load_reference: bool) -> LoadedChampion | None:
        try:
            mlflow.set_tracking_uri(self.settings.mlflow_tracking_uri)
            client = MlflowClient(tracking_uri=self.settings.mlflow_tracking_uri)
            mv = client.get_model_version_by_alias(
                name=self.settings.mlflow_model_name,
                alias=alias,
            )
            model_uri = f"models:/{self.settings.mlflow_model_name}@{alias}"
            loaded = mlflow.pyfunc.load_model(model_uri)
            pyfunc = loaded.unwrap_python_model()
            if not isinstance(pyfunc, ForteScorePyFuncModel):
                raise TypeError(f"Unexpected unwrapped model type: {type(pyfunc)}")

            reference_df: pd.DataFrame | None = None
            if load_reference:
                try:
                    ref_local = client.download_artifacts(
                        mv.run_id,
                        "monitoring/reference_sample.json",
                    )
                    reference_df = pd.read_json(ref_local)
                except Exception:
                    reference_df = None

            return LoadedChampion(
                model_name=self.settings.mlflow_model_name,
                model_version=str(mv.version),
                model_alias=alias,
                run_id=str(mv.run_id),
                pyfunc_model=pyfunc,
                explainer=CreditTreeShapExplainer(pyfunc),
                reference_df=reference_df,
            )
        except Exception:
            return None

    def load_champion(self) -> bool:
        """Load models:/{model_name}@{champion_alias} from MLflow. Returns True on success."""
        self.champion = self._load_alias(
            self.settings.mlflow_champion_alias, load_reference=True
        )
        return self.champion is not None

    def load_challenger(self) -> bool:
        """Load optional @challenger alias for non-blocking shadow scoring."""
        loaded = self._load_alias(self.settings.mlflow_challenger_alias, load_reference=False)
        if (
            loaded is not None
            and self.champion is not None
            and loaded.model_version == self.champion.model_version
        ):
            self.challenger = None
            return False
        self.challenger = loaded
        return self.challenger is not None

    def run_shadow_score(
        self,
        *,
        request_id: str,
        df_one: pd.DataFrame,
        loan_amount_kzt: float,
        champion_version: str,
        champion_pd: float,
        champion_band: str,
    ) -> None:
        """Score asynchronously with @challenger and log delta without impacting /score SLA."""
        chall = self.challenger
        if chall is None:
            return
        try:
            pf = chall.pyfunc_model
            _, chall_arr = pf.predict_both(df_one)
            chall_pd = float(chall_arr[0])
            chall_band, _ = decide_band_and_limit(
                calibrated_pd=chall_pd,
                loan_amount_kzt=loan_amount_kzt,
                t_approve=pf.t_approve,
                t_decline=pf.t_decline,
            )
            with self.engine.begin() as conn:
                conn.execute(
                    insert(ShadowPrediction.__table__),
                    {
                        "request_id": request_id,
                        "created_at": datetime.now(UTC),
                        "champion_version": champion_version,
                        "challenger_version": chall.model_version,
                        "champion_pd": champion_pd,
                        "challenger_pd": chall_pd,
                        "pd_delta": round(chall_pd - champion_pd, 6),
                        "champion_band": champion_band,
                        "challenger_band": chall_band,
                        "band_disagreement": int(chall_band != champion_band),
                    },
                )
        except Exception:
            # Shadow scoring must never disrupt production inference
            return

    def check_db_ok(self) -> bool:
        """Return True if database answers a lightweight connectivity probe."""
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create a configured FastAPI application instance (supports isolated test settings)."""
    cfg = settings or get_settings()
    runtime = ModelRuntime(cfg)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        runtime.startup()
        app_instance.state.runtime = runtime
        try:
            yield
        finally:
            runtime.shutdown()

    app = FastAPI(
        title="ForteScore-MLOps Credit Scoring API",
        version="0.1.0",
        description=(
            "Low-latency Kazakhstan credit default scoring, TreeSHAP reason codes, "
            "and PSI/KS/Evidently drift monitoring."
        ),
        lifespan=lifespan,
    )
    app.state.runtime = runtime

    def _get_runtime(req: Request) -> ModelRuntime:
        return req.app.state.runtime

    def _verify_auth(request: Request) -> None:
        rt = _get_runtime(request)
        if rt.settings.dev_mode or not rt.settings.api_key:
            return
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            raise HTTPException(
                status_code=401,
                detail="Missing Bearer API key. Set Authorization: Bearer <FORTESCORE_API_KEY>.",
            )
        token = auth_header.removeprefix("Bearer ").strip()
        if not secrets.compare_digest(token, rt.settings.api_key):
            raise HTTPException(status_code=401, detail="Invalid Bearer API key.")

    def _require_champion(rt: ModelRuntime) -> LoadedChampion:
        if rt.champion is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"No champion model loaded from MLflow Registry "
                    f"(models:/{rt.settings.mlflow_model_name}@{rt.settings.mlflow_champion_alias})"
                    ". Run training pipeline first."
                ),
            )
        return rt.champion

    @app.get("/", response_class=HTMLResponse)
    def serve_console() -> HTMLResponse:
        """Serve the dark-crimson Underwriter Scoring & Drift Console."""
        return HTMLResponse(content=CONSOLE_HTML_PATH.read_text(encoding="utf-8"))

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        """Report service readiness, active MLflow @champion version, and DB status."""
        rt = _get_runtime(request)
        db_ok = rt.check_db_ok()
        champ = rt.champion
        chall = rt.challenger
        return HealthResponse(
            status="ok" if (db_ok and champ is not None) else "degraded",
            model_loaded=champ is not None,
            model_name=champ.model_name if champ else None,
            model_version=champ.model_version if champ else None,
            run_id=champ.run_id if champ else None,
            challenger_loaded=chall is not None,
            challenger_version=chall.model_version if chall else None,
            db_status="ok" if db_ok else "error",
        )

    @app.get(
        "/model/info",
        response_model=ModelInfoResponse,
        dependencies=[Depends(_verify_auth)],
    )
    def model_info(request: Request) -> ModelInfoResponse:
        """Return active @champion metrics, calibration details, thresholds, and feature schema."""
        rt = _get_runtime(request)
        champ = _require_champion(rt)
        pf = champ.pyfunc_model
        return ModelInfoResponse(
            model_name=champ.model_name,
            model_version=champ.model_version,
            model_alias=champ.model_alias,
            model_family=pf.model_family,
            run_id=champ.run_id,
            calibration_method=pf.calibrator.method,
            t_approve=pf.t_approve,
            t_decline=pf.t_decline,
            holdout_metrics=pf.holdout_metrics,
            feature_schema=list(pf.feature_names),
        )

    @app.post(
        "/model/rollback",
        response_model=RollbackResponse,
        dependencies=[Depends(_verify_auth)],
    )
    def rollback_model(payload: RollbackRequest, request: Request) -> RollbackResponse:
        """Switch MLflow @champion alias to a previous validated Registry version and audit it."""
        rt = _get_runtime(request)
        previous_version = rt.champion.model_version if rt.champion else None

        mlflow.set_tracking_uri(rt.settings.mlflow_tracking_uri)
        client = MlflowClient(tracking_uri=rt.settings.mlflow_tracking_uri)
        try:
            mv = client.get_model_version(
                name=rt.settings.mlflow_model_name,
                version=payload.target_version,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"Model version '{payload.target_version}' not found for "
                    f"'{rt.settings.mlflow_model_name}'."
                ),
            ) from exc

        run = client.get_run(mv.run_id)
        if run.data.params.get("gate_passed") != "True":
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Version '{payload.target_version}' did not pass the MLflow promotion gate "
                    "and cannot be promoted via rollback."
                ),
            )

        client.set_registered_model_alias(
            name=rt.settings.mlflow_model_name,
            alias=rt.settings.mlflow_champion_alias,
            version=str(mv.version),
        )
        if not rt.load_champion():
            raise HTTPException(
                status_code=500,
                detail=f"Failed to reload rolled-back @champion version '{mv.version}'.",
            )
        rt.load_challenger()
        assert rt.champion is not None

        now = datetime.now(UTC)
        with rt.engine.begin() as conn:
            conn.execute(
                insert(ModelRollbackAudit.__table__),
                {
                    "rolled_back_at": now,
                    "model_name": rt.champion.model_name,
                    "previous_version": previous_version,
                    "target_version": rt.champion.model_version,
                    "target_run_id": rt.champion.run_id,
                    "reason": payload.reason,
                },
            )

        return RollbackResponse(
            model_name=rt.champion.model_name,
            previous_version=previous_version,
            active_version=rt.champion.model_version,
            active_run_id=rt.champion.run_id,
            active_model_family=rt.champion.pyfunc_model.model_family,
            rolled_back_at=now,
            reason=payload.reason,
        )

    @app.post(
        "/score",
        response_model=ScoreResponse,
        dependencies=[Depends(_verify_auth)],
    )
    def score_application(
        payload: ScoreRequest,
        request: Request,
        background_tasks: BackgroundTasks,
    ) -> ScoreResponse:
        """Score a credit application with calibrated PD, KZT expected loss, and TreeSHAP."""
        t0 = time.perf_counter()
        rt = _get_runtime(request)
        champ = _require_champion(rt)
        pf = champ.pyfunc_model

        # Validate snapshot freshness guardrail
        assert payload.snapshot_timestamp is not None
        assert payload.feature_source is not None
        now = datetime.now(UTC)
        if payload.snapshot_timestamp > now + timedelta(minutes=5):
            raise HTTPException(
                status_code=422,
                detail="snapshot_timestamp cannot be in the future beyond 5 minutes.",
            )
        max_age = timedelta(hours=rt.settings.max_snapshot_age_hours)
        if now - payload.snapshot_timestamp > max_age:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Feature snapshot is stale (older than "
                    f"{rt.settings.max_snapshot_age_hours:.1f} hours)."
                ),
            )

        features = build_features_from_score_request(payload)
        feat_dict = features.model_dump()
        df_one = pd.DataFrame([feat_dict], columns=list(ALL_FEATURES))

        raw_arr, cal_arr = pf.predict_both(df_one)
        raw_pd = float(raw_arr[0])
        calibrated_pd = float(cal_arr[0])

        band, rec_limit = decide_band_and_limit(
            calibrated_pd=calibrated_pd,
            loan_amount_kzt=payload.loan_amount_kzt,
            t_approve=pf.t_approve,
            t_decline=pf.t_decline,
        )
        el_kzt = compute_expected_loss_kzt(
            calibrated_pd=calibrated_pd,
            loan_amount_kzt=payload.loan_amount_kzt,
            lgd=pf.lgd,
        )
        attribution = champ.explainer.explain_single(features, top_k=5)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        req_id = str(uuid.uuid4())

        # Persist inference audit record with explicit input provenance
        with rt.engine.begin() as conn:
            conn.execute(
                insert(InferenceLog.__table__),
                {
                    "request_id": req_id,
                    "created_at": now,
                    "customer_id": payload.customer_id,
                    "feature_source": payload.feature_source,
                    "snapshot_timestamp": payload.snapshot_timestamp,
                    "model_name": champ.model_name,
                    "model_version": champ.model_version,
                    "run_id": champ.run_id,
                    "raw_pd": raw_pd,
                    "calibrated_pd": calibrated_pd,
                    "decision_band": band,
                    "expected_loss_kzt": el_kzt,
                    "latency_ms": latency_ms,
                    "features_json": json.dumps(feat_dict),
                },
            )

        # Schedule non-blocking @challenger shadow scoring if a challenger is loaded
        if rt.challenger is not None:
            background_tasks.add_task(
                rt.run_shadow_score,
                request_id=req_id,
                df_one=df_one,
                loan_amount_kzt=payload.loan_amount_kzt,
                champion_version=champ.model_version,
                champion_pd=calibrated_pd,
                champion_band=band,
            )

        return ScoreResponse(
            request_id=req_id,
            model_name=champ.model_name,
            model_version=champ.model_version,
            run_id=champ.run_id,
            feature_source=payload.feature_source,
            snapshot_timestamp=payload.snapshot_timestamp,
            raw_pd=round(raw_pd, 6),
            calibrated_pd=round(calibrated_pd, 6),
            decision_band=band,
            expected_loss_kzt=round(el_kzt, 2),
            recommended_limit_kzt=round(rec_limit, 2),
            latency_ms=latency_ms,
            top_reasons=attribution.top_reasons,
        )

    @app.get(
        "/drift/latest",
        response_model=DriftSummaryResponse,
        dependencies=[Depends(_verify_auth)],
    )
    def get_latest_drift(request: Request) -> DriftSummaryResponse:
        """Return the most recent persisted drift monitoring report."""
        rt = _get_runtime(request)
        json_file = Path(rt.settings.reports_dir) / "drift_latest.json"
        if json_file.exists():
            return DriftSummaryResponse.model_validate_json(json_file.read_text(encoding="utf-8"))

        with rt.engine.connect() as conn:
            row = conn.execute(
                select(DriftRun.summary_json).order_by(desc(DriftRun.id)).limit(1)
            ).scalar_one_or_none()

        if row is None:
            raise HTTPException(
                status_code=404,
                detail="No drift report found yet. Trigger POST /drift/run first.",
            )
        return DriftSummaryResponse.model_validate_json(row)

    @app.post(
        "/drift/run",
        response_model=DriftSummaryResponse,
        dependencies=[Depends(_verify_auth)],
    )
    def trigger_drift_check(request: Request) -> DriftSummaryResponse:
        """Run on-demand drift check comparing recent inference_logs vs. Champion reference."""
        rt = _get_runtime(request)
        champ = _require_champion(rt)
        if champ.reference_df is None or champ.reference_df.empty:
            raise HTTPException(
                status_code=503,
                detail="Reference distribution artifact missing for active @champion.",
            )

        with rt.engine.connect() as conn:
            log_rows = conn.execute(
                select(InferenceLog.features_json, InferenceLog.calibrated_pd)
                .order_by(desc(InferenceLog.id))
                .limit(2000)
            ).all()

        if len(log_rows) >= 20:
            records: list[dict[str, Any]] = []
            for feat_json, cal_pd in log_rows:
                rec = json.loads(feat_json)
                rec["calibrated_pd"] = float(cal_pd)
                records.append(rec)
            current_df = pd.DataFrame(records)
        else:
            # Fallback to production_stream rows in DB if fewer than 20 live logs exist
            full_df = extract_training_frame(rt.engine)
            prod_df = full_df[full_df["week_num"] > rt.settings.holdout_end_week].copy()
            if prod_df.empty:
                raise HTTPException(
                    status_code=400,
                    detail="Need at least 20 inference_logs or production_stream rows for drift.",
                )
            _, cal_pd = champ.pyfunc_model.predict_both(prod_df[list(ALL_FEATURES)])
            prod_df["calibrated_pd"] = cal_pd
            current_df = prod_df

        return run_drift_analysis(
            reference_df=champ.reference_df,
            current_df=current_df,
            settings=rt.settings,
            engine=rt.engine,
            reference_gini=champ.pyfunc_model.holdout_metrics.get("holdout_gini"),
        )

    return app


app = create_app()
