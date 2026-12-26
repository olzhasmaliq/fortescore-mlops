# ForteScore-MLOps

[![CI](https://github.com/olzhasmaliq/fortescore-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/olzhasmaliq/fortescore-mlops/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-e1141a.svg)](LICENSE)

Production-oriented MLOps system for temporal credit default scoring, leak-free PostgreSQL 16 point-in-time feature engineering, MLflow Model Registry governance (`@champion` / `@challenger` shadow scoring & audited rollback), bilingual TreeSHAP explainability, and PSI/KS/Evidently drift monitoring — tailored for Kazakhstan consumer lending (`KZT`).

> **Disclaimer:** *Engineering demonstration using synthetic/public credit data. Not financial or underwriting advice.*

---

## Architecture

```mermaid
flowchart LR
    subgraph Data["Point-in-Time Relational Store (PostgreSQL 16 / SQLite)"]
        A[applications] --> V["sql/features.sql\nv_credit_features\n(RANGE window + LATERAL < date_decision)"]
        B[credit_bureau_history] --> V
        C[payment_transactions] --> V
    end

    subgraph Train["Chronological MLOps Pipeline (WEEK_NUM 0..51)"]
        V --> S["Temporal Split + 90d Maturity Censoring\nMatured Train | 90d Buffer | Cal 32..39\nHoldout 40..47 | Prod 48..51"]
        S --> M["LogReg vs LightGBM vs CatBoost\n+ Leak-Free Calibration\n+ KZT Expected-Loss Optimizer"]
        M --> G{"Promotion Gate\nGini >= 0.45 & > Baseline\nPR-AUC > Baseline\nBrier & Stability Slope"}
        G -->|PASS| REG["MLflow Registry (Postgres mlflow_db)\n@champion / @challenger"]
    end

    subgraph Serve["Scoring, Shadow Mode, Rollback & Drift"]
        REG --> API["FastAPI /score (Bearer Auth + Provenance)\nOnline Parity + TreeSHAP (EN/RU)\nPOST /model/rollback"]
        API --> UI["Dark-Crimson Underwriter Console (GET /)"]
        API --> LOG[(inference_logs)]
        API -. async .-> SHAD[(shadow_predictions)]
        LOG --> DRIFT["PSI + KS + Evidently Monitor\n(/drift/run -> JSON + HTML)"]
    end
```

---

## Anti-Leakage & Deployment Lifecycle Guarantees

1. **Strict Chronological Splitting + 90-Day Label-Maturity Censoring:** Zero random `train_test_split`. Applications within the final 90 days prior to the training cutoff (`2025-05-19` → `2025-08-17`, `6,429` immature rows) are explicitly censored so unmatured repayment windows never leak into training labels. Calibration (`weeks 32..39`) and holdout (`weeks 40..47`) remain strictly out-of-time.
2. **Point-in-Time PostgreSQL 16 SQL (`sql/features.sql`):** Every window clause uses `RANGE BETWEEN ... AND INTERVAL '1 day' PRECEDING` and `LEFT JOIN LATERAL` strictly enforcing `< application.date_decision`. Same-day multi-application parity and zero intra-day/future leakage (`atol = 1e-12`) are enforced in unit tests and real PostgreSQL 16 CI.
3. **Online / Offline Feature Parity (`< 1e-9`) & Input Provenance:** Batch SQL (`extract_training_frame`) and online scoring (`compute_online_features`) share one contract. `/score` enforces explicit `feature_source` (`"raw_history" | "underwriter_summary"`) and `snapshot_timestamp` freshness guards.
4. **Deployment Governance, Shadow Scoring & Rollback:** Zero committed `.pkl`/`.cbm` binaries. FastAPI loads `models:/fortescore-credit@champion` from MLflow (backed by PostgreSQL 16 `mlflow_db` in Docker Compose), fails closed `503` without a Champion, supports optional Bearer auth (`FORTESCORE_API_KEY`, bypassed only when `FORTESCORE_DEV_MODE=1`), scores `@challenger` asynchronously into `shadow_predictions` without impacting `/score` latency, and exposes an audited `POST /model/rollback` endpoint (`model_rollbacks`).
5. **Exact TreeSHAP Reason Codes (`EN` + `RU`):** Native C++ TreeSHAP additivity verified (`|base_value + sum(shap) - raw_margin| < 1e-4`), returning top-5 plain-language underwriting explanations in English and Russian.

---

## Verified Holdout Benchmark (26,000 Applications, 52 Weeks, 90-Day Censored)

Reproduced via `PYTHONPATH=src uv run python evals/run_benchmark.py` (`seed=42`, CPU-only Apple Silicon, `matured_train=9,571`, `censored_immature=6,429`, `calibration=4,000`, `holdout=4,000`, `production_stream=2,000`):

### 1. Model Discrimination, Stability & Calibration (Holdout Weeks 40–47)

| Model Family | Registry Alias | Holdout ROC-AUC | Holdout Gini | Holdout PR-AUC | Holdout KS | Home Credit Stability | Weekly Gini Slope | Raw → Cal Brier | Raw → Cal ECE (10-bin) | Calibrator |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `logistic_regression` | baseline | 0.8593 | 0.7186 | 0.6925 | 0.5895 | 0.6978 | +0.00140 | 0.12214 → 0.12218 | 0.01808 → 0.01749 | `isotonic` |
| **`lightgbm`** | **`@champion` (v1)** | **0.8667** | **0.7334** | **0.7297** | **0.5979** | **0.7122** | **+0.00120** | 0.11765 → **0.11738** | 0.02726 → **0.01850** | `platt` |
| `catboost` | `@challenger` (v2) | 0.8685 | 0.7371 | 0.7312 | 0.6042 | 0.6652 | -0.00058 | 0.11717 → 0.11684 | 0.02423 → 0.01437 | `temperature` |

- **Champion Holdout Gini 95% Bootstrap CI (300 resamples):** `0.7334` (`[0.7079, 0.7606]`).
- **Home Credit Stability Formula:** `mean(Gini_w) + 88.0 * min(0, slope) - 0.5 * std(residuals)`.

### 2. Feature-Group Ablation (LightGBM, Holdout Weeks 40–47)

| Feature Block | # Features | Holdout ROC-AUC | Holdout Gini | ΔGini | Holdout PR-AUC | ΔPR-AUC | Stability |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Application-only | 8 | 0.5373 | 0.0746 | — | 0.3129 | — | 0.0588 |
| + Credit Bureau | 15 | 0.8399 | 0.6799 | **+0.6052** | 0.6676 | **+0.3547** | 0.6573 |
| + Payment Transactions | 20 | 0.8640 | 0.7279 | **+0.0481** | 0.7129 | **+0.0452** | **0.7064** |
| Full 24 (+ Velocity) | 24 | 0.8640 | 0.7279 | +0.0000 | 0.7137 | +0.0008 | 0.6504 |

### 3. Kazakhstan KZT Expected-Loss Business Policy Impact (Holdout `n = 4,000`)

Assumptions: `LGD = 0.65`, `NIM = 0.18` (amortizing avg principal `0.55 * EAD`), `manual_review_cost = 15,000 KZT` with 50% limit. Thresholds optimized strictly on `calibration`:

| Policy | Thresholds (`t_approve` / `t_decline`) | Band Split (`Approve / Review / Decline`) | Default Capture Rate | Portfolio Net Profit (KZT) | Lift vs. Approve-All (KZT) |
| :--- | :---: | :---: | :---: | ---: | ---: |
| Naive Approve-All Baseline | — | 100% / 0% / 0% | 0.0% | `-267,556,504 ₸` | — |
| `logistic_regression` | `0.21 / 0.25` | 67.6% / 0.0% / 32.4% | 74.9% | `+456,045,656 ₸` | `+723,602,160 ₸` |
| **`lightgbm@champion`** | **`0.22 / 0.26`** | **67.0% / 2.8% / 30.2%** | **76.0%** | **`+463,653,391 ₸`** | **`+731,209,895 ₸`** |
| `catboost@challenger` | `0.22 / 0.26` | 66.8% / 2.8% / 30.5% | 77.0% | `+481,830,000 ₸` | `+749,386,504 ₸` |

### 4. Real Non-Synthetic Public Benchmark — UCI Credit Card Default (30,000 Real Borrowers)

Evaluated via the identical 3-model + leak-free calibration pipeline on **UCI Default of Credit Card Clients (OpenML ID 42477)** (`train=18,000`, `cal=6,000`, `holdout=6,000`, ordered split, `21.10%` default rate):

| Model Family | Holdout ROC-AUC | Holdout Gini | Holdout PR-AUC | Holdout KS | Raw → Cal Brier | Raw → Cal ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `logistic_regression` | 0.7295 | 0.4591 | 0.4911 | 0.3905 | 0.13882 → 0.13359 | 0.05903 → 0.00922 |
| `lightgbm` | 0.7861 | 0.5721 | 0.5422 | 0.4309 | 0.12775 → 0.12801 | 0.01459 → 0.01417 |
| **`catboost`** | **0.7916** | **0.5831** | **0.5482** | **0.4385** | 0.12628 → 0.12681 | 0.01418 → **0.01070** |

### 5. Concurrent Load Test (50 Workers × 500 Calls) & Drift Monitoring

| Check | Measured Result | Target / SLA |
| :--- | :--- | :---: |
| Concurrent `POST /score` (50 async workers, 500 calls incl. TreeSHAP + DB audit + async shadow) | **`141.7 RPS` · `0` errors · Server p50 `8.48 ms` · Server p95 `39.47 ms`** (single-process E2E queued p50 `280.2 ms`) | `< 50 ms` server p95 |
| Drift Check — Clean Calibration Split-Half | **`OK`** (Prediction PSI `0.0105`, KS `p = 0.577`, `0` critical features) | `OK` |
| Drift Check — Shifted Production Stream (Weeks 48–51) | **`CRITICAL`** (Prediction PSI `0.9806`, KS `0.3785`, `p < 1e-8`, `10` critical features) | `CRITICAL` alert + Evidently HTML |

See [evals/ERROR_ANALYSIS.md](evals/ERROR_ANALYSIS.md) for the full 10-bin calibration audit, ablation findings, regional/channel subgroup checks, and failure modes.

---

## Quickstart (Local CPU)

### Prerequisites
- Python 3.12 + [`uv`](https://docs.astral.sh/uv/)
- **macOS (Apple Silicon):** `brew install libomp` (OpenMP runtime for LightGBM)
- **Ubuntu/Debian:** `sudo apt-get install -y libgomp1`

### 1. Install, Lint & Test
```bash
uv sync --python 3.12
uv run ruff check src tests evals
uv run pytest -v
```

### 2. Run Full Temporal Training + MLflow Promotion + Benchmark
```bash
PYTHONPATH=src uv run python evals/run_benchmark.py
```

### 3. Start the FastAPI Scoring Service & Underwriter Console
```bash
FORTESCORE_DEV_MODE=1 uv run uvicorn fortescore.serving.main:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` for the dark-crimson **Underwriter Scoring & Drift Console**, or call the API directly (set `FORTESCORE_API_KEY` + `FORTESCORE_DEV_MODE=0` to enforce `Authorization: Bearer <token>`):
- `GET /health` — Model versions (`@champion` + `@challenger`), run ID, and DB status
- `GET /model/info` — Holdout metrics, calibration method, KZT thresholds, feature schema
- `POST /score` — Provenance-checked (`feature_source`, `snapshot_timestamp`) calibrated PD, KZT expected loss, recommended limit, top-5 EN/RU TreeSHAP reasons, async shadow logging
- `POST /model/rollback` — Audited switch of `@champion` to a prior promotion-gated MLflow Registry version
- `POST /drift/run` & `GET /drift/latest` — PSI/KS/Evidently covariate & prediction drift check

### 4. Single-Command Docker Compose (PostgreSQL 16 + Postgres-Backed MLflow + FastAPI)
```bash
docker compose up --build
```
Boots `postgres:16-alpine` (initializing both `fortescore` and `mlflow_db` via [sql/init_mlflow_db.sql](sql/init_mlflow_db.sql)), an `mlflow` server backed by `postgresql+pg8000://fortescore:fortescore@postgres:5432/mlflow_db`, runs chronological training + `@champion`/`@challenger` promotion, and serves FastAPI at `http://localhost:8000`.

### 5. Full Kaggle Home Credit 2024 Mode
Run [notebooks/kaggle_2024_full_train.ipynb](notebooks/kaggle_2024_full_train.ipynb) on Colab or Kaggle against the official **Home Credit – Credit Risk Model Stability (2024)** Parquet files (`train_base`, `train_credit_bureau_a_1_*`, `train_applprev_1_*`) to map real multi-table credit histories into the identical `ALL_FEATURES` contract.

---

## Honest Limitations

- **Synthetic vs. Real Data Scope:** The 52-week temporal benchmark uses a deterministic synthetic generator (`~0.73` holdout Gini) to guarantee leak-free multi-table reproducibility and controlled late-week macro shocks; real consumer credit portfolios are noisier (as reflected in the UCI 30k real benchmark above at `0.57–0.58` Gini).
- **Single-Process Concurrency:** Under 50x concurrent load on one Python process, server compute stays `< 40 ms` p95 while GIL queueing adds client wait time; production deployments should run multi-worker ASGI (`uvicorn --workers N`) behind PostgreSQL 16.
- **Static Calibration Under Acute Macro Shocks:** A 2.3x prior shift in weeks 48–51 triggers `CRITICAL` PSI/KS alerts and requires rolling recalibration rather than relying on rank-order Gini alone.
- **No PII / Regulatory Fair-Lending Sign-off:** `region_kz` is included to demonstrate subgroup calibration monitoring; live Kazakh underwriting requires NBRK / ARDFM debt-burden (`КДН`) compliance and formal model-risk committee approval.

## License

MIT — see [LICENSE](LICENSE).
