# ForteScore-MLOps

[![CI](https://github.com/olzhasmaliq/fortescore-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/olzhasmaliq/fortescore-mlops/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-e1141a.svg)](LICENSE)

Production-grade temporal credit default scoring, leak-free SQL feature engineering, MLflow Model Registry governance, bilingual TreeSHAP explainability, and PSI/KS/Evidently drift monitoring — tailored for Kazakhstan consumer lending (`KZT`).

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
        V --> S["Temporal Split\nTrain 0..31 | Cal 32..39\nHoldout 40..47 | Prod 48..51"]
        S --> M["LogReg vs LightGBM vs CatBoost\n+ Leak-Free Calibration\n+ KZT Expected-Loss Optimizer"]
        M --> G{"Promotion Gate\nGini >= 0.45 & > Baseline\nPR-AUC > Baseline\nBrier & Stability Slope"}
        G -->|PASS| REG["MLflow Model Registry\n@champion / @challenger"]
    end

    subgraph Serve["Low-Latency Scoring & Drift Monitoring"]
        REG --> API["FastAPI /score (<50 ms p95)\nOnline Parity Builder + TreeSHAP (EN/RU)"]
        API --> UI["Dark-Crimson Underwriter Console (GET /)"]
        API --> LOG[(inference_logs)]
        LOG --> DRIFT["PSI + KS + Evidently Monitor\n(/drift/run -> JSON + HTML)"]
    end
```

---

## Anti-Leakage & Production Engineering Guarantees

1. **Strict Chronological Splitting (`WEEK_NUM`):** Zero random `train_test_split`. All encoders, numeric imputers, and models fit strictly on `train` (weeks `0..31`); post-hoc calibrators and KZT decision thresholds fit strictly on `calibration` (weeks `32..39`); all reported metrics are evaluated on untouched `holdout` (weeks `40..47`).
2. **Point-in-Time SQL Window Functions (`sql/features.sql`):** PostgreSQL 16 `RANGE BETWEEN ... AND INTERVAL '1 day' PRECEDING` windows and `LEFT JOIN LATERAL` lookbacks strictly enforce `history.date < application.date_decision`. Automated leakage tests inject adversarial same-day and future defaults and assert bit-exact invariance (`atol = 1e-12`).
3. **Online / Offline Feature Parity (`< 1e-9`):** Batch SQL extraction (`extract_training_frame`) and real-time online scoring (`compute_online_features`) share the exact same feature contract, verified continuously by `tests/test_leakage_and_parity.py` and real PostgreSQL 16 CI.
4. **Zero Committed Model Binaries:** No `.pkl`, `.cbm`, or `.joblib` files in git. FastAPI loads `models:/fortescore-credit@champion` directly from MLflow Model Registry and **fails closed with HTTP `503`** if no promoted `@champion` exists.
5. **Exact TreeSHAP Reason Codes (`EN` + `RU`):** Native C++ TreeSHAP additivity verified (`|base_value + sum(shap) - raw_margin| < 1e-4`), returning top-5 human-readable underwriting explanations in English and Russian.

---

## Verified Holdout Benchmark (26,000 Applications, 52 Weeks)

Reproduced via `uv run python evals/run_benchmark.py` (`seed=42`, CPU-only Apple Silicon, `train=16,000`, `calibration=4,000`, `holdout=4,000`, `production_stream=2,000`):

### 1. Model Discrimination, Stability & Calibration (Holdout Weeks 40–47)

| Model Family | Registry Alias | Holdout ROC-AUC | Holdout Gini | Holdout PR-AUC | Holdout KS | Home Credit Stability | Weekly Gini Slope | Raw → Cal Brier | Raw → Cal ECE (10-bin) | Calibrator |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `logistic_regression` | baseline | 0.8608 | 0.7217 | 0.7004 | 0.5951 | 0.7025 | +0.00126 | 0.12158 → 0.12135 | 0.02997 → 0.02157 | `isotonic` |
| **`lightgbm`** | **`@champion` (v1)** | **0.8709** | **0.7418** | **0.7433** | **0.6029** | **0.7231** | **+0.00136** | 0.11552 → **0.11518** | 0.02399 → **0.01392** | `temperature` |
| `catboost` | `@challenger` (v2) | 0.8686 | 0.7372 | 0.7246 | 0.5971 | 0.7165 | +0.00006 | 0.11476 → 0.11610 | 0.01781 → 0.02162 | `isotonic` |

- **Champion Holdout Gini 95% Bootstrap CI (300 resamples):** `0.7418` (`[0.7152, 0.7668]`).
- **Home Credit Stability Formula:** `mean(Gini_w) + 88.0 * min(0, slope) - 0.5 * std(residuals)`.

### 2. Kazakhstan KZT Expected-Loss Business Policy Impact (Holdout `n = 4,000`)

Assumptions: `LGD = 0.65`, `NIM = 0.18` (amortizing avg principal `0.55 * EAD`), `manual_review_cost = 15,000 KZT` with risk-adjusted 50% limit. Thresholds optimized strictly on `calibration`:

| Policy | Thresholds (`t_approve` / `t_decline`) | Band Split (`Approve / Review / Decline`) | Default Capture Rate | Portfolio Net Profit (KZT) | Lift vs. Approve-All (KZT) |
| :--- | :---: | :---: | :---: | ---: | ---: |
| Naive Approve-All Baseline | — | 100% / 0% / 0% | 0.0% | `-267,556,504 ₸` | — |
| `logistic_regression` | `0.19 / 0.23` | 68.1% / 0.9% / 31.1% | 75.6% | `+474,869,456 ₸` | `+742,425,960 ₸` |
| **`lightgbm@champion`** | **`0.19 / 0.23`** | **64.2% / 3.7% / 32.1%** | **80.0%** | **`+476,804,311 ₸`** | **`+744,360,815 ₸`** |
| `catboost@challenger` | `0.18 / 0.22` | 66.8% / 3.3% / 29.9% | 76.9% | `+477,436,614 ₸` | `+744,993,118 ₸` |

### 3. Live CPU Inference Latency & Drift Monitoring

| Check | Measured Result | Target / SLA |
| :--- | :--- | :---: |
| FastAPI `POST /score` Latency (200 live calls incl. TreeSHAP + DB audit) | **p50 `3.96 ms` · p95 `4.23 ms` · p99 `4.86 ms`** | `< 50 ms` p95 |
| Drift Check — Clean Calibration Split-Half | **`OK`** (Prediction PSI `0.0101`, KS `p = 0.252`, `0` critical features) | `OK` |
| Drift Check — Shifted Production Stream (Weeks 48–51) | **`CRITICAL`** (Prediction PSI `0.9846`, KS `0.3790`, `p < 1e-8`, `10` critical features) | `CRITICAL` alert + Evidently HTML |

See [evals/ERROR_ANALYSIS.md](evals/ERROR_ANALYSIS.md) for the full 10-bin calibration audit, regional/channel subgroup checks, and honest failure-mode breakdown.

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
uv run python evals/run_benchmark.py
```

### 3. Start the FastAPI Scoring Service & Underwriter Console
```bash
uv run uvicorn fortescore.serving.main:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` for the dark-crimson **Underwriter Scoring & Drift Console**, or call the API directly:
- `GET /health` — Model version (`@champion`), run ID, and DB status
- `GET /model/info` — Holdout metrics, calibration method, KZT thresholds, feature schema
- `POST /score` — Calibrated PD, decision band, KZT expected loss, recommended limit, top-5 EN/RU TreeSHAP reasons
- `POST /drift/run` & `GET /drift/latest` — PSI/KS/Evidently covariate & prediction drift check

### 4. Single-Command Docker Compose (PostgreSQL 16 + MLflow + FastAPI)
```bash
docker compose up --build
```
This boots `postgres:16-alpine`, `mlflow` tracking/registry server (`:5000`), runs the chronological training & promotion gate against real PostgreSQL 16 `v_credit_features`, and serves FastAPI at `http://localhost:8000`.

### 5. Full Kaggle Home Credit 2024 Mode
See [notebooks/kaggle_2024_full_train.ipynb](notebooks/kaggle_2024_full_train.ipynb) for the Colab/Kaggle Parquet adapter mapping the official Home Credit – Credit Risk Model Stability (2024) files into the identical `ALL_FEATURES` contract.

---

## Repository Layout

```text
fortescore-mlops/
├── pyproject.toml                  # Python 3.12, uv, ruff, pytest, MIT/Apache-2.0/BSD deps only
├── Dockerfile & docker-compose.yml # postgres:16 + mlflow + api
├── .github/workflows/ci.yml        # Job 1: ruff + pytest; Job 2: real PostgreSQL 16 E2E
├── sql/features.sql                # Point-in-time PostgreSQL 16 window + LATERAL feature view
├── src/fortescore/
│   ├── config.py                   # Pydantic Settings (DB, MLflow, LGD/NIM, drift thresholds)
│   ├── schemas.py                  # Strict Pydantic v2 API, feature, SHAP & drift contracts
│   ├── data/synthetic.py           # Deterministic 52-week KZ temporal generator w/ late-week drift
│   ├── db/{models,loader}.py       # SQLAlchemy 2.0 ORM (PostgreSQL 16 & SQLite) + bulk loader
│   ├── features/store.py           # Offline SQL extractor + online parity builder (<1e-9)
│   ├── training/{metrics,calibration,pipeline}.py
│   ├── serving/{explainer,console.html,main}.py
│   └── monitoring/drift.py         # Deterministic PSI/KS + Evidently HTML/JSON reports
├── notebooks/kaggle_2024_full_train.ipynb
├── evals/{run_benchmark.py,ERROR_ANALYSIS.md}
└── tests/                          # Leakage/parity, training gate, TreeSHAP/latency, drift, PG16
```

---

## Honest Limitations

- **Synthetic Default Structure:** The default CI/demo mode uses a seeded synthetic temporal generator (26k rows) rather than proprietary Kazakh bureau data; absolute Gini (`~0.74`) is cleaner than real production unsecured lending portfolios (`~0.45–0.60`), though the full Kaggle 2024 adapter notebook runs the exact same code path on public Parquet data.
- **No Delayed-Maturity Label Lag Modeling:** In real consumer lending, 90+ DPD default labels mature 3–6 months after origination; this demo evaluates holdout weeks immediately without simulating label-maturity censoring.
- **Static Calibration Under Acute Macro Shocks:** As documented in [evals/ERROR_ANALYSIS.md](evals/ERROR_ANALYSIS.md), a 2.3x prior shift in weeks 48–51 triggers `CRITICAL` PSI/KS alerts and requires rolling intercept/temperature recalibration rather than relying on rank-order Gini alone.
- **No PII / Regulatory Fair-Lending Legal Sign-off:** `region_kz` is included to demonstrate subgroup calibration monitoring; production Kazakh underwriting must comply with NBRK / ARDFM debt-burden (`КДН`) caps and internal model risk governance.

## License

MIT — see [LICENSE](LICENSE).
