# ForteScore-MLOps — Honest Error Analysis & Segment Audit

> Generated directly from measured out-of-sample holdout runs (`evals/run_benchmark.py`, 26,000 applications across 52 chronological weeks, holdout = weeks 40–47, `n = 4,000`).  
> *Engineering demonstration using synthetic/public credit data. Not financial or underwriting advice.*

---

## 1. Active Champion Summary (`lightgbm@champion` v1)

| Metric | Measured Value (Holdout Weeks 40–47) |
| :--- | :---: |
| ROC-AUC | **0.8709** |
| Gini (`2*AUC - 1`) | **0.7418** (95% bootstrap CI: `[0.7152, 0.7668]`) |
| PR-AUC | **0.7433** |
| KS Statistic | **0.6029** |
| Home Credit Weekly Stability | **0.7231** (mean weekly Gini `0.7434`, slope `+0.00136`, resid std `0.0406`) |
| Brier Score (Raw → Calibrated) | `0.11552` → **`0.11518`** (`temperature`) |
| 10-bin ECE (Raw → Calibrated) | `0.02399` → **`0.01392`** (-42.0% calibration error) |

---

## 2. Calibration Bin Analysis & Sparse-Bin Failure Modes

Below are all 10 uniform probability bins evaluated on untouched holdout weeks 40–47 (`n = 4,000`):

| Predicted PD Bin | Count | Mean Pred PD | Empirical Default Rate | Abs Gap | Observation |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `[0.0, 0.1)` | 1,798 | 0.0532 | 0.0567 | 0.0036 | Well-calibrated prime core (45% of volume) |
| `[0.1, 0.2)` | 803 | 0.1379 | 0.1544 | 0.0165 | Mild under-prediction near `t_approve = 0.19` |
| `[0.2, 0.3)` | 289 | 0.2437 | 0.2907 | **0.0469** | Largest decision-boundary under-prediction (straddles `t_decline = 0.23`) |
| `[0.3, 0.4)` | 154 | 0.3454 | 0.3377 | 0.0077 | Thin bin (`n = 154`), accurate mean |
| `[0.4, 0.5)` | 115 | 0.4447 | 0.5043 | **0.0596** | Sparsest bin (`n = 115`); widest sampling & shift gap |
| `[0.5, 0.6)` | 126 | 0.5467 | 0.5476 | 0.0009 | Accurate despite thin count |
| `[0.6, 0.7)` | 130 | 0.6522 | 0.6538 | 0.0016 | Accurate despite thin count |
| `[0.7, 0.8)` | 178 | 0.7528 | 0.7921 | 0.0393 | Moderate under-prediction in high-risk slope |
| `[0.8, 0.9)` | 267 | 0.8500 | 0.8502 | 0.0002 | Tight high-risk alignment |
| `[0.9, 1.0]` | 140 | 0.9288 | 0.8786 | **0.0502** | Mild over-confidence in extreme tail (`n = 140`) |

### Key Failure Modes Observed

1. **Temporal Prior Shift Across Calibration → Holdout:**
   - Base default rate increases from `23.10%` in calibration (weeks 32–39) to `26.62%` in holdout (weeks 40–47) as macroeconomic inflation begins in week 42.
   - Because post-hoc calibration is frozen strictly at week 39 (zero leakage), mid-range bins (`[0.2, 0.3)` and `[0.4, 0.5)`) systematically under-predict realized PD by `4.7–6.0 pp`.
   - **Mitigation:** Schedule rolling recalibration (re-fitting 1-parameter intercept/temperature on the latest matured 4-week window) whenever rolling prediction PSI exceeds `0.10`.
2. **Non-Parametric Isotonic Overfitting Under Covariate Shift (CatBoost Runner-Up):**
   - On `@challenger` (`catboost`), 5-fold CV inside stationary `calibration` selected `isotonic`, which slightly degraded out-of-sample holdout Brier (`0.11476 -> 0.11610`) and ECE (`0.01781 -> 0.02162`).
   - By contrast, 1-parameter `temperature` scaling on `@champion` (`lightgbm`) generalized smoothly under mild shift (`ECE 0.02399 -> 0.01392`).
   - **Takeaway:** Under non-stationary credit cycles, low-DOF parametric calibration (Platt or temperature) is safer than unconstrained isotonic step functions.
3. **Compressed Manual-Review Band (`3.72%` Volume):**
   - Unconstrained KZT expected-profit optimization placed `t_approve = 0.19` and `t_decline = 0.23` (hitting the 4 pp minimum band constraint) because expected loan NPV flips sharply near `~21%` PD.
   - In production bank operations, credit committees typically enforce a wider policy grey zone (`~8–12%` of volume) aligned with underwriter staffing and supplemental income verification lift.

---

## 3. Subgroup & Segment Performance Checks (Holdout Weeks 40–47)

### By Kazakhstan Region (`region_kz`)

| Region | Holdout Count | Actual Default Rate | Mean Pred PD | Gini | Brier | 10-bin ECE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Atyrau` | 336 | 25.30% | 23.46% | **0.7129** | 0.1194 | 0.0337 |
| `Other` | 336 | 28.57% | 26.25% | 0.7201 | 0.1216 | **0.0492** |
| `Aktobe` | 355 | 26.76% | 26.90% | 0.7266 | 0.1207 | 0.0408 |
| `Astana` | 761 | 27.07% | 25.04% | 0.7303 | 0.1174 | 0.0354 |
| `Shymkent` | 537 | 31.28% | 28.89% | 0.7338 | 0.1322 | 0.0456 |
| `Almaty` | 941 | 24.55% | 24.01% | 0.7469 | 0.1097 | 0.0238 |
| `East_KZ` | 336 | 23.81% | 26.14% | 0.7697 | 0.0968 | 0.0380 |
| `Karaganda` | 398 | 26.13% | 26.08% | **0.7870** | 0.1026 | 0.0445 |

- **Regional Finding:** All 8 regions exceed `0.71` Gini, with a `7.4 pp` spread between `Atyrau` (`0.7129`) and `Karaganda` (`0.7870`). Smaller regions (`n = 336`) exhibit higher ECE (`0.034–0.049`) than `Almaty` (`0.0238`), driven both by finite-sample variance and the nascent macro shift in `Shymkent` (`31.28%` actual vs `28.89%` predicted).

### By Origination Channel (`channel`)

| Channel | Holdout Count | Actual Default Rate | Mean Pred PD | Gini | Brier | 10-bin ECE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `partner_pos` | 840 | 30.24% | 28.86% | **0.7095** | 0.1348 | **0.0370** |
| `mobile_app` | 1,783 | 26.86% | 25.33% | 0.7403 | 0.1139 | 0.0220 |
| `branch` | 876 | 23.63% | 22.59% | 0.7408 | 0.1070 | 0.0133 |
| `web` | 501 | 24.95% | 26.70% | **0.7789** | 0.1009 | 0.0247 |

- **Channel Finding:** `partner_pos` carries the highest default incidence (`30.24%`), lowest discrimination (`0.7095` Gini), and highest calibration error (`0.0370` ECE), reflecting higher point-of-sale adverse selection and `partner_pos x PTI` tail risk. Dedicated channel-level threshold offsets or merchant-quality features are recommended before scaling POS lending volume.

---

## 4. Production Drift Behavior (Weeks 48–51 Shock)

- **Clean Baseline Check (`calibration` split-half):** `overall_status = OK`, prediction `PSI = 0.0101`, `KS p = 0.2520`, `0` critical features.
- **Acute Macro Stress (`production_stream`, weeks 48–51):** `overall_status = CRITICAL`, prediction `PSI = 0.9846`, `KS = 0.3790 (p < 1e-8)`, `15` drifted features (`10` CRITICAL), led by `credit_utilization` (`PSI = 1.9351`), `utilization_trend_90d` (`PSI = 1.2890`), and `dti_ratio` (`PSI = 0.4718`).
- **Important Caveat on Gini Under Acute Stress:** Notice that `production_stream` default rate spikes to `59.90%` while rank-ordering Gini actually stays strong (`weekly_gini_decay = +0.0565` relative to holdout) because stressed borrowers spread further apart in log-odds. However, **calibration and KZT expected-loss thresholds break severely under a 2.3x prior shift** — proving why monitoring **covariate PSI + prediction KS** is essential even when rank-order AUC/Gini looks deceptively healthy.
