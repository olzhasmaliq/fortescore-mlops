# ForteScore-MLOps — Honest Error Analysis & Segment Audit

> Generated directly from measured out-of-sample holdout runs (`evals/run_benchmark.py`, 26,000 applications across 52 chronological weeks under **90-day label-maturity censoring**: `train = 9,571` matured, `censored = 6,429` immature tail rows, `calibration = 4,000`, `holdout = 4,000`).  
> *Engineering demonstration using synthetic/public credit data. Not financial or underwriting advice.*

---

## 1. Active Champion Summary (`lightgbm@champion` v1)

| Metric | Measured Value (Holdout Weeks 40–47) |
| :--- | :---: |
| Label-Maturity Observation Cutoff | `2025-05-19` (`90` days prior to `2025-08-17` train cutoff; `6,429` immature rows excluded) |
| ROC-AUC | **0.8667** |
| Gini (`2*AUC - 1`) | **0.7334** (95% bootstrap CI: `[0.7079, 0.7606]`) |
| PR-AUC | **0.7297** |
| KS Statistic | **0.5979** |
| Home Credit Weekly Stability | **0.7122** (mean weekly Gini `0.7342`, slope `+0.00120`, resid std `0.0439`) |
| Brier Score (Raw → Calibrated) | `0.11765` → **`0.11738`** (`platt`) |
| 10-bin ECE (Raw → Calibrated) | `0.02726` → **`0.01850`** (-32.1% calibration error) |

- **Stability-vs-Peak Tradeoff (`@champion` vs `@challenger`):** On untouched holdout, `catboost@challenger` v2 edges slightly higher raw Gini (`0.7371`) and KZT profit (`+481.8M ₸`), but its slight downward weekly slope (`-0.00058`) incurs the Home Credit `88 * min(0, slope)` penalty, lowering its Stability score to `0.6652` vs. LightGBM's `0.7122`. The promotion gate therefore selects LightGBM as `@champion` and runs CatBoost asynchronously in shadow mode (`shadow_predictions`).

---

## 2. Feature-Group Ablation Findings

| Feature Block | # Features | Holdout ROC-AUC | Holdout Gini | ΔGini | Holdout PR-AUC | ΔPR-AUC | Stability | Cal Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Application-only | 8 | 0.5373 | 0.0746 | — | 0.3129 | — | 0.0588 | 0.19386 |
| + Credit Bureau | 15 | 0.8399 | 0.6799 | **+0.6052** | 0.6676 | **+0.3547** | 0.6573 | 0.13353 |
| + Payment Transactions | 20 | 0.8640 | 0.7279 | **+0.0481** | 0.7129 | **+0.0452** | **0.7064** | **0.11833** |
| Full 24 (+ Velocity) | 24 | 0.8640 | 0.7279 | +0.0000 | 0.7137 | +0.0008 | 0.6504 | 0.11849 |

- **Honest Ablation Takeaway:** Over 93% of discriminative lift comes from point-in-time **Credit Bureau** (`+0.6052` Gini) and **Payment Transaction** (`+0.0481` Gini) aggregations. Prior-application velocity adds negligible PR-AUC (`+0.0008`) on the synthetic cohort while adding minor weekly variance (`Stability 0.7064 → 0.6504`) — a prime candidate for pruning or stronger regularization in real bank feature selection.

---

## 3. Calibration Bin Analysis & Sparse-Bin Failure Modes

All 10 uniform probability bins evaluated on untouched holdout weeks 40–47 (`n = 4,000`):

| Predicted PD Bin | Count | Mean Pred PD | Empirical Default Rate | Abs Gap | Observation |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `[0.0, 0.1)` | 1,787 | 0.0532 | 0.0588 | 0.0056 | Well-calibrated prime core (44.7% of volume) |
| `[0.1, 0.2)` | 819 | 0.1397 | 0.1587 | 0.0190 | Mild under-prediction approaching `t_approve = 0.22` |
| `[0.2, 0.3)` | 283 | 0.2450 | 0.2721 | 0.0270 | Straddles decision boundary (`t_approve=0.22 / t_decline=0.26`) |
| `[0.3, 0.4)` | 181 | 0.3412 | 0.3702 | 0.0289 | Consistent +2.9 pp macro-onset shift |
| `[0.4, 0.5)` | 132 | 0.4487 | 0.5000 | **0.0513** | Thin bin (`n = 132`); under-predicts by 5.1 pp |
| `[0.5, 0.6)` | 119 | 0.5488 | 0.5630 | 0.0142 | Sparsest mid bin (`n = 119`) |
| `[0.6, 0.7)` | 134 | 0.6493 | 0.7537 | **0.1044** | Largest residual gap (`+10.4 pp`, `n = 134`) |
| `[0.7, 0.8)` | 198 | 0.7551 | 0.7879 | 0.0327 | High-risk tail (already safely inside `decline`) |
| `[0.8, 0.9)` | 247 | 0.8512 | 0.8340 | 0.0172 | Tight high-risk alignment |
| `[0.9, 1.0]` | 100 | 0.9230 | 0.9000 | 0.0230 | Sparsest extreme tail (`n = 100`), mild over-confidence |

### Key Failure Modes Observed

1. **Temporal Prior Shift Across Calibration → Holdout:**
   - Base default rate rises from `23.10%` in calibration (weeks 32–39) to `26.62%` in holdout (weeks 40–47) as inflationary stress begins in week 42.
   - Because Platt calibration is frozen strictly at week 39, mid/high bins (`[0.4, 0.5)` and `[0.6, 0.7)`) under-predict realized default rate by `5.1–10.4 pp`.
   - **Mitigation:** Trigger rolling 1-parameter intercept recalibration on matured cohorts whenever rolling prediction PSI crosses `0.10`.
2. **Compressed Manual-Review Band (`2.78%` Volume):**
   - Expected-profit grid search set `t_approve = 0.22` and `t_decline = 0.26` (hitting the 4 pp minimum band width). Production credit risk committees typically widen the grey zone (`~8–12%` of volume) based on analyst capacity.
3. **Single-Process GIL Queueing Under 50x Concurrency:**
   - Under `50` concurrent workers (`500` total `/score` calls), per-request server execution stays within SLA (`p50 = 8.48 ms`, `p95 = 39.47 ms`, `141.7 RPS`, `0` errors), while end-to-end client queueing reaches `p95 = 668.65 ms` due to single-process Python GIL + TreeSHAP contention. Horizontal multi-worker deployment (`uvicorn --workers 4`) is required for sustained >100 concurrent callers.

---

## 4. Subgroup & Segment Performance Checks (Holdout Weeks 40–47)

### By Kazakhstan Region (`region_kz`)

| Region | Holdout Count | Actual Default Rate | Mean Pred PD | Gini | Brier | 10-bin ECE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Astana` | 761 | 27.07% | 24.85% | **0.7059** | 0.1229 | 0.0340 |
| `Atyrau` | 336 | 25.30% | 24.09% | 0.7111 | 0.1191 | 0.0460 |
| `Aktobe` | 355 | 26.76% | 25.78% | 0.7154 | 0.1265 | 0.0385 |
| `Other` | 336 | 28.57% | 25.49% | 0.7232 | 0.1220 | 0.0415 |
| `Almaty` | 941 | 24.55% | 23.95% | 0.7401 | 0.1102 | **0.0239** |
| `Shymkent` | 537 | 31.28% | 26.98% | 0.7496 | 0.1313 | 0.0527 |
| `Karaganda` | 398 | 26.13% | 25.64% | 0.7655 | 0.1070 | 0.0489 |
| `East_KZ` | 336 | 23.81% | 25.20% | **0.7687** | 0.0993 | **0.0540** |

### By Origination Channel (`channel`)

| Channel | Holdout Count | Actual Default Rate | Mean Pred PD | Gini | Brier | 10-bin ECE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `partner_pos` | 840 | 30.24% | 28.10% | **0.6879** | 0.1386 | 0.0355 |
| `branch` | 876 | 23.63% | 22.40% | 0.7338 | 0.1090 | **0.0212** |
| `mobile_app` | 1,783 | 26.86% | 24.68% | 0.7385 | 0.1162 | 0.0270 |
| `web` | 501 | 24.95% | 26.32% | **0.7778** | 0.1008 | **0.0374** |

- **Channel & Region Finding:** `partner_pos` exhibits the highest default rate (`30.24%`) and lowest discrimination (`0.6879` Gini), while `Shymkent` (`31.28%` actual vs `26.98%` predicted, ECE `0.0527`) shows the largest regional under-prediction under macro onset.

---

## 5. Real Non-Synthetic Sanity Check (UCI Credit Card Default, 30,000 Borrowers)

To ensure modeling and calibration choices are not artifacts of synthetic data generation, `evals/run_benchmark.py` also evaluates the exact same 3-model + leak-free calibration pipeline on **UCI Default of Credit Card Clients (OpenML ID 42477)** (`train = 18,000`, `cal = 6,000`, `holdout = 6,000`, ordered split, `21.10%` holdout default rate):

| Model Family | Holdout ROC-AUC | Holdout Gini | Holdout PR-AUC | Holdout KS | Raw → Cal Brier | Raw → Cal ECE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `logistic_regression` | 0.7295 | 0.4591 | 0.4911 | 0.3905 | 0.13882 → 0.13359 | 0.05903 → 0.00922 |
| `lightgbm` | 0.7861 | 0.5721 | 0.5422 | 0.4309 | 0.12775 → 0.12801 | 0.01459 → 0.01417 |
| **`catboost`** | **0.7916** | **0.5831** | **0.5482** | **0.4385** | 0.12628 → 0.12681 | 0.01418 → **0.01070** |

- **Real vs. Synthetic Contrast:** Real consumer credit data has substantially more irreducible noise (`~0.57–0.58` Gini vs `~0.73` synthetic), yet GBDTs still deliver a `+11.3 to +12.4 pp` Gini lift over linear Logistic Regression with sub-`0.015` calibrated ECE.
