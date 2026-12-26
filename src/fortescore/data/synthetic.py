"""Deterministic 52-week Kazakhstan temporal consumer-lending synthetic data generator.

Produces 3 relational tables modeled directly on the Home Credit 2024 Stability schema:
- applications
- credit_bureau_history
- payment_transactions

Includes realistic non-stationary macroeconomic drift starting in WEEK_NUM >= 42
(stronger shock in production_stream weeks 48..51) so temporal stability and
Evidently / PSI / KS drift monitors are genuinely exercised.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

REGIONS: tuple[str, ...] = (
    "Almaty",
    "Astana",
    "Shymkent",
    "Karaganda",
    "Aktobe",
    "Atyrau",
    "East_KZ",
    "Other",
)
REGION_PROBS = np.array([0.24, 0.18, 0.14, 0.10, 0.09, 0.08, 0.09, 0.08], dtype=np.float64)

CHANNELS: tuple[str, ...] = ("mobile_app", "branch", "partner_pos", "web")
CHANNEL_PROBS = np.array([0.46, 0.22, 0.20, 0.12], dtype=np.float64)

BASE_START_DATE = date(2025, 1, 6)  # Monday of WEEK_NUM = 0


@dataclass(frozen=True)
class SyntheticDataset:
    """Container for the three relational credit tables."""

    applications: pd.DataFrame
    credit_bureau_history: pd.DataFrame
    payment_transactions: pd.DataFrame


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_synthetic_credit_data(
    n_applications: int = 26_000,
    n_weeks: int = 52,
    seed: int = 42,
) -> SyntheticDataset:
    """Generate a deterministic, point-in-time consistent 52-week KZ credit dataset.

    Args:
        n_applications: Total loan applications across all weeks (default 26,000).
        n_weeks: Number of chronological weeks (default 52, week_num 0..51).
        seed: Random seed for bit-exact reproducibility.

    Returns:
        SyntheticDataset with applications, credit_bureau_history, and payment_transactions.
    """
    rng = np.random.default_rng(seed)

    # Create a pool of customers so ~30% of applications are repeat applicants
    n_customers = max(int(n_applications * 0.72), 1)
    customer_risk = rng.normal(loc=0.0, scale=1.0, size=n_customers)
    customer_income_base = np.exp(rng.normal(loc=np.log(420_000.0), scale=0.45, size=n_customers))
    customer_income_base = np.clip(customer_income_base, 110_000.0, 3_200_000.0)
    customer_region_idx = rng.choice(len(REGIONS), size=n_customers, p=REGION_PROBS)

    # Distribute applications uniformly across week_num = 0..n_weeks-1
    week_nums = np.repeat(np.arange(n_weeks), n_applications // n_weeks)
    rem = n_applications - len(week_nums)
    if rem > 0:
        week_nums = np.concatenate([week_nums, np.arange(rem) % n_weeks])
    rng.shuffle(week_nums)
    week_nums.sort()  # Chronological order

    day_offsets = week_nums * 7 + rng.integers(0, 7, size=n_applications)
    app_dates = [BASE_START_DATE + timedelta(days=int(d)) for d in day_offsets]

    # Assign customers ensuring unique (customer_id, date_decision) pairs
    cust_indices = rng.integers(0, n_customers, size=n_applications)
    seen_pairs: set[tuple[int, int]] = set()
    for i in range(n_applications):
        c_idx = int(cust_indices[i])
        d_off = int(day_offsets[i])
        while (c_idx, d_off) in seen_pairs:
            c_idx = int(rng.integers(0, n_customers))
        cust_indices[i] = c_idx
        seen_pairs.add((c_idx, d_off))

    # Macroeconomic stress schedule:
    # - weeks 0..41: stationary baseline
    # - weeks 42..47: mild inflationary pressure (tests holdout stability)
    # - weeks 48..51: acute macro stress in production_stream (triggers PSI/KS drift alerts)
    macro_mild = np.where(week_nums >= 42, (week_nums - 41) / 6.0, 0.0)
    macro_mild = np.clip(macro_mild, 0.0, 1.0)
    macro_prod = np.where(week_nums >= 48, 1.0, 0.0)

    # Application-level attributes
    incomes = customer_income_base[cust_indices] * rng.normal(1.0, 0.08, size=n_applications)
    incomes = np.round(np.clip(incomes, 95_000.0, 4_000_000.0), -2)

    loan_mult = rng.lognormal(mean=0.95, sigma=0.55, size=n_applications)
    # Inflation pushes requested loan amounts higher in late weeks
    loan_mult *= 1.0 + 0.06 * macro_mild + 0.28 * macro_prod
    loan_amounts = np.round(np.clip(incomes * loan_mult, 120_000.0, 15_000_000.0), -3)

    tenure_choices = np.array([6, 12, 18, 24, 36, 48, 60])
    tenure_probs = [0.08, 0.24, 0.14, 0.24, 0.16, 0.08, 0.06]
    tenures = rng.choice(tenure_choices, size=n_applications, p=tenure_probs)
    monthly_rate = 0.22 / 12.0
    annuities = np.round(
        loan_amounts
        * (monthly_rate * (1.0 + monthly_rate) ** tenures)
        / ((1.0 + monthly_rate) ** tenures - 1.0),
        -1,
    )

    regions = np.array(REGIONS)[customer_region_idx[cust_indices]]
    channels = rng.choice(CHANNELS, size=n_applications, p=CHANNEL_PROBS)

    # Build relational histories per customer chronologically so point-in-time semantics are exact.
    # For each application we generate 2-3 prior bureau snapshots (strictly < date_decision)
    # and 4-6 prior payment transactions (strictly < date_decision), plus a small number of
    # post-decision events on a subset of customers to exercise anti-leakage filters.
    bureau_rows: list[tuple[int, str, date, int, float, int, int, float]] = []
    txn_rows: list[tuple[int, str, date, float, int, int]] = []

    # Track per-customer prior records strictly for fast target synthesis
    cust_bureau_dates: dict[int, set[int]] = {}
    cust_prior_apps: dict[int, list[tuple[int, int]]] = {}  # (day_offset, was_approved)

    # Pre-allocate ground-truth point-in-time feature arrays for target generation
    f_util = np.zeros(n_applications, dtype=np.float64)
    f_util_trend = np.zeros(n_applications, dtype=np.float64)
    f_dti = np.zeros(n_applications, dtype=np.float64)
    f_pti = annuities / np.maximum(incomes, 1.0)
    f_max_dpd_90 = np.zeros(n_applications, dtype=np.float64)
    f_missed_90 = np.zeros(n_applications, dtype=np.float64)
    f_missed_30 = np.zeros(n_applications, dtype=np.float64)
    f_bureau_dpd_180 = np.zeros(n_applications, dtype=np.float64)
    f_active_loans = np.zeros(n_applications, dtype=np.float64)
    f_prior_apps = np.zeros(n_applications, dtype=np.float64)
    f_prior_approval = np.ones(n_applications, dtype=np.float64)

    bureau_id = 1
    txn_id = 1
    was_approved_arr = np.zeros(n_applications, dtype=np.int64)

    # Pre-draw vectorized random components for speed
    u_base_noise = rng.normal(0.0, 0.14, size=n_applications)
    u_trend_noise = rng.normal(0.0, 0.11, size=n_applications)
    debt_mult_arr = rng.lognormal(mean=0.2, sigma=0.7, size=n_applications)
    active_loans_arr = rng.poisson(lam=1.8 + 0.7 * macro_prod, size=n_applications)
    dpd_trigger = rng.random(size=n_applications)
    post_event_trigger = rng.random(size=n_applications)

    for i in range(n_applications):
        c_idx = int(cust_indices[i])
        cid = f"CUST-{c_idx:06d}"
        d_off = int(day_offsets[i])
        risk = float(customer_risk[c_idx])
        m_mild = float(macro_mild[i])
        m_prod = float(macro_prod[i])

        # Prior applications strictly before this date
        priors = cust_prior_apps.get(c_idx, [])
        strictly_prior = [p for p in priors if p[0] < d_off]
        f_prior_apps[i] = float(len(strictly_prior))
        if strictly_prior:
            f_prior_approval[i] = sum(p[1] for p in strictly_prior) / len(strictly_prior)
        else:
            f_prior_approval[i] = 1.0

        # Credit bureau utilization & trend (2 snapshots inside last 90d, 1 older)
        base_util = float(
            np.clip(
                0.34 + 0.17 * risk + u_base_noise[i] + 0.04 * m_mild + 0.24 * m_prod,
                0.02,
                1.15,
            )
        )
        trend_delta = float(
            np.clip(
                0.03 * risk + u_trend_noise[i] + 0.03 * m_mild + 0.11 * m_prod,
                -0.35,
                0.45,
            )
        )
        util_old = float(np.clip(base_util - trend_delta, 0.01, 1.15))
        util_recent = float(np.clip(base_util + trend_delta, 0.02, 1.25))

        active_l = int(np.clip(active_loans_arr[i] + (1 if risk > 0.8 else 0), 0, 12))
        debt_factor = max(0.0, (0.6 + 0.45 * active_l) * debt_mult_arr[i] * (1.0 + 0.25 * m_prod))
        total_debt = float(np.round(incomes[i] * debt_factor, -2))
        if active_l == 0:
            total_debt = 0.0
            util_recent = float(np.clip(util_recent * 0.25, 0.0, 0.25))
            util_old = float(np.clip(util_old * 0.25, 0.0, 0.25))

        # Delinquency profile driven by latent risk + macro stress
        delinq_prob = float(_sigmoid(-1.35 + 1.15 * risk + 0.22 * m_mild + 0.95 * m_prod))
        has_delinq = dpd_trigger[i] < delinq_prob

        if has_delinq:
            max_dpd_30_b = int(rng.integers(3, 31))
            max_dpd_180_b = max(max_dpd_30_b, int(rng.integers(10, 95 + int(35 * m_prod))))
        else:
            max_dpd_30_b = 0
            max_dpd_180_b = int(rng.integers(0, 6)) if rng.random() < 0.15 else 0

        # Ensure bureau dates strictly < d_off and distinct per customer
        used_b_dates = cust_bureau_dates.setdefault(c_idx, set())
        snap_offsets = [d_off - 75, d_off - 45, d_off - 12]
        snap_utils = [util_old, (util_old + util_recent) * 0.5, util_recent]
        for s_idx, s_off in enumerate(snap_offsets):
            adj_off = s_off
            while adj_off in used_b_dates:
                adj_off -= 1
            used_b_dates.add(adj_off)
            s_date = BASE_START_DATE + timedelta(days=adj_off)
            is_last = s_idx == len(snap_offsets) - 1
            bureau_rows.append(
                (
                    bureau_id,
                    cid,
                    s_date,
                    active_l if is_last else max(0, active_l - (1 if s_idx == 0 else 0)),
                    total_debt if is_last else round(total_debt * (0.85 + 0.05 * s_idx), 2),
                    max_dpd_30_b if is_last else max(0, max_dpd_30_b - 5),
                    max_dpd_180_b if is_last else max(0, max_dpd_180_b - 8),
                    round(snap_utils[s_idx], 4),
                )
            )
            bureau_id += 1

        # Payment transactions strictly < d_off (1 inside 30d, 2 inside 31..90d, 2 inside 91..180d)
        txn_offsets = [d_off - 150, d_off - 115, d_off - 72, d_off - 42, d_off - 14]
        missed_30 = 0
        missed_90 = 0
        max_dpd_90 = 0
        for t_off in txn_offsets:
            t_date = BASE_START_DATE + timedelta(days=t_off)
            days_ago = d_off - t_off
            if has_delinq:
                miss_p = min(0.85, 0.25 + 0.22 * max(0.0, risk) + 0.22 * m_prod)
                is_m = 1 if rng.random() < miss_p else 0
                if is_m:
                    dpd_val = int(rng.integers(5, 65 + int(30 * m_prod)))
                else:
                    dpd_val = int(rng.integers(0, 5))
            else:
                is_m = 1 if rng.random() < 0.025 else 0
                dpd_val = int(rng.integers(1, 10)) if is_m else 0

            amt = float(np.round(max(12_000.0, annuities[i] * rng.uniform(0.55, 1.15)), -1))
            txn_rows.append((txn_id, cid, t_date, amt, dpd_val, is_m))
            txn_id += 1

            if days_ago <= 30:
                missed_30 += is_m
            if days_ago <= 90:
                missed_90 += is_m
                if dpd_val > max_dpd_90:
                    max_dpd_90 = dpd_val

        # Inject occasional future post-decision bureau/txn events for ~5% of customers
        # to verify SQL & online feature builders strictly ignore >= date_decision rows.
        if post_event_trigger[i] < 0.05:
            future_off = d_off + 15
            if future_off not in used_b_dates:
                used_b_dates.add(future_off)
                bureau_rows.append(
                    (
                        bureau_id,
                        cid,
                        BASE_START_DATE + timedelta(days=future_off),
                        active_l + 2,
                        round(total_debt + 900_000.0, 2),
                        45,
                        120,
                        0.98,
                    )
                )
                bureau_id += 1
            txn_rows.append(
                (
                    txn_id,
                    cid,
                    BASE_START_DATE + timedelta(days=d_off + 10),
                    55_000.0,
                    60,
                    1,
                )
            )
            txn_id += 1

        # Record point-in-time feature summaries for target generation
        f_util[i] = util_recent
        f_util_trend[i] = util_recent - float(np.mean(snap_utils))
        f_dti[i] = (total_debt + loan_amounts[i]) / max(incomes[i] * 12.0, 1.0)
        f_max_dpd_90[i] = float(max_dpd_90)
        f_missed_90[i] = float(missed_90)
        f_missed_30[i] = float(missed_30)
        f_bureau_dpd_180[i] = float(max_dpd_180_b)
        f_active_loans[i] = float(active_l)

        # Historical decision flag (known at application time, independent of future default target)
        app_approved = 1 if (f_pti[i] < 0.52 and max_dpd_90 < 45) else 0
        was_approved_arr[i] = app_approved
        cust_prior_apps.setdefault(c_idx, []).append((d_off, app_approved))

    # Nonlinear ground-truth default logit strictly from point-in-time features
    region_effect = np.select(
        [
            regions == "Almaty",
            regions == "Astana",
            regions == "Shymkent",
            regions == "Atyrau",
            regions == "Other",
        ],
        [-0.22, -0.25, 0.24, -0.10, 0.18],
        default=0.05,
    )
    channel_effect = np.select(
        [
            channels == "mobile_app",
            channels == "branch",
            channels == "partner_pos",
            channels == "web",
        ],
        [-0.12, -0.20, 0.32, 0.14],
        default=0.0,
    )

    # Strong nonlinear terms so GBDTs (LightGBM, CatBoost) genuinely beat LogisticRegression
    nonlinear_stress = (
        1.45 * np.maximum(0.0, f_dti - 0.55) * np.maximum(0.0, f_util - 0.50)
        + 1.25 * (f_max_dpd_90 >= 25.0).astype(np.float64)
        + 0.90 * ((f_missed_90 >= 2.0) & (f_util > 0.55)).astype(np.float64)
        + 0.70 * ((channels == "partner_pos") & (f_pti > 0.30)).astype(np.float64)
        + 0.55 * np.maximum(0.0, f_pti - 0.35) ** 2 * 4.0
        + 0.65 * ((f_util_trend > 0.08) & (f_active_loans >= 3)).astype(np.float64)
        - 0.45 * ((f_max_dpd_90 == 0) & (f_util < 0.35) & (f_pti < 0.25)).astype(np.float64)
    )

    logit = (
        -3.55
        + 1.35 * f_util
        + 1.40 * f_util_trend
        + 0.95 * np.log1p(f_dti)
        + 1.75 * f_pti
        + 0.55 * f_missed_30
        + 0.48 * f_missed_90
        + 0.022 * f_max_dpd_90
        + 0.011 * f_bureau_dpd_180
        + 0.10 * f_active_loans
        - 0.32 * f_prior_approval
        + 0.08 * np.minimum(f_prior_apps, 4.0)
        + region_effect
        + channel_effect
        + nonlinear_stress
        + 0.10 * macro_mild
        + 0.22 * macro_prod
    )
    default_probs = _sigmoid(logit)
    targets = (rng.random(size=n_applications) < default_probs).astype(np.int64)

    applications_df = pd.DataFrame(
        {
            "case_id": np.arange(1, n_applications + 1, dtype=np.int64),
            "customer_id": [f"CUST-{int(c):06d}" for c in cust_indices],
            "date_decision": app_dates,
            "week_num": week_nums.astype(np.int64),
            "loan_amount_kzt": loan_amounts.astype(np.float64),
            "annuity_kzt": annuities.astype(np.float64),
            "income_kzt": incomes.astype(np.float64),
            "tenure_months": tenures.astype(np.int64),
            "region_kz": regions.astype(str),
            "channel": channels.astype(str),
            "was_approved": was_approved_arr,
            "target": targets,
        }
    )

    bureau_df = pd.DataFrame(
        bureau_rows,
        columns=[
            "bureau_id",
            "customer_id",
            "report_date",
            "active_loans",
            "total_debt_kzt",
            "max_dpd_30d",
            "max_dpd_180d",
            "credit_utilization",
        ],
    )

    txns_df = pd.DataFrame(
        txn_rows,
        columns=[
            "txn_id",
            "customer_id",
            "txn_date",
            "amount_kzt",
            "days_past_due",
            "is_missed",
        ],
    )

    return SyntheticDataset(
        applications=applications_df,
        credit_bureau_history=bureau_df,
        payment_transactions=txns_df,
    )
