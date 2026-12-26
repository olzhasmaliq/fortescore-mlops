"""Leak-free post-hoc probability calibration and Kazakhstan KZT expected-loss decision policy."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold

from fortescore.schemas import DecisionBand
from fortescore.training.metrics import compute_ece

CalibrationMethod = Literal["platt", "isotonic", "temperature"]


def _safe_logit(p: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


class ProbabilityCalibrator:
    """Post-hoc binary probability calibrator fitted strictly on the calibration split."""

    def __init__(self, method: CalibrationMethod = "platt") -> None:
        self.method: CalibrationMethod = method
        self._platt: LogisticRegression | None = None
        self._isotonic: IsotonicRegression | None = None
        self._temperature: float = 1.0
        self._fitted: bool = False

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> ProbabilityCalibrator:
        """Fit calibrator strictly on calibration predictions and targets."""
        p = np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        y = np.asarray(y_true, dtype=np.int64)

        if self.method == "platt":
            logits = _safe_logit(p).reshape(-1, 1)
            lr_kwargs: dict[str, object] = {"solver": "lbfgs", "max_iter": 500}
            if "alpha" in inspect.signature(LogisticRegression.__init__).parameters:
                lr_kwargs["alpha"] = 0.1
            else:
                lr_kwargs["C"] = 10.0
            lr = LogisticRegression(**lr_kwargs)
            lr.fit(logits, y)
            self._platt = lr
        elif self.method == "isotonic":
            iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
            iso.fit(p, y)
            self._isotonic = iso
        elif self.method == "temperature":
            logits = _safe_logit(p)

            def _nll(temp: float) -> float:
                cal_p = np.clip(_sigmoid(logits / temp), 1e-7, 1.0 - 1e-7)
                return float(-np.mean(y * np.log(cal_p) + (1.0 - y) * np.log(1.0 - cal_p)))

            res = minimize_scalar(_nll, bounds=(0.25, 4.0), method="bounded")
            self._temperature = float(res.x)
        else:
            raise ValueError(f"Unsupported calibration method: {self.method}")

        self._fitted = True
        return self

    def predict(self, raw_probs: np.ndarray) -> np.ndarray:
        """Transform raw model probabilities into calibrated PDs in [1e-5, 1-1e-5]."""
        if not self._fitted:
            raise RuntimeError("ProbabilityCalibrator must be fitted before predict().")

        p = np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        if self.method == "platt":
            assert self._platt is not None
            out = self._platt.predict_proba(_safe_logit(p).reshape(-1, 1))[:, 1]
        elif self.method == "isotonic":
            assert self._isotonic is not None
            out = self._isotonic.predict(p)
        else:
            out = _sigmoid(_safe_logit(p) / self._temperature)
        return np.clip(np.asarray(out, dtype=np.float64), 1e-5, 1.0 - 1e-5)


def select_and_fit_calibrator(
    cal_raw_probs: np.ndarray,
    cal_y: np.ndarray,
    seed: int = 42,
) -> tuple[ProbabilityCalibrator, dict[str, float]]:
    """Select the best calibrator via 5-fold CV strictly inside the calibration split.

    Never touches holdout data. Refits the winning calibrator on the full calibration split.
    """
    p = np.asarray(cal_raw_probs, dtype=np.float64)
    y = np.asarray(cal_y, dtype=np.int64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    candidate_scores: dict[CalibrationMethod, float] = {}
    methods: tuple[CalibrationMethod, ...] = ("platt", "temperature", "isotonic")

    for method in methods:
        oof = np.zeros_like(p)
        for tr_idx, val_idx in skf.split(p, y):
            cal = ProbabilityCalibrator(method=method).fit(p[tr_idx], y[tr_idx])
            oof[val_idx] = cal.predict(p[val_idx])
        brier = float(brier_score_loss(y, oof))
        ece = compute_ece(y, oof, n_bins=10)
        # Composite calibration objective emphasizing Brier + ECE
        candidate_scores[method] = brier + 0.5 * ece

    best_method = min(candidate_scores, key=lambda m: candidate_scores[m])
    fitted = ProbabilityCalibrator(method=best_method).fit(p, y)
    return fitted, {f"cal_cv_{k}": float(v) for k, v in candidate_scores.items()}


@dataclass(frozen=True)
class BusinessPolicyResult:
    """Kazakhstan KZT Expected-Loss policy evaluation summary."""

    t_approve: float
    t_decline: float
    portfolio_net_profit_kzt: float
    baseline_approve_all_profit_kzt: float
    net_profit_lift_kzt: float
    default_capture_rate: float
    decline_default_capture_rate: float
    approve_rate: float
    manual_review_rate: float
    decline_rate: float


def compute_expected_loss_kzt(calibrated_pd: float, loan_amount_kzt: float, lgd: float) -> float:
    """Expected Loss EL = PD * LGD * EAD in Kazakhstan Tenge (KZT)."""
    return float(max(0.0, calibrated_pd * lgd * loan_amount_kzt))


def decide_band_and_limit(
    calibrated_pd: float,
    loan_amount_kzt: float,
    t_approve: float,
    t_decline: float,
) -> tuple[DecisionBand, float]:
    """Map calibrated PD into approve / manual_review / decline and KZT credit limit."""
    if calibrated_pd < t_approve:
        return "approve", float(round(loan_amount_kzt, -2))
    if calibrated_pd < t_decline:
        return "manual_review", float(round(loan_amount_kzt * 0.5, -3))
    return "decline", 0.0


def evaluate_kzt_policy(
    y_true: np.ndarray,
    calibrated_pd: np.ndarray,
    loan_amount_kzt: np.ndarray,
    tenure_months: np.ndarray,
    t_approve: float,
    t_decline: float,
    *,
    lgd: float = 0.65,
    net_interest_margin: float = 0.18,
    manual_review_cost_kzt: float = 15_000.0,
) -> BusinessPolicyResult:
    """Simulate realized KZT portfolio net profit under the 3-band credit decision policy.

    Economics:
      - Performing loan net interest (amortizing avg balance ~55% of principal):
            interest_i = EAD_i * NIM * (tenure_i / 12.0) * 0.55
      - Default loss:
            loss_i = EAD_i * LGD
      - approve (PD < t_approve): full requested limit (100% EAD)
      - manual_review (t_approve <= PD < t_decline): risk-adjusted 50% limit minus review cost
      - decline (PD >= t_decline): 0 exposure, 0 profit/loss
    """
    y = np.asarray(y_true, dtype=np.int64)
    pd_arr = np.asarray(calibrated_pd, dtype=np.float64)
    ead = np.asarray(loan_amount_kzt, dtype=np.float64)
    tenure = np.asarray(tenure_months, dtype=np.float64)

    interest = ead * net_interest_margin * (tenure / 12.0) * 0.55
    full_loan_pnl = np.where(y == 0, interest, -lgd * ead)
    baseline_profit = float(np.sum(full_loan_pnl))

    approve_mask = pd_arr < t_approve
    review_mask = (pd_arr >= t_approve) & (pd_arr < t_decline)
    decline_mask = pd_arr >= t_decline

    pnl = np.zeros_like(full_loan_pnl)
    pnl[approve_mask] = full_loan_pnl[approve_mask]
    pnl[review_mask] = 0.5 * full_loan_pnl[review_mask] - manual_review_cost_kzt
    pnl[decline_mask] = 0.0

    total_profit = float(np.sum(pnl))
    total_defaults = int(np.sum(y == 1))
    if total_defaults > 0:
        captured_defaults = int(np.sum((y == 1) & (review_mask | decline_mask)))
        declined_defaults = int(np.sum((y == 1) & decline_mask))
        default_capture_rate = captured_defaults / total_defaults
        decline_capture_rate = declined_defaults / total_defaults
    else:
        default_capture_rate = 0.0
        decline_capture_rate = 0.0

    n = max(len(y), 1)
    return BusinessPolicyResult(
        t_approve=float(t_approve),
        t_decline=float(t_decline),
        portfolio_net_profit_kzt=total_profit,
        baseline_approve_all_profit_kzt=baseline_profit,
        net_profit_lift_kzt=total_profit - baseline_profit,
        default_capture_rate=float(default_capture_rate),
        decline_default_capture_rate=float(decline_capture_rate),
        approve_rate=float(np.sum(approve_mask) / n),
        manual_review_rate=float(np.sum(review_mask) / n),
        decline_rate=float(np.sum(decline_mask) / n),
    )


def optimize_kzt_thresholds(
    cal_y: np.ndarray,
    cal_calibrated_pd: np.ndarray,
    cal_loan_amount_kzt: np.ndarray,
    cal_tenure_months: np.ndarray,
    *,
    lgd: float = 0.65,
    net_interest_margin: float = 0.18,
    manual_review_cost_kzt: float = 15_000.0,
) -> tuple[float, float]:
    """Grid-search optimal (t_approve, t_decline) strictly on the calibration split."""
    best_profit = -float("inf")
    best_pair = (0.10, 0.22)

    approve_grid = np.round(np.linspace(0.05, 0.24, 20), 3)
    decline_grid = np.round(np.linspace(0.12, 0.42, 31), 3)

    for t_app in approve_grid:
        for t_dec in decline_grid:
            if t_dec - t_app < 0.04:
                continue
            res = evaluate_kzt_policy(
                cal_y,
                cal_calibrated_pd,
                cal_loan_amount_kzt,
                cal_tenure_months,
                float(t_app),
                float(t_dec),
                lgd=lgd,
                net_interest_margin=net_interest_margin,
                manual_review_cost_kzt=manual_review_cost_kzt,
            )
            if res.portfolio_net_profit_kzt > best_profit:
                best_profit = res.portfolio_net_profit_kzt
                best_pair = (float(t_app), float(t_dec))

    return best_pair
