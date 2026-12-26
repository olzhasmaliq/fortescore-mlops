"""Credit risk discrimination, calibration, Home Credit weekly stability, and bootstrap CIs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


@dataclass(frozen=True)
class BinaryMetrics:
    """Core binary credit risk evaluation metrics."""

    roc_auc: float
    gini: float
    pr_auc: float
    ks_statistic: float
    brier_score: float
    ece_10bin: float


@dataclass(frozen=True)
class StabilityMetrics:
    """Home Credit 2024 weekly Gini stability metric breakdown."""

    mean_weekly_gini: float
    slope: float
    residual_std: float
    stability_score: float
    weekly_gini: dict[int, float]


@dataclass(frozen=True)
class BootstrapCI:
    """Bootstrap point estimate and 95% confidence interval."""

    estimate: float
    ci_low: float
    ci_high: float


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute uniform-width Expected Calibration Error (10-bin ECE by default)."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = len(y_t)
    if n == 0:
        return 0.0

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for idx in range(n_bins):
        low = bin_edges[idx]
        high = bin_edges[idx + 1]
        mask = (y_p >= low) & (y_p <= high) if idx == n_bins - 1 else (y_p >= low) & (y_p < high)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(y_p[mask]))
            avg_acc = float(np.mean(y_t[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def compute_ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Kolmogorov-Smirnov separation statistic max(TPR - FPR)."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    if len(np.unique(y_t)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_t, y_p)
    return float(np.max(tpr - fpr))


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> BinaryMetrics:
    """Compute ROC-AUC, Gini, PR-AUC, KS statistic, Brier score, and 10-bin ECE."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)

    roc_auc = float(roc_auc_score(y_t, y_p))
    gini = 2.0 * roc_auc - 1.0
    pr_auc = float(average_precision_score(y_t, y_p))
    ks = compute_ks_statistic(y_t, y_p)
    brier = float(brier_score_loss(y_t, y_p))
    ece = compute_ece(y_t, y_p, n_bins=10)

    return BinaryMetrics(
        roc_auc=roc_auc,
        gini=gini,
        pr_auc=pr_auc,
        ks_statistic=ks,
        brier_score=brier,
        ece_10bin=ece,
    )


def compute_weekly_stability(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    week_nums: np.ndarray,
) -> StabilityMetrics:
    """Compute Home Credit weekly Gini stability metric:

        stability = mean(Gini_w) + 88.0 * min(0, a) - 0.5 * std(residuals)

    where a * w + b is the linear trend fitted over weekly Gini values.
    """
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    weeks = np.asarray(week_nums, dtype=np.int64)

    weekly_gini: dict[int, float] = {}
    ordered_weeks = sorted(int(w) for w in np.unique(weeks))
    for w in ordered_weeks:
        mask = weeks == w
        if len(np.unique(y_t[mask])) < 2:
            continue
        auc_w = float(roc_auc_score(y_t[mask], y_p[mask]))
        weekly_gini[w] = 2.0 * auc_w - 1.0

    if not weekly_gini:
        return StabilityMetrics(
            mean_weekly_gini=0.0,
            slope=0.0,
            residual_std=0.0,
            stability_score=0.0,
            weekly_gini={},
        )

    w_arr = np.array(list(weekly_gini.keys()), dtype=np.float64)
    g_arr = np.array(list(weekly_gini.values()), dtype=np.float64)
    mean_g = float(np.mean(g_arr))

    if len(w_arr) >= 2:
        w_shifted = w_arr - w_arr[0]
        slope, intercept = np.polyfit(w_shifted, g_arr, 1)
        residuals = g_arr - (slope * w_shifted + intercept)
        resid_std = float(np.std(residuals, ddof=0))
        slope_f = float(slope)
    else:
        slope_f = 0.0
        resid_std = 0.0

    stability = mean_g + 88.0 * min(0.0, slope_f) - 0.5 * resid_std
    return StabilityMetrics(
        mean_weekly_gini=mean_g,
        slope=slope_f,
        residual_std=resid_std,
        stability_score=float(stability),
        weekly_gini=weekly_gini,
    )


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 300,
    seed: int = 42,
    alpha: float = 0.05,
) -> BootstrapCI:
    """Compute non-parametric bootstrap confidence interval for a binary metric."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    n = len(y_t)
    point = float(metric_fn(y_t, y_p))

    rng = np.random.default_rng(seed)
    samples: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_t[idx])) < 2:
            continue
        samples.append(float(metric_fn(y_t[idx], y_p[idx])))

    if not samples:
        return BootstrapCI(estimate=point, ci_low=point, ci_high=point)

    low = float(np.quantile(samples, alpha / 2.0))
    high = float(np.quantile(samples, 1.0 - alpha / 2.0))
    return BootstrapCI(estimate=point, ci_low=low, ci_high=high)
