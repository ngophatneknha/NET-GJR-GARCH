"""Statistical evaluation metrics, Diebold-Mariano tests, MCS, and VaR/interval backtests."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats


def qlike_loss(var_forecast: np.ndarray, var_proxy: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Patton (2011) QLIKE loss: y / h - log(y / h) - 1. Robust to noisy variance proxies."""
    h = np.maximum(np.asarray(var_forecast, dtype=float), eps)
    y = np.maximum(np.asarray(var_proxy, dtype=float), eps)
    ratio = y / h
    return ratio - np.log(ratio) - 1.0


def mse_var_loss(var_forecast: np.ndarray, var_proxy: np.ndarray) -> np.ndarray:
    """Squared error on variance (scaled by 1e6 for readability when summarized)."""
    return (np.asarray(var_forecast, dtype=float) - np.asarray(var_proxy, dtype=float)) ** 2


def mae_vol_loss(var_forecast: np.ndarray, var_proxy: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Absolute error on volatility (standard deviation): |sqrt(h) - sqrt(y)|."""
    h = np.maximum(np.asarray(var_forecast, dtype=float), eps)
    y = np.maximum(np.asarray(var_proxy, dtype=float), eps)
    return np.abs(np.sqrt(h) - np.sqrt(y))


def diebold_mariano_test(
    loss_model: np.ndarray,
    loss_bench: np.ndarray,
    horizon: int = 1,
) -> Tuple[float, float]:
    """Two-sided Diebold-Mariano test with Newey-West HAC variance and Harvey-Leybourne-Newbold correction.

    Negative DM statistic means `loss_model < loss_bench` (model beats benchmark).
    """
    d = np.asarray(loss_model, dtype=float) - np.asarray(loss_bench, dtype=float)
    n = len(d)
    if n < 10:
        return np.nan, np.nan
    d_mean = float(np.mean(d))
    d_centered = d - d_mean

    # Bandwidth: at least horizon-1 and standard Bartlett lag n^(1/3)
    max_lag = max(horizon - 1, int(np.floor(n ** (1.0 / 3.0))))
    gamma0 = float(np.dot(d_centered, d_centered) / n)
    long_run_var = gamma0
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        cov = float(np.dot(d_centered[lag:], d_centered[:-lag]) / n)
        long_run_var += 2.0 * weight * cov

    if long_run_var <= 1e-18:
        return 0.0, 1.0

    dm = d_mean / np.sqrt(long_run_var / n)
    # Harvey, Leybourne & Newbold (1997) finite-sample adjustment
    adj_num = n + 1.0 - 2.0 * horizon + (horizon * (horizon - 1.0)) / n
    if adj_num > 0:
        dm = dm * np.sqrt(adj_num / n)
    pval = float(2.0 * (1.0 - stats.t.cdf(abs(dm), df=n - 1)))
    return float(dm), pval


def model_confidence_set(
    loss_dict: Dict[str, np.ndarray],
    alpha: float = 0.10,
    n_boot: int = 500,
    block_len: int = 10,
    seed: int = 42,
) -> Dict[str, float]:
    """Hansen, Lunde & Nason (2011) Model Confidence Set (MCS) p-values using stationary/block bootstrap.

    Returns a dict {model_name: mcs_p_value}. Models with mcs_p_value >= alpha belong to the superior set.
    """
    names = list(loss_dict.keys())
    L = np.column_stack([np.asarray(loss_dict[k], dtype=float) for k in names])
    n, m = L.shape
    rng = np.random.default_rng(seed)

    # Pre-draw circular block bootstrap indices
    n_blocks = n // block_len + 1
    boot_idx = np.empty((n_boot, n), dtype=int)
    for b in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([(s + np.arange(block_len)) % n for s in starts])[:n]
        boot_idx[b] = idx

    alive = list(range(m))
    pvals = np.ones(m, dtype=float)
    running_max_p = 0.0

    while len(alive) > 1:
        sub = L[:, alive]
        k = len(alive)
        mean_i = sub.mean(axis=0)
        mean_all = mean_i.mean()
        d_bar = mean_i - mean_all  # (k,)

        # Bootstrap distribution of d_bar
        boot_d = np.empty((n_boot, k), dtype=float)
        for b in range(n_boot):
            b_sub = sub[boot_idx[b]]
            bm = b_sub.mean(axis=0)
            boot_d[b] = (bm - bm.mean()) - d_bar

        se = boot_d.std(axis=0, ddof=1)
        se = np.where(se < 1e-12, 1e-12, se)
        t_stats = d_bar / se
        t_max = float(np.max(t_stats))

        boot_t_max = np.max(boot_d / se[None, :], axis=1)
        p_step = float(np.mean(boot_t_max >= t_max))
        running_max_p = max(running_max_p, p_step)

        worst_pos = int(np.argmax(t_stats))
        worst_idx = alive[worst_pos]
        pvals[worst_idx] = running_max_p
        alive.pop(worst_pos)

    pvals[alive[0]] = 1.0
    return {names[i]: float(pvals[i]) for i in range(m)}


def winkler_interval_score(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Winkler (1972) / Gneiting & Raftery (2007) interval score (lower is better)."""
    y = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    width = hi - lo
    below = np.maximum(lo - y, 0.0)
    above = np.maximum(y - hi, 0.0)
    return width + (2.0 / alpha) * (below + above)


def pinball_loss(y_true: np.ndarray, q_pred: np.ndarray, tau: float) -> np.ndarray:
    """Quantile / Pinball loss at quantile level tau in (0, 1)."""
    diff = np.asarray(y_true, dtype=float) - np.asarray(q_pred, dtype=float)
    return np.maximum(tau * diff, (tau - 1.0) * diff)


def kupiec_pof_test(violations: np.ndarray, alpha: float) -> Tuple[float, float]:
    """Kupiec (1995) Proportion of Failures (unconditional coverage) likelihood-ratio test."""
    v = np.asarray(violations, dtype=int)
    n = len(v)
    x = int(v.sum())
    if n == 0:
        return np.nan, np.nan
    p_hat = np.clip(x / n, 1e-12, 1.0 - 1e-12)
    ll_null = (n - x) * np.log(1.0 - alpha) + x * np.log(alpha)
    ll_alt = (n - x) * np.log(1.0 - p_hat) + x * np.log(p_hat)
    lr = max(0.0, -2.0 * (ll_null - ll_alt))
    pval = float(1.0 - stats.chi2.cdf(lr, df=1))
    return float(lr), pval


def christoffersen_cc_test(violations: np.ndarray, alpha: float) -> Tuple[float, float]:
    """Christoffersen (1998) Conditional Coverage (unconditional + independence) LR test."""
    v = np.asarray(violations, dtype=int)
    lr_uc, _ = kupiec_pof_test(v, alpha)
    if len(v) < 5:
        return np.nan, np.nan

    n00 = int(np.sum((v[:-1] == 0) & (v[1:] == 0)))
    n01 = int(np.sum((v[:-1] == 0) & (v[1:] == 1)))
    n10 = int(np.sum((v[:-1] == 1) & (v[1:] == 0)))
    n11 = int(np.sum((v[:-1] == 1) & (v[1:] == 1)))

    pi0 = (n01 / (n00 + n01)) if (n00 + n01) > 0 else 0.0
    pi1 = (n11 / (n10 + n11)) if (n10 + n11) > 0 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)

    def _ll(n0: int, n1: int, p: float) -> float:
        p = np.clip(p, 1e-12, 1.0 - 1e-12)
        return n0 * np.log(1.0 - p) + n1 * np.log(p)

    ll_ind = _ll(n00 + n10, n01 + n11, pi)
    ll_dep = _ll(n00, n01, pi0) + _ll(n10, n11, pi1)
    lr_ind = max(0.0, -2.0 * (ll_ind - ll_dep))
    lr_cc = lr_uc + lr_ind
    pval = float(1.0 - stats.chi2.cdf(lr_cc, df=2))
    return float(lr_cc), pval
