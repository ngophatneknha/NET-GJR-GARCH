"""Econometric baselines, tuned ML baselines, and proposed NET-GJR-GARCH models.

Proposed Model Family (NET-GJR-GARCH):
  Modified variance equation with asymmetric cross-market spillover:
      h_{i,t} = omega_i + (alpha_i + gamma_i * I_{r_{i,t-1}<0}) * r_{i,t-1}^2
                + [beta_i + (delta_i^+ + delta_i^- * g_{i,t-1}) * M_{i,t-1}] * h_{i,t-1}
  where:
    - M_{i,t-1} = mean_{j != i}( r_{j,t-1}^2 / h_{j,t-1} ) is the cross-market standardized volatility shock
    - g_{i,t-1} in [0, 1] is the spillover activation gate:
        * NET-GJR-Sym  (ablation): g_{i,t-1} = 0  (symmetric spillover only)
        * NET-GJR-Hard (econometric): g_{i,t-1} = I(R_{net,t-1} < 0)  (hard downside market switch)
        * NET-GJR-ML   (hybrid ML-econometrics): g_{i,t-1} = p_{i,t-1} in [0, 1], a causal regularized
          logistic probability predicting whether univariate GJR-GARCH underestimates volatility risk
          from cross-market breadth, spreads, and multi-scale volatility state.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from arch import arch_model
from scipy.optimize import minimize
from scipy.special import gammaln
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeRegressor


def fit_garch_family_multi(
    returns: np.ndarray,
    start_idx: int,
    step: int,
    horizons: Tuple[int, ...] = (1, 5, 21),
    vol_type: str = "GARCH",
    o: int = 0,
    dist: str = "t",
) -> Dict[int, np.ndarray]:
    """Walk-forward estimation of GARCH(1,1)-t, GJR-GARCH(1,1)-t (o=1), or EGARCH(1,1)-t.

    Handles rare NaN returns (WTI on 2020-04-20/21) cleanly: excluded from arch fit and
    treated as zero-innovation pass-through in the variance recursion.
    """
    n = len(returns)
    h_out = {h: np.full(n, np.nan, dtype=float) for h in horizons}
    r_pct_raw = returns * 100.0
    r_pct_safe = np.where(np.isfinite(r_pct_raw), r_pct_raw, 0.0)

    for s in range(start_idx, n, step):
        end = min(s + step, n)
        tr = r_pct_raw[:s]
        tr_clean = tr[np.isfinite(tr)]
        try:
            am = arch_model(tr_clean, vol=vol_type, p=1, o=o, q=1, dist=dist, mean="Constant")
            res = am.fit(disp="off", show_warning=False)
            params = res.params
            mu = float(params.get("mu", 0.0))

            if vol_type == "EGARCH":
                om = float(params["omega"])
                al = float(params["alpha[1]"])
                ga = float(params.get("gamma[1]", 0.0))
                be = float(params["beta[1]"])
                log_h = float(np.log(max(res.conditional_volatility[-1] ** 2, 1e-8)))
                ez = np.sqrt(2.0 / np.pi)
                if np.isfinite(r_pct_raw[s - 1]):
                    eps_prev = r_pct_raw[s - 1] - mu
                    z_prev = np.clip(eps_prev / np.sqrt(np.exp(log_h)), -15.0, 15.0)
                    log_h = np.clip(om + al * (abs(z_prev) - ez) + ga * z_prev + be * log_h, -15.0, 15.0)
                for t in range(s, end):
                    h_now = float(np.exp(log_h)) / 1e4
                    h_out[1][t] = h_now
                    for h in horizons:
                        if h == 1:
                            continue
                        lh = log_h
                        acc = np.exp(lh)
                        for _ in range(1, h):
                            lh = np.clip(om + be * lh, -15.0, 15.0)
                            acc += np.exp(lh)
                        h_out[h][t] = float(acc / h) / 1e4
                    if np.isfinite(r_pct_raw[t]):
                        eps_cur = r_pct_raw[t] - mu
                        z_cur = np.clip(eps_cur / np.sqrt(np.exp(log_h)), -15.0, 15.0)
                        log_h = np.clip(om + al * (abs(z_cur) - ez) + ga * z_cur + be * log_h, -15.0, 15.0)
            else:
                om = float(params["omega"])
                al = float(params["alpha[1]"])
                ga = float(params.get("gamma[1]", 0.0)) if o > 0 else 0.0
                be = float(params["beta[1]"])
                hv = float(res.conditional_volatility[-1] ** 2)
                if np.isfinite(r_pct_raw[s - 1]):
                    eps_prev = r_pct_raw[s - 1] - mu
                    hv = max(om + (al + ga * (eps_prev < 0.0)) * (eps_prev ** 2) + be * hv, 1e-8)
                persist = min(al + 0.5 * ga + be, 0.995)
                for t in range(s, end):
                    h_out[1][t] = hv / 1e4
                    for h in horizons:
                        if h == 1:
                            continue
                        hk = hv
                        acc = hk
                        for _ in range(1, h):
                            hk = max(om + persist * hk, 1e-8)
                            acc += hk
                        h_out[h][t] = float(acc / h) / 1e4
                    if np.isfinite(r_pct_raw[t]):
                        eps_cur = r_pct_raw[t] - mu
                        hv = max(om + (al + ga * (eps_cur < 0.0)) * (eps_cur ** 2) + be * hv, 1e-8)
        except Exception:
            fallback = float(np.nanvar(returns[max(0, s - 250):s]))
            for h in horizons:
                h_out[h][s:end] = fallback

    return h_out


def fit_ewma_series(returns: np.ndarray, lam: float = 0.94, init_window: int = 250) -> np.ndarray:
    """Strictly causal RiskMetrics EWMA variance forecast h_t using returns up to t-1."""
    n = len(returns)
    out = np.full(n, np.nan, dtype=float)
    sig = float(np.nanvar(returns[:init_window]))
    for t in range(init_window, n):
        out[t] = sig
        if np.isfinite(returns[t]):
            sig = lam * sig + (1.0 - lam) * (returns[t] ** 2)
    return out


def fit_rolling_var_series(returns: np.ndarray, window: int = 250) -> np.ndarray:
    """Strictly causal rolling variance forecast h_t using returns[t-window : t]."""
    return pd.Series(returns).pow(2).rolling(window, min_periods=120).mean().shift(1).to_numpy()


class QLIKELogLinearModel:
    """L2-regularized log-variance model minimizing exact QLIKE loss (for HAR-QLIKE & ML-Ridge-Vol)."""

    def __init__(self, l2: float = 0.2, clip_f: float = 6.0, u_cap: float = 80.0):
        self.l2 = float(l2)
        self.clip_f = float(clip_f)
        self.u_cap = float(u_cap)
        self.scale_: float = 1.0
        self.mu_: Optional[np.ndarray] = None
        self.sd_: Optional[np.ndarray] = None
        self.w_: Optional[np.ndarray] = None
        self.b_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "QLIKELogLinearModel":
        X = np.asarray(X, dtype=float)
        y = np.maximum(np.asarray(y, dtype=float), 1e-10)
        self.scale_ = float(np.median(y))
        u = np.clip(y / self.scale_, 1e-5, self.u_cap)

        self.mu_ = np.mean(X, axis=0)
        self.sd_ = np.std(X, axis=0)
        self.sd_ = np.where(self.sd_ < 1e-8, 1.0, self.sd_)
        Xs = np.clip((X - self.mu_) / self.sd_, -6.0, 6.0)
        n, p = Xs.shape

        def obj_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            w = theta[:p]
            b = theta[p]
            f = np.clip(Xs @ w + b, -8.0, 8.0)
            u_exp = u * np.exp(-f)
            loss = float(np.mean(u_exp + f) + 0.5 * self.l2 * np.dot(w, w))
            dldf = (1.0 - u_exp) / n
            grad_w = Xs.T @ dldf + self.l2 * w
            grad_b = float(np.sum(dldf))
            return loss, np.concatenate([grad_w, [grad_b]])

        theta0 = np.zeros(p + 1, dtype=float)
        res = minimize(obj_and_grad, theta0, jac=True, method="L-BFGS-B")
        self.w_ = res.x[:p]
        self.b_ = float(res.x[p])
        return self

    def predict_var(self, X: np.ndarray) -> np.ndarray:
        Xs = np.clip((np.asarray(X, dtype=float) - self.mu_) / self.sd_, -6.0, 6.0)
        f = np.clip(Xs @ self.w_ + self.b_, -self.clip_f, self.clip_f)
        return self.scale_ * np.exp(f)


def select_l2_direct_qlike(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    l2_grid: Tuple[float, ...] = (0.005, 0.02, 0.1, 0.5, 2.0),
    val_frac: float = 0.25,
) -> float:
    """Strictly causal chronological split inside training window to tune L2 fairly."""
    n = len(y_tr)
    split = int(n * (1.0 - val_frac))
    if split < 250 or (n - split) < 80:
        return 0.1
    X_sub, y_sub = X_tr[:split], y_tr[:split]
    X_val, y_val = X_tr[split:], y_tr[split:]
    best_l2, best_loss = 0.1, np.inf
    for l2 in l2_grid:
        mdl = QLIKELogLinearModel(l2=l2).fit(X_sub, y_sub)
        h_val = np.maximum(mdl.predict_var(X_val), 1e-10)
        y_v = np.maximum(y_val, 1e-10)
        loss = float(np.mean(y_v / h_val - np.log(y_v / h_val) - 1.0))
        if loss < best_loss:
            best_loss = loss
            best_l2 = l2
    return best_l2


class QLIKEBoostedDirectModel:
    """Shallow Newton-step Gradient Boosting minimizing exact QLIKE loss on log-variance."""

    def __init__(
        self,
        n_estimators: int = 35,
        learning_rate: float = 0.08,
        max_depth: int = 2,
        min_samples_leaf: int = 40,
        l2_leaf: float = 10.0,
        clip_f: float = 6.0,
        u_cap: float = 80.0,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2_leaf = l2_leaf
        self.clip_f = clip_f
        self.u_cap = u_cap
        self.random_state = random_state
        self.scale_: float = 1.0
        self.init_f_: float = 0.0
        self.trees_: List[Tuple[DecisionTreeRegressor, Dict[int, float]]] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "QLIKEBoostedDirectModel":
        X = np.asarray(X, dtype=float)
        y = np.maximum(np.asarray(y, dtype=float), 1e-10)
        self.scale_ = float(np.median(y))
        u = np.clip(y / self.scale_, 1e-5, self.u_cap)
        self.init_f_ = float(np.clip(np.log(np.mean(u)), -2.0, 2.0))
        f = np.full(len(u), self.init_f_, dtype=float)
        self.trees_ = []

        for m in range(self.n_estimators):
            u_exp = u * np.exp(-np.clip(f, -6.0, 6.0))
            grad = 1.0 - u_exp
            hess = np.maximum(u_exp, 1e-4)
            target = -grad / (hess + 1.0)
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                random_state=self.random_state + m,
            )
            tree.fit(X, target, sample_weight=hess)
            leaves = tree.apply(X)
            leaf_vals: Dict[int, float] = {}
            for lid in np.unique(leaves):
                idx = leaves == lid
                step_val = -np.sum(grad[idx]) / (np.sum(hess[idx]) + self.l2_leaf)
                leaf_vals[int(lid)] = float(np.clip(step_val, -1.5, 1.5))
            upd = np.array([leaf_vals[int(lid)] for lid in leaves], dtype=float)
            f = np.clip(f + self.learning_rate * upd, -self.clip_f, self.clip_f)
            self.trees_.append((tree, leaf_vals))
        return self

    def predict_var(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        f = np.full(len(X), self.init_f_, dtype=float)
        for tree, leaf_vals in self.trees_:
            leaves = tree.apply(X)
            upd = np.array([leaf_vals.get(int(lid), 0.0) for lid in leaves], dtype=float)
            f = f + self.learning_rate * upd
        return self.scale_ * np.exp(np.clip(f, -self.clip_f, self.clip_f))


def fit_ml_stress_gate(
    X_state: np.ndarray,
    r_target: np.ndarray,
    h_base: np.ndarray,
    start_idx: int,
    step: int,
) -> np.ndarray:
    """Strictly causal ML gate p_{t} in [0, 1] predicting whether univariate GJR-GARCH
    underestimates risk (r_t^2 > 1.5 * h_base_t) using lagged cross-market & regime state.
    """
    n = len(r_target)
    p_gate = np.full(n, 0.5, dtype=float)
    y_stress = (r_target ** 2 > 1.5 * np.maximum(h_base, 1e-10)).astype(float)
    valid_row = np.isfinite(X_state).all(axis=1) & np.isfinite(r_target) & np.isfinite(h_base)

    fit_start = start_idx + 250
    for s in range(fit_start, n, step):
        end = min(s + step, n)
        tr_mask = valid_row[:s]
        if tr_mask.sum() < 200 or y_stress[:s][tr_mask].mean() < 0.02:
            continue
        X_tr = X_state[:s][tr_mask]
        y_tr = y_stress[:s][tr_mask].astype(int)
        mu = X_tr.mean(axis=0)
        sd = np.where(X_tr.std(axis=0) < 1e-8, 1.0, X_tr.std(axis=0))
        Xs_tr = np.clip((X_tr - mu) / sd, -6.0, 6.0)
        clf = LogisticRegression(C=0.2, class_weight="balanced", max_iter=500).fit(Xs_tr, y_tr)

        X_te = X_state[s:end]
        ok = np.isfinite(X_te).all(axis=1)
        if ok.any():
            Xs_te = np.clip((X_te[ok] - mu) / sd, -6.0, 6.0)
            p_seg = np.full(end - s, 0.5, dtype=float)
            p_seg[ok] = clf.predict_proba(Xs_te)[:, 1]
            p_gate[s:end] = p_seg
    return p_gate


def fit_net_gjr_garch_multi(
    r: np.ndarray,
    peer_z2: np.ndarray,
    gate_series: np.ndarray,
    start_idx: int,
    step: int,
    horizons: Tuple[int, ...] = (1, 5, 21),
    use_asym_spillover: bool = True,
) -> Tuple[Dict[int, np.ndarray], np.ndarray]:
    """Unified NET-GJR-GARCH estimator supporting Sym (g=0), Hard (g=I_{R_net<0}), and ML-Gate (g=p_t).

    Equation:
        h_{i,t} = omega + (alpha + gamma * I_{r_{i,t-1}<0}) * r_{i,t-1}^2
                  + [beta + (delta_pos + delta_neg * g_{i,t-1}) * M_{i,t-1}] * h_{i,t-1}
    Handles rare NaN returns cleanly (excluded from Student-t likelihood and pass-through in recursion).
    """
    T = len(r)
    h_out = {h: np.full(T, np.nan, dtype=float) for h in horizons}
    r_ok = np.isfinite(r)
    r_safe = np.where(r_ok, r, 0.0)
    r2 = r_safe ** 2
    neg = (r_safe < 0.0).astype(float)
    # Equal-weighted cross-market standardized shock (ignoring any NaN peer on 2020-04-20/21)
    m_all = np.nanmean(peer_z2, axis=1)
    g_all = np.where(np.isfinite(gate_series), gate_series, 0.5)

    def run_rec(om: float, al: float, ga: float, be: float, dp: float, dn: float,
                r2_l: List[float], ok_l: List[bool], neg_l: List[float],
                m_l: List[float], g_l: List[float], h0: float) -> np.ndarray:
        m = len(r2_l)
        h = [0.0] * m
        h[0] = h0
        hv = h0
        for t in range(1, m):
            if ok_l[t - 1]:
                hv = (
                    om
                    + (al + ga * neg_l[t - 1]) * r2_l[t - 1]
                    + (be + (dp + dn * g_l[t - 1]) * m_l[t - 1]) * hv
                )
            else:
                # Pass-through on missing WTI negative-price day using only peer spillover
                hv = om + (be + (dp + dn * g_l[t - 1]) * m_l[t - 1]) * hv
            h[t] = hv
        return np.array(h, dtype=float)

    def unpack(raw: np.ndarray) -> Tuple[float, float, float, float, float, float, float]:
        om = float(np.exp(np.clip(raw[0], -15.0, 5.0)) * 1e-5)
        if use_asym_spillover:
            ex = np.exp(np.clip(raw[1:6], -10.0, 10.0))
            tot = 1.0 + float(np.sum(ex))
            al, ga_h, be, dp, dn_h = (ex / tot).tolist()
            ga = 2.0 * ga_h
            dn = 2.0 * dn_h
            nu = float(2.5 + np.exp(np.clip(raw[6], -4.0, 4.0)))
        else:
            ex = np.exp(np.clip(raw[1:5], -10.0, 10.0))
            tot = 1.0 + float(np.sum(ex))
            al, ga_h, be, dp = (ex / tot).tolist()
            ga = 2.0 * ga_h
            dn = 0.0
            nu = float(2.5 + np.exp(np.clip(raw[5], -4.0, 4.0)))
        return om, al, ga, be, dp, dn, nu

    def loss_fn(raw: np.ndarray, r2_s: np.ndarray, ok_mask: np.ndarray,
                r2_l: List[float], ok_l: List[bool], neg_l: List[float],
                m_l: List[float], g_l: List[float], h0: float) -> float:
        om, al, ga, be, dp, dn, nu = unpack(raw)
        h = run_rec(om, al, ga, be, dp, dn, r2_l, ok_l, neg_l, m_l, g_l, h0)
        if np.any(h <= 1e-12):
            return 1e9
        h_v = h[ok_mask]
        r2_v = r2_s[ok_mask]
        c_nu = gammaln(0.5 * (nu + 1.0)) - gammaln(0.5 * nu) - 0.5 * np.log(np.pi * (nu - 2.0))
        ll = c_nu - 0.5 * np.log(h_v) - 0.5 * (nu + 1.0) * np.log1p(r2_v / ((nu - 2.0) * h_v))
        return float(-np.mean(ll))

    fit_start = start_idx + 250
    prev_raw = (
        np.array([-0.5, -2.8, -3.2, 1.8, -3.5, -2.8, 1.5], dtype=float)
        if use_asym_spillover
        else np.array([-0.5, -2.8, -3.2, 1.8, -3.2, 1.5], dtype=float)
    )
    param_hist: List[Tuple[float, ...]] = []

    for s in range(fit_start, T, step):
        end = min(s + step, T)
        valid = np.isfinite(m_all[:s])
        idx0 = int(np.argmax(valid))

        m_tr = np.where(np.isfinite(m_all[idx0:s]), m_all[idx0:s], 1.0)
        m_full = np.where(np.isfinite(m_all[idx0:end]), m_all[idx0:end], 1.0)
        g_tr = g_all[idx0:s]
        g_full = g_all[idx0:end]

        r2_tr = r2[idx0:s]
        ok_tr = r_ok[idx0:s]
        h0 = float(np.nanvar(r[max(0, idx0 - 250):idx0 + 1]))

        res = minimize(
            loss_fn,
            prev_raw,
            args=(
                r2_tr,
                ok_tr,
                r2_tr.tolist(),
                ok_tr.tolist(),
                neg[idx0:s].tolist(),
                m_tr.tolist(),
                g_tr.tolist(),
                h0,
            ),
            method="Nelder-Mead",
            options={"maxiter": 260, "xatol": 1e-3, "fatol": 1e-4},
        )
        prev_raw = res.x
        om, al, ga, be, dp, dn, nu = unpack(prev_raw)
        param_hist.append((om, al, ga, be, dp, dn, nu))

        h_full = run_rec(
            om, al, ga, be, dp, dn,
            r2[idx0:end].tolist(),
            r_ok[idx0:end].tolist(),
            neg[idx0:end].tolist(),
            m_full.tolist(),
            g_full.tolist(),
            h0,
        )
        h_seg = h_full[s - idx0:]
        h_out[1][s:end] = h_seg

        g_mean = float(np.mean(g_tr))
        persist = min(al + 0.5 * ga + be + dp + dn * g_mean, 0.995)
        for h in horizons:
            if h == 1:
                continue
            for k, t in enumerate(range(s, end)):
                hk = h_seg[k]
                acc = hk
                for _ in range(1, h):
                    hk = om + persist * hk
                    acc += hk
                h_out[h][t] = acc / h

    return h_out, np.array(param_hist, dtype=float)
