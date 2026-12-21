"""Econometric baselines (1986-2015), modern ML/DL baselines (2018-2023), and proposed NET-GJR-GARCH family.

Proposed Parsimonious Equation (NET-GJR-D — adds only ONE parameter delta^- over GJR-GARCH):
    h_{i,t} = omega_i + (alpha_i + gamma_i * I_{r_{i,t-1}<0}) * r_{i,t-1}^2
              + [beta_i + delta_i^- * I(R_{net,t-1} < 0) * M_{i,t-1}] * h_{i,t-1}

General Asymmetric Form (NET-GJR-Full — estimates both delta^+ and delta^- to verify downside dominance):
    h_{i,t} = omega_i + (alpha_i + gamma_i * I_{r_{i,t-1}<0}) * r_{i,t-1}^2
              + [beta_i + (delta_i^+ + delta_i^- * I(R_{net,t-1} < 0)) * M_{i,t-1}] * h_{i,t-1}
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from arch import arch_model
from scipy.optimize import minimize
from scipy.special import gammaln


def fit_garch_family_multi(
    returns: np.ndarray,
    start_idx: int,
    step: int,
    horizons: Tuple[int, ...] = (1, 5, 21),
    vol_type: str = "GARCH",
    o: int = 0,
    dist: str = "t",
) -> Dict[int, np.ndarray]:
    """Walk-forward estimation of GARCH(1,1)-t, GJR-GARCH(1,1)-t (o=1), or EGARCH(1,1)-t."""
    n = len(returns)
    h_out = {h: np.full(n, np.nan, dtype=float) for h in horizons}
    r_pct_raw = returns * 100.0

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
    """Strictly causal RiskMetrics (1996) EWMA variance forecast h_t using returns up to t-1."""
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
    """L2-regularized log-variance model minimizing exact QLIKE loss (HAR-QLIKE 2009 & SHAR 2015)."""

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

        res = minimize(obj_and_grad, np.zeros(p + 1, dtype=float), jac=True, method="L-BFGS-B")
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
    l2_grid: Tuple[float, ...] = (0.01, 0.05, 0.2, 1.0, 5.0),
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


def fit_predict_xgb_qlike(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    """Christensen, Siggaard & Veliyev (2023) style XGBoost with exact QLIKE custom objective."""
    scale = float(np.median(np.maximum(y_tr, 1e-10)))
    u = np.clip(np.maximum(y_tr, 1e-10) / scale, 1e-5, 80.0)
    dtrain = xgb.DMatrix(X_tr, label=u)
    dtest = xgb.DMatrix(X_te)

    def qlike_obj(preds: np.ndarray, dmat: xgb.DMatrix) -> Tuple[np.ndarray, np.ndarray]:
        y_u = dmat.get_label()
        f = np.clip(preds, -6.0, 6.0)
        u_exp = y_u * np.exp(-f)
        return 1.0 - u_exp, np.maximum(u_exp, 1e-4)

    params = {
        "max_depth": 2,
        "eta": 0.06,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "lambda": 10.0,
        "min_child_weight": 30.0,
        "seed": 42,
        "nthread": 4,
        "base_score": float(np.clip(np.log(np.mean(u)), -2.0, 2.0)),
    }
    bst = xgb.train(params, dtrain, num_boost_round=45, obj=qlike_obj, verbose_eval=False)
    f_te = np.clip(bst.predict(dtest), -6.0, 6.0)
    return scale * np.exp(f_te)


def fit_predict_garch_nn_qlike(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    """Kim & Won (2018) / Bucci (2020) style Neural Hybrid (PyTorch MLP minimizing exact QLIKE)."""
    scale = float(np.median(np.maximum(y_tr, 1e-10)))
    u = np.clip(np.maximum(y_tr, 1e-10) / scale, 1e-5, 80.0)
    mu = X_tr.mean(0)
    sd = np.where(X_tr.std(0) < 1e-8, 1.0, X_tr.std(0))
    Xs_tr = np.clip((X_tr - mu) / sd, -6.0, 6.0)
    Xs_te = np.clip((X_te - mu) / sd, -6.0, 6.0)

    torch.manual_seed(42)
    p = Xs_tr.shape[1]
    net = nn.Sequential(nn.Linear(p, 16), nn.SiLU(), nn.Dropout(0.1), nn.Linear(16, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.02, weight_decay=0.05)
    xt = torch.tensor(Xs_tr, dtype=torch.float32)
    ut = torch.tensor(u, dtype=torch.float32)
    net.train()
    for _ in range(45):
        opt.zero_grad()
        f = torch.clamp(net(xt).squeeze(-1), -6.0, 6.0)
        loss = torch.mean(ut * torch.exp(-f) + f)
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        f_te = torch.clamp(net(torch.tensor(Xs_te, dtype=torch.float32)).squeeze(-1), -6.0, 6.0).numpy()
    return scale * np.exp(f_te)


def fit_net_gjr_garch_multi(
    r: np.ndarray,
    peer_z2: np.ndarray,
    gate_series: np.ndarray,
    start_idx: int,
    step: int,
    horizons: Tuple[int, ...] = (1, 5, 21),
    mode: str = "downside_only",
) -> Tuple[Dict[int, np.ndarray], np.ndarray]:
    """Unified NET-GJR-GARCH estimator:
      - mode="sym"          : symmetric spillover only (delta^- = 0)
      - mode="full"         : estimates both delta^+ and delta^- (verifies downside dominance)
      - mode="downside_only": parsimonious NET-GJR-D (sets delta^+ = 0, adds only 1 param delta^-)
    """
    T = len(r)
    h_out = {h: np.full(T, np.nan, dtype=float) for h in horizons}
    r_ok = np.isfinite(r)
    r_safe = np.where(r_ok, r, 0.0)
    r2 = r_safe ** 2
    neg = (r_safe < 0.0).astype(float)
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
            spill = (dp + dn * g_l[t - 1]) * m_l[t - 1]
            if ok_l[t - 1]:
                hv = om + (al + ga * neg_l[t - 1]) * r2_l[t - 1] + (be + spill) * hv
            else:
                hv = om + (be + spill) * hv
            h[t] = hv
        return np.array(h, dtype=float)

    def unpack(raw: np.ndarray) -> Tuple[float, float, float, float, float, float, float]:
        om = float(np.exp(np.clip(raw[0], -15.0, 5.0)) * 1e-5)
        if mode == "full":
            ex = np.exp(np.clip(raw[1:6], -10.0, 10.0))
            tot = 1.0 + float(np.sum(ex))
            al, ga_h, be, dp, dn_h = (ex / tot).tolist()
            return om, al, 2.0 * ga_h, be, dp, 2.0 * dn_h, float(2.5 + np.exp(np.clip(raw[6], -4.0, 4.0)))
        if mode == "downside_only":
            ex = np.exp(np.clip(raw[1:5], -10.0, 10.0))
            tot = 1.0 + float(np.sum(ex))
            al, ga_h, be, dn_h = (ex / tot).tolist()
            return om, al, 2.0 * ga_h, be, 0.0, 2.0 * dn_h, float(2.5 + np.exp(np.clip(raw[5], -4.0, 4.0)))
        # mode == "sym"
        ex = np.exp(np.clip(raw[1:5], -10.0, 10.0))
        tot = 1.0 + float(np.sum(ex))
        al, ga_h, be, dp = (ex / tot).tolist()
        return om, al, 2.0 * ga_h, be, dp, 0.0, float(2.5 + np.exp(np.clip(raw[5], -4.0, 4.0)))

    def loss_fn(raw: np.ndarray, r2_s: np.ndarray, ok_mask: np.ndarray,
                r2_l: List[float], ok_l: List[bool], neg_l: List[float],
                m_l: List[float], g_l: List[float], h0: float) -> float:
        om, al, ga, be, dp, dn, nu = unpack(raw)
        h = run_rec(om, al, ga, be, dp, dn, r2_l, ok_l, neg_l, m_l, g_l, h0)
        if np.any(h <= 1e-12):
            return 1e9
        h_v, r2_v = h[ok_mask], r2_s[ok_mask]
        c_nu = gammaln(0.5 * (nu + 1.0)) - gammaln(0.5 * nu) - 0.5 * np.log(np.pi * (nu - 2.0))
        ll = c_nu - 0.5 * np.log(h_v) - 0.5 * (nu + 1.0) * np.log1p(r2_v / ((nu - 2.0) * h_v))
        return float(-np.mean(ll))

    fit_start = start_idx + 250
    prev_raw = (
        np.array([-0.5, -2.8, -3.2, 1.8, -3.5, -2.8, 1.5], dtype=float)
        if mode == "full"
        else np.array([-0.5, -2.8, -3.2, 1.8, -2.8, 1.5], dtype=float)
    )
    param_hist: List[Tuple[float, ...]] = []

    for s in range(fit_start, T, step):
        end = min(s + step, T)
        idx0 = int(np.argmax(np.isfinite(m_all[:s])))
        m_full = np.where(np.isfinite(m_all[idx0:end]), m_all[idx0:end], 1.0)
        g_full = g_all[idx0:end]
        r2_tr, ok_tr = r2[idx0:s], r_ok[idx0:s]
        h0 = float(np.nanvar(r[max(0, idx0 - 250):idx0 + 1]))

        res = minimize(
            loss_fn,
            prev_raw,
            args=(r2_tr, ok_tr, r2_tr.tolist(), ok_tr.tolist(), neg[idx0:s].tolist(),
                  m_full[:s - idx0].tolist(), g_full[:s - idx0].tolist(), h0),
            method="Nelder-Mead",
            options={"maxiter": 260, "xatol": 1e-3, "fatol": 1e-4},
        )
        prev_raw = res.x
        om, al, ga, be, dp, dn, nu = unpack(prev_raw)
        param_hist.append((om, al, ga, be, dp, dn, nu))

        h_full = run_rec(
            om, al, ga, be, dp, dn,
            r2[idx0:end].tolist(), r_ok[idx0:end].tolist(), neg[idx0:end].tolist(),
            m_full.tolist(), g_full.tolist(), h0,
        )
        h_seg = h_full[s - idx0:]
        h_out[1][s:end] = h_seg

        g_mean = float(np.mean(g_full[:s - idx0]))
        persist = min(al + 0.5 * ga + be + dp + dn * g_mean, 0.995)
        for h in horizons:
            if h == 1:
                continue
            for k, t in enumerate(range(s, end)):
                hk, acc = h_seg[k], h_seg[k]
                for _ in range(1, h):
                    hk = om + persist * hk
                    acc += hk
                h_out[h][t] = acc / h

    return h_out, np.array(param_hist, dtype=float)



def fit_ds_net_garch_multi(
    r: np.ndarray,
    peer_z2: np.ndarray,
    gate_series: np.ndarray,
    start_idx: int,
    step: int,
    horizons: Tuple[int, ...] = (1, 5, 21),
    smooth_slope: float = 1.5,
) -> Tuple[Dict[int, np.ndarray], np.ndarray]:
    """Proposed DS-NET-GARCH (Damped Smooth-Leverage Downside-Network GARCH-t).

    Customizes BOTH the classical GJR-GARCH(1,1) core AND adds downside network spillover:
        h_{i,t} = omega_i
                  + [alpha_i + gamma_i / (1 + exp(c * z_{i,t-1}))] * [r_{i,t-1}^2 / (1 + kappa_i * z_{i,t-1}^2)]
                  + [beta_i + delta_i^- * I(R_{net,t-1} < 0) * M_{i,t-1}] * h_{i,t-1}
    where z_{i,t-1} = r_{i,t-1} / sqrt(h_{i,t-1}).

    Returns:
        h_out: dict {horizon: variance forecast array}
        param_hist: array (n_refits, 7) -> (omega, alpha, gamma, beta, delta_neg, kappa, nu)
    """
    T = len(r)
    h_out = {h: np.full(T, np.nan, dtype=float) for h in horizons}
    r_ok = np.isfinite(r)
    r_safe = np.where(r_ok, r, 0.0)
    r2 = r_safe ** 2
    m_all = np.nanmean(peer_z2, axis=1)
    g_all = np.where(np.isfinite(gate_series), gate_series, 0.5)
    exp_fn = math.exp
    sqrt_fn = math.sqrt

    def run_rec(om: float, al: float, ga: float, be: float, dn: float, kappa: float,
                r_l: List[float], r2_l: List[float], ok_l: List[bool],
                m_l: List[float], g_l: List[float], h0: float) -> np.ndarray:
        m = len(r2_l)
        h = [0.0] * m
        h[0] = h0
        hv = h0
        for t in range(1, m):
            spill = dn * g_l[t - 1] * m_l[t - 1]
            if ok_l[t - 1]:
                r2_prev = r2_l[t - 1]
                z2 = r2_prev / hv
                shock = r2_prev / (1.0 + kappa * z2)
                z = r_l[t - 1] / sqrt_fn(hv)
                if z > 10.0:
                    z = 10.0
                elif z < -10.0:
                    z = -10.0
                lev = 1.0 / (1.0 + exp_fn(smooth_slope * z))
                hv = om + (al + ga * lev) * shock + (be + spill) * hv
            else:
                hv = om + (be + spill) * hv
            if hv < 1e-10:
                hv = 1e-10
            h[t] = hv
        return np.array(h, dtype=float)

    def unpack(raw: np.ndarray) -> Tuple[float, float, float, float, float, float, float]:
        om = float(math.exp(max(-15.0, min(5.0, float(raw[0])))) * 1e-5)
        ex = np.exp(np.clip(raw[1:5], -10.0, 10.0))
        tot = 1.0 + float(np.sum(ex))
        al, ga_h, be, dn_h = (ex / tot).tolist()
        nu = float(2.5 + math.exp(max(-4.0, min(4.0, float(raw[5])))))
        kappa = float(math.exp(max(-8.0, min(1.0, float(raw[6])))))
        return om, al, 2.0 * ga_h, be, 2.0 * dn_h, kappa, nu

    def loss_fn(raw: np.ndarray, r2_s: np.ndarray, ok_mask: np.ndarray,
                r_l: List[float], r2_l: List[float], ok_l: List[bool],
                m_l: List[float], g_l: List[float], h0: float) -> float:
        om, al, ga, be, dn, kappa, nu = unpack(raw)
        h = run_rec(om, al, ga, be, dn, kappa, r_l, r2_l, ok_l, m_l, g_l, h0)
        if np.any(h <= 1e-12):
            return 1e9
        h_v, r2_v = h[ok_mask], r2_s[ok_mask]
        c_nu = gammaln(0.5 * (nu + 1.0)) - gammaln(0.5 * nu) - 0.5 * np.log(np.pi * (nu - 2.0))
        ll = c_nu - 0.5 * np.log(h_v) - 0.5 * (nu + 1.0) * np.log1p(r2_v / ((nu - 2.0) * h_v))
        return float(-np.mean(ll))

    fit_start = start_idx + 250
    prev_raw = np.array([-0.5, -2.5, -3.0, 1.8, -2.8, 1.5, -2.5], dtype=float)
    param_hist: List[Tuple[float, ...]] = []

    for s in range(fit_start, T, step):
        end = min(s + step, T)
        idx0 = int(np.argmax(np.isfinite(m_all[:s])))
        m_full = np.where(np.isfinite(m_all[idx0:end]), m_all[idx0:end], 1.0)
        g_full = g_all[idx0:end]
        r2_tr, ok_tr = r2[idx0:s], r_ok[idx0:s]
        h0 = float(np.nanvar(r[max(0, idx0 - 250):idx0 + 1]))

        res = minimize(
            loss_fn,
            prev_raw,
            args=(r2_tr, ok_tr, r_safe[idx0:s].tolist(), r2_tr.tolist(), ok_tr.tolist(),
                  m_full[:s - idx0].tolist(), g_full[:s - idx0].tolist(), h0),
            method="Nelder-Mead",
            options={"maxiter": 280, "xatol": 1e-3, "fatol": 1e-4},
        )
        prev_raw = res.x
        om, al, ga, be, dn, kappa, nu = unpack(prev_raw)
        param_hist.append((om, al, ga, be, dn, kappa, nu))

        h_full = run_rec(
            om, al, ga, be, dn, kappa,
            r_safe[idx0:end].tolist(), r2[idx0:end].tolist(), ok_l=r_ok[idx0:end].tolist(),
            m_l=m_full.tolist(), g_l=g_full.tolist(), h0=h0,
        )
        h_seg = h_full[s - idx0:]
        h_out[1][s:end] = h_seg

        d_eff = 1.0 / (1.0 + 1.5 * kappa)
        g_mean = float(np.mean(g_full[:s - idx0]))
        persist = min((al + 0.5 * ga) * d_eff + be + dn * g_mean, 0.995)
        for h in horizons:
            if h == 1:
                continue
            for k, t in enumerate(range(s, end)):
                hk, acc = h_seg[k], h_seg[k]
                for _ in range(1, h):
                    hk = om + persist * hk
                    acc += hk
                h_out[h][t] = acc / h

    return h_out, np.array(param_hist, dtype=float)


def fit_ovx_garch_multi(
    r: np.ndarray,
    peer_z2: np.ndarray,
    gate_series: np.ndarray,
    ovx_var: np.ndarray,
    use_ds_net: bool = True,
    step: int = 60,
    horizons: Tuple[int, ...] = (1, 5, 21),
    smooth_slope: float = 1.5,
) -> Tuple[Dict[int, np.ndarray], np.ndarray]:
    """Fit either GJR-OVX (use_ds_net=False, fair OVX control) or DS-NET-GARCH-OVX (use_ds_net=True).

    DS-NET-GARCH-OVX equation (strictly causal: uses OVX_{t-1} to forecast day t):
        h_{i,t} = omega_i
                  + [alpha_i + gamma_i / (1 + exp(c * z_{i,t-1}))] * [r_{i,t-1}^2 / (1 + kappa_i * z_{i,t-1}^2)]
                  + [beta_i + delta_i^- * I(R_{net,t-1} < 0) * M_{i,t-1}] * h_{i,t-1}
                  + theta_i * V_{t-1}^{OVX}
    where V_{t-1}^{OVX} = (OVX_{t-1} / 100)^2 / 252 is daily option-implied variance.

    Returns:
        h_out: dict {horizon: variance forecast array}
        param_hist: array (n_refits, 8) -> (omega, alpha, gamma, beta, delta_neg, kappa, theta_ovx, nu)
    """
    T = len(r)
    h_out = {h: np.full(T, np.nan, dtype=float) for h in horizons}
    r_ok = np.isfinite(r)
    r_safe = np.where(r_ok, r, 0.0)
    r2 = r_safe ** 2
    neg = (r_safe < 0.0).astype(float)
    m_all = np.nanmean(peer_z2, axis=1)
    g_all = np.where(np.isfinite(gate_series), gate_series, 0.5)
    ovx_start = int(np.argmax(np.isfinite(ovx_var)))
    exp_fn, sqrt_fn = math.exp, math.sqrt

    def run_rec(om: float, al: float, ga: float, be: float, dn: float, kappa: float, theta: float,
                r_l: List[float], r2_l: List[float], ok_l: List[bool], neg_l: List[float],
                m_l: List[float], g_l: List[float], ov_l: List[float], h0: float) -> np.ndarray:
        m = len(r2_l)
        h = [0.0] * m
        h[0] = h0
        hv = h0
        for t in range(1, m):
            ov_term = theta * ov_l[t - 1]
            if use_ds_net:
                spill = dn * g_l[t - 1] * m_l[t - 1]
                if ok_l[t - 1]:
                    r2_p = r2_l[t - 1]
                    z2 = r2_p / hv
                    shock = r2_p / (1.0 + kappa * z2)
                    z = r_l[t - 1] / sqrt_fn(hv)
                    if z > 10.0:
                        z = 10.0
                    elif z < -10.0:
                        z = -10.0
                    lev = 1.0 / (1.0 + exp_fn(smooth_slope * z))
                    hv = om + (al + ga * lev) * shock + (be + spill) * hv + ov_term
                else:
                    hv = om + (be + spill) * hv + ov_term
            else:
                if ok_l[t - 1]:
                    hv = om + (al + ga * neg_l[t - 1]) * r2_l[t - 1] + be * hv + ov_term
                else:
                    hv = om + be * hv + ov_term
            if hv < 1e-10:
                hv = 1e-10
            h[t] = hv
        return np.array(h, dtype=float)

    def unpack(raw: np.ndarray) -> Tuple[float, float, float, float, float, float, float, float]:
        om = float(math.exp(max(-16.0, min(4.0, float(raw[0])))) * 1e-5)
        if use_ds_net:
            ex = np.exp(np.clip(raw[1:6], -10.0, 10.0))
            tot = 1.0 + float(np.sum(ex))
            al, ga_h, be, dn_h, theta = (ex / tot).tolist()
            nu = float(2.5 + math.exp(max(-4.0, min(4.0, float(raw[6])))))
            kappa = float(math.exp(max(-8.0, min(1.0, float(raw[7])))))
            return om, al, 2.0 * ga_h, be, 2.0 * dn_h, kappa, theta, nu
        ex = np.exp(np.clip(raw[1:5], -10.0, 10.0))
        tot = 1.0 + float(np.sum(ex))
        al, ga_h, be, theta = (ex / tot).tolist()
        nu = float(2.5 + math.exp(max(-4.0, min(4.0, float(raw[5])))))
        return om, al, 2.0 * ga_h, be, 0.0, 0.0, theta, nu

    def loss_fn(raw: np.ndarray, r2_s: np.ndarray, ok_mask: np.ndarray,
                r_l: List[float], r2_l: List[float], ok_l: List[bool], neg_l: List[float],
                m_l: List[float], g_l: List[float], ov_l: List[float], h0: float) -> float:
        om, al, ga, be, dn, kappa, theta, nu = unpack(raw)
        h = run_rec(om, al, ga, be, dn, kappa, theta, r_l, r2_l, ok_l, neg_l, m_l, g_l, ov_l, h0)
        if np.any(h <= 1e-12):
            return 1e9
        hv, r2v = h[ok_mask], r2_s[ok_mask]
        c_nu = gammaln(0.5 * (nu + 1.0)) - gammaln(0.5 * nu) - 0.5 * np.log(np.pi * (nu - 2.0))
        return float(-np.mean(c_nu - 0.5 * np.log(hv) - 0.5 * (nu + 1.0) * np.log1p(r2v / ((nu - 2.0) * hv))))

    prev_raw = (
        np.array([-1.5, -2.8, -3.0, 1.4, -3.0, -0.8, 1.5, -2.5], dtype=float)
        if use_ds_net
        else np.array([-1.5, -2.8, -3.0, 1.4, -0.8, 1.5], dtype=float)
    )
    fit_start = max(ovx_start + 300, 1000)
    param_hist: List[Tuple[float, ...]] = []

    for s in range(fit_start, T, step):
        end = min(s + step, T)
        idx0 = max(ovx_start, int(np.argmax(np.isfinite(m_all[:s]))))
        m_full = np.where(np.isfinite(m_all[idx0:end]), m_all[idx0:end], 1.0)
        g_full = g_all[idx0:end]
        ov_full = np.where(np.isfinite(ovx_var[idx0:end]), ovx_var[idx0:end], np.nanmedian(ovx_var[idx0:s]))
        r2_tr, ok_tr = r2[idx0:s], r_ok[idx0:s]
        h0 = float(np.nanvar(r[max(0, idx0 - 250):idx0 + 1]))

        res = minimize(
            loss_fn,
            prev_raw,
            args=(r2_tr, ok_tr, r_safe[idx0:s].tolist(), r2_tr.tolist(), ok_tr.tolist(),
                  neg[idx0:s].tolist(), m_full[:s - idx0].tolist(), g_full[:s - idx0].tolist(),
                  ov_full[:s - idx0].tolist(), h0),
            method="Nelder-Mead",
            options={"maxiter": 280, "xatol": 1e-3, "fatol": 1e-4},
        )
        prev_raw = res.x
        om, al, ga, be, dn, kappa, theta, nu = unpack(prev_raw)
        param_hist.append((om, al, ga, be, dn, kappa, theta, nu))

        h_full = run_rec(
            om, al, ga, be, dn, kappa, theta,
            r_safe[idx0:end].tolist(), r2[idx0:end].tolist(), r_ok[idx0:end].tolist(),
            neg[idx0:end].tolist(), m_full.tolist(), g_full.tolist(), ov_full.tolist(), h0,
        )
        h_seg = h_full[s - idx0:]
        h_out[1][s:end] = h_seg

        d_eff = 1.0 / (1.0 + 1.5 * kappa) if use_ds_net else 1.0
        g_mean = float(np.mean(g_full[:s - idx0]))
        persist = min((al + 0.5 * ga) * d_eff + be + dn * g_mean, 0.992)
        for h in horizons:
            if h == 1:
                continue
            for k, t in enumerate(range(s, end)):
                hk, acc = h_seg[k], h_seg[k]
                ov_anchor = theta * ov_full[(s - idx0) + k - 1]
                for _ in range(1, h):
                    hk = om + persist * hk + ov_anchor
                    acc += hk
                h_out[h][t] = acc / h

    return h_out, np.array(param_hist, dtype=float)
