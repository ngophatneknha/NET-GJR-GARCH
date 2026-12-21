"""Complete v3 paper experiment pipeline for NET-GJR-D (and NET-GJR-Full / NET-GJR-Sym)
benchmarked against classical (1986-2009) AND modern (2015-2023) volatility models:
  Classical: Rolling-250, EWMA (1996), GARCH(1,1)-t (1986), EGARCH(1,1)-t (1991),
             GJR-GARCH(1,1)-t (1993), HAR-QLIKE (2009)
  Modern   : SHAR (Patton & Sheppard, 2015), GARCH-NN (Kim & Won, 2018 / Bucci, 2020),
             XGB-HAR (Christensen, Siggaard & Veliyev, 2023)
  Proposed : NET-GJR-Sym (ablation), NET-GJR-Full (delta+ & delta-), NET-GJR-D (parsimonious delta- only)
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from net_gjr_garch.data import (
    ALL_COMMODITIES,
    COMMODITY_LABELS,
    TARGET_COMMODITIES,
    build_target_realized_variance,
    load_energy_volatility_data,
)
from net_gjr_garch.metrics import (
    christoffersen_cc_test,
    diebold_mariano_test,
    kupiec_pof_test,
    mae_vol_loss,
    model_confidence_set,
    mse_var_loss,
    pinball_loss,
    qlike_loss,
    winkler_interval_score,
)
from net_gjr_garch.models import (
    QLIKELogLinearModel,
    fit_ds_net_garch_multi,
    fit_ewma_series,
    fit_garch_family_multi,
    fit_net_gjr_garch_multi,
    fit_ovx_garch_multi,
    fit_predict_garch_nn_qlike,
    fit_predict_xgb_qlike,
    fit_rolling_var_series,
    select_l2_direct_qlike,
)

warnings.filterwarnings("ignore")

HORIZONS: Tuple[int, ...] = (1, 5, 21)

SUBPERIODS: Dict[str, Tuple[str, str]] = {
    "Full OOS (2015-2026)": ("2015-01-01", "2026-12-31"),
    "Pre-COVID (2015-2019)": ("2015-01-01", "2019-12-31"),
    "Crisis (2020-2022)": ("2020-01-01", "2022-12-31"),
    "Recent (2023-2026)": ("2023-01-01", "2026-12-31"),
}

MODEL_ORDER: List[str] = [
    "Rolling-250",
    "EWMA (1996)",
    "GARCH(1,1)-t (1986)",
    "EGARCH(1,1)-t (1991)",
    "GJR-GARCH(1,1)-t (1993)",
    "HAR-QLIKE (2009)",
    "SHAR (2015)",
    "GARCH-NN (2018)",
    "XGB-HAR (2023)",
    "NET-GJR-Sym",
    "NET-GJR-Full",
    "NET-GJR-D",
    "DS-NET-GARCH",
    "GJR-OVX",
    "DS-NET-GARCH-OVX",
]


def _walk_forward_qlike_linear_cv(
    X: np.ndarray, y_target: np.ndarray, eval_start: int, step: int, horizon: int
) -> np.ndarray:
    n = len(y_target)
    pred = np.full(n, np.nan, dtype=float)
    for s in range(eval_start, n, step):
        end = min(s + step, n)
        tr_end = s - horizon
        if tr_end < 400:
            continue
        valid = np.isfinite(X[:tr_end]).all(axis=1) & np.isfinite(y_target[:tr_end])
        if valid.sum() < 250:
            continue
        l2 = select_l2_direct_qlike(X[:tr_end][valid], y_target[:tr_end][valid])
        mdl = QLIKELogLinearModel(l2=l2, clip_f=6.0).fit(X[:tr_end][valid], y_target[:tr_end][valid])
        X_te = X[s:end]
        ok = np.isfinite(X_te).all(axis=1)
        if ok.any():
            seg = np.full(end - s, np.nan, dtype=float)
            seg[ok] = mdl.predict_var(X_te[ok])
            pred[s:end] = seg
    return pred


def _walk_forward_modern_ml(
    X: np.ndarray, y_target: np.ndarray, eval_start: int, step: int, horizon: int, kind: str
) -> np.ndarray:
    n = len(y_target)
    pred = np.full(n, np.nan, dtype=float)
    fn = fit_predict_xgb_qlike if kind == "xgb" else fit_predict_garch_nn_qlike
    for s in range(eval_start, n, step):
        end = min(s + step, n)
        tr_end = s - horizon
        if tr_end < 400:
            continue
        valid = np.isfinite(X[:tr_end]).all(axis=1) & np.isfinite(y_target[:tr_end])
        if valid.sum() < 250:
            continue
        X_te = X[s:end]
        ok = np.isfinite(X_te).all(axis=1)
        if ok.any():
            seg = np.full(end - s, np.nan, dtype=float)
            seg[ok] = fn(X[:tr_end][valid], y_target[:tr_end][valid], X_te[ok])
            pred[s:end] = seg
    return pred


def _compute_price_intervals(
    prices: np.ndarray,
    returns: np.ndarray,
    var_forecast: np.ndarray,
    eval_mask: np.ndarray,
    alpha: float = 0.05,
    calib_window: int = 300,
    adaptive_gamma: float = 0.0,
) -> Dict[str, object]:
    n = len(returns)
    sd = np.sqrt(np.maximum(var_forecast, 1e-10))
    std_resid = np.where(np.isfinite(var_forecast) & np.isfinite(returns) & (sd > 1e-8), returns / sd, np.nan)

    lo_ret = np.full(n, np.nan, dtype=float)
    hi_ret = np.full(n, np.nan, dtype=float)
    lo_px = np.full(n, np.nan, dtype=float)
    hi_px = np.full(n, np.nan, dtype=float)

    alpha_t = float(alpha)
    for t in np.where(eval_mask)[0]:
        if not (np.isfinite(prices[t - 1]) and np.isfinite(prices[t]) and np.isfinite(returns[t])):
            continue
        hist = std_resid[max(0, t - calib_window):t]
        hist = hist[np.isfinite(hist)]
        if len(hist) < 80:
            continue
        a_eff = float(np.clip(alpha_t, 0.004, 0.25))
        ql = float(np.quantile(hist, a_eff / 2.0))
        qh = float(np.quantile(hist, 1.0 - a_eff / 2.0))
        lo_ret[t] = ql * sd[t]
        hi_ret[t] = qh * sd[t]
        lo_px[t] = prices[t - 1] * np.exp(lo_ret[t])
        hi_px[t] = prices[t - 1] * np.exp(hi_ret[t])

        if adaptive_gamma > 0.0:
            err_t = 1.0 if (returns[t] < lo_ret[t] or returns[t] > hi_ret[t]) else 0.0
            alpha_t = float(np.clip(alpha_t + adaptive_gamma * (alpha - err_t), 0.004, 0.25))

    valid = eval_mask & np.isfinite(lo_ret) & np.isfinite(hi_ret) & np.isfinite(returns)
    r_eval = returns[valid]
    px_eval = prices[valid]

    winkler_ret = winkler_interval_score(r_eval, lo_ret[valid], hi_ret[valid], alpha=alpha)
    pb_lo = pinball_loss(r_eval, lo_ret[valid], tau=alpha / 2.0)
    pb_hi = pinball_loss(r_eval, hi_ret[valid], tau=1.0 - alpha / 2.0)
    winkler_px = winkler_interval_score(px_eval, lo_px[valid], hi_px[valid], alpha=alpha)
    width_px_pct = float(np.mean((hi_px[valid] - lo_px[valid]) / prices[np.where(valid)[0] - 1]) * 100.0)

    viol_both = ((r_eval < lo_ret[valid]) | (r_eval > hi_ret[valid])).astype(int)
    viol_left = (r_eval < lo_ret[valid]).astype(int)
    _, kupiec_p_both = kupiec_pof_test(viol_both, alpha=alpha)
    _, cc_p_both = christoffersen_cc_test(viol_both, alpha=alpha)
    _, kupiec_p_var = kupiec_pof_test(viol_left, alpha=alpha / 2.0)
    _, cc_p_var = christoffersen_cc_test(viol_left, alpha=alpha / 2.0)

    return {
        "n_eval": int(valid.sum()),
        "coverage": float(1.0 - viol_both.mean()),
        "var_exceed_rate": float(viol_left.mean()),
        "kupiec_p_interval": kupiec_p_both,
        "cc_p_interval": cc_p_both,
        "kupiec_p_var": kupiec_p_var,
        "cc_p_var": cc_p_var,
        "winkler_ret_pct": float(np.mean(winkler_ret) * 100.0),
        "pinball_tail_bps": float(0.5 * (np.mean(pb_lo) + np.mean(pb_hi)) * 1e4),
        "winkler_px": float(np.mean(winkler_px)),
        "avg_width_pct": width_px_pct,
        "_winkler_ret_series": winkler_ret,
        "_valid_mask": valid,
        "_lo_px": lo_px,
        "_hi_px": hi_px,
    }


def run_full_volatility_paper(
    csv_path: str | Path = "data/raw/energy_commodities_2007_2026.csv",
    ovx_path: str | Path = "data/raw/ovx_cboe_2009_2026.csv",
    output_dir: str | Path = "outputs",
    refit_step: int = 60,
) -> Dict[str, pd.DataFrame]:
    """Run the complete study with classical (1986-2009), modern (2015-2023), DS-NET-GARCH, and OVX models."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "forecasts").mkdir(exist_ok=True)

    dataset = load_energy_volatility_data(csv_path)
    dates = dataset.dates
    ret_df = dataset.returns
    n = len(dates)

    # Strictly causal CBOE OVX daily implied variance: V_t = (OVX_t / 100)^2 / 252
    ovx_raw = pd.read_csv(ovx_path)
    ovx_raw["DATE"] = pd.to_datetime(ovx_raw["DATE"])
    ovx_s = ovx_raw.sort_values("DATE").set_index("DATE")["OVX"].reindex(dates).ffill()
    ovx_var = ((ovx_s / 100.0) ** 2 / 252.0).to_numpy()

    garch_start = 500
    oos_start = int(np.searchsorted(dates, pd.Timestamp("2015-01-01")))
    ml_start = garch_start + 300

    # Precompute causal realized variances & semivariances for HAR (2009), SHAR (2015), GARCH-NN (2018), XGB-HAR (2023)
    eps = 1e-8
    r_fill = ret_df.fillna(0.0)
    r2 = r_fill.pow(2)
    r2_neg = r2 * (r_fill < 0).astype(float)
    r2_pos = r2 * (r_fill >= 0).astype(float)
    rv1 = r2.shift(1)
    rv5 = r2.rolling(5).mean().shift(1)
    rv21 = r2.rolling(21).mean().shift(1)
    rv5_neg = r2_neg.rolling(5).mean().shift(1)
    rv5_pos = r2_pos.rolling(5).mean().shift(1)
    rv21_neg = r2_neg.rolling(21).mean().shift(1)
    rv21_pos = r2_pos.rolling(21).mean().shift(1)

    # 1. Fit GJR-GARCH(1,1)-t for all 6 commodities (causal standardized shocks for spillover)
    gjr_all_multi: Dict[str, Dict[int, np.ndarray]] = {}
    for c in ALL_COMMODITIES:
        gjr_all_multi[c] = fit_garch_family_multi(
            ret_df[c].to_numpy(),
            start_idx=garch_start,
            step=refit_step,
            horizons=HORIZONS if c in TARGET_COMMODITIES else (1,),
            vol_type="GARCH",
            o=1,
            dist="t",
        )

    gjr1_df = pd.DataFrame({c: gjr_all_multi[c][1] for c in ALL_COMMODITIES}, index=dates)
    z2_df = pd.DataFrame(
        {c: np.clip(ret_df[c].pow(2) / gjr1_df[c].clip(lower=1e-10), 0.0, 16.0) for c in ALL_COMMODITIES},
        index=dates,
    )

    main_rows: List[Dict] = []
    mcs_rows: List[Dict] = []
    subperiod_rows: List[Dict] = []
    regime_rows: List[Dict] = []
    interval_rows: List[Dict] = []
    param_rows: List[Dict] = []
    robust_ex2020_rows: List[Dict] = []

    pooled_qlike: Dict[int, Dict[str, List[Tuple[pd.DatetimeIndex, np.ndarray]]]] = {
        h: {m: [] for m in MODEL_ORDER} for h in HORIZONS
    }
    pooled_mae: Dict[int, Dict[str, List[Tuple[pd.DatetimeIndex, np.ndarray]]]] = {
        h: {m: [] for m in MODEL_ORDER} for h in HORIZONS
    }

    for col in TARGET_COMMODITIES:
        label = COMMODITY_LABELS[col]
        r_series = ret_df[col]
        r_arr = r_series.to_numpy()
        px_arr = dataset.prices[col].to_numpy()
        peers = [p for p in ALL_COMMODITIES if p != col]

        # Classical GARCH family baselines
        roll_250 = fit_rolling_var_series(r_arr, window=250)
        ewma_1 = fit_ewma_series(r_arr, lam=0.94, init_window=250)
        garch_multi = fit_garch_family_multi(r_arr, garch_start, refit_step, HORIZONS, "GARCH", o=0, dist="t")
        egarch_multi = fit_garch_family_multi(r_arr, garch_start, refit_step, HORIZONS, "EGARCH", o=1, dist="t")
        gjr_multi = gjr_all_multi[col]

        # Proposed NET-GJR family (Sym ablation, Full delta+/delta-, Parsimonious NET-GJR-D)
        hard_gate = (np.nanmean(ret_df[peers].to_numpy(), axis=1) < 0.0).astype(float)
        net_sym_multi, _ = fit_net_gjr_garch_multi(
            r_arr, z2_df[peers].to_numpy(), np.zeros(n), garch_start, refit_step, HORIZONS, mode="sym"
        )
        net_full_multi, p_full = fit_net_gjr_garch_multi(
            r_arr, z2_df[peers].to_numpy(), hard_gate, garch_start, refit_step, HORIZONS, mode="full"
        )
        net_d_multi, p_d = fit_net_gjr_garch_multi(
            r_arr, z2_df[peers].to_numpy(), hard_gate, garch_start, refit_step, HORIZONS, mode="downside_only"
        )
        ds_net_multi, p_ds = fit_ds_net_garch_multi(
            r_arr, z2_df[peers].to_numpy(), hard_gate, garch_start, refit_step, HORIZONS
        )
        gjr_ovx_multi, p_go = fit_ovx_garch_multi(
            r_arr, z2_df[peers].to_numpy(), hard_gate, ovx_var, use_ds_net=False, step=refit_step, horizons=HORIZONS
        )
        ds_ovx_multi, p_do = fit_ovx_garch_multi(
            r_arr, z2_df[peers].to_numpy(), hard_gate, ovx_var, use_ds_net=True, step=refit_step, horizons=HORIZONS
        )

        # Record structural parameters for NET-GJR-Full, NET-GJR-D, DS-NET-GARCH, and DS-NET-GARCH-OVX
        for vname, ph in (("NET-GJR-Full", p_full), ("NET-GJR-D", p_d)):
            pm = ph.mean(axis=0)
            ps = ph.std(axis=0)
            param_rows.append(
                {
                    "commodity": label,
                    "variant": vname,
                    "omega_1e5_mean": float(pm[0] * 1e5),
                    "alpha_mean": float(pm[1]),
                    "gamma_mean": float(pm[2]),
                    "beta_mean": float(pm[3]),
                    "delta_pos_mean": float(pm[4]),
                    "delta_pos_std": float(ps[4]),
                    "delta_neg_mean": float(pm[5]),
                    "delta_neg_std": float(ps[5]),
                    "kappa_mean": 0.0,
                    "theta_ovx_mean": 0.0,
                    "pct_refits_neg_gt_pos": float(100.0 * np.mean(ph[:, 5] > ph[:, 4])),
                    "nu_mean": float(pm[6]),
                    "n_refits": int(len(ph)),
                }
            )
        pm_ds = p_ds.mean(axis=0)
        ps_ds = p_ds.std(axis=0)
        param_rows.append(
            {
                "commodity": label,
                "variant": "DS-NET-GARCH",
                "omega_1e5_mean": float(pm_ds[0] * 1e5),
                "alpha_mean": float(pm_ds[1]),
                "gamma_mean": float(pm_ds[2]),
                "beta_mean": float(pm_ds[3]),
                "delta_pos_mean": 0.0,
                "delta_pos_std": 0.0,
                "delta_neg_mean": float(pm_ds[4]),
                "delta_neg_std": float(ps_ds[4]),
                "kappa_mean": float(pm_ds[5]),
                "theta_ovx_mean": 0.0,
                "pct_refits_neg_gt_pos": 100.0,
                "nu_mean": float(pm_ds[6]),
                "n_refits": int(len(p_ds)),
            }
        )
        pm_do = p_do.mean(axis=0)
        ps_do = p_do.std(axis=0)
        param_rows.append(
            {
                "commodity": label,
                "variant": "DS-NET-GARCH-OVX",
                "omega_1e5_mean": float(pm_do[0] * 1e5),
                "alpha_mean": float(pm_do[1]),
                "gamma_mean": float(pm_do[2]),
                "beta_mean": float(pm_do[3]),
                "delta_pos_mean": 0.0,
                "delta_pos_std": 0.0,
                "delta_neg_mean": float(pm_do[4]),
                "delta_neg_std": float(ps_do[4]),
                "kappa_mean": float(pm_do[5]),
                "theta_ovx_mean": float(pm_do[6]),
                "pct_refits_neg_gt_pos": 100.0,
                "nu_mean": float(pm_do[7]),
                "n_refits": int(len(p_do)),
            }
        )

        # Design matrices for HAR (2009), SHAR (2015), GARCH-NN (2018), XGB-HAR (2023)
        X_har = np.column_stack([np.log(rv1[col] + eps), np.log(rv5[col] + eps), np.log(rv21[col] + eps)])
        X_shar = np.column_stack([
            np.log(r2_pos[col].shift(1) + eps), np.log(r2_neg[col].shift(1) + eps),
            np.log(rv5_pos[col] + eps), np.log(rv5_neg[col] + eps),
            np.log(rv21_pos[col] + eps), np.log(rv21_neg[col] + eps),
        ])
        peer_rv5 = np.log(rv5[peers].mean(axis=1) + eps)
        peer_down5 = np.log(rv5_neg[peers].mean(axis=1) + eps) - np.log(rv5_pos[peers].mean(axis=1) + eps)

        for h in HORIZONS:
            y_target = build_target_realized_variance(r_series, horizon=h).to_numpy()
            log_gjr = np.log(np.maximum(gjr_multi[h], eps))
            X_modern_ml = np.column_stack([log_gjr, X_shar, peer_rv5, peer_down5])

            har_var = _walk_forward_qlike_linear_cv(X_har, y_target, ml_start, refit_step, horizon=h)
            shar_var = _walk_forward_qlike_linear_cv(X_shar, y_target, ml_start, refit_step, horizon=h)
            garch_nn_var = _walk_forward_modern_ml(X_modern_ml, y_target, ml_start, refit_step, horizon=h, kind="nn")
            xgb_har_var = _walk_forward_modern_ml(X_modern_ml, y_target, ml_start, refit_step, horizon=h, kind="xgb")

            models_h: Dict[str, np.ndarray] = {
                "Rolling-250": roll_250,
                "EWMA (1996)": ewma_1,
                "GARCH(1,1)-t (1986)": garch_multi[h],
                "EGARCH(1,1)-t (1991)": egarch_multi[h],
                "GJR-GARCH(1,1)-t (1993)": gjr_multi[h],
                "HAR-QLIKE (2009)": har_var,
                "SHAR (2015)": shar_var,
                "GARCH-NN (2018)": garch_nn_var,
                "XGB-HAR (2023)": xgb_har_var,
                "NET-GJR-Sym": net_sym_multi[h],
                "NET-GJR-Full": net_full_multi[h],
                "NET-GJR-D": net_d_multi[h],
                "DS-NET-GARCH": ds_net_multi[h],
                "GJR-OVX": gjr_ovx_multi[h],
                "DS-NET-GARCH-OVX": ds_ovx_multi[h],
            }

            eval_mask = (np.arange(n) >= oos_start) & np.isfinite(y_target)
            for arr in models_h.values():
                eval_mask &= np.isfinite(arr)

            y_eval = y_target[eval_mask]
            dates_eval = dates[eval_mask]

            fc_df = pd.DataFrame({"date": dates_eval, "target_rv": y_eval})
            for mname in MODEL_ORDER:
                fc_df[mname] = models_h[mname][eval_mask]
            fc_df.to_csv(out / "forecasts" / f"{col}_h{h}.csv", index=False)

            q_gjr = qlike_loss(models_h["GJR-GARCH(1,1)-t (1993)"][eval_mask], y_eval)
            q_garch = qlike_loss(models_h["GARCH(1,1)-t (1986)"][eval_mask], y_eval)
            q_roll = qlike_loss(models_h["Rolling-250"][eval_mask], y_eval)
            mae_gjr = mae_vol_loss(models_h["GJR-GARCH(1,1)-t (1993)"][eval_mask], y_eval)

            qlike_map: Dict[str, np.ndarray] = {}
            for mname in MODEL_ORDER:
                f_eval = models_h[mname][eval_mask]
                q_m = qlike_loss(f_eval, y_eval)
                mae_m = mae_vol_loss(f_eval, y_eval)
                mse_m = mse_var_loss(f_eval, y_eval)
                qlike_map[mname] = q_m
                pooled_qlike[h][mname].append((dates_eval, q_m))
                pooled_mae[h][mname].append((dates_eval, mae_m))

                dm_gjr, p_gjr = (0.0, 1.0) if mname == "GJR-GARCH(1,1)-t (1993)" else diebold_mariano_test(q_m, q_gjr, horizon=h)
                dm_gar, p_gar = (0.0, 1.0) if mname == "GARCH(1,1)-t (1986)" else diebold_mariano_test(q_m, q_garch, horizon=h)
                dm_mae, p_mae = (0.0, 1.0) if mname == "GJR-GARCH(1,1)-t (1993)" else diebold_mariano_test(mae_m, mae_gjr, horizon=h)

                main_rows.append(
                    {
                        "commodity": label,
                        "horizon": h,
                        "model": mname,
                        "n_oos": int(eval_mask.sum()),
                        "qlike": float(np.mean(q_m)),
                        "qlike_imp_vs_roll_pct": float(100.0 * (1.0 - np.mean(q_m) / np.mean(q_roll))),
                        "qlike_imp_vs_gjr_pct": float(100.0 * (1.0 - np.mean(q_m) / np.mean(q_gjr))),
                        "dm_vs_gjr": dm_gjr,
                        "p_vs_gjr": p_gjr,
                        "qlike_imp_vs_garch_pct": float(100.0 * (1.0 - np.mean(q_m) / np.mean(q_garch))),
                        "p_vs_garch": p_gar,
                        "mae_vol_pct": float(np.mean(mae_m) * 100.0),
                        "mae_imp_vs_gjr_pct": float(100.0 * (1.0 - np.mean(mae_m) / np.mean(mae_gjr))),
                        "p_mae_vs_gjr": p_mae,
                        "mse_var_1e6": float(np.mean(mse_m) * 1e6),
                    }
                )

                ex20 = dates_eval.year != 2020
                dm_ex, p_ex = (0.0, 1.0) if mname == "GJR-GARCH(1,1)-t (1993)" else diebold_mariano_test(q_m[ex20], q_gjr[ex20], horizon=h)
                robust_ex2020_rows.append(
                    {
                        "commodity": label,
                        "horizon": h,
                        "model": mname,
                        "n_ex2020": int(ex20.sum()),
                        "qlike_ex2020": float(np.mean(q_m[ex20])),
                        "imp_vs_gjr_ex2020_pct": float(100.0 * (1.0 - np.mean(q_m[ex20]) / np.mean(q_gjr[ex20]))),
                        "p_vs_gjr_ex2020": p_ex,
                    }
                )

            mcs_p = model_confidence_set(qlike_map, alpha=0.10, n_boot=500, block_len=max(10, h + 5), seed=42)
            for mname, mp in mcs_p.items():
                mcs_rows.append(
                    {
                        "commodity": label,
                        "horizon": h,
                        "model": mname,
                        "mcs_p": mp,
                        "in_mcs_90": bool(mp >= 0.10),
                        "in_mcs_95": bool(mp >= 0.05),
                    }
                )

            # Subperiod breakdown
            for sp_name, (d0, d1) in SUBPERIODS.items():
                sp_mask = (dates_eval >= pd.Timestamp(d0)) & (dates_eval <= pd.Timestamp(d1))
                if sp_mask.sum() < 60:
                    continue
                q_b = qlike_map["GJR-GARCH(1,1)-t (1993)"][sp_mask]
                for mname in ("GJR-GARCH(1,1)-t (1993)", "HAR-QLIKE (2009)", "SHAR (2015)", "GARCH-NN (2018)", "XGB-HAR (2023)", "DS-NET-GARCH", "GJR-OVX", "DS-NET-GARCH-OVX"):
                    q_s = qlike_map[mname][sp_mask]
                    dm_s, p_s = (0.0, 1.0) if mname == "GJR-GARCH(1,1)-t (1993)" else diebold_mariano_test(q_s, q_b, horizon=h)
                    subperiod_rows.append(
                        {
                            "commodity": label,
                            "horizon": h,
                            "subperiod": sp_name,
                            "n": int(sp_mask.sum()),
                            "model": mname,
                            "qlike": float(np.mean(q_s)),
                            "imp_vs_gjr_pct": float(100.0 * (1.0 - np.mean(q_s) / np.mean(q_b))),
                            "p_vs_gjr": p_s,
                        }
                    )

            # Regime breakdown
            lag_vol21 = r_series.fillna(0.0).pow(2).rolling(21).mean().shift(1).to_numpy()
            q33 = pd.Series(lag_vol21).expanding(250).quantile(1.0 / 3.0).to_numpy()
            q67 = pd.Series(lag_vol21).expanding(250).quantile(2.0 / 3.0).to_numpy()
            lv_eval = lag_vol21[eval_mask]
            reg_labels = np.where(
                lv_eval <= q33[eval_mask], "Low-Vol (Calm)",
                np.where(lv_eval <= q67[eval_mask], "Mid-Vol (Normal)", "High-Vol (Stress)"),
            )
            for rname in ("Low-Vol (Calm)", "Mid-Vol (Normal)", "High-Vol (Stress)"):
                rm = reg_labels == rname
                if rm.sum() < 50:
                    continue
                q_b = qlike_map["GJR-GARCH(1,1)-t (1993)"][rm]
                for mname in ("GJR-GARCH(1,1)-t (1993)", "HAR-QLIKE (2009)", "GARCH-NN (2018)", "XGB-HAR (2023)", "DS-NET-GARCH", "GJR-OVX", "DS-NET-GARCH-OVX"):
                    q_r = qlike_map[mname][rm]
                    dm_r, p_r = (0.0, 1.0) if mname == "GJR-GARCH(1,1)-t (1993)" else diebold_mariano_test(q_r, q_b, horizon=h)
                    regime_rows.append(
                        {
                            "commodity": label,
                            "horizon": h,
                            "regime": rname,
                            "n": int(rm.sum()),
                            "model": mname,
                            "qlike": float(np.mean(q_r)),
                            "imp_vs_gjr_pct": float(100.0 * (1.0 - np.mean(q_r) / np.mean(q_b))),
                            "p_vs_gjr": p_r,
                        }
                    )

            # Price Prediction Intervals & VaR backtests at h=1 (Static FHS & Adaptive Conformal FHS)
            if h == 1:
                for method_name, gamma_aci in (("Static-FHS", 0.0), ("Adaptive-FHS", 0.005)):
                    for alpha in (0.10, 0.05):
                        base_iv = _compute_price_intervals(
                            px_arr, r_arr, models_h["GJR-GARCH(1,1)-t (1993)"], eval_mask,
                            alpha=alpha, calib_window=300, adaptive_gamma=gamma_aci,
                        )
                        for mname in ("Rolling-250", "GARCH(1,1)-t (1986)", "GJR-GARCH(1,1)-t (1993)", "HAR-QLIKE (2009)", "GARCH-NN (2018)", "XGB-HAR (2023)", "DS-NET-GARCH", "GJR-OVX", "DS-NET-GARCH-OVX"):
                            iv = _compute_price_intervals(
                                px_arr, r_arr, models_h[mname], eval_mask,
                                alpha=alpha, calib_window=300, adaptive_gamma=gamma_aci,
                            )
                            dm_w, p_w = (0.0, 1.0) if mname == "GJR-GARCH(1,1)-t (1993)" else diebold_mariano_test(
                                iv["_winkler_ret_series"], base_iv["_winkler_ret_series"], horizon=1
                            )
                            interval_rows.append(
                                {
                                    "method": method_name,
                                    "commodity": label,
                                    "level_pct": int(round((1.0 - alpha) * 100)),
                                    "model": mname,
                                    "n_eval": iv["n_eval"],
                                    "coverage": iv["coverage"],
                                    "var_exceed_rate": iv["var_exceed_rate"],
                                    "kupiec_p_interval": iv["kupiec_p_interval"],
                                    "cc_p_interval": iv["cc_p_interval"],
                                    "kupiec_p_var": iv["kupiec_p_var"],
                                    "cc_p_var": iv["cc_p_var"],
                                    "winkler_ret_pct": iv["winkler_ret_pct"],
                                    "winkler_imp_vs_gjr_pct": float(100.0 * (1.0 - iv["winkler_ret_pct"] / base_iv["winkler_ret_pct"])),
                                    "p_winkler_vs_gjr": p_w,
                                    "pinball_tail_bps": iv["pinball_tail_bps"],
                                    "winkler_px": iv["winkler_px"],
                                    "avg_width_pct": iv["avg_width_pct"],
                                }
                            )
                            if method_name == "Adaptive-FHS" and alpha == 0.05 and mname in ("Rolling-250", "GJR-GARCH(1,1)-t (1993)", "DS-NET-GARCH", "DS-NET-GARCH-OVX"):
                                vm = iv["_valid_mask"]
                                safe_name = "GJR-GARCH" if mname.startswith("GJR") else mname
                                pd.DataFrame(
                                    {"date": dates[vm], "price": px_arr[vm], "lo_95": iv["_lo_px"][vm], "hi_95": iv["_hi_px"][vm]}
                                ).to_csv(out / "forecasts" / f"{col}_interval95_{safe_name}.csv", index=False)

    # Pooled Panel across all 4 commodities
    pooled_rows: List[Dict] = []
    for h in HORIZONS:
        common_dates = pooled_qlike[h]["GJR-GARCH(1,1)-t (1993)"][0][0]
        for d_idx, _ in pooled_qlike[h]["GJR-GARCH(1,1)-t (1993)"][1:]:
            common_dates = common_dates.intersection(d_idx)

        def _align_panel(store, mname):
            return np.mean([pd.Series(vals, index=d_idx).reindex(common_dates).to_numpy() for d_idx, vals in store[mname]], axis=0)

        q_gjr_p = _align_panel(pooled_qlike[h], "GJR-GARCH(1,1)-t (1993)")
        q_roll_p = _align_panel(pooled_qlike[h], "Rolling-250")
        m_gjr_p = _align_panel(pooled_mae[h], "GJR-GARCH(1,1)-t (1993)")
        ex20_mask = (common_dates.year != 2020)

        panel_dict = {}
        for mname in MODEL_ORDER:
            qm = _align_panel(pooled_qlike[h], mname)
            mm = _align_panel(pooled_mae[h], mname)
            panel_dict[mname] = qm
            dm_gjr, p_gjr = (0.0, 1.0) if mname == "GJR-GARCH(1,1)-t (1993)" else diebold_mariano_test(qm, q_gjr_p, horizon=h)
            _, p_ex = (0.0, 1.0) if mname == "GJR-GARCH(1,1)-t (1993)" else diebold_mariano_test(qm[ex20_mask], q_gjr_p[ex20_mask], horizon=h)
            _, p_m = (0.0, 1.0) if mname == "GJR-GARCH(1,1)-t (1993)" else diebold_mariano_test(mm, m_gjr_p, horizon=h)

            pooled_rows.append(
                {
                    "horizon": h,
                    "model": mname,
                    "n_days": int(len(common_dates)),
                    "qlike": float(np.mean(qm)),
                    "imp_vs_roll_pct": float(100.0 * (1.0 - np.mean(qm) / np.mean(q_roll_p))),
                    "imp_vs_gjr_pct": float(100.0 * (1.0 - np.mean(qm) / np.mean(q_gjr_p))),
                    "dm_vs_gjr": dm_gjr,
                    "p_vs_gjr": p_gjr,
                    "qlike_ex2020": float(np.mean(qm[ex20_mask])),
                    "imp_vs_gjr_ex2020_pct": float(100.0 * (1.0 - np.mean(qm[ex20_mask]) / np.mean(q_gjr_p[ex20_mask]))),
                    "p_vs_gjr_ex2020": p_ex,
                    "mae_vol_pct": float(np.mean(mm) * 100.0),
                    "mae_imp_vs_gjr_pct": float(100.0 * (1.0 - np.mean(mm) / np.mean(m_gjr_p))),
                    "p_mae_vs_gjr": p_m,
                }
            )
        mcs_panel = model_confidence_set(panel_dict, alpha=0.10, n_boot=500, block_len=max(10, h + 5), seed=42)
        for row in pooled_rows:
            if row["horizon"] == h:
                row["mcs_p"] = mcs_panel[row["model"]]
                row["in_mcs_90"] = bool(row["mcs_p"] >= 0.10)

    tables = {
        "main_results": pd.DataFrame(main_rows).merge(pd.DataFrame(mcs_rows), on=["commodity", "horizon", "model"], how="left"),
        "pooled_results": pd.DataFrame(pooled_rows),
        "subperiod_results": pd.DataFrame(subperiod_rows),
        "regime_results": pd.DataFrame(regime_rows),
        "interval_results": pd.DataFrame(interval_rows),
        "structural_params": pd.DataFrame(param_rows),
        "robustness_ex_2020": pd.DataFrame(robust_ex2020_rows),
    }
    for name, df_t in tables.items():
        df_t.to_csv(out / f"{name}.csv", index=False)

    meta = {
        "version": "v3-modern-baselines-2015-2023",
        "proposed_model": "NET-GJR-D (Parsimonious Downside-Spillover GJR-GARCH-t)",
        "dataset": str(csv_path),
        "date_start": str(dates[0].date()),
        "date_end": str(dates[-1].date()),
        "n_total_days": n,
        "oos_start_date": str(dates[oos_start].date()),
        "masked_nonpositive_entries": dataset.masked_nonpositive_entries,
        "target_commodities": TARGET_COMMODITIES,
        "all_commodities_for_spillover": ALL_COMMODITIES,
        "horizons": list(HORIZONS),
        "refit_step": refit_step,
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return tables
