"""Automated verification tests for v2 clean NET-GJR-GARCH causality, data hygiene, and paper artifacts."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from net_gjr_garch.data import (
    ALL_COMMODITIES,
    build_causal_features,
    load_energy_volatility_data,
)
from net_gjr_garch.metrics import (
    christoffersen_cc_test,
    diebold_mariano_test,
    kupiec_pof_test,
    model_confidence_set,
    qlike_loss,
    winkler_interval_score,
)
from net_gjr_garch.models import (
    fit_ewma_series,
    fit_rolling_var_series,
)


def test_data_loader_handles_2020_04_20_without_distorting_other_commodities() -> None:
    ds = load_energy_volatility_data()
    assert "wti_price" in ds.masked_nonpositive_entries
    assert "2020-04-20" in ds.masked_nonpositive_entries["wti_price"]
    # 2020-04-20 MUST still be present so Brent/HO/Jet do not suffer an artificial 2-day return jump
    assert pd.Timestamp("2020-04-20") in ds.dates
    assert np.isfinite(ds.returns.loc["2020-04-20", "brent_price"])
    assert np.isfinite(ds.returns.loc["2020-04-21", "brent_price"])
    # WTI returns on 2020-04-20 and 2020-04-21 are cleanly masked as NaN
    assert np.isnan(ds.returns.loc["2020-04-20", "wti_price"])
    assert np.isnan(ds.returns.loc["2020-04-21", "wti_price"])
    # All non-NaN prices are strictly positive
    for col in ALL_COMMODITIES:
        valid_px = ds.prices[col].dropna()
        assert (valid_px > 0).all()


def test_strict_causality_of_features_and_ewma() -> None:
    """Mutating future prices after index t0 must NOT change any feature or EWMA forecast at <= t0."""
    ds = load_energy_volatility_data()
    r = ds.returns["brent_price"].to_numpy()
    t0 = 1500

    ewma_orig = fit_ewma_series(r)
    roll_orig = fit_rolling_var_series(r)

    r_mut = r.copy()
    r_mut[t0:] = r_mut[t0:] * 3.0 + 0.05
    ewma_mut = fit_ewma_series(r_mut)
    roll_mut = fit_rolling_var_series(r_mut)

    assert np.allclose(ewma_orig[: t0 + 1], ewma_mut[: t0 + 1], equal_nan=True)
    assert np.allclose(roll_orig[: t0 + 1], roll_mut[: t0 + 1], equal_nan=True)

    base = pd.Series(ewma_orig, index=ds.dates)
    f_orig, _ = build_causal_features(ds, "brent_price", base)

    ds_mut_ret = ds.returns.copy()
    ds_mut_ret.iloc[t0:] = ds_mut_ret.iloc[t0:] * 2.5 - 0.03
    ds_mut_px = ds.prices.copy()
    ds_mut_px.iloc[t0:] = ds_mut_px.iloc[t0:] * 1.5
    ds_mut = type(ds)(ds.dates, ds_mut_px, ds_mut_ret, ds.masked_nonpositive_entries)
    f_mut, _ = build_causal_features(ds_mut, "brent_price", pd.Series(ewma_mut, index=ds.dates))

    assert np.allclose(f_orig.iloc[: t0 + 1].to_numpy(), f_mut.iloc[: t0 + 1].to_numpy(), equal_nan=True)


def test_metrics_and_statistical_tests() -> None:
    rng = np.random.default_rng(0)
    y = rng.exponential(0.0004, size=500)
    assert np.all(qlike_loss(y, y) == 0.0)
    assert float(qlike_loss(y * 2.0, y).mean()) > 0.0

    loss_good = rng.normal(1.0, 0.2, size=500)
    loss_bad = loss_good + 0.3 + rng.normal(0.0, 0.1, size=500)
    dm, p = diebold_mariano_test(loss_good, loss_bad, horizon=1)
    assert dm < -5.0 and p < 1e-4

    mcs = model_confidence_set({"good": loss_good, "bad": loss_bad}, alpha=0.10, n_boot=200, seed=0)
    assert mcs["good"] == 1.0
    assert mcs["bad"] < 0.05

    viol = np.zeros(400, dtype=int)
    viol[::20] = 1
    _, p_k = kupiec_pof_test(viol, alpha=0.05)
    _, p_cc = christoffersen_cc_test(viol, alpha=0.05)
    assert p_k > 0.5 and p_cc > 0.2
    w_sc = winkler_interval_score(np.array([10.0, 12.0]), np.array([9.0, 9.0]), np.array([11.0, 11.0]), alpha=0.05)
    assert w_sc[0] == 2.0 and w_sc[1] > 2.0


def test_v2_paper_outputs_adaptive_calibration_and_figures() -> None:
    out = Path("outputs")
    required_csvs = [
        "main_results.csv",
        "pooled_results.csv",
        "subperiod_results.csv",
        "regime_results.csv",
        "interval_results.csv",
        "structural_params.csv",
        "robustness_ex_2020.csv",
    ]
    for f in required_csvs:
        p = out / f
        assert p.exists() and len(pd.read_csv(p)) > 0, f"Missing or empty {p}"

    # Verify downside spillover dominance in NET-GJR-Hard across all 4 commodities
    sp = pd.read_csv(out / "structural_params.csv")
    ph = sp[sp["variant"] == "NET-GJR-Hard"]
    assert len(ph) == 4
    assert (ph["delta_neg_mean"] > ph["delta_pos_mean"]).all()
    assert (ph["pct_refits_neg_gt_pos"] >= 75.0).all()

    # Verify Adaptive-FHS passes Kupiec unconditional coverage at 95% on ALL 4 commodities
    iv = pd.read_csv(out / "interval_results.csv")
    ad95 = iv[(iv["method"] == "Adaptive-FHS") & (iv["level_pct"] == 95) & (iv["model"] == "NET-GJR-Hard")]
    assert len(ad95) == 4
    assert (ad95["kupiec_p_interval"] > 0.50).all()

    # Verify all 5 publication figures exist
    figs = [
        "fig1_pooled_qlike_comparison.png",
        "fig2_asymmetric_spillover_params.png",
        "fig3_adaptive_fhs_calibration.png",
        "fig4_brent_price_intervals_95.png",
        "fig5_subperiod_regime_robustness.png",
    ]
    for fn in figs:
        fp = out / "figures" / fn
        assert fp.exists() and fp.stat().st_size > 15_000, f"Missing or tiny figure {fp}"
