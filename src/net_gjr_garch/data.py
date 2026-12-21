"""Causal data loading and feature engineering for 6-commodity energy volatility forecasting.

Handles the historic negative WTI price on 2020-04-20 (-36.98 USD/bbl) cleanly:
- Preserves 2020-04-20 for Brent, Heating Oil, Jet Fuel, Gasoline, and Henry Hub so no artificial
  2-day return jump is introduced into those 5 series.
- Masks only WTI's non-positive price on 2020-04-20 as NaN, yielding NaN returns solely for WTI
  on 2020-04-20 and 2020-04-21 (excluded from WTI likelihood and OOS evaluation).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

TARGET_COMMODITIES: List[str] = [
    "wti_price",
    "brent_price",
    "heating_oil_price",
    "jet_fuel_price",
]

ALL_COMMODITIES: List[str] = [
    "wti_price",
    "brent_price",
    "heating_oil_price",
    "jet_fuel_price",
    "gasoline_price",
    "henry_hub_price",
]

COMMODITY_LABELS: Dict[str, str] = {
    "wti_price": "WTI Crude",
    "brent_price": "Brent Crude",
    "heating_oil_price": "Heating Oil",
    "jet_fuel_price": "Jet Fuel",
    "gasoline_price": "RBOB Gasoline",
    "henry_hub_price": "Henry Hub Gas",
}


@dataclass(frozen=True)
class EnergyVolatilityDataset:
    dates: pd.DatetimeIndex
    prices: pd.DataFrame               # positive prices (NaN only where price <= 0, e.g. WTI 2020-04-20)
    returns: pd.DataFrame              # daily 1-day log-returns (NaN only for WTI 2020-04-20 & 2020-04-21)
    masked_nonpositive_entries: Dict[str, List[str]]


def load_energy_volatility_data(
    csv_path: str | Path = "data/raw/energy_commodities_2007_2026.csv",
) -> EnergyVolatilityDataset:
    """Load the 6-commodity daily energy dataset without distorting other series on 2020-04-20."""
    df = pd.read_csv(csv_path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    df = df.set_index("date")
    px = df[ALL_COMMODITIES].copy()

    # Record and mask any non-positive prices per column (only WTI on 2020-04-20)
    masked_entries: Dict[str, List[str]] = {}
    for col in ALL_COMMODITIES:
        bad = px[col] <= 0
        if bad.any():
            masked_entries[col] = [d.strftime("%Y-%m-%d") for d in px.index[bad]]
            px.loc[bad, col] = np.nan

    # Strictly causal forward-fill ONLY for missing auxiliary prices (gasoline: 2 NaNs, henry_hub: 38 NaNs)
    # Do NOT forward-fill target non-positive prices (like WTI 2020-04-20), keep them NaN so returns are honest.
    for col in ("gasoline_price", "henry_hub_price"):
        px[col] = px[col].ffill()

    # Drop leading rows before all series start (if any)
    first_valid = max(px[c].first_valid_index() for c in ALL_COMMODITIES)
    px = px.loc[first_valid:].copy()

    # Compute exact 1-day log-returns without bridging over NaNs (fill_method=None)
    lp = np.log(px)
    ret = lp.diff()
    # Drop the very first row where all returns are NaN
    ret = ret.iloc[1:].copy()
    px = px.loc[ret.index].copy()

    return EnergyVolatilityDataset(
        dates=ret.index,
        prices=px,
        returns=ret,
        masked_nonpositive_entries=masked_entries,
    )


def build_target_realized_variance(returns: pd.Series, horizon: int) -> pd.Series:
    """Average daily realized variance over [t, t+1, ..., t+horizon-1]:
        y_{t,h} = (1/h) * sum_{j=0}^{h-1} r_{t+j}^2
    If any return in the window is NaN (e.g. WTI on 2020-04-20/21), the target is NaN (excluded).
    """
    r2 = returns.pow(2)
    if horizon == 1:
        return r2.copy()
    return r2.iloc[::-1].rolling(horizon, min_periods=horizon).mean().iloc[::-1]


def build_causal_features(
    dataset: EnergyVolatilityDataset,
    target_col: str,
    base_var: pd.Series,
) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """Build strictly causal features at index t using ONLY information up to t-1."""
    # For feature computation only, fill rare NaN returns (WTI 2020-04-20/21) with 0.0 AFTER shifting
    ret_raw = dataset.returns
    ret = ret_raw.fillna(0.0)
    px = dataset.prices.ffill()
    r_own = ret[target_col]
    eps = 1e-8

    rv1 = r_own.pow(2).shift(1)
    rv5 = r_own.pow(2).rolling(5).mean().shift(1)
    rv21 = r_own.pow(2).rolling(21).mean().shift(1)
    rv63 = r_own.pow(2).rolling(63).mean().shift(1)

    h_base = base_var.clip(lower=eps)
    h_prev = h_base.shift(1).clip(lower=eps)
    z_prev = (r_own.shift(1) / np.sqrt(h_prev)).clip(-10.0, 10.0)

    # 1. Own multi-scale (HAR-style) & asymmetry features
    f_own = pd.DataFrame(
        {
            "log_rv1": np.log(rv1 + eps),
            "log_rv5": np.log(rv5 + eps),
            "log_rv21": np.log(rv21 + eps),
            "log_rv63": np.log(rv63 + eps),
            "abs_z_prev": z_prev.abs(),
            "neg_z_prev": np.minimum(z_prev, 0.0).abs(),
            "own_ret5_neg": np.minimum(r_own.rolling(5).sum().shift(1), 0.0).abs(),
        },
        index=ret.index,
    )

    # 2. Cross-market spillover & spread features
    others = [c for c in ALL_COMMODITIES if c != target_col]
    other_r2_1 = pd.DataFrame({c: ret[c].pow(2).shift(1) for c in others}, index=ret.index)
    other_rv5 = pd.DataFrame({c: ret[c].pow(2).rolling(5).mean().shift(1) for c in others}, index=ret.index)
    other_rv63 = pd.DataFrame({c: ret[c].pow(2).rolling(63).mean().shift(1) for c in others}, index=ret.index)

    rel_1 = np.log((other_r2_1 + eps) / (other_rv63 + eps))
    rel_5 = np.log((other_rv5 + eps) / (other_rv63 + eps))

    wti_brent_sp = (np.log(px["brent_price"]) - np.log(px["wti_price"])).shift(1)
    crack_ho = (np.log(px["heating_oil_price"] * 42.0) - np.log(px["wti_price"])).shift(1)

    f_cross = pd.DataFrame(
        {
            "x_all_shock1": rel_1.mean(axis=1),
            "x_all_shock5": rel_5.mean(axis=1),
            "x_neg_breadth": (ret[others].shift(1) < 0).mean(axis=1),
            "x_peer_ret1": ret[others].shift(1).mean(axis=1),
            "x_peer_ret5": ret[others].rolling(5).sum().shift(1).mean(axis=1),
            "x_spread_move5": wti_brent_sp.diff(5).abs(),
            "x_crack_move5": crack_ho.diff(5).abs(),
        },
        index=ret.index,
    )

    # 3. Regime / state & calendar features
    vol_ratio_5_63 = np.log((rv5 + eps) / (rv63 + eps))
    all_rv5_norm = pd.DataFrame(
        {c: np.log((ret[c].pow(2).rolling(5).mean().shift(1) + eps) / (ret[c].pow(2).rolling(63).mean().shift(1) + eps))
         for c in ALL_COMMODITIES},
        index=ret.index,
    )
    market_stress = all_rv5_norm.mean(axis=1)
    market_disp = all_rv5_norm.std(axis=1)

    f_regime = pd.DataFrame(
        {
            "reg_vol_ratio": vol_ratio_5_63,
            "reg_market_stress": market_stress,
            "reg_market_disp": market_disp,
            "cal_monday": (ret.index.dayofweek == 0).astype(float),
        },
        index=ret.index,
    )

    features = pd.concat([f_own, f_cross, f_regime], axis=1)
    groups = {
        "own": list(f_own.columns),
        "cross": list(f_cross.columns),
        "regime": list(f_regime.columns),
    }
    return features, groups
