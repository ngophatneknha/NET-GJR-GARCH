"""Publication-quality figures (300 DPI) for the v3 NET-GJR-D energy volatility paper."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 300,
        }
    )


def generate_all_paper_figures(output_dir: str | Path = "outputs") -> list[Path]:
    _set_style()
    out = Path(output_dir)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    pooled = pd.read_csv(out / "pooled_results.csv")
    params = pd.read_csv(out / "structural_params.csv")
    iv = pd.read_csv(out / "interval_results.csv")
    subp = pd.read_csv(out / "subperiod_results.csv")
    reg = pd.read_csv(out / "regime_results.csv")

    # ------------------------------------------------------------------
    # Figure 1: Pooled QLIKE across 4 commodities (12 models: 1986-2023 + NET-GJR-D)
    # ------------------------------------------------------------------
    models_plot = [
        "Rolling-250",
        "XGB-HAR (2023)",
        "SHAR (2015)",
        "GARCH-NN (2018)",
        "EWMA (1996)",
        "GJR-GARCH(1,1)-t (1993)",
        "GARCH(1,1)-t (1986)",
        "EGARCH(1,1)-t (1991)",
        "HAR-QLIKE (2009)",
        "NET-GJR-D",
        "DS-NET-GARCH",
        "GJR-OVX",
        "DS-NET-GARCH-OVX",
    ]
    colors = [
        "#9E9E9E", "#7E57C2", "#AB47BC", "#5C6BC0",
        "#78909C", "#455A64", "#546E7A", "#607D8B", "#2E7D32",
        "#1976D2", "#1565C0", "#00897B", "#0B3D91",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.4), sharey=True)
    for ax, h in zip(axes, (1, 5, 21)):
        sub = pooled[pooled["horizon"] == h].set_index("model").reindex(models_plot)
        y_pos = np.arange(len(models_plot))
        vals = sub["qlike"].to_numpy()
        mcs_p = sub["mcs_p"].to_numpy()
        bars = ax.barh(y_pos, vals, color=colors, edgecolor="white", height=0.72)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(models_plot)
        ax.invert_yaxis()
        ax.set_title(f"Horizon h = {h} day{'s' if h > 1 else ''}")
        ax.set_xlabel("Mean QLIKE Loss (lower is better)")
        x_max = vals.max() * 1.21
        ax.set_xlim(0, x_max)
        for bar, v, mp in zip(bars, vals, mcs_p):
            star = " ★" if mp >= 0.99 else (" *" if mp >= 0.10 else "")
            ax.text(v + x_max * 0.014, bar.get_y() + bar.get_height() / 2,
                    f"{v:.4f}{star}", va="center", ha="left", fontsize=8)
    fig.suptitle(
        "Out-of-Sample Volatility Forecast Accuracy vs Classical (1986–2009) & Modern (2015–2023) Baselines\n"
        "(Pooled Across 4 Energy Commodities, 2015–2026 | ★ = Rank #1 MCS p = 1.00; * = Inside 90% MCS)",
        fontsize=11.5, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    p1 = fig_dir / "fig1_pooled_qlike_comparison.png"
    fig.savefig(p1, bbox_inches="tight", dpi=300)
    plt.close(fig)
    saved.append(p1)

    # ------------------------------------------------------------------
    # Figure 2: Asymmetric Cross-Market Spillover (NET-GJR-Full: delta+ vs delta-)
    # ------------------------------------------------------------------
    ph = params[params["variant"] == "NET-GJR-Full"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    comms = ph["commodity"].tolist()
    x = np.arange(len(comms))
    w = 0.34
    dp = ph["delta_pos_mean"].to_numpy()
    dp_sd = ph["delta_pos_std"].to_numpy()
    dn = ph["delta_neg_mean"].to_numpy()
    dn_sd = ph["delta_neg_std"].to_numpy()
    pcts = ph["pct_refits_neg_gt_pos"].to_numpy()

    ax.bar(x - w / 2, dp, width=w, yerr=dp_sd, capsize=4, color="#42A5F5",
           label=r"Upside / Neutral Network Spillover ($\delta^+$)", edgecolor="white")
    ax.bar(x + w / 2, dn, width=w, yerr=dn_sd, capsize=4, color="#C62828",
           label=r"Downside Network Spillover ($\delta^-$ when $R^{\mathrm{net}}_{t-1} < 0$)", edgecolor="white")
    for xi, dnv, dns, pc in zip(x, dn, dn_sd, pcts):
        ax.text(xi + w / 2, dnv + dns + 0.0025, f"{pc:.0f}% refits\n($\\delta^- > \\delta^+$)",
                ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#8E0000")
    ax.set_xticks(x)
    ax.set_xticklabels(comms)
    ax.set_ylabel("Estimated Spillover Coefficient (mean ± 1 SD, 69 refits)")
    ax.set_title("Asymmetric Cross-Market Volatility Spillover Justifying Parsimonious NET-GJR-D")
    ax.set_ylim(0, max(dn + dn_sd) * 1.28)
    ax.legend(frameon=True, facecolor="white", loc="upper right")
    fig.tight_layout()
    p2 = fig_dir / "fig2_asymmetric_spillover_params.png"
    fig.savefig(p2, bbox_inches="tight", dpi=300)
    plt.close(fig)
    saved.append(p2)

    # ------------------------------------------------------------------
    # Figure 3: Static-FHS vs Adaptive Conformal FHS (95% Coverage & Kupiec p-value)
    # ------------------------------------------------------------------
    iv95 = iv[(iv["level_pct"] == 95) & (iv["model"] == "DS-NET-GARCH-OVX")]
    st = iv95[iv95["method"] == "Static-FHS"].set_index("commodity").reindex(comms)
    ad = iv95[iv95["method"] == "Adaptive-FHS"].set_index("commodity").reindex(comms)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3))
    x = np.arange(len(comms))
    bw = 0.34
    ax1.axhline(95.0, color="#2E7D32", ls="--", lw=1.2, label="Nominal Target (95.0%)")
    ax1.bar(x - bw / 2, st["coverage"] * 100, width=bw, color="#90A4AE", label="Static FHS (1999)")
    ax1.bar(x + bw / 2, ad["coverage"] * 100, width=bw, color="#0B3D91", label="Adaptive Conformal FHS")
    ax1.set_xticks(x)
    ax1.set_xticklabels(comms, rotation=12)
    ax1.set_ylim(93.0, 95.6)
    ax1.set_ylabel("Empirical Coverage (%)")
    ax1.set_title("95% Price Interval Coverage (DS-NET-GARCH-OVX)")
    ax1.legend(loc="lower right", frameon=True, facecolor="white")

    ax2.axhline(0.05, color="#C62828", ls="--", lw=1.2, label="5% Rejection Threshold")
    ax2.bar(x - bw / 2, st["kupiec_p_interval"], width=bw, color="#90A4AE", label="Static FHS (1999)")
    ax2.bar(x + bw / 2, ad["kupiec_p_interval"], width=bw, color="#0B3D91", label="Adaptive Conformal FHS")
    ax2.set_xticks(x)
    ax2.set_xticklabels(comms, rotation=12)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_ylabel("Kupiec POF p-value (higher = better calibration)")
    ax2.set_title("Kupiec Unconditional Coverage Test (95% Interval)")
    ax2.legend(loc="upper left", frameon=True, facecolor="white")
    fig.tight_layout()
    p3 = fig_dir / "fig3_adaptive_fhs_calibration.png"
    fig.savefig(p3, bbox_inches="tight", dpi=300)
    plt.close(fig)
    saved.append(p3)

    # ------------------------------------------------------------------
    # Figure 4: Brent Crude 95% Adaptive-FHS Price Prediction Interval (2020-2026)
    # ------------------------------------------------------------------
    iv_net = pd.read_csv(out / "forecasts" / "brent_price_interval95_DS-NET-GARCH-OVX.csv", parse_dates=["date"])
    iv_roll = pd.read_csv(out / "forecasts" / "brent_price_interval95_Rolling-250.csv", parse_dates=["date"])
    iv_net = iv_net[iv_net["date"] >= "2020-01-01"]
    iv_roll = iv_roll[iv_roll["date"] >= "2020-01-01"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    ax1.fill_between(iv_net["date"], iv_net["lo_95"], iv_net["hi_95"], color="#0B3D91", alpha=0.22,
                     label="DS-NET-GARCH-OVX 95% Price Interval (Adaptive Conformal FHS)")
    ax1.plot(iv_net["date"], iv_net["price"], color="#111111", lw=1.0, label="Actual Brent Spot Price (USD/bbl)")
    ax1.set_ylabel("Brent Price (USD/barrel)")
    ax1.set_title("Brent Crude Out-of-Sample 95% Price Prediction Interval (2020–2026)")
    ax1.legend(loc="upper left", frameon=True, facecolor="white")

    w_net = (iv_net["hi_95"] - iv_net["lo_95"]) / iv_net["price"] * 100.0
    w_roll = (iv_roll["hi_95"] - iv_roll["lo_95"]) / iv_roll["price"] * 100.0
    ax2.plot(iv_net["date"], w_net, color="#0B3D91", lw=1.1, label="DS-NET-GARCH-OVX Width (%)")
    ax2.plot(iv_roll["date"], w_roll, color="#9E9E9E", lw=1.0, ls="--", label="Rolling-250 Width (%)")
    ax2.set_ylabel("Interval Width\n(% of Price)")
    ax2.set_xlabel("Date")
    ax2.legend(loc="upper right", frameon=True, facecolor="white")
    fig.tight_layout()
    p4 = fig_dir / "fig4_brent_price_intervals_95.png"
    fig.savefig(p4, bbox_inches="tight", dpi=300)
    plt.close(fig)
    saved.append(p4)

    # ------------------------------------------------------------------
    # Figure 5: Subperiod & Regime Robustness (NET-GJR-D vs Modern Baselines)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5))
    sp_order = ["Pre-COVID (2015-2019)", "Crisis (2020-2022)", "Recent (2023-2026)"]
    sp21 = subp[(subp["horizon"] == 21) & (subp["subperiod"].isin(sp_order))].pivot_table(
        index="subperiod", columns="model", values="imp_vs_gjr_pct", aggfunc="mean"
    ).reindex(sp_order)
    x = np.arange(len(sp_order))
    bw = 0.20
    ax1.axhline(0, color="black", lw=0.8)
    ax1.bar(x - 1.5 * bw, sp21["HAR-QLIKE (2009)"], width=bw, color="#2E7D32", label="HAR-QLIKE (2009)")
    ax1.bar(x - 0.5 * bw, sp21["DS-NET-GARCH"], width=bw, color="#1976D2", label="DS-NET-GARCH")
    ax1.bar(x + 0.5 * bw, sp21["GJR-OVX"], width=bw, color="#00897B", label="GJR-OVX (control)")
    ax1.bar(x + 1.5 * bw, sp21["DS-NET-GARCH-OVX"], width=bw, color="#0B3D91", label="DS-NET-GARCH-OVX (proposed)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Pre-COVID\n(2015–2019)", "Crisis\n(2020–2022)", "Recent\n(2023–2026)"])
    ax1.set_ylabel("QLIKE Improvement vs GJR-GARCH (%)")
    ax1.set_title("Stability Across Market Eras (h = 21 days)")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8)

    rg_order = ["Low-Vol (Calm)", "Mid-Vol (Normal)", "High-Vol (Stress)"]
    rg5 = reg[reg["horizon"] == 5].pivot_table(
        index="regime", columns="model", values="imp_vs_gjr_pct", aggfunc="mean"
    ).reindex(rg_order)
    x2 = np.arange(len(rg_order))
    ax2.axhline(0, color="black", lw=0.8)
    ax2.bar(x2 - 1.5 * bw, rg5["HAR-QLIKE (2009)"], width=bw, color="#2E7D32", label="HAR-QLIKE (2009)")
    ax2.bar(x2 - 0.5 * bw, rg5["DS-NET-GARCH"], width=bw, color="#1976D2", label="DS-NET-GARCH")
    ax2.bar(x2 + 0.5 * bw, rg5["GJR-OVX"], width=bw, color="#00897B", label="GJR-OVX (control)")
    ax2.bar(x2 + 1.5 * bw, rg5["DS-NET-GARCH-OVX"], width=bw, color="#0B3D91", label="DS-NET-GARCH-OVX (proposed)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Low-Vol\n(Calm)", "Mid-Vol\n(Normal)", "High-Vol\n(Stress)"])
    ax2.set_ylabel("QLIKE Improvement vs GJR-GARCH (%)")
    ax2.set_title("Stability Across Volatility Regimes (h = 5 days)")
    ax2.legend(loc="lower left", frameon=True, facecolor="white", fontsize=8)

    fig.tight_layout()
    p5 = fig_dir / "fig5_subperiod_regime_robustness.png"
    fig.savefig(p5, bbox_inches="tight", dpi=300)
    plt.close(fig)
    saved.append(p5)

    return saved


if __name__ == "__main__":
    for p in generate_all_paper_figures():
        print("Saved:", p)
