"""Export publication-ready LaTeX tables (booktabs) for v3 NET-GJR-D with 1986-2023 baselines."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

OUT = Path("outputs")


def _fmt_p(p: float) -> str:
    if p < 0.01:
        return f"{p:.4f}***"
    if p < 0.05:
        return f"{p:.4f}**"
    if p < 0.10:
        return f"{p:.4f}*"
    return f"{p:.4f}"


def main() -> None:
    pooled = pd.read_csv(OUT / "pooled_results.csv")
    params = pd.read_csv(OUT / "structural_params.csv")
    iv = pd.read_csv(OUT / "interval_results.csv")

    lines = [
        "% Auto-generated LaTeX tables for v3 NET-GJR-D paper (requires \\usepackage{booktabs})",
        "",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Out-of-sample volatility forecast performance pooled across WTI, Brent, Heating Oil, and Jet Fuel (2015--2026) against classical (1986--2009) and modern (2015--2023) baselines. Lower QLIKE is better.}",
        r"\label{tab:pooled_results}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l rrr rrr rrr}",
        r"\toprule",
        r" & \multicolumn{3}{c}{$h = 1$ day} & \multicolumn{3}{c}{$h = 5$ days} & \multicolumn{3}{c}{$h = 21$ days} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
        r"Model & QLIKE & Ex-2020 & MCS $p$ & QLIKE & Ex-2020 & MCS $p$ & QLIKE & Ex-2020 & MCS $p$ \\",
        r"\midrule",
    ]
    order = [
        "Rolling-250", "EWMA (1996)", "GARCH(1,1)-t (1986)", "EGARCH(1,1)-t (1991)",
        "GJR-GARCH(1,1)-t (1993)", "HAR-QLIKE (2009)", "SHAR (2015)",
        "GARCH-NN (2018)", "XGB-HAR (2023)", "NET-GJR-Sym", "NET-GJR-Full",
        "NET-GJR-D", "DS-NET-GARCH", "GJR-OVX", "DS-NET-GARCH-OVX",
    ]
    for m in order:
        cells = [m.replace("_", r"\_")]
        for h in (1, 5, 21):
            r = pooled[(pooled["horizon"] == h) & (pooled["model"] == m)].iloc[0]
            q_str = f"\\textbf{{{r['qlike']:.4f}}}" if r["mcs_p"] >= 0.999 else f"{r['qlike']:.4f}"
            cells.extend([q_str, f"{r['qlike_ex2020']:.4f}", f"{r['mcs_p']:.3f}"])
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
        "",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Walk-forward parameter estimates of NET-GJR-Full (verifying $\delta^+ \approx 0$) and parsimonious NET-GJR-D across 69 refits (2009--2026).}",
        r"\label{tab:structural_params}",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Commodity & Variant & $\alpha$ & $\gamma$ & $\beta$ & $\delta^+$ & $\delta^-$ & $\%(\delta^- > \delta^+)$ & $\nu$ \\",
        r"\midrule",
    ])
    for _, r in params.iterrows():
        lines.append(
            f"{r['commodity']} & {r['variant']} & {r['alpha_mean']:.4f} & {r['gamma_mean']:.4f} & {r['beta_mean']:.4f} "
            f"& {r['delta_pos_mean']:.4f} & \\textbf{{{r['delta_neg_mean']:.4f}}} "
            f"& {r['pct_refits_neg_gt_pos']:.1f}\\% & {r['nu_mean']:.1f} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{95\% one-day-ahead price prediction intervals (2015--2026) using Adaptive Conformal FHS.}",
        r"\label{tab:price_intervals}",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Commodity & Model & Coverage & Kupiec $p$ & CC $p$ & Winkler (\%) & DM $p$ vs GJR \\",
        r"\midrule",
    ])
    iv95 = iv[(iv["method"] == "Adaptive-FHS") & (iv["level_pct"] == 95) & (iv["model"].isin(["GJR-GARCH(1,1)-t (1993)", "GARCH-NN (2018)", "XGB-HAR (2023)", "GJR-OVX", "DS-NET-GARCH", "DS-NET-GARCH-OVX"]))]
    for _, r in iv95.iterrows():
        lines.append(
            f"{r['commodity']} & {r['model']} & {r['coverage']*100:.2f}\\% & {r['kupiec_p_interval']:.3f} "
            f"& {r['cc_p_interval']:.3f} & {r['winkler_ret_pct']:.3f} & {_fmt_p(r['p_winkler_vs_gjr'])} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    (OUT / "latex_tables.tex").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote", OUT / "latex_tables.tex")


if __name__ == "__main__":
    main()
