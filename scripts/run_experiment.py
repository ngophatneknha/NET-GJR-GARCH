"""Run the complete clean v2 NET-GJR-GARCH paper experiment and print summary tables."""
from __future__ import annotations

import time
import pandas as pd

from net_gjr_garch.experiment import MODEL_ORDER, run_full_volatility_paper


def main() -> None:
    t0 = time.time()
    tables = run_full_volatility_paper(refit_step=60)
    elapsed = time.time() - t0
    print(f"Completed v2 clean NET-GJR-GARCH experiment in {elapsed:.1f}s\n")

    print("=== TABLE 1: POOLED PANEL RESULTS (FULL OOS & EX-2020) ===")
    pr = tables["pooled_results"]
    for h in (1, 5, 21):
        print(f"\n-- Horizon h = {h} trading day(s) --")
        sub = pr[pr["horizon"] == h].set_index("model").reindex(MODEL_ORDER).reset_index()
        print(
            sub[["model", "qlike", "imp_vs_gjr_pct", "p_vs_gjr", "imp_vs_garch_pct", "qlike_ex2020", "imp_vs_gjr_ex2020_pct", "mcs_p"]]
            .round(4)
            .to_string(index=False)
        )

    print("\n=== TABLE 2: STRUCTURAL ECONOMETRIC PARAMETERS (HARD & ML GATE) ===")
    print(
        tables["structural_params"][["commodity", "variant", "alpha_mean", "gamma_mean", "beta_mean", "delta_pos_mean", "delta_neg_mean", "pct_refits_neg_gt_pos", "asymmetry_ratio", "nu_mean"]]
        .round(4)
        .to_string(index=False)
    )

    print("\n=== TABLE 3: 95% PRICE INTERVALS — STATIC FHS vs ADAPTIVE CONFORMAL FHS ===")
    iv = tables["interval_results"]
    iv95 = iv[(iv["level_pct"] == 95) & (iv["model"].isin(["GJR-GARCH(1,1)-t", "NET-GJR-Hard", "NET-GJR-ML"]))]
    print(
        iv95[["method", "commodity", "model", "coverage", "kupiec_p_interval", "cc_p_interval", "kupiec_p_var", "winkler_ret_pct", "winkler_imp_vs_gjr_pct", "p_winkler_vs_gjr"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
