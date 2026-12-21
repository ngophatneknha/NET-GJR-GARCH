"""Run the complete v3 NET-GJR-D study against classical (1986-2009) and modern (2015-2023) baselines."""
from __future__ import annotations

import time
from net_gjr_garch.experiment import MODEL_ORDER, run_full_volatility_paper


def main() -> None:
    t0 = time.time()
    tables = run_full_volatility_paper(refit_step=60)
    print(f"Completed v3 study in {time.time() - t0:.1f}s\n")

    pr = tables["pooled_results"]
    for h in (1, 5, 21):
        print(f"\n=== POOLED PANEL h = {h} (4 COMMODITIES) ===")
        sub = pr[pr["horizon"] == h].set_index("model").reindex(MODEL_ORDER).reset_index()
        print(
            sub[["model", "qlike", "imp_vs_gjr_pct", "p_vs_gjr", "qlike_ex2020", "imp_vs_gjr_ex2020_pct", "mcs_p"]]
            .round(4)
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
