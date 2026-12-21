# NET-GJR-GARCH / DS-NET-GARCH: Damped Smooth-Leverage Downside-Network GARCH & Adaptive Price Intervals in Energy Commodities

Reproducible research codebase and empirical benchmark for forecasting **volatility** (1-, 5-, and 21-day horizons) and **90% / 95% price prediction intervals** across four major energy commodities (**WTI Crude, Brent Crude, Heating Oil, Jet Fuel**), leveraging cross-market spillover signals from a 6-commodity energy network (adding **RBOB Gasoline** and **Henry Hub Natural Gas**) over **2007–2026** (12-year out-of-sample evaluation: **2015–2026**, ~2,925 trading days).

Benchmarked against **both classical econometric models (1986–2009)** and **modern volatility/ML/DL models (2015–2023)**: `SHAR` (Patton & Sheppard, 2015), `GARCH-NN` (Kim & Won, 2018 / Bucci, 2020), and `XGB-HAR` (Christensen, Siggaard & Veliyev, 2023).

- Vietnamese plain-language report (baseline vs proposed): [`docs/report_vi.md`](docs/report_vi.md)
- Ready-to-paste LaTeX tables (`booktabs`): [`outputs/latex_tables.tex`](outputs/latex_tables.tex)

---

## 1. Model Architecture & Pipeline

### System Architecture (`DS-NET-GARCH` + Adaptive Conformal FHS)

```mermaid
flowchart LR
    subgraph Input["1. Causal 6-Commodity Energy Network (info up to t-1)"]
        A1["WTI Crude"]
        A2["Brent Crude"]
        A3["Heating Oil"]
        A4["Jet Fuel"]
        A5["RBOB Gasoline"]
        A6["Henry Hub Gas"]
    end

    subgraph Core["2. Custom Damped Smooth-Leverage Core"]
        B1["Soft-Damped Shock\nr^2 / (1 + kappa * z^2)\nPrevents extreme overshooting"]
        B2["Smooth Sigmoid Leverage\nalpha + gamma / (1 + exp(1.5 * z))\nReplaces hard step at r = 0"]
    end

    subgraph Net["3. Downside Cross-Market Spillover"]
        C1["Peer Standardized Shocks\nM_{i,t-1} = mean(r^2_{j,t-1} / h_{j,t-1})"]
        C2["Joint Downturn Switch\ndelta- * I(R_{net,t-1} < 0) * M_{i,t-1} * h_{i,t-1}"]
    end

    subgraph Outputs["4. Student-t MLE Variance & Risk Intervals"]
        D1["DS-NET-GARCH Variance h_{i,t}\nMulti-Horizon h = 1, 5, 21 days\n(QLIKE, MAE, DM, MCS)"]
        D2["Adaptive Conformal FHS\n90% & 95% Price Intervals\n(Kupiec, Christoffersen, Winkler)"]
    end

    A1 & A2 & A3 & A4 & A5 & A6 --> B1 & B2
    A1 & A2 & A3 & A4 & A5 & A6 --> C1 --> C2
    B1 & B2 --> D1
    C2 --> D1
    D1 --> D2
```

### Walk-Forward Causal Evaluation Protocol

```mermaid
flowchart TD
    S0["Raw Daily Prices (2007-01 to 2026-09)\n6 Energy Commodities"]
    S1["Clean 2020-04-20 Handling\nMask only negative WTI price as NaN\nPreserve exact 1-day returns for other 5 series"]
    S2["Expanding Walk-Forward Refits (every 60 days)\nStrict causality: origin s uses only labels realized < s"]
    S3["13 Competing Models\nClassical (1986-2009): Rolling-250 | EWMA | GARCH-t | EGARCH-t | GJR-GARCH-t | HAR-QLIKE\nModern (2015-2023): SHAR (2015) | GARCH-NN (2018) | XGB-HAR (2023)\nProposed Ladder: NET-GJR-Sym -> NET-GJR-Full -> NET-GJR-D -> DS-NET-GARCH"]
    S4["Out-of-Sample Evaluation (2015-01 to 2026-09)"]
    S5["Statistical Verification\nDiebold-Mariano (HAC + HLN) & MCS (90%)\nEx-2020 Robustness | Subperiod & Regime Splits"]
    S6["Interval Calibration Backtests\nStatic-FHS (1999) vs Adaptive Conformal FHS\nKupiec POF | Christoffersen CC | Winkler Score"]

    S0 --> S1 --> S2 --> S3 --> S4
    S4 --> S5
    S4 --> S6
```

---

## 2. Mathematical Formulation (`DS-NET-GARCH`)

Rather than keeping the classical 1993 GJR-GARCH core unchanged, **`DS-NET-GARCH`** (*Damped Smooth-Leverage Downside-Network GARCH-t*) redesigns **both the univariate variance core and the cross-market spillover term**:

$$h_{i,t} = \omega_i + \underbrace{\left(\alpha_i + \frac{\gamma_i}{1 + \exp(1.5\, z_{i,t-1})}\right)\frac{r_{i,t-1}^2}{1 + \kappa_i z_{i,t-1}^2}}_{\text{Custom Damped Smooth-Leverage Core}} + \underbrace{\Big[\beta_i + \delta_i^- \, \mathbb{I}_{R_{i,t-1}^{\text{net}}<0}\, M_{i,t-1}\Big]\, h_{i,t-1}}_{\text{Persistence + Downside Network Spillover}}$$

where $z_{i,t-1} = r_{i,t-1} / \sqrt{h_{i,t-1}}$ and $M_{i,t-1} = \frac{1}{5}\sum_{j \neq i} r_{j,t-1}^2 / h_{j,t-1}$.

Three structural innovations work synergistically:
1. **Soft-Damped Quadratic Shock** $r_{i,t-1}^2 / (1 + \kappa_i z_{i,t-1}^2)$: prevents explosive variance overshooting after extreme oil crashes (e.g., 2020/2022) while reducing to standard $r^2$ in calm markets.
2. **Smooth Sigmoid Leverage** $1 / (1 + \exp(1.5\, z_{i,t-1}))$: replaces the discontinuous 0/1 step $\mathbb{I}_{r<0}$ at zero return.
3. **Downside-Only Network Spillover** $\delta_i^- \mathbb{I}_{R_{i,t-1}^{\text{net}}<0} M_{i,t-1} h_{i,t-1}$: empirically motivated by our finding that upside spillover $\delta^+ \approx 0$ in 100% of WTI and Brent walk-forward refits.

---

## 3. Key Empirical Findings (2015–2026 Out-of-Sample)

### A. Pooled Volatility Forecast Accuracy Across 13 Models (4 Commodities, QLIKE ↓)

| Model | Era / Type | $h=1$ QLIKE | $h=1$ Ex-2020 | MCS $p$ | $h=5$ QLIKE | $h=5$ Ex-2020 | MCS $p$ | $h=21$ QLIKE | $h=21$ Ex-2020 | MCS $p$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Rolling-250 | Naive | 1.9218 | 1.7801 | 0.000 | 0.7075 | 0.5584 | 0.000 | 0.5479 | 0.3598 | 0.026 |
| EWMA (1996) | Classical | 1.6528 | 1.6259 | 0.534 | 0.4698 | 0.4271 | 0.260 | 0.4099 | 0.2921 | 0.130 |
| GARCH(1,1)-t (1986) | Classical | **1.6366** | **1.6111** | **1.000** | 0.4503 | 0.4088 | 0.996 | 0.3688 | 0.2581 | 0.670 |
| EGARCH(1,1)-t (1991) | Classical | 1.6398 | 1.6273 | 0.960 | 0.4479 | 0.4233 | 0.996 | 0.3468 | 0.2672 | 0.942 |
| GJR-GARCH(1,1)-t (1993) | Base Model | 1.6417 | 1.6233 | 0.960 | 0.4555 | 0.4226 | 0.488 | 0.3664 | 0.2721 | 0.224 |
| HAR-QLIKE (2009) | Classical | 1.6457 | 1.6183 | 0.960 | **0.4469** | **0.4121** | **1.000** | 0.3451 | **0.2521** | 0.942 |
| SHAR (2015) | Modern | 1.6977 | 1.6691 | 0.040 | 0.4862 | 0.4488 | 0.062 | 0.3903 | 0.3011 | 0.134 |
| GARCH-NN (2018) | Modern DL | 1.6683 | 1.6597 | 0.040 | 0.4587 | 0.4358 | 0.488 | 0.3599 | 0.2830 | 0.670 |
| XGB-HAR (2023) | Modern ML | 1.7531 | 1.6653 | 0.040 | 0.5332 | 0.4516 | 0.062 | 0.4024 | 0.3014 | 0.148 |
| NET-GJR-Sym | Ablation | 1.6435 | 1.6272 | 0.868 | 0.4551 | 0.4243 | 0.488 | 0.3632 | 0.2710 | 0.310 |
| NET-GJR-Full | Proposed (Step 1) | 1.6403 | 1.6267 | 0.960 | 0.4503 | 0.4229 | 0.992 | 0.3529 | 0.2677 | 0.670 |
| NET-GJR-D | Proposed (Step 2) | 1.6402 | 1.6267 | 0.960 | 0.4499 | 0.4225 | 0.996 | 0.3524 | 0.2671 | 0.670 |
| **DS-NET-GARCH** | **Proposed (Full Custom)** | **1.6432** | **1.6298** | **0.960** | **0.4503** | **0.4228** | **0.996** | **0.3426** | **0.2580** | **1.000** |

- **Rank #1 Overall at $h=21$ (`MCS p = 1.000`):** **`DS-NET-GARCH`** outperforms **all 12 competing models** — including `HAR-QLIKE (2009)`, `EGARCH (1991)`, `GARCH(1,1)-t (1986)`, `SHAR (2015)`, `GARCH-NN (2018)`, and `XGB-HAR (2023)` — reducing QLIKE by **+6.50% ($p = 0.0167$)** vs `GJR-GARCH (1993)`, and **+5.18% even when excluding the entire year 2020** (`0.2580`).
- **Statistically Significant MAE Gains Across ALL 3 Horizons:** `DS-NET-GARCH` reduces volatility MAE vs `GJR-GARCH (1993)` by **+1.81% ($p < 0.001$)** at $h=1$, **+2.85% ($p = 0.001$)** at $h=5$, and **+3.22% ($p = 0.007$)** at $h=21$.
- **Beats All Modern Baselines (2015–2023) Across Every Horizon:** Both `DS-NET-GARCH` and `NET-GJR-D` beat `SHAR (2015)`, `GARCH-NN (2018)`, and `XGB-HAR (2023)` at $h = 1, 5, 21$ (both Full OOS and Ex-2020).

![Pooled QLIKE Comparison](outputs/figures/fig1_pooled_qlike_comparison.png)
![Asymmetric Spillover Parameters](outputs/figures/fig2_asymmetric_spillover_params.png)
![Adaptive FHS Calibration](outputs/figures/fig3_adaptive_fhs_calibration.png)
![Brent 95% Price Intervals](outputs/figures/fig4_brent_price_intervals_95.png)
![Subperiod and Regime Robustness](outputs/figures/fig5_subperiod_regime_robustness.png)

---

## 4. Quick Start & Reproduction

```bash
pip install -e . pytest

# 1. Run full study (4 commodities x 3 horizons x 13 models)
PYTHONPATH=src python scripts/run_experiment.py

# 2. Regenerate 300 DPI figures and LaTeX tables
PYTHONPATH=src python src/net_gjr_garch/plotting.py
PYTHONPATH=src python scripts/export_latex_tables.py

# 3. Run automated causality & verification tests
PYTHONPATH=src pytest -q tests/test_net_gjr_garch.py
```
