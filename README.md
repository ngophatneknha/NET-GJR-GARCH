# NET-GJR-GARCH: Parsimonious Downside Cross-Market Volatility Spillovers & Adaptive Price Intervals in Energy Commodities

Reproducible research codebase and empirical benchmark for forecasting **volatility** (1-, 5-, and 21-day horizons) and **90% / 95% price prediction intervals** across four major energy commodities (**WTI Crude, Brent Crude, Heating Oil, Jet Fuel**), leveraging cross-market spillover signals from a 6-commodity energy network (adding **RBOB Gasoline** and **Henry Hub Natural Gas**) over **2007–2026** (12-year out-of-sample evaluation: **2015–2026**, ~2,925 trading days).

Benchmarked against **both classical econometric models (1986–2009)** and **modern volatility/ML models (2015–2023)**: `SHAR` (Patton & Sheppard, 2015), `GARCH-NN` (Kim & Won, 2018 / Bucci, 2020), and `XGB-HAR` (Christensen, Siggaard & Veliyev, 2023).

- Vietnamese plain-language report (baseline vs proposed): [`docs/report_vi.md`](docs/report_vi.md)
- Ready-to-paste LaTeX tables (`booktabs`): [`outputs/latex_tables.tex`](outputs/latex_tables.tex)

---

## 1. Model Architecture & Pipeline

### System Architecture (`NET-GJR-D` + Adaptive Conformal FHS)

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

    subgraph Stage1["2. Peer Standardized Shocks & Downside Switch"]
        B1["Univariate GJR-GARCH(1,1)-t\nCausal Variance h_{j,t-1}"]
        B2["Network Shock Index\nM_{i,t-1} = mean(r^2_{j,t-1} / h_{j,t-1})"]
        B3["Joint Downturn Switch\nI(R_{net,t-1} < 0)"]
    end

    subgraph Stage2["3. Parsimonious NET-GJR-D Variance Equation"]
        C1["Own Persistence & Leverage\nomega + (alpha + gamma * I_{r<0}) r^2 + beta * h"]
        C2["Downside-Only Network Spillover\ndelta- * I(R_{net,t-1} < 0) * M_{i,t-1} * h_{i,t-1}"]
        C3["Student-t MLE\nConditional Variance h_{i,t}"]
    end

    subgraph Outputs["4. Forecasts & Risk Intervals"]
        D1["Multi-Horizon Volatility\nh = 1, 5, 21 trading days\n(QLIKE, MAE, DM, MCS)"]
        D2["Adaptive Conformal FHS\n90% & 95% Price Intervals\n(Kupiec, Christoffersen, Winkler)"]
    end

    A1 & A2 & A3 & A4 & A5 & A6 --> B1
    B1 --> B2
    A1 & A2 & A3 & A4 & A5 & A6 --> B3
    B2 --> C2
    B3 --> C2
    C1 --> C3
    C2 --> C3
    C3 --> D1
    C3 --> D2
```

### Walk-Forward Causal Evaluation Protocol

```mermaid
flowchart TD
    S0["Raw Daily Prices (2007-01 to 2026-09)\n6 Energy Commodities"]
    S1["Clean 2020-04-20 Handling\nMask only negative WTI price as NaN\nPreserve exact 1-day returns for other 5 series"]
    S2["Expanding Walk-Forward Refits (every 60 days)\nStrict causality: origin s uses only labels realized < s"]
    S3["12 Competing Models\nClassical (1986-2009): Rolling-250 | EWMA | GARCH-t | EGARCH-t | GJR-GARCH-t | HAR-QLIKE\nModern (2015-2023): SHAR (2015) | GARCH-NN (2018) | XGB-HAR (2023)\nProposed Family: NET-GJR-Sym | NET-GJR-Full | NET-GJR-D"]
    S4["Out-of-Sample Evaluation (2015-01 to 2026-09)"]
    S5["Statistical Verification\nDiebold-Mariano (HAC + HLN) & MCS (90%)\nEx-2020 Robustness | Subperiod & Regime Splits"]
    S6["Interval Calibration Backtests\nStatic-FHS (1999) vs Adaptive Conformal FHS\nKupiec POF | Christoffersen CC | Winkler Score"]

    S0 --> S1 --> S2 --> S3 --> S4
    S4 --> S5
    S4 --> S6
```

---

## 2. Mathematical Formulation (`NET-GJR-D`)

Starting from the classical Glosten–Jagannathan–Runkle GARCH(1,1)-$t$ equation (1993), our general asymmetric spillover test (`NET-GJR-Full`) reveals that upside/neutral cross-market spillover is empirically indistinguishable from zero ($\delta^+ \approx 0.0000$ in 100% of WTI and Brent refits). Eliminating the redundant $\delta^+$ parameter yields the **parsimonious Downside-Only Network GJR-GARCH (`NET-GJR-D`)**, adding **only one structural parameter ($\delta_i^-$)**:

$$h_{i,t} = \omega_i + \big(\alpha_i + \gamma_i \mathbb{I}_{r_{i,t-1}<0}\big)\, r_{i,t-1}^2 + \Big[\beta_i + \delta_i^- \, \mathbb{I}_{R_{i,t-1}^{\text{net}}<0}\, M_{i,t-1}\Big]\, h_{i,t-1}$$

where:
- $M_{i,t-1} = \frac{1}{5} \sum_{j \neq i} \frac{r_{j,t-1}^2}{h_{j,t-1}}$ is the causal standardized volatility shock of the five peer energy commodities.
- $\mathbb{I}_{R_{i,t-1}^{\text{net}}<0}$ activates cross-market spillover exclusively during joint energy-basket downturns.
- Innovations follow a fat-tailed Student-$t(\nu_i)$ distribution estimated via walk-forward MLE.

For one-day-ahead price intervals at nominal level $(1 - \alpha)$, **Adaptive Conformal FHS** updates $\alpha_t$ causally after each day:

$$\alpha_{t+1} = \mathrm{clip}\big(\alpha_t + \gamma_{\text{aci}}(\alpha - \mathrm{err}_t),\; 0.004,\; 0.25\big), \qquad \gamma_{\text{aci}} = 0.005$$

---

## 3. Key Empirical Findings (2015–2026 Out-of-Sample)

### A. Pooled Volatility Forecast Accuracy vs Classical (1986–2009) & Modern (2015–2023) Baselines (QLIKE ↓)

| Model | Era / Type | $h=1$ QLIKE | $h=1$ Ex-2020 | MCS $p$ | $h=5$ QLIKE | $h=5$ Ex-2020 | MCS $p$ | $h=21$ QLIKE | $h=21$ Ex-2020 | MCS $p$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Rolling-250 | Naive | 1.9218 | 1.7801 | 0.000 | 0.7075 | 0.5584 | 0.000 | 0.5479 | 0.3598 | 0.024 |
| EWMA (1996) | Classical | 1.6528 | 1.6259 | 0.400 | 0.4698 | 0.4271 | 0.204 | 0.4099 | 0.2921 | 0.144 |
| GARCH(1,1)-t (1986) | Classical | **1.6366** | **1.6111** | **1.000** | 0.4503 | 0.4088 | 0.986 | 0.3688 | 0.2581 | 0.682 |
| EGARCH(1,1)-t (1991) | Classical | 1.6398 | 1.6273 | 0.928 | 0.4479 | 0.4233 | 0.986 | 0.3468 | 0.2672 | 0.936 |
| GJR-GARCH(1,1)-t (1993) | Base Model | 1.6417 | 1.6233 | 0.928 | 0.4555 | 0.4226 | 0.492 | 0.3664 | 0.2721 | 0.320 |
| HAR-QLIKE (2009) | Classical | 1.6457 | 1.6183 | 0.928 | **0.4469** | **0.4121** | **1.000** | **0.3451** | **0.2521** | **1.000** |
| SHAR (2015) | Modern | 1.6977 | 1.6691 | 0.042 | 0.4862 | 0.4488 | 0.058 | 0.3903 | 0.3011 | 0.148 |
| GARCH-NN (2018) | Modern DL | 1.6683 | 1.6597 | 0.042 | 0.4587 | 0.4358 | 0.492 | 0.3599 | 0.2830 | 0.682 |
| XGB-HAR (2023) | Modern ML | 1.7531 | 1.6653 | 0.042 | 0.5332 | 0.4516 | 0.048 | 0.4024 | 0.3014 | 0.148 |
| NET-GJR-Sym | Ablation | 1.6435 | 1.6272 | 0.848 | 0.4551 | 0.4243 | 0.492 | 0.3632 | 0.2710 | 0.500 |
| NET-GJR-Full | Proposed (2-param) | 1.6403 | 1.6267 | 0.928 | 0.4503 | 0.4229 | 0.984 | 0.3529 | 0.2677 | 0.708 |
| **NET-GJR-D** | **Proposed (1-param)** | **1.6402** | **1.6267** | **0.928** | **0.4499** | **0.4225** | **0.986** | **0.3524** | **0.2671** | **0.758** |

- **`NET-GJR-D` outperforms all three modern baselines (`SHAR 2015`, `GARCH-NN 2018`, `XGB-HAR 2023`) across every horizon ($h = 1, 5, 21$) on both Full OOS and Ex-2020** (at $h=1$, all three modern baselines are rejected from the 90% MCS with $p = 0.042$, while `NET-GJR-D` achieves $p = 0.928$).
- **`NET-GJR-D` improves over its `GJR-GARCH(1,1)-t` base across all horizons** (+0.09%, +1.21%, **+3.81%** at $h=21$, $p=0.072$) and over both `NET-GJR-Sym` and `NET-GJR-Full` at every horizon.

![Pooled QLIKE Comparison](outputs/figures/fig1_pooled_qlike_comparison.png)

### B. Downside Spillover Dominance & Adaptive 95% Price Intervals
- In `NET-GJR-Full`, downside spillover exceeds upside spillover in **100% of WTI and Brent refits (69/69)**, **98.6% of Jet Fuel refits**, and **79.7% of Heating Oil refits**, directly justifying the parsimonious `NET-GJR-D` equation.
- **Adaptive Conformal FHS** lifts 95% interval coverage from `94.1%` (failing Kupiec on 3/4 commodities) to **94.87%–94.98%** (**passing Kupiec with $p > 0.74$ on all 4/4 commodities**), while `NET-GJR-D` significantly lowers Brent's 95% Winkler score.

![Asymmetric Spillover Parameters](outputs/figures/fig2_asymmetric_spillover_params.png)
![Adaptive FHS Calibration](outputs/figures/fig3_adaptive_fhs_calibration.png)
![Brent 95% Price Intervals](outputs/figures/fig4_brent_price_intervals_95.png)
![Subperiod and Regime Robustness](outputs/figures/fig5_subperiod_regime_robustness.png)

---

## 4. Quick Start & Reproduction

```bash
pip install -e . pytest

# 1. Run full v3 walk-forward study (4 commodities x 3 horizons x 12 models)
PYTHONPATH=src python scripts/run_experiment.py

# 2. Regenerate 300 DPI figures and LaTeX tables
PYTHONPATH=src python src/net_gjr_garch/plotting.py
PYTHONPATH=src python scripts/export_latex_tables.py

# 3. Run automated causality & verification tests
PYTHONPATH=src pytest -q tests/test_net_gjr_garch.py
```
