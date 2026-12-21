# NET-GJR-GARCH: Asymmetric Cross-Market Volatility Spillovers & Adaptive Price Intervals in Energy Commodities

Reproducible research codebase and empirical benchmark for forecasting **volatility** (1-, 5-, and 21-day horizons) and **90% / 95% price prediction intervals** across major energy commodities (**WTI Crude, Brent Crude, Heating Oil, Jet Fuel**), leveraging cross-market spillover signals from a 6-commodity energy network (adding **RBOB Gasoline** and **Henry Hub Natural Gas**) over **2007–2026** (12-year out-of-sample evaluation: **2015–2026**, ~2,925 trading days).

- Vietnamese technical report & paper blueprint: [`docs/report_vi.md`](docs/report_vi.md)
- Ready-to-paste LaTeX tables (`booktabs`): [`outputs/latex_tables.tex`](outputs/latex_tables.tex)

---

## 1. Model Architecture & Pipeline

### System Architecture (`NET-GJR-GARCH` + Adaptive Conformal FHS)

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

    subgraph Stage1["2. Peer Standardized Shocks"]
        B1["Univariate GJR-GARCH(1,1)-t\nCausal Variance h_{j,t-1}"]
        B2["Network Shock Index\nM_{i,t-1} = mean(r^2_{j,t-1} / h_{j,t-1})"]
        B3["Asymmetric Gate g_{i,t-1}\nHard: I(R_net < 0)\nML: Logistic Stress Prob p_{t-1}\nSym Ablation: g = 0"]
    end

    subgraph Stage2["3. Modified Variance Equation (NET-GJR-GARCH)"]
        C1["Own Persistence & Leverage\nomega + (alpha + gamma * I_{r<0}) r^2 + beta * h"]
        C2["Asymmetric Network Spillover\n(delta+ + delta- * g_{i,t-1}) * M_{i,t-1} * h_{i,t-1}"]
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
    S3["11 Competing Models\nRolling-250 | EWMA | GARCH-t | EGARCH-t | GJR-GARCH-t\nHAR-QLIKE | ML-Ridge-Vol | ML-Boost-Vol\nNET-GJR-Sym | NET-GJR-Hard | NET-GJR-ML"]
    S4["Out-of-Sample Evaluation (2015-01 to 2026-09)"]
    S5["Statistical Verification\nDiebold-Mariano (HAC + HLN) & MCS (90%)\nEx-2020 Robustness | Subperiod & Regime Splits"]
    S6["Interval Calibration Backtests\nStatic-FHS vs Adaptive Conformal FHS\nKupiec POF | Christoffersen CC | Winkler Score"]

    S0 --> S1 --> S2 --> S3 --> S4
    S4 --> S5
    S4 --> S6
```

---

## 2. Mathematical Formulation

For target commodity $i$, **NET-GJR-GARCH** extends the classical Glosten–Jagannathan–Runkle GARCH(1,1)-$t$ equation with an asymmetric cross-market spillover term:

$$h_{i,t} = \omega_i + \big(\alpha_i + \gamma_i \mathbb{I}_{r_{i,t-1}<0}\big)\, r_{i,t-1}^2 + \Big[\beta_i + \big(\delta_i^+ + \delta_i^- \, g_{i,t-1}\big)\, M_{i,t-1}\Big]\, h_{i,t-1}$$

where:
- $M_{i,t-1} = \frac{1}{5} \sum_{j \neq i} \frac{r_{j,t-1}^2}{h_{j,t-1}}$ is the causal cross-market standardized volatility shock across the other five energy commodities.
- $g_{i,t-1} \in [0, 1]$ is the spillover activation gate:
  - **`NET-GJR-Sym`** *(ablation)*: $g_{i,t-1} = 0$ (symmetric spillover only).
  - **`NET-GJR-Hard`** *(econometric switch)*: $g_{i,t-1} = \mathbb{I}(R_{i,t-1}^{\text{net}} < 0)$, activating downside spillover when the peer energy basket declines.
  - **`NET-GJR-ML`** *(hybrid ML gate)*: $g_{i,t-1} = \hat{p}_{i,t-1} \in [0,1]$, a causal L2-regularized logistic probability predicting whether univariate GJR-GARCH underestimates volatility risk from cross-market breadth, spreads, and volatility regimes.
- Standardized innovations follow a fat-tailed Student-$t(\nu_i)$ distribution estimated via walk-forward maximum likelihood.

For one-day-ahead price intervals at nominal level $(1 - \alpha)$, **Adaptive Conformal FHS** updates the effective tail level $\alpha_t$ causally after each observation:

$$\alpha_{t+1} = \mathrm{clip}\big(\alpha_t + \gamma_{\text{aci}}(\alpha - \mathrm{err}_t),\; 0.004,\; 0.25\big), \qquad \gamma_{\text{aci}} = 0.005$$

constructing the price interval $\big[P_{t-1}\exp(\hat{q}_{\alpha_t/2}\hat{\sigma}_t),\; P_{t-1}\exp(\hat{q}_{1-\alpha_t/2}\hat{\sigma}_t)\big]$ from the trailing 300-day standardized residuals.

---

## 3. Key Empirical Findings (2015–2026 Out-of-Sample)

### A. Extreme Downside Asymmetry in Energy Volatility Spillovers
Across **69 walk-forward refits (2009–2026)**, cross-market volatility spillover occurs almost exclusively during **joint market downturns** ($\delta^- \gg \delta^+$):

| Commodity | $\alpha$ | $\gamma$ | $\beta$ | $\delta^+$ (Upside) | **$\delta^-$ (Downside)** | **% Refits ($\delta^- > \delta^+$)** | $\nu$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| WTI Crude | 0.0168 | 0.0692 | 0.9258 | 0.0000 | **0.0267** | **100.0% (69/69)** | 12.7 |
| Brent Crude | 0.0404 | 0.0255 | 0.9144 | 0.0000 | **0.0487** | **100.0% (69/69)** | 8.7 |
| Heating Oil | 0.0216 | 0.0168 | 0.9430 | 0.0051 | **0.0329** | **79.7% (55/69)** | 8.1 |
| Jet Fuel | 0.0190 | 0.0227 | 0.9385 | 0.0024 | **0.0447** | **98.6% (68/69)** | 11.7 |

![Asymmetric Spillover Parameters](outputs/figures/fig2_asymmetric_spillover_params.png)

### B. Pooled Volatility Forecast Accuracy (4 Commodities, QLIKE ↓)

| Model | $h=1$ QLIKE | $h=1$ Ex-2020 | MCS $p$ | $h=5$ QLIKE | $h=5$ Ex-2020 | MCS $p$ | $h=21$ QLIKE | $h=21$ Ex-2020 | MCS $p$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Rolling-250 | 1.9218 | 1.7801 | 0.000 | 0.7075 | 0.5584 | 0.000 | 0.5479 | 0.3598 | 0.016 |
| EWMA | 1.6528 | 1.6259 | 0.560 | 0.4698 | 0.4271 | 0.192 | 0.4099 | 0.2921 | 0.034 |
| ML-Boost-Vol | 1.7587 | 1.6565 | 0.040 | 0.5218 | 0.4357 | 0.138 | 0.3931 | 0.2779 | 0.498 |
| ML-Ridge-Vol (CV) | 1.6508 | 1.6313 | 0.682 | 0.4591 | 0.4188 | 0.648 | 0.3600 | 0.2567 | 0.708 |
| GARCH(1,1)-t | **1.6366** | **1.6111** | **1.000** | 0.4503 | 0.4088 | 0.864 | 0.3688 | 0.2581 | 0.498 |
| EGARCH(1,1)-t | 1.6398 | 1.6273 | 0.944 | 0.4479 | 0.4233 | 0.864 | 0.3468 | 0.2672 | 0.708 |
| GJR-GARCH(1,1)-t | 1.6417 | 1.6233 | 0.942 | 0.4555 | 0.4226 | 0.648 | 0.3664 | 0.2721 | 0.498 |
| **HAR-QLIKE** | 1.6419 | 1.6189 | 0.944 | **0.4398** | **0.4077** | **1.000** | **0.3331** | **0.2476** | **1.000** |
| NET-GJR-Sym | 1.6435 | 1.6272 | 0.798 | 0.4550 | 0.4242 | 0.648 | 0.3632 | 0.2709 | 0.498 |
| NET-GJR-ML | 1.6540 | 1.6374 | 0.560 | 0.4631 | 0.4322 | 0.372 | 0.3690 | 0.2767 | 0.498 |
| **NET-GJR-Hard** | **1.6403** | 1.6267 | **0.944** | **0.4503** | 0.4229 | **0.864** | **0.3529** | 0.2677 | **0.708** |

- **`NET-GJR-Hard`** consistently beats its `GJR-GARCH(1,1)-t` base across all horizons (+0.09%, +1.13%, +3.67% at $h=21$, $p=0.080$), beats both `NET-GJR-Sym` and `NET-GJR-ML`, and achieves **`MCS p = 1.000`** on **5/12 commodity-horizon cells** (WTI $h=5, 21$; Brent $h=1, 5, 21$).
- On **Brent Crude**, `NET-GJR-Hard` statistically outperforms `GJR-GARCH(1,1)-t` at all three horizons ($p = 0.009, 0.016, 0.016$; up to **+8.32% QLIKE** reduction) and also beats `GARCH(1,1)-t` at $h=1$ ($p=0.045$).
- **`HAR-QLIKE`** leads on pooled medium/long horizons ($h=5, 21$), though pooled DM differences against `NET-GJR-Hard` are not statistically significant ($p = 0.64, 0.73, 0.53$) and `HAR-QLIKE` underperforms during Pre-COVID 2015–2019.

![Pooled QLIKE Comparison](outputs/figures/fig1_pooled_qlike_comparison.png)

### C. 95% Price Intervals: Adaptive Conformal FHS Calibration
- **Static FHS** under-covers at 95% (`93.9%–94.3%`), failing the Kupiec POF test ($p < 0.05$) on 3 of 4 commodities.
- **Adaptive Conformal FHS** restores empirical coverage to **94.87%–94.98%** and passes Kupiec POF with wide margins (**$p = 0.75\text{–}0.95$**) across all 4 commodities (with a modest ~0.9 percentage-point width trade-off), while `NET-GJR-Hard` still significantly improves Brent's 95% Winkler score (**+1.66%, $p = 0.018$**).

![Adaptive FHS Calibration](outputs/figures/fig3_adaptive_fhs_calibration.png)

![Brent 95% Price Intervals](outputs/figures/fig4_brent_price_intervals_95.png)

![Subperiod and Regime Robustness](outputs/figures/fig5_subperiod_regime_robustness.png)

---

## 4. Repository Structure

```text
NET-GJR-GARCH/
├── data/raw/energy_commodities_2007_2026.csv   # 6-commodity daily spot prices (2007-2026)
├── src/net_gjr_garch/
│   ├── data.py                                 # Clean 2020-04-20 handling & causal features
│   ├── models.py                               # GARCH family, HAR/ML-QLIKE, NET-GJR-GARCH
│   ├── metrics.py                              # QLIKE, DM (HAC+HLN), MCS, Kupiec, Christoffersen
│   ├── experiment.py                           # Full walk-forward evaluation pipeline
│   └── plotting.py                             # 300 DPI publication figures
├── scripts/
│   ├── run_experiment.py                       # Reproduces all CSVs & forecasts
│   └── export_latex_tables.py                  # Exports booktabs LaTeX tables
├── tests/test_net_gjr_garch.py                 # Causality, data hygiene & artifact integrity tests
├── docs/report_vi.md                           # Detailed Vietnamese report & paper blueprint
└── outputs/
    ├── figures/                                # 5 publication figures (300 DPI)
    ├── forecasts/                              # Daily OOS forecasts & 95% price intervals
    ├── latex_tables.tex                        # Paper-ready LaTeX tables
    └── *.csv                                   # Complete statistical tables
```

---

## 5. Quick Start & Reproduction

```bash
# Install dependencies (Python >= 3.11)
pip install -e . pytest

# 1. Run full walk-forward study (4 commodities x 3 horizons x 11 models)
PYTHONPATH=src python scripts/run_experiment.py

# 2. Regenerate 300 DPI figures and LaTeX tables
PYTHONPATH=src python src/net_gjr_garch/plotting.py
PYTHONPATH=src python scripts/export_latex_tables.py

# 3. Run automated causality & verification tests
PYTHONPATH=src pytest -q tests/test_net_gjr_garch.py
```
