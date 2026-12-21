# DS-NET-GARCH-OVX: Damped Smooth-Leverage Downside-Network GARCH with Option-Implied Volatility & Adaptive Price Intervals

Reproducible research codebase and empirical benchmark for forecasting **energy commodity volatility** (1-, 5-, and 21-day horizons) and **90% / 95% price prediction intervals** across **WTI Crude, Brent Crude, Heating Oil, and Jet Fuel**, combining a 6-commodity energy spillover network (adding **RBOB Gasoline** and **Henry Hub Gas**) with **CBOE Crude Oil Volatility Index (OVX)** over **2007–2026** (12-year out-of-sample evaluation: **2015–2026**, ~2,925 trading days).

Benchmarked against **15 models** spanning classical econometrics (1986–2009), modern ML/DL volatility models (2015–2023), and fair OVX controls (`GJR-OVX`).

- Vietnamese plain-language report (baseline vs proposed): [`docs/report_vi.md`](docs/report_vi.md)
- Ready-to-paste LaTeX tables (`booktabs`): [`outputs/latex_tables.tex`](outputs/latex_tables.tex)

---

## 1. Model Architecture & Pipeline

### System Architecture (`DS-NET-GARCH-OVX` + Adaptive Conformal FHS)

```mermaid
flowchart LR
    subgraph Input["1. Strictly Causal Inputs (info up to t-1)"]
        A1["6-Commodity Energy Network\nWTI | Brent | Heating Oil\nJet Fuel | Gasoline | Henry Hub"]
        A2["CBOE OVX (Options Market)\nDaily Implied Variance\nV_{t-1}^{OVX} = (OVX_{t-1}/100)^2 / 252"]
    end

    subgraph Core["2. Custom Damped Smooth-Leverage Core"]
        B1["Soft-Damped Shock\nr^2 / (1 + kappa * z^2)\nPrevents extreme overshooting"]
        B2["Smooth Sigmoid Leverage\nalpha + gamma / (1 + exp(1.5 * z))\nReplaces hard step at r = 0"]
    end

    subgraph Spill["3. Downside Network & OVX Anchor"]
        C1["Downside Network Spillover\ndelta- * I(R_{net,t-1} < 0) * M_{i,t-1} * h_{i,t-1}"]
        C2["Option-Implied Anchor\ntheta_i * V_{t-1}^{OVX}"]
    end

    subgraph Outputs["4. Student-t MLE Variance & Risk Intervals"]
        D1["DS-NET-GARCH-OVX h_{i,t}\nMulti-Horizon h = 1, 5, 21 days\n(QLIKE, MAE, DM, MCS)"]
        D2["Adaptive Conformal FHS\n90% & 95% Price Intervals\n(Kupiec, Christoffersen, Winkler)"]
    end

    A1 --> B1 & B2
    A1 --> C1
    A2 --> C2
    B1 & B2 --> D1
    C1 & C2 --> D1
    D1 --> D2
```

### Walk-Forward Causal Evaluation Protocol (15 Models)

```mermaid
flowchart TD
    S0["Raw Daily Data (2007-2026)\n6 Energy Commodities + CBOE OVX (2009-2026)"]
    S1["Clean 2020-04-20 Handling\nMask only negative WTI price as NaN\nPreserve exact 1-day returns for other 5 series"]
    S2["Expanding Walk-Forward Refits (every 60 days)\nStrict causality: origin s uses only data & OVX up to s-1"]
    S3["15 Competing Models\nClassical (1986-2009): Rolling-250 | EWMA | GARCH-t | EGARCH-t | GJR-GARCH-t | HAR-QLIKE\nModern (2015-2023): SHAR (2015) | GARCH-NN (2018) | XGB-HAR (2023)\nProposed & OVX: NET-GJR-Sym/Full/D | DS-NET-GARCH | GJR-OVX | DS-NET-GARCH-OVX"]
    S4["Out-of-Sample Evaluation (2015-01 to 2026-09, ~2,925 days)"]
    S5["Statistical Verification\nQLIKE & MAE | Diebold-Mariano (HAC + HLN) | MCS (90%)\nEx-2020 Robustness | Subperiod & Volatility-Regime Splits"]
    S6["Price Interval Calibration\nStatic-FHS (1999) vs Adaptive Conformal FHS\nCoverage | Kupiec POF | Christoffersen CC | Winkler Score"]

    S0 --> S1 --> S2 --> S3 --> S4
    S4 --> S5
    S4 --> S6
```

---

## 2. Mathematical Formulation (`DS-NET-GARCH-OVX`)

$$h_{i,t} = \omega_i + \underbrace{\left(\alpha_i + \frac{\gamma_i}{1 + \exp(1.5\, z_{i,t-1})}\right)\frac{r_{i,t-1}^2}{1 + \kappa_i z_{i,t-1}^2}}_{\text{Custom Damped Smooth-Leverage Core}} + \underbrace{\Big[\beta_i + \delta_i^- \, \mathbb{I}_{R_{i,t-1}^{\text{net}}<0}\, M_{i,t-1}\Big]\, h_{i,t-1}}_{\text{Persistence + Downside Network Spillover}} + \underbrace{\theta_i \, V_{t-1}^{\text{OVX}}}_{\text{CBOE OVX Anchor}}$$

where $z_{i,t-1} = r_{i,t-1} / \sqrt{h_{i,t-1}}$, $M_{i,t-1} = \frac{1}{5}\sum_{j \neq i} r_{j,t-1}^2 / h_{j,t-1}$, and $V_{t-1}^{\text{OVX}} = (\text{OVX}_{t-1}/100)^2 / 252$.

---

## 3. Key Empirical Findings (15 Models, 2015–2026 Out-of-Sample, QLIKE ↓)

| Model | Era / Type | $h=1$ QLIKE | $h=1$ Ex-2020 | MCS $p$ | $h=5$ QLIKE | $h=5$ Ex-2020 | MCS $p$ | $h=21$ QLIKE | $h=21$ Ex-2020 | MCS $p$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Rolling-250 | Naive | 1.9218 | 1.7801 | 0.000 | 0.7075 | 0.5584 | 0.002 | 0.5479 | 0.3598 | 0.022 |
| EWMA (1996) | Classical | 1.6528 | 1.6259 | 0.136 | 0.4698 | 0.4271 | 0.060 | 0.4099 | 0.2921 | 0.064 |
| GARCH(1,1)-t (1986) | Classical | 1.6366 | 1.6111 | 0.320 | 0.4503 | 0.4088 | 0.244 | 0.3688 | 0.2581 | 0.200 |
| EGARCH(1,1)-t (1991) | Classical | 1.6398 | 1.6273 | 0.320 | 0.4479 | 0.4233 | 0.244 | 0.3468 | 0.2672 | 0.254 |
| GJR-GARCH(1,1)-t (1993) | Base Model | 1.6417 | 1.6233 | 0.136 | 0.4555 | 0.4226 | 0.060 | 0.3664 | 0.2721 | 0.104 |
| HAR-QLIKE (2009) | Classical | 1.6457 | 1.6183 | 0.320 | 0.4469 | 0.4121 | 0.244 | 0.3451 | 0.2521 | 0.254 |
| SHAR (2015) | Modern | 1.6977 | 1.6691 | 0.020 | 0.4862 | 0.4488 | 0.040 | 0.3903 | 0.3011 | 0.064 |
| GARCH-NN (2018) | Modern DL | 1.6683 | 1.6597 | 0.034 | 0.4587 | 0.4358 | 0.060 | 0.3599 | 0.2830 | 0.112 |
| XGB-HAR (2023) | Modern ML | 1.7531 | 1.6653 | 0.034 | 0.5332 | 0.4516 | 0.040 | 0.4024 | 0.3014 | 0.088 |
| NET-GJR-D | Proposed (No OVX) | 1.6402 | 1.6267 | 0.320 | 0.4499 | 0.4225 | 0.188 | 0.3524 | 0.2671 | 0.200 |
| DS-NET-GARCH | Proposed (No OVX) | 1.6432 | 1.6298 | 0.320 | 0.4503 | 0.4228 | 0.244 | 0.3426 | 0.2580 | 0.254 |
| GJR-OVX | Fair OVX Control | **1.6032** | **1.5994** | **1.000** | 0.4100 | 0.3927 | 0.626 | 0.3005 | 0.2229 | 0.254 |
| **DS-NET-GARCH-OVX** | **Proposed (Full)** | **1.6089** | **1.6049** | **0.320** | **0.4076** | **0.3912** | **1.000** | **0.2833** | **0.2117** | **1.000** |

- **Massive, Statistically Significant Gains Across ALL 3 Horizons:**
  - **$h = 21$ days:** **Rank #1 (`MCS p = 1.000`)**, **+22.68% QLIKE reduction** vs `GJR-GARCH` ($p = 0.0053$), **+5.74% over fair `GJR-OVX` control** ($p = 0.0256$), **+22.21% even excluding 2020**, and **+16.93% MAE reduction** ($p = 0.0002$).
  - **$h = 5$ days:** **Rank #1 (`MCS p = 1.000`)**, **+10.51% QLIKE reduction** ($p = 0.0017$), **+7.44% Ex-2020**, and **+13.23% MAE reduction** ($p < 0.0001$).
  - **$h = 1$ day:** **+1.99% QLIKE reduction** ($p = 0.0077$) and **+7.45% MAE reduction** ($p < 0.0001$).
- **Economic Interpretability:** Estimated $\theta_{\text{OVX}}$ declines monotonically down the petroleum refining chain — **WTI (`0.222`) > Brent (`0.128`) > Heating Oil (`0.058`) > Jet Fuel (`0.038`)** — while downside network spillover $\delta^-$ remains strong (`0.053–0.087`) across all four commodities.
- **Per-Commodity & 95% Interval Breakthrough:** `DS-NET-GARCH-OVX` achieves **`MCS p = 1.000`** on **all 4/4 commodities at $h=21$** (WTI **+30.13%**, Brent **+23.16%**, Heating Oil **+19.38%**, Jet Fuel **+13.31%** QLIKE vs `GJR-GARCH`), reduces MAE significantly ($p \le 0.013$) on **12/12 commodity-horizon cells**, and passes **both Kupiec ($p = 0.69\text{–}0.82$) and Christoffersen CC ($p = 0.28\text{–}0.95$)** on all 4/4 commodities while cutting 95% Winkler scores by **+3.35% to +8.98% ($p \le 0.0002$)** across every commodity.

![Pooled QLIKE Comparison](outputs/figures/fig1_pooled_qlike_comparison.png)
![Asymmetric Spillover Parameters](outputs/figures/fig2_asymmetric_spillover_params.png)
![Adaptive FHS Calibration](outputs/figures/fig3_adaptive_fhs_calibration.png)
![Brent 95% Price Intervals](outputs/figures/fig4_brent_price_intervals_95.png)
![Subperiod and Regime Robustness](outputs/figures/fig5_subperiod_regime_robustness.png)

---

## 4. Quick Start & Reproduction

```bash
pip install -e . pytest

# 1. Run full 15-model walk-forward study (2015-2026 OOS)
PYTHONPATH=src python scripts/run_experiment.py

# 2. Regenerate 300 DPI figures and LaTeX tables
PYTHONPATH=src python src/net_gjr_garch/plotting.py
PYTHONPATH=src python scripts/export_latex_tables.py

# 3. Run automated causality & verification tests
PYTHONPATH=src pytest -q tests/test_net_gjr_garch.py
```
