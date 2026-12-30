# Hard-Constrained C4-Equivariant Physics-Informed Neural Networks (HC-C4-PINN) for 3D Hydrogen Swirl Combustor Reconstruction

[![SSRN Preprint: 7539041](https://img.shields.io/badge/SSRN-doi.org%2F10.2139%2Fssrn.7539041-b31b1b.svg)](https://doi.org/10.2139/ssrn.7539041)
[![DOI: 10.6084/m9.figshare.33986668](https://img.shields.io/badge/DOI-10.6084%2Fm9.figshare.33986668-blue.svg)](https://doi.org/10.6084/m9.figshare.33986668)
[![Architecture: HC-C4-PINN](https://img.shields.io/badge/Architecture-HC--C4--PINN-orange.svg)]()
[![Physics: 3D%20Favre--RANS%20%2B%20Kinetics](https://img.shields.io/badge/Physics-3D%20Favre--RANS%20%2B%20Kinetics-blueviolet.svg)]()
[![Optimization: AdamW%20%2B%20L--BFGS%20%7C%20ReLoBRaLo](https://img.shields.io/badge/Optimization-AdamW%20%2B%20L--BFGS%20%7C%20ReLoBRaLo-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python: 3.11+ | PyTorch: 2.12.1](https://img.shields.io/badge/Python-3.11%2B%20%7C%20PyTorch-2.12.1-brightgreen.svg)]()

**Author:** [Prashant Suresh Kamble](https://orcid.org/0009-0005-4228-3795)  
**Email:** [prashantsk.272@gmail.com](mailto:prashantsk.272@gmail.com)  
**Affiliation:** AeroMyne, Solapur, Maharashtra 413305, India  
**Preprint:** [SSRN Electronic Journal (doi:10.2139/ssrn.7539041)](https://doi.org/10.2139/ssrn.7539041)  
**Figshare Archive:** [doi:10.6084/m9.figshare.33986668](https://doi.org/10.6084/m9.figshare.33986668)  
**Journal:** *Physics of Fluids* (AIP Publishing)

---

## 1. Executive Summary

Simulating 3D reacting hydrogen swirl combustion across multi-throttle aero-engine envelopes demands **tens of CPU core-hours per operating point** ($7,200\,\text{s}$ / $32.0\,\text{CPU core-hours}$ on a 16-core workstation). This repository implements a **Hard-Constrained $C_4$-Equivariant Physics-Informed Neural Network (HC-$C_4$-PINN)** for 3D aerothermal flowfield reconstruction across $\Phi \in [0.55, 1.00]$:

* **Exact $90^\circ$ ($C_4$) Rotational Equivariance:** Transverse coordinates $(x, y)$ are lifted to smooth $C_4$-invariant descriptors $(r, 4x^2y^2, z)$ and polar outputs $(v_r, v_\theta)$ are mapped analytically to $(u, v)$, eliminating off-plane $90^\circ$ jet collapse (**$0.00\%$ asymmetry**: $61.38\,\text{m/s}$ at $z = 25\,\text{mm}$ and $45.62\,\text{m/s}$ at $z = 80\,\text{mm}$ in both $y = 0$ and $x = 0$ planes).
* **Hard Square-Wall & Species Constraints:** Algebraic wall distance $d_{\text{wall}} = (1 - 4\tilde{x}^2)(1 - 4\tilde{y}^2)$ enforces $u = v = w = 0$ and $T_w = 800\,\text{K}$ identically on all four square quartz walls ($|x| = 42.5\,\text{mm}$ or $|y| = 42.5\,\text{mm}$); a 4-class Softmax layer guarantees $Y_k > 0$ and $\sum_{k=1}^4 Y_k = 1.0000$ identically everywhere.
* **Square-Chamber Collocation & Reacting Physics:** Samples the full $85 \times 85\,\text{mm}^2$ square cross-section ($N_{\text{pde}} = 80,000$), enforces exact Section II.A coaxial nozzle BCs ($44.15\,\text{g/s}$ constant air flow), includes stoichiometric heat release ($Q_{\text{heat}} = 1/Y_{\text{H}_2,\text{st}} = 35.2$) and coupled $\text{H}_2/\text{O}_2/\text{H}_2\text{O}$ transport ($1:8:9$), and uses genuine Bernoulli random-lookback ReLoBRaLo ($\rho_{\text{lookback}} = 0.95$, $\text{WEIGHT\_DATA} = 100.0$) with real recalculated L-BFGS logging.
* **Complete Data Archive:** All 40 raw ANSYS Fluent 2025 R2 `.xy` and scalar report files (`SR_0.55`, `SR_0.70`, `SR_0.895 BASELINE`, `SR_1`) are archived in `data/raw_fluent/` for full independent retraining.

<p align="center">
  <img src="figures/figure_2_neural_architecture.png" width="95%" alt="HC-C4-PINN Neural Architecture Schematic">
</p>

<p align="center">
  <img src="figures/figure_1_architecture_and_domain.png" width="95%" alt="Combustor Architecture and Measurement Rakes">
</p>

---

## 2. 3-Fold Leave-One-Condition-Out Cross-Validation (LOCO-CV)

Evaluated using `src/evaluate.py --loto` (saved in `data/loto_cv_report.json`) across interpolation ($\Phi = 0.70, 0.895$) and true extrapolation ($\Phi = 1.00$):

| Blind Holdout Fold | Regime | $W_z$ Rel. $L_2$ | $V_\theta$ Rel. $L_2$ | $p$ Rel. $L_2$ | $T$ Rel. $L_2$ | $X_{\text{OH}}$ Rel. $L_2$ | $\|q''_{\text{wall}}\|$ Rel. $L_2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$\Phi = 0.70$ (HC-$C_4$-PINN)** | Interpolation | $6.13\%$ | $7.88\%$ | $7.31\%$ | $4.43\%$ | $27.64\%$ | $26.58\%$ |
| **$\Phi = 0.895$ (HC-$C_4$-PINN)** | Interpolation | $6.53\%$ | $7.43\%$ | $1.27\%$ | $2.37\%$ | **$21.57\%$** | $25.97\%$ |
| **$\Phi = 0.895$ (Linear Interp $0.70 \leftrightarrow 1.00$)** | Interpolation | $2.14\%$ | $3.42\%$ | $0.73\%$ | $1.09\%$ | $40.52\%$ | — |
| **$\Phi = 1.00$ (HC-$C_4$-PINN)** | Extrapolation | $8.77\%$ | $8.99\%$ | $3.55\%$ | $3.03\%$ | $29.88\%$ | $26.35\%$ |

---

## 3. Primary Blind Holdout Matrix ($\Phi = 0.70$) & Baseline Trade-Offs

Across $N = 1,218$ interior rake nodes and $N = 13,409$ liner surface nodes ($z \in [0, 110]\,\text{mm}$) at $\Phi = 0.70$ (`data/phi070_multi_physics_audit_report.json`):

| Physical Field | Symbol | $R^2$ Score | RMSE | MAE | NRMSE | Relative $L_2$ Error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Axial Velocity** | $W_z$ | $0.9951$ | $1.97\,\text{m/s}$ | $1.23\,\text{m/s}$ | $1.22\%$ | $6.13\%$ |
| **Tangential Swirl Velocity** | $V_\theta$ | $0.9895$ | $1.18\,\text{m/s}$ | $0.76\,\text{m/s}$ | $2.23\%$ | $7.88\%$ |
| **Static Temperature** | $T$ | $0.9871$ | $71.60\,\text{K}$ | $53.39\,\text{K}$ | $3.61\%$ | $4.43\%$ |
| **Gauge Static Pressure** | $p$ | $0.7694$ | $41.15\,\text{Pa}$ | $40.66\,\text{Pa}$ | $6.81\%$ | $7.31\%$ |
| **Hydroxyl Radical Fraction** | $X_{\text{OH}}$ | $0.8826$ | $0.79 \times 10^{-3}$ | $0.41 \times 10^{-3}$ | $10.34\%$ | $27.64\%$ |
| **Liner Wall Heat Flux** | $\|q''_{\text{wall}}\|$ | $0.7663$ | $33.53\,\text{kW/m}^2$ | $24.67\,\text{kW/m}^2$ | $11.39\%$ | $26.58\%$ |

* **CTRZ Topology & Pressure Drop ($\Phi = 0.70$):** Captures forward stagnation ($z_{\text{start}} = 2.53\,\text{mm}$ vs. $2.50\,\text{mm}$ CFD) and closure ($z_{\text{close}} = 107.43\,\text{mm}$ vs. $101.80\,\text{mm}$ CFD; $W_{z,\min} = -25.06\,\text{m/s}$), and predicts $\Delta P = 1288.3\,\text{Pa}$ vs. $1312.2\,\text{Pa}$ ($1.82\%$ error).
* **PDE Residual Reduction vs. Data+BC-Only NN:** Continuity $0.229$ vs. $1.121$ ($4.9\times$), Momentum $0.0338$ vs. $0.234$ ($6.9\times$), Swirl $0.0279$ vs. $0.0883$ ($3.2\times$), Energy $0.0326$ vs. $0.679$ ($20.8\times$), and Species $0.00858$ vs. $0.990$ ($115\times$).
* **Disclosed Limitations:** Data+BC-only trains faster ($6.46$ vs. $49.71\,\text{min}$) with lower rake $W_z$ ($4.90\%$) and $T$ ($4.12\%$) errors; off-rake peak flame temperature is overpredicted ($2742.1\,\text{K}$ vs. $2426.9\,\text{K}$), and cross-sectional mass flux decays downstream ($21.3 \to 22.4 \to 8.7 \to 3.0\,\text{g/s}$) due to weak integral flux weighting ($0.05\,\mathcal{L}_{\text{mflux}}$).

---

## 4. Reproducing Everything from Scratch

```bash
pip install -r requirements.txt
cd src

# 1. Train Data+BC-Only baseline (Phi = 0.70 held out)
python train.py --mode data_only --holdout-phi 0.70 --adam-steps 1500 --lbfgs-steps 250

# 2. Train all 3 LOCO-CV HC-C4-PINN folds
python train.py --mode pinn --holdout-phi 0.70 --adam-steps 1500 --lbfgs-steps 250
python train.py --mode pinn --holdout-phi 0.895 --adam-steps 1500 --lbfgs-steps 250
python train.py --mode pinn --holdout-phi 1.00 --adam-steps 1500 --lbfgs-steps 250

# 3. Audit primary fold & full 3-fold LOCO-CV
python evaluate.py
python evaluate.py --loto
```
