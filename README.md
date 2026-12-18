# Physics-Informed Neural Networks for 3D Aerodynamic and Reacting Flow Reconstruction in a Hydrogen Swirl Aero-Engine Combustor

[![SSRN Preprint: 7539041](https://img.shields.io/badge/SSRN-doi.org%2F10.2139%2Fssrn.7539041-b31b1b.svg)](https://doi.org/10.2139/ssrn.7539041)
[![DOI: 10.6084/m9.figshare.33986668](https://img.shields.io/badge/DOI-10.6084%2Fm9.figshare.33986668-blue.svg)](https://doi.org/10.6084/m9.figshare.33986668)
[![Status: Under Review](https://img.shields.io/badge/Status-Under%20Review-success.svg)]()
[![Architecture: Fourier--ResNet--PINN](https://img.shields.io/badge/Architecture-Fourier--ResNet--PINN-orange.svg)]()
[![Physics: 3D%20Favre--RANS%20%2B%20Kinetics](https://img.shields.io/badge/Physics-3D%20Favre--RANS%20%2B%20Kinetics-blueviolet.svg)]()
[![Optimization: AdamW%20%2B%20L--BFGS%20%7C%20ReLoBRaLo](https://img.shields.io/badge/Optimization-AdamW%20%2B%20L--BFGS%20%7C%20ReLoBRaLo-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python: 3.11+ | PyTorch: 2.12](https://img.shields.io/badge/Python-3.11%2B%20%7C%20PyTorch-2.12-brightgreen.svg)]()

**Author:** [Prashant Suresh Kamble](https://orcid.org/0009-0005-4228-3795)  
**Email:** [prashantsk.272@gmail.com](mailto:prashantsk.272@gmail.com)  
**Affiliation:** AeroMyne, Solapur, Maharashtra 413305, India  
**Preprint:** [SSRN Electronic Journal (doi:10.2139/ssrn.7539041)](https://doi.org/10.2139/ssrn.7539041)  
**Figshare Archive:** [doi:10.6084/m9.figshare.33986668](https://doi.org/10.6084/m9.figshare.33986668)  
**Journal Status:** Under Review in *Physics of Fluids* (AIP Publishing)  

---

## 1. Executive Summary

Transitioning commercial aviation to neat hydrogen ($\text{H}_2$) offers a direct route to zero in-flight carbon emissions, supported by an exceptional gravimetric lower heating value of $120.9\,\text{MJ/kg}$. However, simulating 3D reacting hydrogen swirl combustion across dynamic engine flight envelopes demands **tens of CPU core-hours per flight point** ($7,200\,\text{s}$ / $32.0\,\text{CPU core-hours}$ on a 16-core workstation), motivating continuous surrogate models for rapid steady-state parametric screening.

Purely data-driven neural networks struggle on sparse interior measurements due to spectral bias across steep annular shear layers and lack of physical conservation regularization. To address this, this repository implements a **Data-Assisted Physics-Informed Neural Network (DA-PINN)** framework that embeds continuous Favre-averaged Navier-Stokes momentum (with variable-coefficient stress divergence), mass continuity, radial swirl equilibrium, sensible energy conservation, and $\text{H}_2$ species transport into a 6-block Fourier-ResNet architecture trained with 7-term dynamic ReLoBRaLo loss balancing.

<p align="center">
  <img src="figures/figure_2_neural_architecture.png" width="95%" alt="DA-PINN Neural Architecture Schematic">
  <br>
  <em>Schematic of the DA-PINN architecture mapping 4D inputs $(x, y, z, \Phi)$ through a 128-feature Gaussian Fourier layer and a 6-block SiLU ResNet (192 units per block) to 11 physical output fields evaluated under the composite physics-informed loss $\mathcal{L}_{\text{total}}(\theta)$.</em>
</p>

### Key Verified Highlights (Blind Holdout $\Phi = 0.70$)
* **Strict Blind Holdout Integrity:** Trained exclusively on $\Phi \in \{0.55, 0.895, 1.00\}$ (archived in `data/split_manifest.json` with runtime leakage assertions in `src/data_loader.py`) and evaluated on the strictly withheld Approach condition ($\Phi = 0.70$, $N = 1,218$ interior rake points; $N = 13,409$ liner surface points over $z \in [0, 110]\,\text{mm}$).
* **Vortex Breakdown & CTRZ Reverse Flow:** Resolves continuous reverse flow along the chamber centerline ($z \in [0, 110]\,\text{mm}$), reaching $W_{z,\min} = -22.88\,\text{m/s}$ at $z = 25.0\,\text{mm}$ against $-24.17\,\text{m/s}$ in CFD, while cylindrical swirl projection $V_\theta = (xv - yu)/r$ preserves axisymmetric swirl ($R^2 = 0.9895$).
* **Blind Holdout Field Accuracy:** Achieves $R^2 = 0.9962$ ($W_z$, $5.37\%$ Rel. $L_2$), $0.9895$ ($V_\theta$, $7.87\%$), $0.9871$ ($T$, $4.43\%$), $0.7955$ ($p$, $6.89\%$), $0.8743$ ($X_{\text{OH}}$, $28.61\%$), and $0.7650$ ($|q''_{\text{wall}}|$, $26.65\%$), tracking plane-averaged combustor pressure drop within $2.96\%$ ($1273.4\,\text{Pa}$ vs. $1312.2\,\text{Pa}$).
* **Baseline Trade-Offs:** Outperforms direct linear $\Phi$-interpolation ($0.55 \leftrightarrow 0.895$) on static temperature ($4.43\%$ vs. $4.47\%$) and static pressure ($6.89\%$ vs. $7.04\%$) while providing continuous 3D off-rake evaluation regularized by conservation laws (unweighted PDE RMS residuals $4.37 \times 10^{-3}\text{--}1.44 \times 10^{-1}$).
* **Compact Parameter Footprint:** Stores the multi-throttle steady surrogate in a $2.1\,\text{MB}$ FP32 checkpoint ($526,380$ parameters), trained in $34.83\,\text{minutes}$ on CPU.

<p align="center">
  <img src="figures/figure_1_architecture_and_domain.png" width="95%" alt="Combustor Architecture and Measurement Rakes">
  <br>
  <em>Combustor domain and aerodynamic flow topology: (a) chamber cross-section with the coaxial swirl nozzle, center hub, and seven transverse measurement rakes ($z = 5\text{--}80\,\text{mm}$); (b) schematic of the central toroidal recirculation zone (CTRZ, $W_z < 0$), forward stagnation point ($z_{\text{start}} \approx 2.50\,\text{mm}$), inner shear layers, and corner recirculation zones (CORZ).</em>
</p>

---

## 2. Multi-Point Flight Operating Envelope & Data Strategy

The neural surrogate is parameterized over $(x, y, z, \Phi)$ across four steady ANSYS Fluent 2025 R2 operating points (20-species non-premixed PDF hydrogen-air model, SST $k$-$\omega$, Discrete Ordinates radiation):

| Flight Operating Point | Equivalence Ratio ($\Phi$) | Thermal Power $P_{\text{th}}$ [kW] | Fuel Velocity $U_{\text{fuel}}$ [m/s] | Air Mass Flow $\dot{m}_{\text{air}}$ [g/s] | Supervised Data Role | Supervision Points |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Lean Idle** | **0.550** | 85.7 | 21.6 | 44.15 | Training Pool (80/20 split) | 1,218 fluid + 1,032 liner wall |
| **Approach** | **0.700** | 109.1 | 27.5 | 44.15 | **Strictly Blind Holdout** | **1,218 fluid + 13,409 liner wall** |
| **Cruise Baseline** | **0.895** | 139.4 | 35.3 | 44.15 | Training Pool (80/20 split) | 1,218 fluid + 1,032 liner wall |
| **Maximum Takeoff** | **1.000** | 155.7 | 39.4 | 44.15 | Training Pool (80/20 split) | 1,218 fluid + 1,032 liner wall |

* **Pooled Training Split (`split_manifest.json`):** $3,654$ interior rake samples ($2,923$ train / $731$ test) and $3,096$ liner wall samples ($z \in [0, 110]\,\text{mm}$; $2,476$ train / $620$ test).
* **Interior Collocation:** $N_{\text{pde}} = 80,000$ 4D Latin Hypercube points (mini-batch size $256$).
* **Boundary Collocation:** $N_{\text{bc}} = 10,000$ points ($2,500$ each on swirler inlet, dump plane, quartz liner, and exit).

---

## 3. Blind Holdout Verification Matrix ($\Phi = 0.70$)

Quantitative verification at the strictly withheld Approach condition ($\Phi = 0.70$) against ANSYS Fluent 2025 R2 across $N = 1,218$ interior rake points ($y = 0$) and $N = 13,409$ liner surface points ($z \in [0, 110]\,\text{mm}$):

| Physical Field / Metric | Symbol | $R^2$ Score | RMSE | MAE | NRMSE | Relative $L_2$ Error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Axial Velocity** | $W_z$ | $0.9962$ | $1.72\,\text{m/s}$ | $1.04\,\text{m/s}$ | $1.07\%$ | $5.37\%$ |
| **Tangential Swirl Velocity** | $V_\theta$ | $0.9895$ | $1.17\,\text{m/s}$ | $0.77\,\text{m/s}$ | $2.23\%$ | $7.87\%$ |
| **Static Temperature** | $T$ | $0.9871$ | $71.51\,\text{K}$ | $51.62\,\text{K}$ | $3.61\%$ | $4.43\%$ |
| **Gauge Static Pressure** | $p$ | $0.7955$ | $38.76\,\text{Pa}$ | $38.42\,\text{Pa}$ | $6.41\%$ | $6.89\%$ |
| **Hydroxyl Radical Fraction** | $X_{\text{OH}}$ | $0.8743$ | $0.81 \times 10^{-3}$ | $0.43 \times 10^{-3}$ | $10.71\%$ | $28.61\%$ |
| **Liner Wall Heat Flux** | $\|q''_{\text{wall}}\|$ | $0.7650$ | $33.62\,\text{kW/m}^2$ | $24.81\,\text{kW/m}^2$ | $11.43\%$ | $26.65\%$ |

### Global Diagnostics & Baseline Comparison ($\Phi = 0.70$)
* **CTRZ Reverse-Flow Core:** CFD (Ref. [2]): $z_{\text{start}} = 2.50\,\text{mm}$, $z_{\text{close}} = 101.80\,\text{mm}$ ($W_{z,\min} = -24.17\,\text{m/s}$) | DA-PINN: $W_{z,\min} = -22.88\,\text{m/s}$ at $z = 25.0\,\text{mm}$.
* **Combustor Pressure Drop ($\Delta P$):** CFD: $1312.2\,\text{Pa}$ | DA-PINN: $1273.4\,\text{Pa}$ ($2.96\%$ error).
* **Peak Flame Temperature ($T_{\max}$):** CFD: $2426.9\,\text{K}$ | DA-PINN: $2691.2\,\text{K}$ ($10.89\%$ off-rake grid peak).
* **Linear $\Phi$-Interpolation ($0.55 \leftrightarrow 0.895$):** $2.38\%$ ($W_z$), $5.21\%$ ($V_\theta$), $7.04\%$ ($p$), $4.47\%$ ($T$), $27.25\%$ ($X_{\text{OH}}$).
* **Matched Data+BC-Only NN (No PDE Loss):** $3.99\%$ ($W_z$), $7.24\%$ ($V_\theta$), $4.83\%$ ($p$), $3.20\%$ ($T$), $27.88\%$ ($X_{\text{OH}}$).

---

## 4. Mathematical Formulation & Continuous Governing Physics

```text
       +---------------------------------------------------------------------------------+
       |                  Continuous 4D Parameter Space: (x, y, z, \Phi)                 |
       +---------------------------------------------------------------------------------+
                                               |
                                               v
       +---------------------------------------------------------------------------------+
       |     Random Gaussian Fourier Feature Projections: \gamma(x) \in R^{128}          |
       |     * d = 64 frequency pairs, \sigma = 2.5                                      |
       +---------------------------------------------------------------------------------+
                                               |
                                               v
       +---------------------------------------------------------------------------------+
       |     6-Block Deep ResNet Trunk (192 units/block with SiLU activations)           |
       |     * Identity skip connections preserve gradient flow & higher-order derivatives|
       +---------------------------------------------------------------------------------+
                                               |
                        +----------------------+----------------------+
                        |                      |                      |
                        v                      v                      v
       +-------------------------------+ +-------------------+ +-------------------------+
       | Hydrodynamic Head             | | Thermal Head      | | Chemical Kinetics Head  |
       | * u, v, w, p                  | | * T, q''_wall     | | * Y_H2, Y_O2, Y_H2O     |
       | * \nu_t = 1e-3*Softplus(a_\nu)| | * q''_wall direct | | * X_OH >= 0 (X_NO untrn)|
       +-------------------------------+ +-------------------+ +-------------------------+
                        |                      |                      |
                        +----------------------+----------------------+
                                               |
                                               v
       +---------------------------------------------------------------------------------+
       |              Automatic Differentiation Engine (PyTorch Autograd)                |
       +---------------------------------------------------------------------------------+
                                               |
                                               v
       +---------------------------------------------------------------------------------+
       |     5 Continuous Conservation Residuals (Plus Data & BC Losses = 7 Terms)       |
       |     1. R_cont   = \nabla \cdot (\rho u) = 0                                     |
       |     2. R_mom    = \rho(u \cdot \nabla)u + (P_ref/P_0)\nabla p - \nabla\cdot\tau |
       |     3. R_swirl  = (P_ref/P_0)\partial p/\partial r - \rho (v_\theta^2 / r) = 0  |
       |     4. R_energy = \rho(u \cdot \nabla)T - \nabla\cdot[\rho \alpha_eff \nabla T] - Da \omega_T|
       |     5. R_species= \rho(u \cdot \nabla)Y_H2 - \nabla\cdot[\rho D_eff \nabla Y_H2] + Da \omega_T|
       +---------------------------------------------------------------------------------+
                                               |
                                               v
       +---------------------------------------------------------------------------------+
       |     Dynamic 7-Term ReLoBRaLo Loss Balancing & Phased Optimization               |
       |     * Stage 1: AdamW (1,500 steps, cosine decay 1e-3 -> 1e-5, active ReLoBRaLo) |
       |     * Stage 2: L-BFGS (250 iterations, frozen weights)                          |
       +---------------------------------------------------------------------------------+
```

### Governing Dimensionless Conservation Laws

All quantities are non-dimensionalized by characteristic scales ($L_0 = 85.0\,\text{mm}$, $U_0 = 151.54\,\text{m/s}$, $\rho_0 = 1.18\,\text{kg/m}^3$, $\Delta T_0 = 2080\,\text{K}$, $P_0 = \rho_0 U_0^2 = 2.71 \times 10^4\,\text{Pa}$, $\mu_0 = 1.85 \times 10^{-5}\,\text{Pa}\cdot\text{s}$), establishing $Re = 8.22 \times 10^5$, $Pr = 0.71$, $Sc = 0.65$, $Da = 12.8$, $Pr_t = 0.85$, and $Sc_t = 0.70$.

1. **Mass Conservation (Continuity):**

$$\mathcal{R}_{\text{cont}} \equiv \tilde{\nabla} \cdot (\tilde{\rho} \tilde{u}) = 0$$

2. **Favre-Averaged Navier-Stokes Momentum:**

$$\mathcal{R}_{\text{mom}} \equiv \tilde{\rho}(\tilde{u} \cdot \tilde{\nabla})\tilde{u} + \frac{P_{\text{ref}}}{P_0}\tilde{\nabla}\tilde{p} - \tilde{\nabla} \cdot \left[ \tilde{\rho}\tilde{\nu}_{\text{eff}} \left( \tilde{\nabla}\tilde{u} + (\tilde{\nabla}\tilde{u})^T - \frac{2}{3}(\tilde{\nabla}\cdot\tilde{u})I \right) \right] = 0$$

3. **Radial Swirl Momentum Balance (Soft Core Prior):**

$$\mathcal{R}_{\text{swirl}} \equiv \frac{P_{\text{ref}}}{P_0}\frac{\partial \tilde{p}}{\partial \tilde{r}} - \tilde{\rho} \frac{\tilde{v}_\theta^2}{\tilde{r}} = 0, \quad \tilde{r} = \sqrt{\tilde{x}^2 + \tilde{y}^2 + 10^{-8}}$$

4. **Sensible Thermal Energy Conservation:**

$$\mathcal{R}_{\text{energy}} \equiv \tilde{\rho}(\tilde{u} \cdot \tilde{\nabla})\tilde{T} - \tilde{\nabla} \cdot \left[ \tilde{\rho}\left(\frac{1}{Re Pr} + \frac{\tilde{\nu}_t}{Pr_t}\right)\tilde{\nabla}\tilde{T} \right] - Da \cdot \tilde{\dot{\omega}}_T = 0$$

5. **Fuel ($\text{H}_2$) Species Transport:**

$$\mathcal{R}_{\text{species}} \equiv \tilde{\rho}(\tilde{u} \cdot \tilde{\nabla})Y_{\text{H}_2} - \tilde{\nabla} \cdot \left[ \tilde{\rho}\left(\frac{1}{Re Sc} + \frac{\tilde{\nu}_t}{Sc_t}\right)\tilde{\nabla}Y_{\text{H}_2} \right] + Da \cdot \tilde{\dot{\omega}}_T = 0$$

6. **Ideal Gas State Coupling:**

$$\tilde{\rho}(\tilde{T}) = \frac{1}{1 + \beta \tilde{T}}, \quad \beta = \frac{\Delta T_0}{T_0} = 6.93$$

7. **Dynamic ReLoBRaLo Loss Weighting ($N_{\text{loss}} = 7$):**

$$\rho_m(t) = \frac{\mathcal{L}_m(t)}{\tau \mathcal{L}_m(t - \Delta t) + \epsilon}, \quad \hat{\lambda}_m(t) = N_{\text{loss}} \cdot \frac{\exp(\rho_m(t) / T_{\text{soft}})}{\sum_k \exp(\rho_k(t) / T_{\text{soft}})}$$

$$\lambda_m(t) = \alpha_{\text{ema}} \lambda_m(t - 1) + (1 - \alpha_{\text{ema}}) \hat{\lambda}_m(t), \quad \lambda_m \in [0.05, 50.0]$$

---

## 5. Key Visual Results

### A. Logged Optimization & Dynamic ReLoBRaLo Loss Balancing
Total logged loss decreases from $199.4$ at step 1 to $0.303$ at step 1,500 (AdamW) and $0.288$ after Stage 2 L-BFGS refinement (250 iterations with frozen weights).

<p align="center">
  <img src="figures/figure_3_training_convergence_relobralo.png" width="90%" alt="Logged Convergence History and ReLoBRaLo Weights">
  <br>
  <em>Logged optimization convergence and ReLoBRaLo weight trajectories across Stage 1 (AdamW, steps 1–1,500) and Stage 2 (L-BFGS, steps 1,501–1,750).</em>
</p>

### B. Blind Holdout Axial Velocity Traverses ($\Phi = 0.70$)
Compares ANSYS Fluent CFD, DA-PINN, and the matched Data+BC-only NN at $z = 5, 15, 25,$ and $80\,\text{mm}$ ($R^2 = 0.9962$, $\text{Rel. } L_2 = 5.37\%$ across all 1,218 interior coordinates).

<p align="center">
  <img src="figures/figure_4_axial_velocity_profiles.png" width="90%" alt="Axial Velocity Profiles">
  <br>
  <em>Radial profiles of axial velocity $W_z(r)$ at $z = 5, 15, 25,$ and $80\,\text{mm}$ for the blind holdout ($\Phi = 0.70$).</em>
</p>

### C. Centerline CTRZ, Baseline Benchmark, & Velocity Ratio
Evaluates the full $z \in [0, 110]\,\text{mm}$ centerline ($W_{z,\min} = -22.88\,\text{m/s}$ at $z = 25.0\,\text{mm}$), compares DA-PINN against Data+BC-only NN and linear $\Phi$-interpolation, and plots $|U|/S_{\text{T}}$ at $z = 5\,\text{mm}$ ($S_{\text{T}} \approx 1.69\,\text{m/s}$, $g_c \approx 4.34 \times 10^3\,\text{s}^{-1}$).

<p align="center">
  <img src="figures/figure_9_crz_and_flashback.png" width="90%" alt="Centerline CTRZ, Baseline Comparison, and Velocity Ratio">
  <br>
  <em>Flow stabilization, baseline benchmark, and radial velocity ratio $|U|/S_{\text{T}}$ at $\Phi = 0.70$.</em>
</p>

### D. Multi-Throttle Operability Scaling ($\Phi \in [0.55, 1.00]$)
Tracks peak flame temperature $T_{\max}(\Phi)$ and plane-averaged combustor pressure drop $\Delta P(\Phi)$ across all four operating conditions, highlighting the strictly blind holdout ($\Phi = 0.70$, green square marker).

<p align="center">
  <img src="figures/figure_10_scaling_and_computational_speedup.png" width="90%" alt="Multi-Throttle Scaling">
  <br>
  <em>Multi-throttle operability scaling across $\Phi \in [0.55, 1.00]$ including the blind holdout ($\Phi = 0.70$, green square).</em>
</p>

---

## 6. Repository Architecture

```text
.
├── .gitignore                          # Clean filter for python cache, binaries & local folders
├── LICENSE                             # Open-source MIT License
├── README.md                           # Master repository documentation
├── requirements.txt                    # Minimal scientific & deep learning dependencies
│
├── src/                                # Core Neural Network, PDE & Evaluation Modules
│   ├── config.py                       # Physical scales, strict holdout split & hyperparameters
│   ├── network.py                      # Gaussian Fourier projection, ResNet trunk & decoupled heads
│   ├── physics_loss.py                 # Stress-divergence Navier-Stokes, swirl, energy & H2 PDEs
│   ├── relobralo.py                    # Relative Loss Balancing with Random Lookback controller
│   ├── collocation_sampler.py          # 4D Latin Hypercube Sampling & boundary sampling
│   ├── data_loader.py                  # Multi-throttle CFD ingestion with leakage assertions
│   ├── train.py                        # Two-stage AdamW + L-BFGS training (DA-PINN & Data-Only)
│   ├── evaluate.py                     # Blind holdout, PDE RMS, & interpolation benchmark auditor
│   ├── generate_figures_synced.py      # Synced figure generator (Figs. 3-10 from real logs/CSVs)
│   └── plot_figure1_clean.py           # Clean Fig. 1 domain & CTRZ/CORZ topology schematic
│
├── models/                             # Trained Neural Surrogate Checkpoints
│   ├── best_multi_physics_model.pt     # 2.1 MB FP32 DA-PINN checkpoint (526,380 weights)
│   ├── final_multi_physics_model.pt    # Final DA-PINN checkpoint
│   ├── data_only_model.pt              # Matched Data+BC-only control checkpoint
│   └── final_data_only_model.pt        # Final Data+BC-only checkpoint
│
├── data/                               # Logged Training, Split Manifest & Holdout Outputs
│   ├── split_manifest.json             # Exact 80/20 train/test indices & holdout exclusion record
│   ├── multi_physics_training_history.json
│   ├── data_only_training_history.json
│   ├── phi070_multi_physics_audit_report.json
│   ├── phi070_multi_physics_blind_predictions.csv
│   ├── phi070_wall_heat_flux_predictions.csv
│   └── phi070_centerline_profile.csv
│
├── references/                         # Bibliography Database
│   └── references.bib
│
└── figures/                            # Master Publication Figures (300 DPI PNG & Vector PDF)
    ├── figure_1_architecture_and_domain.png / .pdf
    ├── figure_2_neural_architecture.png / .pdf
    ├── figure_3_training_convergence_relobralo.png / .pdf
    ├── figure_4_axial_velocity_profiles.png / .pdf
    ├── figure_5_tangential_velocity_profiles.png / .pdf
    ├── figure_6_static_temperature_profiles.png / .pdf
    ├── figure_7_chemical_kinetics_oh.png / .pdf
    ├── figure_8_pressure_and_heat_flux.png / .pdf
    ├── figure_9_crz_and_flashback.png / .pdf
    └── figure_10_scaling_and_computational_speedup.png / .pdf
```

---

## 7. Quick Start & Reproduction Guide

### Prerequisites
* Python 3.11+
* PyTorch 2.12+ (CPU or CUDA)

### 1. Environment Setup
```bash
git clone https://github.com/Prashantsk45/PINN_NEW.git
cd PINN_NEW
pip install -r requirements.txt
```

### 2. Running Inference with Pretrained Weights
```python
import torch
from src.network import MultiPhysicsFourierResPINN
from src.config import Scaler

scaler = Scaler()
model = MultiPhysicsFourierResPINN(fourier_dim=128, hidden_dim=192, num_blocks=6)
checkpoint = torch.load("models/best_multi_physics_model.pt", map_location="cpu")
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# Sample 4D coordinate: (x=0 mm, y=0 mm, z=25 mm, Phi=0.70)
input_tensor = scaler.transform(torch.tensor([[0.0, 0.0, 25.0, 0.70]]))
with torch.no_grad():
    predictions = model(input_tensor)
    print("Predicted static temperature:", predictions["T"].item(), "K")
```

### 3. Executing Full Training, Holdout Audit, & Figure Generation
```bash
# Train both DA-PINN and matched Data+BC-only control (1,500 AdamW + 250 L-BFGS)
python src/train.py

# Run blind holdout audit (Phi = 0.70), PDE RMS check, and linear interpolation baseline
python src/evaluate.py

# Regenerate Fig. 1 and Figs. 3-10 directly from logged JSON/CSV outputs
python src/plot_figure1_clean.py
python src/generate_figures_synced.py
```

---

## 8. Citation

```bibtex
@article{kamble2026pinncombustor,
  title     = {Physics-Informed Neural Networks for 3D Aerodynamic and Reacting Flow Reconstruction in a Hydrogen Swirl Aero-Engine Combustor},
  author    = {Kamble, Prashant Suresh},
  journal   = {Physics of Fluids},
  year      = {2026},
  note      = {Under Review in Physics of Fluids (AIP Publishing)},
  doi       = {10.2139/ssrn.7539041},
  url       = {https://doi.org/10.2139/ssrn.7539041}
}

@software{kamble2026pinndataset,
  author    = {Kamble, Prashant Suresh},
  title     = {Multi-Throttle Hydrogen Aero-Engine Swirl Combustor CFD and Physics-Informed Neural Network Dataset},
  month     = sep,
  year      = {2026},
  publisher = {Figshare},
  version   = {1.0},
  doi       = {10.6084/m9.figshare.33986668},
  url       = {https://doi.org/10.6084/m9.figshare.33986668}
}
```

---

## 9. Contact & Academic Inquiries

* **Author:** Prashant Suresh Kamble
* **Email:** [prashantsk.272@gmail.com](mailto:prashantsk.272@gmail.com)
* **ORCID:** [0009-0005-4228-3795](https://orcid.org/0009-0005-4228-3795)
* **Affiliation:** AeroMyne, Solapur, Maharashtra 413305, India
* **Preprint:** [SSRN Electronic Journal (doi:10.2139/ssrn.7539041)](https://doi.org/10.2139/ssrn.7539041)
* **Journal Status:** Under Review in *Physics of Fluids* (AIP Publishing)
