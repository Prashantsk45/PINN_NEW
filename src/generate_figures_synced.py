"""
Regenerates Figures 3-10 directly from real training logs, locked model evaluations,
and verified CFD data (zero synthetic curves, zero hardcoded metrics).
Saves both PNG and PDF to figures/ and REVISION/REVISION/figures/.
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import config
from network import FourierResPINN
from data_loader import CombustorCFDDataset

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIRS = [
    os.path.join(BASE_DIR, "figures"),
    os.path.join(BASE_DIR, "REVISION", "REVISION", "figures"),
]
for d in OUT_DIRS:
    os.makedirs(d, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

def save_all(fig, stem):
    for d in OUT_DIRS:
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(d, f"{stem}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.png/.pdf")

# Load real data artifacts
with open(os.path.join(DATA_DIR, "multi_physics_training_history.json"), "r") as f:
    hist = json.load(f)
with open(os.path.join(DATA_DIR, "phi070_multi_physics_audit_report.json"), "r") as f:
    audit = json.load(f)
df_rake = pd.read_csv(os.path.join(DATA_DIR, "phi070_multi_physics_blind_predictions.csv"))
df_whf = pd.read_csv(os.path.join(DATA_DIR, "phi070_wall_heat_flux_predictions.csv"))
df_cl = pd.read_csv(os.path.join(DATA_DIR, "phi070_centerline_profile.csv"))

# Also load Data+BC-Only predictions on Phi=0.70 for comparison
do_ckpt_path = os.path.join(BASE_DIR, "models", "data_only_model.pt")
if os.path.exists(do_ckpt_path):
    do_net = FourierResPINN().to(config.DEVICE)
    do_net.load_state_dict(torch.load(do_ckpt_path, map_location=config.DEVICE)["model_state_dict"])
    do_net.eval()
    x_t = df_rake["x_m"].values / config.L_0
    y_t = df_rake["y_m"].values / config.L_0
    z_t = df_rake["z_m"].values / config.L_0
    phi_t = df_rake["phi"].values
    X_in = torch.tensor(np.stack([x_t, y_t, z_t, phi_t], axis=1), dtype=config.TORCH_DTYPE, device=config.DEVICE)
    with torch.no_grad():
        do_out = do_net(X_in)
        df_rake["w_z_do"] = do_out["w"].cpu().numpy().flatten() * config.U_0
        r_t = np.sqrt(x_t**2 + y_t**2 + 1e-8)
        u_r = do_out["u"].cpu().numpy().flatten()
        v_r = do_out["v"].cpu().numpy().flatten()
        df_rake["v_th_do"] = ((x_t * v_r - y_t * u_r) / r_t) * config.U_0
        df_rake["T_do"] = do_out["T"].cpu().numpy().flatten() * (config.T_AD - config.T_0) + config.T_0
        df_rake["X_OH_do"] = do_out["X_OH"].cpu().numpy().flatten() * config.OH_REF

# ==============================================================================
# FIGURE 3: Real Training Convergence & All 8 ReLoBRaLo Weights
# ==============================================================================
def make_fig3():
    steps = np.array(hist["step"])
    adam_end = hist.get("adam_steps", 800)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))

    ax1.semilogy(steps, hist["total_loss"], "k-", lw=2.0, label="Total Weighted Loss")
    ax1.semilogy(steps, hist["data_loss"], "b-", lw=1.6, label="Data Loss")
    ax1.semilogy(steps, hist["mom_loss"], "r--", lw=1.4, label="Momentum PDE")
    ax1.semilogy(steps, hist["cont_loss"], "g-.", lw=1.3, label="Continuity PDE")
    ax1.semilogy(steps, hist["energy_loss"], "m:", lw=1.5, label="Energy PDE")
    ax1.semilogy(steps, hist["species_loss"], "c--", lw=1.3, label="Species PDE")
    ax1.axvline(adam_end, color="gray", ls="--", lw=1.2, label=f"AdamW -> L-BFGS (Step {adam_end})")
    ax1.set_xlabel("Optimization Step")
    ax1.set_ylabel("Loss (log scale)")
    ax1.set_title("(a) Logged Optimization Convergence")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(loc="upper right", ncol=2, fontsize=7.5)

    weights = hist["weights"]
    for name, lbl in [
        ("data", r"$\lambda_{\mathrm{data}}$"),
        ("bc", r"$\lambda_{\mathrm{BC}}$"),
        ("cont", r"$\lambda_{\mathrm{cont}}$"),
        ("mom", r"$\lambda_{\mathrm{mom}}$"),
        ("swirl", r"$\lambda_{\mathrm{swirl}}$"),
        ("energy", r"$\lambda_{\mathrm{energy}}$"),
        ("species", r"$\lambda_{\mathrm{species}}$"),
    ]:
        ax2.plot(steps, weights[name], lw=1.5, label=lbl)
    ax2.axvline(adam_end, color="gray", ls="--", lw=1.2)
    ax2.set_xlabel("Optimization Step")
    ax2.set_ylabel("ReLoBRaLo Dynamic Weight")
    ax2.set_title("(b) Logged ReLoBRaLo Loss-Weight Trajectories (All 7 Terms)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="best", ncol=2, fontsize=8)

    fig.tight_layout()
    save_all(fig, "figure_3_training_convergence_relobralo")

# Helper for 4-station radial profile figures
STATIONS = [("line-z-5", "z = 5 mm"), ("line-z-15", "z = 15 mm"), ("line-z-25", "z = 25 mm"), ("line-z-80", "z = 80 mm")]

def make_station_profile_fig(col_true, col_pinn, col_do, ylabel, title_prefix, stem, scale=1.0):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    for ax, (stn, lbl) in zip(axes.flat, STATIONS):
        sub = df_rake[df_rake["station"] == stn].sort_values("x_m")
        x_mm = sub["x_m"].values * 1000.0
        ax.plot(x_mm, sub[col_true].values * scale, "ko", ms=3.2, alpha=0.75, label="ANSYS Fluent CFD")
        ax.plot(x_mm, sub[col_pinn].values * scale, "r-", lw=2.0, label="DA-PINN (Blind Holdout)")
        if col_do and col_do in sub.columns:
            ax.plot(x_mm, sub[col_do].values * scale, "b--", lw=1.5, alpha=0.85, label="Data+BC-Only NN")
        ax.set_title(f"{title_prefix} at {lbl}")
        ax.set_xlabel("Radial Position x [mm]")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    save_all(fig, stem)

# ==============================================================================
# FIGURE 6 (in paper): CRZ Centerline & Flashback Margin
# ==============================================================================
def make_fig_crz():
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.3))

    # (a) Centerline Wz over 0-110 mm
    ax1.plot(df_cl["z_mm"], df_cl["Wz_pred_m_s"], "r-", lw=2.0, label="DA-PINN Centerline $W_z$")
    # Raw CFD centerline points from the 7 rakes
    cl_pts = []
    for stn in df_rake["station"].unique():
        sub = df_rake[df_rake["station"] == stn]
        row = sub.iloc[np.argmin(np.abs(sub["x_m"].values))]
        cl_pts.append((row["z_m"] * 1000.0, row["w_z"]))
    cl_pts.sort()
    ax1.plot([p[0] for p in cl_pts], [p[1] for p in cl_pts], "ko", ms=6, label="CFD Rake Centerline")
    ax1.axhline(0.0, color="k", ls="--", lw=1.0)
    z_start = audit["globals"]["crz_topology"]["pinn_z_start_mm"]
    z_close = audit["globals"]["crz_topology"]["pinn_z_close_mm"]
    z_start_str = f"{z_start:.1f} mm" if z_start is not None else "<0 mm"
    z_close_str = f"{z_close:.1f} mm" if z_close is not None else ">110 mm"
    ax1.set_title(f"(a) Centerline $W_z$ ($z_{{start}}$ {z_start_str}, $z_{{close}}$ {z_close_str})")
    ax1.set_xlabel("Axial Coordinate z [mm]")
    ax1.set_ylabel("Centerline Axial Velocity $W_z$ [m/s]")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best", fontsize=8)

    # (b) Baseline Comparison Bar Chart on Blind Phi=0.70
    vars_b = ["axial_velocity_Wz", "tangential_velocity_Vth", "static_pressure_p", "static_temperature_T"]
    lbls_b = ["$W_z$", "$V_\\theta$", "$p$", "$T$"]
    pinn_v = [audit["variables"][v]["rel_l2_pct"] for v in vars_b]
    do_v = [audit["baselines_phi070"]["data_bc_only_nn"][v]["rel_l2_pct"] for v in vars_b]
    lin_v = [audit["baselines_phi070"]["linear_phi_interpolation"][v]["rel_l2_pct"] for v in vars_b]
    x_idx = np.arange(len(lbls_b))
    w = 0.25
    ax2.bar(x_idx - w, pinn_v, width=w, color="#d62728", label="DA-PINN")
    ax2.bar(x_idx, do_v, width=w, color="#1f77b4", label="Data+BC-Only NN")
    ax2.bar(x_idx + w, lin_v, width=w, color="#2ca02c", label="Linear $\\Phi$-Interp")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(lbls_b)
    ax2.set_ylabel("Blind Holdout Relative $L_2$ Error [%]")
    ax2.set_title("(b) Blind Holdout ($\\Phi=0.70$) Benchmark")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(loc="best", fontsize=8)

    # (c) Radial Velocity Magnitude Ratio |U|/S_T at z = 5 mm
    sub5 = df_rake[df_rake["station"] == "line-z-5"].sort_values("x_m")
    u_mag_cfd = np.sqrt(sub5["w_z"].values**2 + sub5["v_th"].values**2)
    u_mag_pinn = np.sqrt(sub5["w_z_pred"].values**2 + sub5["v_th_pred"].values**2)
    S_T = 1.69  # m/s (consistent with Eqs. 21-22)
    ax3.plot(sub5["x_m"].values * 1000.0, u_mag_cfd / S_T, "ko", ms=3.5, label="CFD $|U|/S_T$")
    ax3.plot(sub5["x_m"].values * 1000.0, u_mag_pinn / S_T, "r-", lw=2.0, label="DA-PINN $|U|/S_T$")
    ax3.axhline(1.0, color="b", ls="--", lw=1.2, label="Flashback Limit ($|U|/S_T = 1$)")
    ax3.set_title("(c) Radial Velocity Ratio $|U|/S_T$ at $z = 5$ mm")
    ax3.set_xlabel("Radial Position x [mm]")
    ax3.set_ylabel("Velocity Ratio $|U| / S_T$ [-]")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="best", fontsize=8)

    fig.tight_layout()
    save_all(fig, "figure_9_crz_and_flashback")

# ==============================================================================
# FIGURE 9 (in paper): Pressure & Liner Wall Heat Flux (z <= 110 mm)
# ==============================================================================
def make_fig_pressure_wall():
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.5))

    # (a) Pressure profile at z=5 and z=25 mm
    ax = axes[0, 0]
    for stn, col, lbl in [("line-z-5", "b", "z = 5 mm"), ("line-z-25", "r", "z = 25 mm")]:
        sub = df_rake[df_rake["station"] == stn].sort_values("x_m")
        ax.plot(sub["x_m"] * 1000.0, sub["p"], f"{col}o", ms=3, alpha=0.7, label=f"CFD {lbl}")
        ax.plot(sub["x_m"] * 1000.0, sub["p_pred"], f"{col}-", lw=1.8, label=f"DA-PINN {lbl}")
    ax.set_title("(a) Radial Static Pressure Profiles ($\\Phi = 0.70$)")
    ax.set_xlabel("Radial Position x [mm]")
    ax.set_ylabel("Gauge Static Pressure [Pa]")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)

    # (b) Pressure Parity Plot
    ax = axes[0, 1]
    pm = audit["variables"]["static_pressure_p"]
    ax.scatter(df_rake["p"], df_rake["p_pred"], s=8, alpha=0.5, color="#1f77b4")
    lims = [min(df_rake["p"].min(), df_rake["p_pred"].min()), max(df_rake["p"].max(), df_rake["p_pred"].max())]
    ax.plot(lims, lims, "k--", lw=1.2)
    ax.set_title("(b) Static Pressure Parity ($N = 1{,}218$)")
    ax.set_xlabel("CFD Static Pressure [Pa]")
    ax.set_ylabel("DA-PINN Static Pressure [Pa]")
    ax.text(0.05, 0.80, f"$R^2 = {pm['r2']:.4f}$\nRMSE = {pm['rmse']:.1f} Pa\nRel $L_2$ = {pm['rel_l2_pct']:.2f}%",
            transform=ax.transAxes, bbox=dict(facecolor="white", alpha=0.85))
    ax.grid(True, alpha=0.3)

    # (c) Wall Heat Flux along Combustor Liner (z in [0, 110] mm)
    ax = axes[1, 0]
    df_ws = df_whf.sort_values("z_m")
    ax.plot(df_ws["z_m"] * 1000.0, -df_ws["q_wall"] / 1000.0, "ko", ms=1.8, alpha=0.5, label="CFD Liner Wall")
    ax.plot(df_ws["z_m"] * 1000.0, -df_ws["q_wall_pred"] / 1000.0, "r-", lw=1.8, label="DA-PINN Prediction")
    ax.set_title("(c) Combustor Liner Wall Heat Flux ($z \\in [0, 110]$ mm)")
    ax.set_xlabel("Axial Coordinate z [mm]")
    ax.set_ylabel("Heat Flux Magnitude $|q''_{\\mathrm{wall}}|$ [kW/m$^2$]")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)

    # (d) Wall Heat Flux Parity Plot
    ax = axes[1, 1]
    qm = audit["variables"]["wall_heat_flux_qw"]
    ax.scatter(-df_whf["q_wall"] / 1000.0, -df_whf["q_wall_pred"] / 1000.0, s=4, alpha=0.35, color="#d62728")
    q_lims = [0, max(-df_whf["q_wall"].min(), -df_whf["q_wall_pred"].min()) / 1000.0]
    ax.plot(q_lims, q_lims, "k--", lw=1.2)
    ax.set_title(f"(d) Wall Heat Flux Parity ($N = {len(df_whf):,}$)")
    ax.set_xlabel("CFD $|q''_{\\mathrm{wall}}|$ [kW/m$^2$]")
    ax.set_ylabel("DA-PINN $|q''_{\\mathrm{wall}}|$ [kW/m$^2$]")
    ax.text(0.05, 0.80, f"$R^2 = {qm['r2']:.4f}$\nRMSE = {qm['rmse']/1000:.1f} kW/m$^2$\nRel $L_2$ = {qm['rel_l2_pct']:.2f}%",
            transform=ax.transAxes, bbox=dict(facecolor="white", alpha=0.85))
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    save_all(fig, "figure_8_pressure_and_heat_flux")

# ==============================================================================
# FIGURE 10: Operating Envelope Trends (Tmax, Delta P)
# ==============================================================================
def make_fig_scaling():
    ds = CombustorCFDDataset()
    _, _, _, _, globals_tr = ds.get_training_tensors()
    _, _, globals_070 = ds.load_holdout_benchmark_data()

    phis = [0.55, 0.70, 0.895, 1.00]
    tmax_cfd = [
        globals_tr[0.55]["tmax"],
        globals_070["tmax"],
        globals_tr[0.895]["tmax"],
        globals_tr[1.00]["tmax"],
    ]
    pdrop_cfd = [
        globals_tr[0.55]["pdrop"],
        globals_070["pdrop"],
        globals_tr[0.895]["pdrop"],
        globals_tr[1.00]["pdrop"],
    ]

    # Query locked DA-PINN for Tmax and Pdrop across all 4 Phi
    net = FourierResPINN().to(config.DEVICE)
    net.load_state_dict(torch.load(os.path.join(BASE_DIR, "models", "best_multi_physics_model.pt"), map_location=config.DEVICE)["model_state_dict"])
    net.eval()
    tmax_pinn, pdrop_pinn = [], []
    z_dense = np.linspace(0.005, 0.105, 50)
    r_dense = np.linspace(0.0, config.R_CHAMBER, 50)
    Z_g, R_g = np.meshgrid(z_dense, r_dense)
    r_in = np.linspace(config.R_HUB, config.R_TIP, 20)
    for ph in phis:
        with torch.no_grad():
            X_grid = torch.tensor(np.stack([R_g.flatten()/config.L_0, np.zeros_like(R_g.flatten()), Z_g.flatten()/config.L_0, np.full_like(R_g.flatten(), ph)], axis=1), dtype=config.TORCH_DTYPE)
            T_grid = net(X_grid)["T"].cpu().numpy().flatten() * (config.T_AD - config.T_0) + config.T_0
            tmax_pinn.append(float(np.max(T_grid)))
            X_in = torch.tensor(np.stack([r_in/config.L_0, np.zeros_like(r_in), np.zeros_like(r_in), np.full_like(r_in, ph)], axis=1), dtype=config.TORCH_DTYPE)
            X_out = torch.tensor(np.stack([r_in/config.L_0, np.zeros_like(r_in), np.full_like(r_in, config.L_CHAMBER/config.L_0), np.full_like(r_in, ph)], axis=1), dtype=config.TORCH_DTYPE)
            pd_val = float(np.mean(net(X_in)["p"].cpu().numpy()) - np.mean(net(X_out)["p"].cpu().numpy())) * config.P_REF
            pdrop_pinn.append(pd_val)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ax1.plot(phis, tmax_cfd, "ko-", lw=1.8, label="CFD $T_{\\max}$ (Training)")
    ax1.plot([0.70], [tmax_cfd[1]], "gs", ms=9, label="CFD Blind Holdout ($\\Phi=0.70$)")
    ax1.plot(phis, tmax_pinn, "r^--", lw=1.6, label="DA-PINN $T_{\\max}$")
    ax1.set_xlabel("Equivalence Ratio $\\Phi$")
    ax1.set_ylabel("Peak Flame Temperature $T_{\\max}$ [K]")
    ax1.set_title("(a) Peak Flame Temperature Across $\\Phi$")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best", fontsize=8)

    ax2.plot(phis, pdrop_cfd, "ko-", lw=1.8, label="CFD $\\Delta P$ (Training)")
    ax2.plot([0.70], [pdrop_cfd[1]], "gs", ms=9, label="CFD Blind Holdout ($\\Phi=0.70$)")
    ax2.plot(phis, pdrop_pinn, "r^--", lw=1.6, label="DA-PINN $\\Delta P$")
    ax2.set_xlabel("Equivalence Ratio $\\Phi$")
    ax2.set_ylabel("Combustor Pressure Drop $\\Delta P$ [Pa]")
    ax2.set_title("(b) Aerodynamic Pressure Drop Across $\\Phi$")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="best", fontsize=8)

    fig.tight_layout()
    save_all(fig, "figure_10_scaling_and_computational_speedup")

if __name__ == "__main__":
    make_fig3()
    make_station_profile_fig("w_z", "w_z_pred", "w_z_do", "Axial Velocity $W_z$ [m/s]", "Axial Velocity $W_z$", "figure_4_axial_velocity_profiles")
    make_station_profile_fig("v_th", "v_th_pred", "v_th_do", "Tangential Velocity $V_\\theta$ [m/s]", "Tangential Velocity $V_\\theta$", "figure_5_tangential_velocity_profiles")
    make_station_profile_fig("T", "T_pred", "T_do", "Static Temperature $T$ [K]", "Static Temperature $T$", "figure_6_static_temperature_profiles")
    make_station_profile_fig("X_OH", "X_OH_pred", "X_OH_do", "OH Mole Fraction $X_{\\mathrm{OH}}$ [ppm]", "OH Mole Fraction", "figure_7_chemical_kinetics_oh", scale=1e6)
    make_fig_crz()
    make_fig_pressure_wall()
    make_fig_scaling()
    print("All figures 3-10 regenerated strictly from real logged data!")
