"""
Generate clean Figure 1 (Combustor Domain & Aerodynamic Flow Topology)
with consistent CTRZ / CORZ labels, wall geometry, and forward stagnation point.
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 11.5
plt.rcParams['legend.fontsize'] = 8.5

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIRS = [
    os.path.join(BASE_DIR, "figures"),
    os.path.join(BASE_DIR, "REVISION", "REVISION", "figures"),
]
for d in OUT_DIRS:
    os.makedirs(d, exist_ok=True)

station_z = [5, 10, 15, 25, 40, 60, 80]
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2']

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))

# --- Panel (a): Combustor Domain & 7 Measurement Stations ---
ax1.set_xlim(-5, 115)
ax1.set_ylim(-50, 50)
ax1.grid(True, linestyle='--', alpha=0.35)

# Chamber walls
ax1.plot([0, 110], [42.5, 42.5], 'k-', lw=2.8, label='Combustor Liner Wall (|x| = 42.5 mm)')
ax1.plot([0, 110], [-42.5, -42.5], 'k-', lw=2.8)
ax1.plot([0, 0], [15.0, 42.5], 'k-', lw=2.8)
ax1.plot([0, 0], [-42.5, -15.0], 'k-', lw=2.8)

# Annular swirl nozzle
ax1.fill_between([0, 5], [6.0, 6.0], [15.0, 15.0], color='#ffbb78', alpha=0.7, label='Swirl Nozzle ($R_{\\mathrm{tip}}$ = 15 mm)')
ax1.fill_between([0, 5], [-15.0, -15.0], [-6.0, -6.0], color='#ffbb78', alpha=0.7)

# Center hub
ax1.fill_between([-5, 0], [-6.0, -6.0], [6.0, 6.0], color='#8c8c8c', alpha=0.85, label='Center Hub ($R_{\\mathrm{hub}}$ = 6 mm)')

# 7 Rakes
for z, c in zip(station_z, colors):
    ax1.plot([z, z], [-42.5, 42.5], '--', color=c, lw=1.8, label=f'Rake $z$ = {z} mm')

# Centerline
ax1.plot([0, 110], [0, 0], 'k-.', lw=1.1, alpha=0.8, label='Centerline ($r = 0$)')

ax1.set_xlabel('Axial Distance $z$ [mm]')
ax1.set_ylabel('Transverse Coordinate $x$ [mm]')
ax1.set_title('(a) Combustor Domain & 7 Measurement Stations')
ax1.legend(loc='lower right', fontsize=7.8, framealpha=0.92)

# --- Panel (b): Swirl Flow Aerodynamic Topology & Recirculation ---
ax2.set_xlim(-5, 115)
ax2.set_ylim(-50, 50)
ax2.grid(True, linestyle='--', alpha=0.35)

# Chamber walls
ax2.plot([0, 110], [42.5, 42.5], 'k-', lw=2.8)
ax2.plot([0, 110], [-42.5, -42.5], 'k-', lw=2.8)
ax2.plot([0, 0], [15.0, 42.5], 'k-', lw=2.8)
ax2.plot([0, 0], [-42.5, -15.0], 'k-', lw=2.8)

# CTRZ bubble schematic (z_start = 2.5 mm, z_close = 101.8 mm)
z_ctrz = np.linspace(2.5, 101.8, 200)
# Smooth asymmetric bubble envelope
t_norm = (z_ctrz - 2.5) / (101.8 - 2.5)
r_env = 18.0 * np.sin(np.pi * t_norm ** 0.7)
ax2.fill_between(z_ctrz, -r_env, r_env, color='#f49ac1', alpha=0.35, label='Central Toroidal Recirculation Zone (CTRZ, $W_z < 0$)')

# Corner Recirculation Zones (CORZ)
ax2.fill([0, 20, 0], [25, 42.5, 42.5], color='#b2df8a', alpha=0.35, label='Corner Recirculation Zone (CORZ)')
ax2.fill([0, 20, 0], [-25, -42.5, -42.5], color='#b2df8a', alpha=0.35)

# Inner Flame Shear Layer
ax2.plot([5, 50], [12, 32], 'r-', lw=2.2, label='Inner Flame Shear Layer')
ax2.plot([5, 50], [-12, -32], 'r-', lw=2.2)

# Forward Stagnation Point marker at z = 2.5 mm
ax2.plot(2.5, 0, 'ko', ms=6.5, zorder=5)
ax2.annotate(
    'Forward Stagnation Point\n$z_{\\mathrm{start}} \\approx 2.50\\,\\mathrm{mm}$ ($W_z = 0$)',
    xy=(2.5, 0), xytext=(30, 0),
    ha='left', va='center', fontsize=8.8,
    bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='black', lw=1.0),
    arrowprops=dict(arrowstyle='->', lw=1.5, color='black')
)

ax2.set_xlabel('Axial Distance $z$ [mm]')
ax2.set_ylabel('Transverse Coordinate $x$ [mm]')
ax2.set_title('(b) Swirl Flow Aerodynamic Topology & Recirculation')
ax2.legend(loc='lower right', fontsize=8.0, framealpha=0.92)

plt.tight_layout()
for d in OUT_DIRS:
    fig.savefig(os.path.join(d, "figure_1_architecture_and_domain.png"), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(d, "figure_1_architecture_and_domain.pdf"), dpi=300, bbox_inches='tight')
plt.close(fig)
print("Regenerated figure_1_architecture_and_domain.png and .pdf cleanly.")
