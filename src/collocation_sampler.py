"""
Meshless Collocation Point Sampler for 3D Square-Chamber Swirl Combustor PINN.
Generates interior PDE collocation points via Latin Hypercube Sampling (LHS)
over the full 85 x 85 x 110 mm^3 square chamber and boundary condition
collocation points (Coaxial Dual-Swirl Inlet, Square Dump Step, Four Flat Liner Walls, Square Outlet).
"""

import numpy as np
import torch
from scipy.stats import qmc

import config


class CombustorCollocationSampler:
    """
    Generates space-filling meshless collocation points in the square
    combustor domain: x, y in [-42.5, +42.5] mm, z in [0, 110] mm, Phi in [0.55, 1.00].
    """
    def __init__(self, seed=config.RANDOM_SEED):
        self.seed = seed
        self.sampler = qmc.LatinHypercube(d=4, seed=seed)

    def sample_interior_points(self, n_points=config.N_PDE_COLLOCATION):
        """
        Samples n_points uniformly in the full square chamber volume:
        x in [-R_CHAMBER, +R_CHAMBER]
        y in [-R_CHAMBER, +R_CHAMBER]
        z in [0, L_CHAMBER]
        phi in [0.55, 1.00]

        Returns:
            torch.Tensor of shape (n_points, 4): [x_tilde, y_tilde, z_tilde, phi_tilde]
        """
        lhs_samples = self.sampler.random(n=n_points)

        x = (2.0 * lhs_samples[:, 0] - 1.0) * config.R_CHAMBER
        y = (2.0 * lhs_samples[:, 1] - 1.0) * config.R_CHAMBER
        z = config.L_CHAMBER * lhs_samples[:, 2]
        phi = 0.55 + (1.00 - 0.55) * lhs_samples[:, 3]

        x_tilde = x / config.L_0
        y_tilde = y / config.L_0
        z_tilde = z / config.L_0
        phi_tilde = phi

        X_pde = np.stack([x_tilde, y_tilde, z_tilde, phi_tilde], axis=1)
        return torch.tensor(X_pde, dtype=config.TORCH_DTYPE, requires_grad=True)

    def sample_boundary_points(self, n_points_per_bc=2500):
        """
        Generates boundary collocation points matching Section II.A geometry:
        1. Inlet (z = 0, r <= 12.5 mm): central air, H2 slot, and outer swirl air
        2. Dump Wall (z = 0, x,y in [-42.5, +42.5] mm, r > 12.5 mm)
        3. Liner Wall (four flat quartz walls: |x|=42.5 mm or |y|=42.5 mm, z in [0, 110] mm)
        4. Outlet (z = 110 mm, full square cross-section x,y in [-42.5, +42.5] mm)
        """
        rng = np.random.default_rng(self.seed)
        r_outer_tip = 0.0125  # 12.5 mm outer swirler radius (Section II.A)

        # 1. Coaxial Dual-Swirl Inlet (z = 0, 0 <= r <= 12.5 mm)
        r_in = r_outer_tip * np.sqrt(rng.uniform(0.0, 1.0, n_points_per_bc))
        th_in = rng.uniform(0.0, 2.0 * np.pi, n_points_per_bc)
        x_in = r_in * np.cos(th_in)
        y_in = r_in * np.sin(th_in)
        z_in = np.zeros(n_points_per_bc)
        phi_in = rng.uniform(0.55, 1.00, n_points_per_bc)
        inlet_coords = np.stack([x_in / config.L_0, y_in / config.L_0, z_in / config.L_0, phi_in], axis=1)

        # 2. Square Dump Step Wall (z = 0, x,y in [-42.5, +42.5] mm, r > 12.5 mm)
        x_list, y_list = [], []
        while sum(len(a) for a in x_list) < n_points_per_bc:
            cand_x = rng.uniform(-config.R_CHAMBER, config.R_CHAMBER, n_points_per_bc * 2)
            cand_y = rng.uniform(-config.R_CHAMBER, config.R_CHAMBER, n_points_per_bc * 2)
            mask = (cand_x ** 2 + cand_y ** 2) > (r_outer_tip ** 2)
            x_list.append(cand_x[mask])
            y_list.append(cand_y[mask])
        x_dump = np.concatenate(x_list)[:n_points_per_bc]
        y_dump = np.concatenate(y_list)[:n_points_per_bc]
        z_dump = np.zeros(n_points_per_bc)
        phi_dump = rng.uniform(0.55, 1.00, n_points_per_bc)
        dump_coords = np.stack([x_dump / config.L_0, y_dump / config.L_0, z_dump / config.L_0, phi_dump], axis=1)

        # 3. Four Flat Combustor Liner Walls (|x| = 42.5 mm or |y| = 42.5 mm)
        face_idx = rng.integers(0, 4, size=n_points_per_bc)
        t_pos = rng.uniform(-config.R_CHAMBER, config.R_CHAMBER, n_points_per_bc)
        x_wall = np.empty(n_points_per_bc)
        y_wall = np.empty(n_points_per_bc)
        x_wall[face_idx == 0] = config.R_CHAMBER
        y_wall[face_idx == 0] = t_pos[face_idx == 0]
        x_wall[face_idx == 1] = -config.R_CHAMBER
        y_wall[face_idx == 1] = t_pos[face_idx == 1]
        x_wall[face_idx == 2] = t_pos[face_idx == 2]
        y_wall[face_idx == 2] = config.R_CHAMBER
        x_wall[face_idx == 3] = t_pos[face_idx == 3]
        y_wall[face_idx == 3] = -config.R_CHAMBER
        z_wall = rng.uniform(0.0, config.L_CHAMBER, n_points_per_bc)
        phi_wall = rng.uniform(0.55, 1.00, n_points_per_bc)
        wall_coords = np.stack([x_wall / config.L_0, y_wall / config.L_0, z_wall / config.L_0, phi_wall], axis=1)

        # 4. Square Combustor Outlet (z = L_chamber, x,y in [-42.5, +42.5] mm)
        x_out = rng.uniform(-config.R_CHAMBER, config.R_CHAMBER, n_points_per_bc)
        y_out = rng.uniform(-config.R_CHAMBER, config.R_CHAMBER, n_points_per_bc)
        z_out = np.full(n_points_per_bc, config.L_CHAMBER)
        phi_out = rng.uniform(0.55, 1.00, n_points_per_bc)
        outlet_coords = np.stack([x_out / config.L_0, y_out / config.L_0, z_out / config.L_0, phi_out], axis=1)

        return {
            'inlet': torch.tensor(inlet_coords, dtype=config.TORCH_DTYPE, requires_grad=True),
            'dump': torch.tensor(dump_coords, dtype=config.TORCH_DTYPE, requires_grad=True),
            'wall': torch.tensor(wall_coords, dtype=config.TORCH_DTYPE, requires_grad=True),
            'outlet': torch.tensor(outlet_coords, dtype=config.TORCH_DTYPE, requires_grad=True)
        }


if __name__ == "__main__":
    sampler = CombustorCollocationSampler()
    pde_pts = sampler.sample_interior_points(10000)
    bc_dict = sampler.sample_boundary_points(1000)

    print("--- Collocation Sampler Verification (Square Domain) ---")
    print(f"Interior PDE Points Shape: {pde_pts.shape}, x_tilde range=[{pde_pts[:,0].min():.3f}, {pde_pts[:,0].max():.3f}]")
    print(f"Inlet BC Points Shape:     {bc_dict['inlet'].shape}")
    print(f"Dump Wall Points Shape:    {bc_dict['dump'].shape}")
    print(f"Liner Wall Points Shape:   {bc_dict['wall'].shape}")
    print(f"Outlet BC Points Shape:    {bc_dict['outlet'].shape}")
