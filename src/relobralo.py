"""
ReLoBRaLo: Relative Loss Balancing with Random Lookback for Multi-Objective Physics-Informed Learning.
Paper: Bischof & Kraus (2025/2022), Computer Methods in Applied Mechanics and Engineering.
Dynamically balances PDE, BC, and Data losses with genuine Bernoulli random lookback.
"""

import torch
import config


class ReLoBRaLo:
    """
    Tracks loss components across iterations and dynamically balances weights
    based on relative loss progress with Bernoulli random lookback to step 0.
    """
    def __init__(self,
                 loss_names=('data', 'bc', 'cont', 'mom', 'swirl', 'energy', 'species'),
                 temperature=config.RELOBRALO_TEMPERATURE,
                 alpha=config.RELOBRALO_ALPHA,
                 tau=config.RELOBRALO_TAU,
                 rho_lookback=0.95,
                 seed=config.RANDOM_SEED,
                 device=config.DEVICE):
        self.loss_names = list(loss_names)
        self.num_losses = len(self.loss_names)
        self.temperature = temperature
        self.alpha = alpha
        self.tau = tau
        self.rho_lookback = rho_lookback
        self.device = device
        self.rng = torch.Generator(device='cpu')
        self.rng.manual_seed(seed)

        self.lambdas = torch.ones(self.num_losses, device=self.device, dtype=torch.float32)
        self.prev_losses = None
        self.init_losses = None
        self.step_count = 0
        self.weight_history = {name: [] for name in self.loss_names}

    def _softmax_weights(self, ratio_vec):
        eps = 1e-8
        scaled = ratio_vec / self.temperature
        exp_vals = torch.exp(scaled - torch.max(scaled))
        return self.num_losses * (exp_vals / (torch.sum(exp_vals) + eps))

    def update(self, current_loss_dict):
        """
        Updates dynamic weights using Bischof & Kraus random lookback:
        - Step 0: initializes L_0 and L_prev with uniform weights (1.0).
        - Step t > 0: computes candidate weights relative to L_{t-1} (lam_hat) and
          relative to L_0 (lam_hist), blends historical weight via Bernoulli random
          lookback rho ~ Bernoulli(rho_lookback), and applies EMA smoothing.
        """
        losses = torch.stack([current_loss_dict[name].detach() for name in self.loss_names])

        if self.step_count == 0:
            self.init_losses = losses.clone()
            self.prev_losses = losses.clone()
            self.step_count += 1
            for i, name in enumerate(self.loss_names):
                self.weight_history[name].append(self.lambdas[i].item())
            total_loss = sum(self.lambdas[i] * current_loss_dict[name]
                             for i, name in enumerate(self.loss_names))
            return {name: self.lambdas[i].item() for i, name in enumerate(self.loss_names)}, total_loss

        eps = 1e-8
        # Short-term progress relative to t - 1
        ratio_prev = losses / (self.tau * self.prev_losses + eps)
        lam_hat_prev = self._softmax_weights(ratio_prev)

        # Long-term lookback relative to t = 0
        ratio_init = losses / (self.tau * self.init_losses + eps)
        lam_hat_init = self._softmax_weights(ratio_init)

        # Bernoulli random lookback: rho = 1 keeps EMA history, rho = 0 resets toward L_0 weights
        rho_sample = 1.0 if torch.rand(1, generator=self.rng).item() < self.rho_lookback else 0.0
        lam_hist = rho_sample * self.lambdas + (1.0 - rho_sample) * lam_hat_init

        self.lambdas = self.alpha * lam_hist + (1.0 - self.alpha) * lam_hat_prev
        self.lambdas = torch.clamp(self.lambdas, min=0.05, max=50.0)

        self.prev_losses = losses.clone()
        self.step_count += 1

        for i, name in enumerate(self.loss_names):
            self.weight_history[name].append(self.lambdas[i].item())

        total_loss = sum(self.lambdas[i] * current_loss_dict[name]
                         for i, name in enumerate(self.loss_names))
        weight_dict = {name: self.lambdas[i].item() for i, name in enumerate(self.loss_names)}
        return weight_dict, total_loss
