"""The exact (Bayes-optimal) flow-matching velocity for an isotropic Gaussian mixture.

With independent pairing, x ~ p_data and eps ~ N(0, I), the regression target eps - x has
conditional mean

    v*(z, t) = E[eps - x | z_t = z] = (z - E[x | z_t = z]) / t,

because eps = (z - (1 - t) x) / t on the line through z. For a mixture of N(mu_k, s^2 I):

    z_t | k ~ N((1 - t) mu_k, sigma_t^2 I),   sigma_t^2 = (1 - t)^2 s^2 + t^2
    E[x | z, k] = mu_k + (1 - t) s^2 / sigma_t^2 * (z - (1 - t) mu_k)

and the posterior over components is proportional to w_k N(z; (1 - t) mu_k, sigma_t^2 I).
This is what a perfect network trained with infinite data would learn.
"""
from __future__ import annotations

import torch


class ExactGMMVelocity:
    def __init__(self, means, std: float, weights=None):
        self.mu = torch.as_tensor(means, dtype=torch.float32)
        self.s2 = float(std) ** 2
        k = self.mu.shape[0]
        w = torch.full((k,), 1.0 / k) if weights is None else torch.as_tensor(weights, dtype=torch.float32)
        self.logw = torch.log(w / w.sum())

    def posterior_mean(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t = t[:, None]
        sig2 = (1 - t) ** 2 * self.s2 + t ** 2  # (n, 1)
        centers = (1 - t)[:, :, None] * self.mu.T[None]  # (n, 2, k)
        d2 = ((z[:, :, None] - centers) ** 2).sum(1)  # (n, k)
        logr = self.logw[None] - 0.5 * d2 / sig2
        r = torch.softmax(logr, 1)  # (n, k)
        gain = (1 - t) * self.s2 / sig2  # (n, 1)
        ex_k = self.mu.T[None] + gain[:, :, None] * (z[:, :, None] - centers)  # (n, 2, k)
        return (ex_k * r[:, None, :]).sum(2)

    def __call__(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 0:
            t = t.expand(z.shape[0])
        tc = t.clamp_min(1e-4)
        return (z - self.posterior_mean(z, tc)) / tc[:, None]
