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

    def _conditional_center(self, z, t, variance):
        centers = (1 - t[:, None]) * self.mu[None]
        distance_sq = (z[:, None] - centers).square().sum(2)
        weights = torch.softmax(self.logw - 0.5 * distance_sq / variance, dim=1)
        return weights @ self.mu.to(weights.dtype)

    def posterior_mean(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t = t.reshape(-1, 1)
        variance = (1 - t).square() * self.s2 + t.square()
        center = self._conditional_center(z, t, variance)
        gain = (1 - t) * self.s2 / variance
        return center + gain * (z - (1 - t) * center)

    def __call__(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t = t.reshape(-1, 1)
        variance = (1 - t).square() * self.s2 + t.square()
        center = self._conditional_center(z, t, variance)
        # Gaussian conditioning on each component, including the endpoint v(z, 0) = -z.
        return ((t - (1 - t) * self.s2) * z - t * center) / variance
