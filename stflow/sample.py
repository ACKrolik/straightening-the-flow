"""ODE samplers. Time runs from t = 1 (pure noise) down to t = 0 (data).

The interpolant is z_t = (1 - t) x + t eps, so dz/dt = eps - x = v. Moving backwards in time,
one Euler step is z_{t - h} = z_t - h v(z_t, t).
"""
from __future__ import annotations

import torch


@torch.no_grad()
def euler(net, eps: torch.Tensor, steps: int, return_path: bool = False):
    z, h = eps.clone(), 1.0 / steps
    path = [z.clone()]
    for i in range(steps):
        t = torch.full((z.shape[0],), 1.0 - i * h)
        z = z - h * net(z, t)
        if return_path:
            path.append(z.clone())
    return (z, torch.stack(path)) if return_path else z


@torch.no_grad()
def heun(net, eps: torch.Tensor, steps: int):
    """Second-order (trapezoidal) steps: 2 network evaluations per step."""
    z, h = eps.clone(), 1.0 / steps
    for i in range(steps):
        t0 = 1.0 - i * h
        v0 = net(z, torch.full((z.shape[0],), t0))
        z_pred = z - h * v0
        v1 = net(z_pred, torch.full((z.shape[0],), t0 - h))
        z = z - 0.5 * h * (v0 + v1)
    return z


@torch.no_grad()
def rk4(net, eps: torch.Tensor, steps: int, chunk: int = 20000):
    """Classical Runge-Kutta, used to build accurate reflow pairs."""
    outs = []
    for s in range(0, eps.shape[0], chunk):
        z, h = eps[s : s + chunk].clone(), 1.0 / steps
        n = z.shape[0]
        for i in range(steps):
            t = 1.0 - i * h
            f = lambda zz, tt: net(zz, torch.full((n,), tt))
            k1 = f(z, t)
            k2 = f(z - 0.5 * h * k1, t - 0.5 * h)
            k3 = f(z - 0.5 * h * k2, t - 0.5 * h)
            k4 = f(z - h * k3, t - h)
            z = z - h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        outs.append(z)
    return torch.cat(outs)
