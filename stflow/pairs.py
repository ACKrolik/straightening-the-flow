"""Geometry of the training pairs: how often do two training lines give the network
conflicting targets for (almost) the same input?

Two lines z_i(t) = (1 - t) x_i + t eps_i and z_j(t) conflict when they pass within `radius`
of each other at the same time t while asking for clearly different velocities
(eps_i - x_i vs eps_j - x_j). Parallel neighbours that travel together are not a conflict:
they ask for the same thing.
"""
from __future__ import annotations

import numpy as np
import torch

from . import datasets as D
from .sample import rk4
from .train import MinibatchOTPairs


def line_geometry(noise_end: np.ndarray, data_end: np.ndarray, radius: float = 0.05, min_dv: float = 0.5,
                  n_pairs: int = 400_000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(noise_end), n_pairs)
    j = rng.integers(0, len(noise_end), n_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    p, q = noise_end, data_end
    d0 = q[i] - q[j]                      # separation at t = 0
    dv = (p[i] - q[i]) - (p[j] - q[j])    # difference of the two velocities
    tt = np.clip(-(d0 * dv).sum(1) / np.maximum((dv * dv).sum(1), 1e-12), 0, 1)
    dmin = np.linalg.norm(d0 + tt[:, None] * dv, axis=1)
    conflict = (dmin < radius) & (np.linalg.norm(dv, axis=1) > min_dv)

    def orient(u, v, w):
        return np.sign((v[:, 0] - u[:, 0]) * (w[:, 1] - u[:, 1]) - (v[:, 1] - u[:, 1]) * (w[:, 0] - u[:, 0]))

    a, b, c, d = p[i], q[i], p[j], q[j]
    cross = (orient(a, b, c) != orient(a, b, d)) & (orient(c, d, a) != orient(c, d, b))
    return {"conflicts": float(conflict.mean()), "crossing_fraction": float(cross.mean())}


@torch.no_grad()
def pair_report(name: str, fm_net, n: int = 20_000) -> dict:
    """Pair geometry for independent, reflow and minibatch-OT couplings of dataset `name`."""
    indep = (D.noise(n, seed=21).numpy(), D.sample(name, n, seed=22).numpy())
    e = D.noise(n, seed=23)
    reflow = (e.numpy(), rk4(fm_net, e, 25).numpy())
    sampler = MinibatchOTPairs(D.sample(name, 200_000, seed=1), seed=5)
    xs, es = zip(*(sampler(512) for _ in range(n // 512)))
    ot = (torch.cat(es).numpy(), torch.cat(xs).numpy())
    return {k: line_geometry(*v) for k, v in {"independent": indep, "reflow": reflow, "minibatch_ot": ot}.items()}
