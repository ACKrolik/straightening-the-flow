"""How good are the samples, and how straight are the paths?"""
from __future__ import annotations

import numpy as np
import torch


def sliced_wasserstein(a: torch.Tensor, b: torch.Tensor, n_proj: int = 256, seed: int = 0) -> float:
    """Sliced 1-Wasserstein distance between two equal-size 2D point clouds.

    Project both clouds onto `n_proj` random directions; in 1D the optimal matching is sorted
    order, so the distance along a direction is the mean gap between sorted projections.
    Average over directions. Same units as the data; 0 means identical distributions.
    """
    assert a.shape == b.shape
    g = torch.Generator().manual_seed(seed)
    ang = torch.rand(n_proj, generator=g) * np.pi
    th = torch.stack([torch.cos(ang), torch.sin(ang)], 1)
    pa = (a @ th.T).sort(0).values
    pb = (b @ th.T).sort(0).values
    return (pa - pb).abs().mean().item()


@torch.no_grad()
def path_stats(net, eps: torch.Tensor, steps: int = 128) -> dict:
    """Straightness (Liu et al. 2022) and excess path length of the sampling paths.

    straightness = int_0^1 E || (z_1 - z_0) - v(z_t, t) ||^2 dt, which is 0 iff every path is a
    straight line traversed at constant speed. excess = E[path length / endpoint distance] - 1.
    """
    z, h = eps.clone(), 1.0 / steps
    vs, length = [], torch.zeros(z.shape[0])
    for i in range(steps):
        t = torch.full((z.shape[0],), 1.0 - i * h)
        v = net(z, t)
        vs.append(v)
        length += h * v.norm(dim=1)
        z = z - h * v
    chord = eps - z  # z(1) - z(0)
    s = torch.stack([((v - chord) ** 2).sum(1).mean() for v in vs]).mean().item()
    excess = (length / chord.norm(dim=1).clamp_min(1e-6)).mean().item() - 1.0
    return {"straightness": s, "excess_length": excess}


def segment_crossing_fraction(p: np.ndarray, q: np.ndarray, n_pairs: int = 200000, seed: int = 0) -> float:
    """Fraction of random pairs of segments p_i -> q_i that intersect in the plane."""
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(p), n_pairs)
    j = rng.integers(0, len(p), n_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    a, b, c, d = p[i], q[i], p[j], q[j]

    def orient(u, v, w):
        return np.sign((v[:, 0] - u[:, 0]) * (w[:, 1] - u[:, 1]) - (v[:, 1] - u[:, 1]) * (w[:, 0] - u[:, 0]))

    hit = (orient(a, b, c) != orient(a, b, d)) & (orient(c, d, a) != orient(c, d, b))
    return float(hit.mean())


def spacetime_near_collisions(p: np.ndarray, q: np.ndarray, radius: float = 0.05, n_pairs: int = 200000,
                              seed: int = 0) -> float:
    """Fraction of pairs of training lines z_t = (1-t) q + t p that come within `radius` of each
    other at the same time t, somewhere in t in [0, 1]. (p = noise end, q = data end.)

    This is the collision that matters for flow matching: two lines meeting at the same place at
    the same time give the network two different targets for one input.
    """
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(p), n_pairs)
    j = rng.integers(0, len(p), n_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    # difference of the two lines is affine in t: d(t) = d0 + t (d1 - d0)
    d0 = q[i] - q[j]
    d1 = p[i] - p[j]
    u = d1 - d0
    tt = np.clip(-(d0 * u).sum(1) / np.maximum((u * u).sum(1), 1e-12), 0, 1)
    dmin = np.linalg.norm(d0 + tt[:, None] * u, axis=1)
    return float((dmin < radius).mean())
