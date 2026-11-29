"""Two-dimensional target distributions.

Every sampler takes ``(n, rng)`` with ``rng`` a ``numpy.random.Generator`` so that runs are
bit-for-bit reproducible on any machine (torch's RNG differs between CPU and GPU). All datasets
live at roughly unit scale, the same scale as the N(0, I) noise they are transported from.
"""
from __future__ import annotations

import numpy as np
import torch

TAU = 2 * np.pi


def eight_gaussians(n: int, rng: np.random.Generator) -> np.ndarray:
    k = rng.integers(0, 8, n)
    ang = k * TAU / 8
    centers = 2.0 * np.stack([np.cos(ang), np.sin(ang)], 1)
    return centers + 0.15 * rng.standard_normal((n, 2))


def two_moons(n: int, rng: np.random.Generator) -> np.ndarray:
    n1 = n // 2
    a1 = rng.uniform(0, np.pi, n1)
    a2 = rng.uniform(0, np.pi, n - n1)
    upper = np.stack([np.cos(a1), np.sin(a1)], 1)
    lower = np.stack([1 - np.cos(a2), 0.5 - np.sin(a2)], 1)
    x = np.concatenate([upper, lower]) + 0.06 * rng.standard_normal((n, 2))
    return (x - np.array([0.5, 0.25])) * 1.6


def checkerboard(n: int, rng: np.random.Generator) -> np.ndarray:
    # eight unit squares of a 4x4 board on [-2, 2]^2, alternating colours
    x = rng.uniform(-2, 2, n)
    y = rng.uniform(0, 1, n) - 2 * rng.integers(0, 2, n) + (np.floor(x) % 2)
    return np.stack([x, y], 1)


def spiral(n: int, rng: np.random.Generator) -> np.ndarray:
    # two interleaved arms; radius grows linearly with angle
    s = np.sqrt(rng.uniform(0, 1, n))  # more mass on the outer, longer part of each arm
    theta = 0.6 + s * 3.0 * np.pi
    r = 0.25 + 0.6 * (theta - 0.6) / np.pi
    arm = rng.integers(0, 2, n)
    theta = theta + np.pi * arm
    x = np.stack([r * np.cos(theta), r * np.sin(theta)], 1)
    return x + 0.07 * rng.standard_normal((n, 2))


def rings(n: int, rng: np.random.Generator) -> np.ndarray:
    # two concentric circles; the outer one carries more mass (longer circumference)
    outer = rng.uniform(0, 1, n) < 0.64
    r = np.where(outer, 2.1, 1.0)
    a = rng.uniform(0, TAU, n)
    x = np.stack([r * np.cos(a), r * np.sin(a)], 1)
    return x + 0.06 * rng.standard_normal((n, 2))


DATASETS = {
    "eight": eight_gaussians,
    "moons": two_moons,
    "checker": checkerboard,
    "spiral": spiral,
    "rings": rings,
}

LABELS = {
    "eight": "Eight Gaussians",
    "moons": "Two moons",
    "checker": "Checkerboard",
    "spiral": "Spiral",
    "rings": "Rings",
}

# Parameters of the datasets that are exactly Gaussian mixtures, used by stflow.exact.
GMM = {
    "eight": {
        "means": (2.0 * np.stack([np.cos(np.arange(8) * TAU / 8), np.sin(np.arange(8) * TAU / 8)], 1)).tolist(),
        "std": 0.15,
        "weights": [1 / 8] * 8,
    }
}


def sample(name: str, n: int, seed: int) -> torch.Tensor:
    """n points from dataset `name`, deterministic given `seed`."""
    return torch.from_numpy(DATASETS[name](n, np.random.default_rng(seed))).float()


def noise(n: int, seed: int) -> torch.Tensor:
    """Standard Gaussian noise, deterministic given `seed`."""
    return torch.from_numpy(np.random.default_rng(seed).standard_normal((n, 2))).float()
