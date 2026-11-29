"""The velocity network v_theta(z, t): a small MLP with Fourier features of time.

Time enters only through the first layer, so for a fixed t the time features collapse into a
bias vector. The browser engine (web/src/engine.js) uses exactly that trick to stay fast.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class VelocityMLP(nn.Module):
    def __init__(self, width: int = 128, depth: int = 3, n_freq: int = 8):
        super().__init__()
        self.width, self.depth, self.n_freq = width, depth, n_freq
        self.register_buffer("freqs", torch.arange(1, n_freq + 1).float() * math.pi)
        dims = [2 + 2 * n_freq] + [width] * depth
        layers: list[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.SiLU()]
        layers.append(nn.Linear(width, 2))
        self.net = nn.Sequential(*layers)

    def time_features(self, t: torch.Tensor) -> torch.Tensor:
        e = t[:, None] * self.freqs[None]
        return torch.cat([torch.sin(e), torch.cos(e)], 1)

    def forward(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 0:
            t = t.expand(z.shape[0])
        return self.net(torch.cat([z, self.time_features(t)], 1))

    def config(self) -> dict:
        return {"width": self.width, "depth": self.depth, "n_freq": self.n_freq}

    def linear_layers(self) -> list[nn.Linear]:
        return [m for m in self.net if isinstance(m, nn.Linear)]


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
