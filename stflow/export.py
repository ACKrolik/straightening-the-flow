"""Serialise trained networks for the browser.

Weights are rounded to float16 *before* any evaluation (see ``round_fp16``), so the numbers
reported in results/ are the numbers the browser reproduces. Arrays are base64 of
little-endian float16; the first layer is split into its position part (width x 2) and its
time part (width x 2*n_freq), because the browser folds the time features into a bias.
"""
from __future__ import annotations

import base64

import numpy as np
import torch

from .model import VelocityMLP


@torch.no_grad()
def round_fp16(net: VelocityMLP) -> VelocityMLP:
    for p in net.parameters():
        p.copy_(p.half().float())
    return net


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f2").tobytes()).decode()


@torch.no_grad()
def export_mlp(net: VelocityMLP) -> dict:
    lins = net.linear_layers()
    w1 = lins[0].weight.numpy()
    layers = [{"Wz": _b64(w1[:, :2]), "Wt": _b64(w1[:, 2:]), "b": _b64(lins[0].bias.numpy())}]
    for lin in lins[1:]:
        layers.append({"W": _b64(lin.weight.numpy()), "b": _b64(lin.bias.numpy())})
    return {**net.config(), "layers": layers}


def export_points(x: torch.Tensor | np.ndarray, decimals: int = 3) -> list:
    """Compact point list [[x, y], ...] rounded for JSON."""
    a = x.numpy() if isinstance(x, torch.Tensor) else x
    return np.round(a.astype(np.float64), decimals).tolist()
