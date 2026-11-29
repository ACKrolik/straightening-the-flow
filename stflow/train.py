"""Flow matching with three ways of pairing noise and data.

Every method regresses v_theta(z_t, t) onto eps - x along the straight line
z_t = (1 - t) x + t eps. They differ only in which (x, eps) pairs are used:

  independent  x and eps drawn independently (standard flow matching, "1-rectified flow")
  reflow       eps and the sample x_hat = ODE_prev(eps) of a previously trained model
  minibatch_ot within each batch, eps and x matched by an optimal assignment (Tong et al. 2023)
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .model import VelocityMLP


@dataclass
class TrainConfig:
    width: int = 128
    depth: int = 3
    steps: int = 5000
    batch: int = 512
    lr: float = 2e-3
    warmup: int = 200
    seed: int = 0
    log_every: int = 50


@dataclass
class TrainLog:
    step: list = field(default_factory=list)
    loss: list = field(default_factory=list)
    lr: list = field(default_factory=list)
    seconds: float = 0.0

    def as_dict(self) -> dict:
        return {"step": self.step, "loss": self.loss, "lr": self.lr, "seconds": self.seconds}


class IndependentPairs:
    """Fresh noise for each batch; data drawn from a large fixed pool."""

    def __init__(self, data_pool: torch.Tensor, seed: int):
        self.x = data_pool
        self.g = torch.Generator().manual_seed(seed)

    def __call__(self, bs: int):
        idx = torch.randint(0, self.x.shape[0], (bs,), generator=self.g)
        return self.x[idx], torch.randn(bs, 2, generator=self.g)


class FixedPairs:
    """A fixed coupling, e.g. (x_hat, eps) pairs produced by a previous model's ODE."""

    def __init__(self, x: torch.Tensor, eps: torch.Tensor, seed: int):
        assert x.shape == eps.shape
        self.x, self.eps = x, eps
        self.g = torch.Generator().manual_seed(seed)

    def __call__(self, bs: int):
        idx = torch.randint(0, self.x.shape[0], (bs,), generator=self.g)
        return self.x[idx], self.eps[idx]


class MinibatchOTPairs:
    """Independent draws, then re-paired inside the batch by exact optimal assignment."""

    def __init__(self, data_pool: torch.Tensor, seed: int):
        self.base = IndependentPairs(data_pool, seed)

    def __call__(self, bs: int):
        x, eps = self.base(bs)
        cost = torch.cdist(x, eps).pow(2).numpy()
        rows, cols = linear_sum_assignment(cost)
        return x[rows], eps[cols]


def train_velocity(pairs, cfg: TrainConfig, init: VelocityMLP | None = None, verbose: str = "") -> tuple[VelocityMLP, TrainLog]:
    torch.manual_seed(cfg.seed)
    net = VelocityMLP(cfg.width, cfg.depth)
    if init is not None:
        net.load_state_dict(init.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)

    def lr_at(i):
        if i < cfg.warmup:
            return cfg.lr * (i + 1) / cfg.warmup
        p = (i - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
        return cfg.lr * 0.5 * (1 + math.cos(math.pi * p))

    g = torch.Generator().manual_seed(cfg.seed + 1)
    log, t0, run = TrainLog(), time.time(), 0.0
    for i in range(cfg.steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(i)
        x, eps = pairs(cfg.batch)
        t = torch.rand(cfg.batch, generator=g)
        z = (1 - t[:, None]) * x + t[:, None] * eps
        loss = ((net(z, t) - (eps - x)) ** 2).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        run = loss.item() if i == 0 else 0.98 * run + 0.02 * loss.item()
        if (i + 1) % cfg.log_every == 0 or i == 0:
            log.step.append(i + 1)
            log.loss.append(round(run, 5))
            log.lr.append(lr_at(i))
        if verbose and (i + 1) % 1000 == 0:
            print(f"  {verbose} step {i+1}/{cfg.steps} loss {run:.4f} ({time.time()-t0:.0f}s)", flush=True)
    log.seconds = time.time() - t0
    return net.eval(), log
