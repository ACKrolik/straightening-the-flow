"""How small can the network be? The demo runs the networks live in the browser, so every
multiply counts. For each architecture: train flow matching, build reflow pairs, train the
reflowed model, and report quality relative to the sampling floor.

usage: python scripts/size_sweep.py [out.json]
"""
import json
import sys
import time

import torch

sys.path.insert(0, ".")
from stflow import datasets as D
from stflow.metrics import sliced_wasserstein
from stflow.model import n_params
from stflow.sample import euler, rk4
from stflow.train import FixedPairs, IndependentPairs, TrainConfig, train_velocity

torch.set_num_threads(2)
out = sys.argv[1] if len(sys.argv) > 1 else "results/size_sweep.json"
archs = [(64, 3), (96, 3), (128, 2), (128, 3)]
names = ["checker", "spiral", "eight"]
rows = []
for name in names:
    pool = D.sample(name, 200_000, seed=1)
    test = D.sample(name, 4000, seed=2)
    floor = sliced_wasserstein(D.sample(name, 4000, seed=3), test)
    e = D.noise(4000, seed=4)
    for w, d in archs:
        t0 = time.time()
        cfg = TrainConfig(width=w, depth=d, steps=4000)
        rf1, _ = train_velocity(IndependentPairs(pool, 0), cfg)
        E = D.noise(40_000, seed=5)
        X = rk4(rf1, E, 25)
        rf2, _ = train_velocity(FixedPairs(X, E, 1), TrainConfig(width=w, depth=d, steps=4000, lr=1e-3), init=rf1)
        r = dict(dataset=name, width=w, depth=d, params=n_params(rf1), floor=floor,
                 rf1_128=sliced_wasserstein(euler(rf1, e, 128), test),
                 rf1_1=sliced_wasserstein(euler(rf1, e, 1), test),
                 rf2_1=sliced_wasserstein(euler(rf2, e, 1), test),
                 rf2_128=sliced_wasserstein(euler(rf2, e, 128), test), secs=time.time() - t0)
        rows.append(r)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        json.dump(rows, open(out, "w"), indent=1)
