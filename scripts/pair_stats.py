"""Recompute the pair-geometry numbers for finished datasets from their saved checkpoints.

usage: python scripts/pair_stats.py [dataset ...]
"""
import json
import sys

import torch

sys.path.insert(0, ".")
from stflow import datasets as D
from stflow.model import VelocityMLP
from stflow.pairs import pair_report

torch.set_num_threads(1)
for name in sys.argv[1:] or list(D.DATASETS):
    res = json.load(open(f"results/{name}.json"))
    net = VelocityMLP(96, 3)
    net.load_state_dict(torch.load(f"results/checkpoints/{name}_fm.pt"))
    res["pairs"] = pair_report(name, net.eval())
    json.dump(res, open(f"results/{name}.json", "w"), indent=1)
    print(name, {k: {m: round(100 * v, 3) for m, v in d.items()} for k, d in res["pairs"].items()}, flush=True)
