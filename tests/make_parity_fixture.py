"""Reference outputs from PyTorch for tests/parity.test.js.

usage: python tests/make_parity_fixture.py <results_dir> <web_data_dir> <dataset> <out.json>
"""
import json
import sys

import torch

sys.path.insert(0, ".")
from stflow import datasets as D
from stflow.exact import ExactGMMVelocity
from stflow.model import VelocityMLP
from stflow.sample import euler, heun

res, web, name, out = sys.argv[1:5]
spec = json.load(open(f"{web}/{name}.json"))
z = D.noise(200, seed=99) * 1.5
fixture = {"dataset": name, "z": z.flatten().tolist(), "times": [1.0, 0.73, 0.5, 0.1, 0.0], "models": {}}
for key, m in spec["models"].items():
    net = VelocityMLP(m["width"], m["depth"], m["n_freq"])
    net.load_state_dict(torch.load(f"{res}/checkpoints/{name}_{key}.pt"))
    net.eval()
    with torch.no_grad():
        vel = {f"{t:g}": net(z, torch.full((200,), t)).flatten().tolist() for t in fixture["times"]}
        e4 = euler(net, z, 4).flatten().tolist()
        h3 = heun(net, z, 3).flatten().tolist()
    fixture["models"][key] = {"velocity": vel, "euler4": e4, "heun3": h3}
if name in D.GMM:
    g = D.GMM[name]
    ex = ExactGMMVelocity(g["means"], g["std"], g["weights"])
    fixture["exact"] = {"gmm": g, "velocity": {f"{t:g}": ex(z, torch.full((200,), t)).flatten().tolist()
                                              for t in [1.0, 0.73, 0.5, 0.1]}}
json.dump(fixture, open(out, "w"))
print("wrote", out)
