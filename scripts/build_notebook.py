"""Generate notebooks/straightening_the_flow.ipynb, a self-contained Colab notebook.

The notebook writes the stflow package from this repository into the runtime, so it works
without cloning the repo, then retrains flow matching and reflow on one dataset and plots
the results.

usage: python scripts/build_notebook.py
"""
import pathlib

import nbformat as nbf

ROOT = pathlib.Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Straightening the flow: retrain it yourself

This notebook retrains the models behind the interactive page, on one dataset at a time:

1. **Flow matching**: noise and data paired at random.
2. **Reflow**: retrain on (noise, model output) pairs produced by the flow-matching model.
3. Optionally, **minibatch optimal-transport pairing**. It is slow on a CPU, so it is off by default.

It runs on the free Colab CPU runtime. Flow matching plus reflow on one dataset takes a few minutes. Every number is computed fresh, and with the same seeds it reproduces `results/<dataset>.json` from the repository, up to floating-point differences between machines.
""")

md("## 1. Install the small `stflow` package\nThese cells write the package files from the repository into this runtime.")
for f in ["__init__.py", "datasets.py", "model.py", "sample.py", "metrics.py", "exact.py", "train.py", "pairs.py", "export.py"]:
    src = (ROOT / "stflow" / f).read_text()
    code(f"%%writefile stflow/{f}\n{src}")
cells.insert(2, nbf.v4.new_code_cell("import os\nos.makedirs('stflow', exist_ok=True)"))

md("## 2. Choose a dataset")
code("""
import time, torch, numpy as np, matplotlib.pyplot as plt
from stflow import datasets as D
from stflow.train import TrainConfig, IndependentPairs, FixedPairs, MinibatchOTPairs, train_velocity
from stflow.sample import euler, heun, rk4
from stflow.metrics import sliced_wasserstein, path_stats
from stflow.export import round_fp16

DATASET = "eight"      # one of: eight, moons, checker, spiral, rings
RUN_OT = False         # minibatch optimal transport: several minutes on a CPU
torch.set_num_threads(2)

pool = D.sample(DATASET, 200_000, seed=1)
test = D.sample(DATASET, 5000, seed=2)
eps = D.noise(5000, seed=4)
floor = sliced_wasserstein(D.sample(DATASET, 5000, seed=3), test)
print(f"{D.LABELS[DATASET]}: sampling floor (two real samples) = {floor:.4f}")
plt.figure(figsize=(3.2, 3.2)); plt.scatter(*test[:2000].T, s=1, c="k"); plt.gca().set_aspect("equal"); plt.title(D.LABELS[DATASET]); plt.show()
""")

md("## 3. Flow matching with random pairs")
code("""
t0 = time.time()
fm, fm_log = train_velocity(IndependentPairs(pool, seed=0), TrainConfig(width=96, depth=3, steps=6000, lr=2e-3, seed=0), verbose="fm")
fm = round_fp16(fm)
print(f"trained in {time.time() - t0:.0f}s, final loss {fm_log.loss[-1]:.4f}")
""")

md("## 4. Reflow: pair each noise sample with where flow matching sends it")
code("""
t0 = time.time()
e1 = D.noise(60_000, seed=11)
x1 = rk4(fm, e1, 25)  # 100 network evaluations per pair
rf, rf_log = train_velocity(FixedPairs(x1, e1, seed=1), TrainConfig(width=96, depth=3, steps=5000, lr=1e-3, seed=1), init=fm, verbose="reflow")
rf = round_fp16(rf)
print(f"pairs + training in {time.time() - t0:.0f}s, final loss {rf_log.loss[-1]:.5f}")
models = {"flow matching": fm, "reflow": rf}
if RUN_OT:
    ot, ot_log = train_velocity(MinibatchOTPairs(pool, seed=0), TrainConfig(width=96, depth=3, steps=6000, lr=2e-3, seed=2), verbose="ot")
    models["minibatch OT"] = round_fp16(ot)
""")

md("## 5. One step, six steps, many steps")
code("""
fig, ax = plt.subplots(2, 3, figsize=(10, 6.8))
for row, (name, net) in enumerate([("flow matching", fm), ("reflow", rf)]):
    for col, K in enumerate([1, 6, 64]):
        z, path = euler(net, eps[:900], K, return_path=True)
        a = ax[row, col]
        a.scatter(*test[:1500].T, s=1, c="#c9d0da")
        for p in range(0, 900, 4):
            a.plot(path[:, p, 0], path[:, p, 1], lw=0.4, alpha=0.35, c="#c93356" if row == 0 else "#2368b3")
        a.scatter(*z.T, s=2, c="#c93356" if row == 0 else "#2368b3")
        err = sliced_wasserstein(euler(net, eps, K), test)
        a.set_title(f"{name}, {K} step{'s' if K > 1 else ''}: error {err:.3f}", fontsize=9)
        a.set_xlim(-3.3, 3.3); a.set_ylim(-3.3, 3.3); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.show()
""")

md("## 6. Error against the number of steps, and the training loss")
code("""
Ks = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64, 128]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
colors = {"flow matching": "#c93356", "reflow": "#2368b3", "minibatch OT": "#c47a0e"}
for name, net in models.items():
    ax[0].plot(Ks, [sliced_wasserstein(euler(net, eps, k), test) for k in Ks], "o-", ms=3, c=colors[name], label=name)
ax[0].axhline(floor, c="gray", lw=1); ax[0].text(90, floor * 1.08, "sampling floor", fontsize=8, color="gray", ha="right")
ax[0].set_xscale("log", base=2); ax[0].set_yscale("log"); ax[0].set_xlabel("Euler steps"); ax[0].set_ylabel("sliced Wasserstein error"); ax[0].legend()
ax[1].plot(fm_log.step, fm_log.loss, c=colors["flow matching"], label="flow matching")
ax[1].plot(rf_log.step, rf_log.loss, c=colors["reflow"], label="reflow")
if RUN_OT: ax[1].plot(ot_log.step, ot_log.loss, c=colors["minibatch OT"], label="minibatch OT")
ax[1].set_yscale("log"); ax[1].set_xlabel("training step"); ax[1].set_ylabel("training loss"); ax[1].legend()
plt.tight_layout(); plt.show()
for name, net in models.items():
    s = path_stats(net, eps[:2000])
    print(f"{name:14s} extra path length {100 * s['excess_length']:6.1f}%   straightness {s['straightness']:.4f}")
""")

md("""
## 7. What to look for

- **One step of flow matching lands near the data mean.** Equation (4) on the page explains why: a single Euler step from pure noise lands on the average of all possible destinations.
- **Reflow's one-step error is close to flow matching's many-step error.**
- **Flow matching's loss plateaus far above zero, and reflow's falls almost to zero.** On eight Gaussians the plateau is the irreducible loss computed from the exact velocity, 3.72.
""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}, "colab": {"provenance": []}}
out = ROOT / "notebooks" / "straightening_the_flow.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
