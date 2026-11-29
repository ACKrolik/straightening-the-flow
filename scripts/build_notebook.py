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
# Straightening the flow

How much does the pairing of noise and data matter for one-step sampling? This notebook trains two networks on one of the five datasets in the demo. The first uses independent pairs. The second learns from pairs made by running the first model. You can also train the minibatch optimal transport baseline with `RUN_OT = True`.

Select a CPU runtime in Colab and run the cells in order. The settings and seeds match the demo. PyTorch versions and CPU implementations can change the fitted weights and the resulting errors.
""")

md("## 1. Set up the experiment\nThese cells copy the model and training code into the Colab runtime.")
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
print(f"{D.LABELS[DATASET]}: distance between two real samples = {floor:.4f}")
plot_order = np.random.default_rng(42).permutation(len(test))
plt.figure(figsize=(3.2, 3.2))
plt.scatter(*test[plot_order[:2000]].T, s=1, c="k")
plt.gca().set(aspect="equal", title=D.LABELS[DATASET], xlabel="x₁", ylabel="x₂")
plt.show()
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
        a.scatter(*test[plot_order[:1500]].T, s=1, c="#c9d0da")
        for p in range(0, 900, 4):
            a.plot(path[:, p, 0], path[:, p, 1], lw=0.4, alpha=0.35, c="#c93356" if row == 0 else "#2368b3")
        a.scatter(*z.T, s=2, c="#c93356" if row == 0 else "#2368b3")
        err = sliced_wasserstein(euler(net, eps, K), test)
        a.set_title(f"{name}, {K} step{'s' if K > 1 else ''}: error {err:.3f}", fontsize=9)
        a.set(xlim=(-3.3, 3.3), ylim=(-3.3, 3.3), aspect="equal", xlabel="x₁", ylabel="x₂")
plt.tight_layout(); plt.show()
""")

md("## 6. Error against the number of steps, and the training loss")
code("""
Ks = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64, 128]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
colors = {"flow matching": "#c93356", "reflow": "#2368b3", "minibatch OT": "#c47a0e"}
for name, net in models.items():
    ax[0].plot(Ks, [sliced_wasserstein(euler(net, eps, k), test) for k in Ks], "o-", ms=3, c=colors[name], label=name)
ax[0].axhline(floor, c="gray", lw=1, ls="--", label="two real samples")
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
## Reading the plots

With independent pairing, knowing the starting noise tells us nothing about the destination. The optimal first Euler step therefore lands at the data mean. Look at the spread of the learned model's one-step samples around that point.

Compare one step of reflow with 64 steps of flow matching. The dashed line gives a scale for the finite-sample error by comparing two draws of real data. The training losses use different pairs, so a lower training loss alone does not establish better sample quality.
""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}, "colab": {"provenance": []}}
out = ROOT / "notebooks" / "straightening_the_flow.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
