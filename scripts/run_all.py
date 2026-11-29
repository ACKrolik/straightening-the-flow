"""Train every model in the demo, measure it, and export what the web page needs.

For each dataset:
  fm   flow matching with independent noise/data pairs (1-rectified flow)
  rf2  reflow: retrain on (eps, ODE_fm(eps)) pairs, initialised from fm
  rf3  reflow again, from rf2's own pairs
  ot   flow matching with minibatch optimal-transport pairs (no second training run)

The trained networks are rounded to float16 before evaluating sample quality and path geometry.

usage:  python scripts/run_all.py --force          # retrain all five datasets
        python scripts/run_all.py eight --force    # retrain just one
Re-running skips datasets that already have results unless --force is given.
"""
import json
import os
import platform
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
from stflow import datasets as D
from stflow.exact import ExactGMMVelocity
from stflow.export import export_mlp, export_points, round_fp16
from stflow.metrics import path_stats, sliced_wasserstein
from stflow.pairs import pair_report
from stflow.sample import euler, heun, rk4
from stflow.train import FixedPairs, IndependentPairs, MinibatchOTPairs, TrainConfig, train_velocity

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

WIDTH, DEPTH = 96, 3
FM_CFG = TrainConfig(width=WIDTH, depth=DEPTH, steps=6000, lr=2e-3, seed=0)
RF_CFG = TrainConfig(width=WIDTH, depth=DEPTH, steps=5000, lr=1e-3, seed=1)
OT_CFG = TrainConfig(width=WIDTH, depth=DEPTH, steps=6000, lr=2e-3, seed=2)
N_PAIRS = 60_000          # size of each reflow dataset
PAIR_RK4_STEPS = 25       # 100 network evaluations per reflow pair
EULER_K = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64, 128]
HEUN_K = [1, 2, 3, 4, 6, 8, 16, 32, 64]
N_EVAL = 5000

OUT = "results"
WEB = "web/data"
if os.environ.get("STFLOW_QUICK"):  # smoke test: tiny runs, separate output folders
    for c in (FM_CFG, RF_CFG, OT_CFG):
        c.steps = 150
    N_PAIRS, N_EVAL, OUT, WEB = 2000, 1000, "/tmp/stflow_quick/results", "/tmp/stflow_quick/web"
os.makedirs(f"{OUT}/logs", exist_ok=True)
os.makedirs(f"{OUT}/checkpoints", exist_ok=True)
os.makedirs(WEB, exist_ok=True)


def evaluate(f, eps, test, label):
    """Sample quality at every step count, both solvers, plus path geometry."""
    t0 = time.time()
    res = {
        "euler": {k: sliced_wasserstein(euler(f, eps, k), test) for k in EULER_K},
        "heun": {k: sliced_wasserstein(heun(f, eps, k), test) for k in HEUN_K},
        **path_stats(f, eps[:2000], steps=128),
    }
    print(f"    {label:5s} 1 step {res['euler'][1]:.3f} | 4 steps {res['euler'][4]:.3f} | 128 steps "
          f"{res['euler'][128]:.3f} | straightness {res['straightness']:.4f} | extra length "
          f"{100 * res['excess_length']:.1f}% ({time.time() - t0:.0f}s)", flush=True)
    return res



def run(name):
    t_start = time.time()
    print(f"\n== {name} ==", flush=True)
    pool = D.sample(name, 200_000, seed=1)
    test = D.sample(name, N_EVAL, seed=2)
    floor = sliced_wasserstein(D.sample(name, N_EVAL, seed=3), test)
    eps = D.noise(N_EVAL, seed=4)
    out = {"dataset": name, "label": D.LABELS[name], "floor": floor, "models": {}, "pairs": {}}
    logs, nets = {}, {}

    # 1. flow matching, independent pairs
    fm, log = train_velocity(IndependentPairs(pool, seed=0), FM_CFG, verbose="fm")
    nets["fm"], logs["fm"] = round_fp16(fm), log

    # 2. reflow: pair each noise sample with where flow matching sends it
    e1 = D.noise(N_PAIRS, seed=11)
    x1 = rk4(nets["fm"], e1, PAIR_RK4_STEPS)
    rf2, log = train_velocity(FixedPairs(x1, e1, seed=1), RF_CFG, init=nets["fm"], verbose="rf2")
    nets["rf2"], logs["rf2"] = round_fp16(rf2), log

    # 3. reflow a second time
    e2 = D.noise(N_PAIRS, seed=12)
    x2 = rk4(nets["rf2"], e2, PAIR_RK4_STEPS)
    rf3, log = train_velocity(FixedPairs(x2, e2, seed=1), RF_CFG, init=nets["rf2"], verbose="rf3")
    nets["rf3"], logs["rf3"] = round_fp16(rf3), log

    # 4. minibatch optimal-transport pairs, single training run
    ot, log = train_velocity(MinibatchOTPairs(pool, seed=0), OT_CFG, verbose="ot")
    nets["ot"], logs["ot"] = round_fp16(ot), log

    print("  evaluating", flush=True)
    for key, net in nets.items():
        out["models"][key] = evaluate(net, eps, test, key)
        out["models"][key]["train_seconds"] = logs[key].seconds
        out["models"][key]["final_loss"] = logs[key].loss[-1]
        torch.save(net.state_dict(), f"{OUT}/checkpoints/{name}_{key}.pt")
        json.dump(logs[key].as_dict(), open(f"{OUT}/logs/{name}_{key}.json", "w"))

    # where does a single Euler step of flow matching land?
    one = euler(nets["fm"], eps, 1)
    out["fm_one_step_to_mean"] = (one - test.mean(0)).norm(dim=1).mean().item()
    out["fm_one_step_spread"] = one.std(0).mean().item()

    # geometry of the training pairs themselves (see stflow/pairs.py)
    out["pairs"] = pair_report(name, nets["fm"])
    rnd_data = D.sample(name, 20_000, seed=22)

    # the exact optimal velocity, for datasets that are Gaussian mixtures
    if name in D.GMM:
        g = D.GMM[name]
        ex = ExactGMMVelocity(g["means"], g["std"], g["weights"])
        out["models"]["exact"] = evaluate(ex, eps, test, "exact")
        # Monte Carlo estimate of E || (eps - x) - v*(z_t, t) ||^2 with independent pairs.
        n = 400_000
        x = D.sample(name, n, seed=31)
        e = D.noise(n, seed=32)
        t = torch.from_numpy(np.random.default_rng(33).uniform(0, 1, n)).float()
        z = (1 - t[:, None]) * x + t[:, None] * e
        exact_velocity = ex(z, t)
        losses = (e - x - exact_velocity).square().sum(1)
        out["irreducible_loss"] = losses.mean().item()
        out["irreducible_loss_se"] = losses.std().item() / np.sqrt(n)
        # For squared loss, the mean squared distance to the conditional mean is excess risk.
        with torch.no_grad():
            fitted_velocity = torch.cat([nets["fm"](zz, tt) for zz, tt in zip(z.split(8192), t.split(8192))])
        excess = (fitted_velocity - exact_velocity).square().sum(1)
        out["fm_excess_loss"] = excess.mean().item()
        out["fm_excess_loss_se"] = excess.std().item() / np.sqrt(n)

    # what the page draws
    # The moons sampler groups points by arc. Draw a random subset before displaying a prefix.
    display_indices = np.random.default_rng(42).choice(len(rnd_data), size=600, replace=False)
    web = {
        "label": D.LABELS[name],
        "floor": floor,
        "points": export_points(D.sample(name, 1500, seed=41), 3),
        "pairs_independent": [export_points(e1[:600], 3), export_points(rnd_data[display_indices], 3)],
        "pairs_reflow": [export_points(e1[:600], 3), export_points(x1[:600], 3)],
        "models": {k: export_mlp(v) for k, v in nets.items()},
    }
    json.dump(web, open(f"{WEB}/{name}.json", "w"), separators=(",", ":"))
    out["seconds"] = time.time() - t_start
    json.dump(out, open(f"{OUT}/{name}.json", "w"), indent=1)
    print(f"  done in {out['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    force = "--force" in sys.argv
    names = args or list(D.DATASETS)
    ran = False
    for name in names:
        if os.path.exists(f"{OUT}/{name}.json") and not force:
            print(f"skip {name} (results exist; use --force)")
            continue
        run(name)
        ran = True
    if not ran:
        sys.exit(0)
    meta = {
        "width": WIDTH, "depth": DEPTH, "fm": vars(FM_CFG), "reflow": vars(RF_CFG), "ot": vars(OT_CFG),
        "n_pairs": N_PAIRS, "pair_rk4_steps": PAIR_RK4_STEPS, "euler_k": EULER_K, "heun_k": HEUN_K,
        "n_eval": N_EVAL, "torch": torch.__version__, "python": platform.python_version(),
        "machine": platform.machine(), "threads": torch.get_num_threads(),
    }
    json.dump(meta, open(f"{OUT}/config.json", "w"), indent=1)
