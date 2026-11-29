# Straightening the flow

Flow-matching models turn noise into data by integrating a learned velocity field, and they need many integration steps because the paths they learn are curved. This project shows where the curvature comes from. Training pairs noise with data at random, those training lines cross, and the best any network can do where they cross is predict the average direction. It then shows how one round of **reflow** (Liu et al., 2022) fixes this: retraining on the model's own noise-to-sample pairs straightens the paths until a single Euler step is enough.

All of it is an interactive page that runs the trained networks live in the browser: [`docs/index.html`](docs/index.html). It is a single self-contained file, so it works offline.

![One Euler step from the same noise: flow matching collapses to the middle of the data, while the reflowed model lands on it](assets/one-step.gif)

## What the page shows

| Figure | Question it answers |
|---|---|
| 1. Side-by-side sampling | How do flow matching and reflow compare at 1 to 128 Euler steps, from the same noise? |
| 2. Training pairs | What does each pairing ask the network to learn, and how often do two training lines give it conflicting targets? |
| 3. Exact-field probe | Why do the paths bend? Uses the closed-form optimal velocity for a Gaussian mixture: drag a point, move time, and see one Euler step land on the *average* possible destination. |
| 4. Training loss | Flow matching's loss stops at the irreducible value computed from the exact velocity (3.718 against 3.717). Reflow's falls to 0.0014. |
| 5. Error against evaluations | Is a better ODE solver enough? (No.) How do one and two rounds of reflow and minibatch optimal-transport pairing compare? |
| 6. Draw your own data | The same recipe, trained from scratch in your browser on whatever you draw. |

## Results

Sliced Wasserstein distance to 5,000 held-out points (lower is better). The sampling floor is the distance between two independent real samples.

| Dataset | Sampling floor | Flow matching, 1 step | Reflow, 1 step | Reflow twice, 1 step | Minibatch OT, 1 step | Flow matching, 128 steps | Extra path length, flow matching → reflow |
|---|---:|---:|---:|---:|---:|---:|---:|
| Eight Gaussians | 0.016 | 1.246 | **0.036** | 0.030 | 0.049 | 0.021 | 80% → 0.1% |
| Two moons | 0.014 | 0.897 | **0.031** | 0.029 | 0.043 | 0.030 | 101% → 0.2% |
| Checkerboard | 0.026 | 0.951 | **0.039** | 0.037 | 0.047 | 0.037 | 171% → 0.1% |
| Spiral | 0.022 | 0.907 | **0.033** | 0.033 | 0.037 | 0.034 | 219% → 0.0% |
| Rings | 0.024 | 1.055 | **0.051** | 0.049 | 0.037 | 0.046 | 264% → 0.5% |

- **The curvature is built in, not a training artifact.** On eight Gaussians the exact optimal velocity, computed in closed form, gives paths 80.1% longer than straight lines, and the trained network matches it (80.1%).
- **One step of flow matching lands on the data mean.** From pure noise a single Euler step lands on $\mathbb E[x \mid z_1] = \mathbb E[x]$; on eight Gaussians the one-step samples land on average 0.055 from the mean, in a region with no data.
- **A better solver does not fix it.** Heun's method with one step (two evaluations) still scores 0.53–0.87.
- **Reflow pairs almost never conflict.** Two random training lines meet at the same place and time with different directions 2.8–3.3% of the time. For reflow pairs the rate is 0–0.003%.
- **Reflow can only copy its teacher.** Its many-step error matches flow matching's, and a second round barely helps.

![Six Euler steps: flow matching's paths bend, reflow's are straight](assets/six-steps.png)

## Reproduce

```bash
pip install -r requirements.txt
python scripts/run_all.py        # trains every model, about 30 min on 2 CPU cores (mostly minibatch OT)
python scripts/pair_stats.py     # pair-conflict statistics
cd web && npm install && npm run build && npm test   # builds docs/index.html; checks the JS engine against PyTorch
```

Or open [`notebooks/straightening_the_flow.ipynb`](notebooks/straightening_the_flow.ipynb) in Colab, which retrains flow matching and reflow on any one dataset in a few minutes on the free CPU runtime.

## How it works

- **Models.** Each model is an MLP over $(z, \sin k\pi t, \cos k\pi t)_{k=1..8}$ with three hidden layers of 96 SiLU units, about 20.6k parameters. Training uses Adam with a cosine schedule. Flow matching trains for 6,000 steps. Reflow trains for 5,000 more steps on 60,000 pairs generated with 25 RK4 steps. Weights are rounded to float16 before any evaluation, so the numbers above are exactly what the page computes.
- **Couplings.** [`stflow/train.py`](stflow/train.py) implements independent pairs, fixed reflow pairs and minibatch optimal transport (an exact assignment per batch of 512).
- **Exact field.** [`stflow/exact.py`](stflow/exact.py) computes $v^\star(z,t) = (z - \mathbb E[x \mid z_t = z])/t$ in closed form for isotropic Gaussian mixtures. It is checked against Monte Carlo.
- **Browser engine.** [`web/src/engine.js`](web/src/engine.js) is a plain-JavaScript forward pass that folds the time features into a per-step bias and computes four particles at a time. It runs in Web Workers and falls back to the main thread if workers are blocked. [`tests/parity.test.js`](tests/parity.test.js) checks it against PyTorch, with a worst relative error of 4×10⁻⁶.
- **In-browser training.** The playground uses a small Adam trainer written from scratch (`Trainer` in `engine.js`). [`tests/trainer.test.js`](tests/trainer.test.js) checks its gradients against finite differences.

```
stflow/            datasets, model, couplings and training, samplers, metrics, exact field, pair geometry
scripts/           run_all.py (everything), pair_stats.py, size_sweep.py, build_notebook.py, results_table.py
results/           metrics per dataset, training logs, float16 checkpoints, architecture sweep
web/src/           page template, styles, engine, interactive figures; web/build.mjs inlines it all
docs/index.html    the built page
tests/             JS against PyTorch parity, trainer gradient check
```

## References

- Liu, Gong and Liu. *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow.* ICLR 2023.
- Lipman, Chen, Ben-Hamu, Nickel and Le. *Flow Matching for Generative Modeling.* ICLR 2023.
- Albergo and Vanden-Eijnden. *Building Normalizing Flows with Stochastic Interpolants.* ICLR 2023.
- Tong et al. *Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport.* TMLR 2024.
- Pooladian et al. *Multisample Flow Matching: Straightening Flows with Minibatch Couplings.* ICML 2023.
- Liu, Zhang, Ma, Peng and Liu. *InstaFlow: One Step is Enough for High-Quality Diffusion-Based Text-to-Image Generation.* ICLR 2024.
- Esser et al. *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis.* ICML 2024.

Made for 6.7960 Deep Learning (MIT, fall 2026), homework 5 mini-project.
