# One-Step Sampling in Flow Matching

I built this for the Homework 5 mini-project in MIT 6.7960 (Deep Learning, fall 2026). It's an interactive look at one question: why does a single Euler step of a flow-matching model put almost every sample in the empty middle of eight well-separated clusters, and what does reflow change?

With independent training pairs, the noise you start from says nothing about the data point it was paired with, so the best one-step guess is just the mean of the data. Reflow re-pairs each starting point with the endpoint the first model actually generates from it. On all five datasets I tried, that makes the paths much straighter and cuts the one-step error by more than a factor of 20.

**[Open the interactive demo](https://ackrolik.github.io/straightening-the-flow/).** A good place to start is eight Gaussians, switching from one Euler step to 16. The faint background points are the target distribution, and both models start from the same noise. The page is a single file, so you can also download [the standalone HTML](docs/index.html) and open it offline.

![Flow matching concentrates near the center while reflow reaches the eight clusters.](assets/one-step.gif)

*One Euler step on eight Gaussians. The faint dots mark the target data.*

## Results

Every error below is a sliced Wasserstein distance between 5,000 generated samples and 5,000 held-out points (lower is better). For a sense of scale, the first numeric column compares two independent samples of real data.

| Dataset | Two real samples | Flow matching, 1 step | Reflow, 1 step | Reflow twice, 1 step | Minibatch OT, 1 step | Flow matching, 128 steps | Extra path length, flow matching → reflow |
|---|---:|---:|---:|---:|---:|---:|---:|
| Eight Gaussians | 0.016 | 1.246 | **0.036** | 0.030 | 0.049 | 0.021 | 80% → 0.1% |
| Two moons | 0.014 | 0.897 | **0.031** | 0.029 | 0.043 | 0.030 | 101% → 0.2% |
| Checkerboard | 0.026 | 0.951 | **0.039** | 0.037 | 0.047 | 0.037 | 171% → 0.1% |
| Spiral | 0.022 | 0.907 | **0.033** | 0.033 | 0.037 | 0.034 | 219% → 0.03% |
| Rings | 0.024 | 1.055 | **0.051** | 0.049 | 0.037 | 0.046 | 264% → 0.5% |

On eight Gaussians, paths under the exact velocity field and under the learned one are both about 80% longer than the straight line between their endpoints. Under the exact field, one Euler step sends every noise sample to the origin. The trained model gets close to that: its one-step samples land 0.055 units from the held-out mean on average. Each round of reflow costs 60,000 generated endpoints plus 5,000 more weight updates.

![After six Euler steps, the flow-matching paths bend toward the clusters. The reflow paths are nearly straight.](assets/six-steps.png)

*Six Euler steps from the same starting points.*

## Using the demo

- **Figures 1–2.** Change the step count, then compare the two kinds of training pairs. Scrubbing through time shows where nearby points are asked to move in different directions.
- **Figure 3.** Drag the probe around the Gaussian mixture. The cross marks where one Euler step lands, and the curve follows the exact velocity field in many small steps.
- **Figures 4–5.** Training loss, and sample error at a fixed number of network evaluations. The solver toggle switches Figure 5 between Euler and Heun, and the table underneath has every value.
- **Figure 6.** Draw your own target distribution, or use the smiley. A smaller model trains right in the browser, and you can compare its samples after 1 and 32 steps.

## Reproducing the experiments

The repository includes the trained weights and evaluation results. To build the page and run the browser-engine and trainer checks:

```sh
cd web
npm ci
npm run build
npm test
```

The build writes `docs/index.html` and `web/dist/straightening-the-flow.html`. These files are identical. The browser computes the animated paths from the saved weights. The preset error readouts use a separate evaluation on the larger held-out sample.

To retrain from the repository root:

```sh
python -m pip install -r requirements.txt
python scripts/run_all.py eight --force
```

Omit `eight` to retrain all five datasets. The command replaces the selected results and weights. Rebuild the page to display them. The [Colab notebook](notebooks/straightening_the_flow.ipynb) runs the independent-pair and reflow experiments for one dataset and plots the Euler results. Seeds are fixed, but retraining can give slightly different values across environments.

[Training](stflow/train.py) uses a three-hidden-layer MLP with 96 units per layer for the preset experiments. The [Gaussian-mixture field](stflow/exact.py) provides an analytic comparison. [Pair statistics](stflow/pairs.py) count lines that come within 0.05 units at the same time and differ in velocity by more than 0.5. [Sampling and path metrics](stflow/metrics.py) give the definitions used in the table.

## References

- Lipman et al. *Flow Matching for Generative Modeling.* ICLR 2023. [Paper](https://arxiv.org/abs/2210.02747)
- Liu, Gong and Liu. *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow.* ICLR 2023. [Paper](https://arxiv.org/abs/2209.03003)
- Pooladian et al. *Multisample Flow Matching: Straightening Flows with Minibatch Couplings.* ICML 2023. [Paper](https://proceedings.mlr.press/v202/pooladian23a.html)
- Tong et al. *Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport.* TMLR 2024. [Paper](https://arxiv.org/abs/2302.00482)

MIT 6.7960 Deep Learning, Fall 2026. Homework 5 mini-project.
