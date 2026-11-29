// node tests/trainer.test.js : finite-difference gradient check of the in-browser trainer,
// plus a check that its forward pass agrees with the sampling engine.
const E = require("../web/src/engine.js");
const tr = new E.Trainer({ width: 16, depth: 3, nf: 8, seed: 3 }), B = 8;
const rnd = E.mulberry32(5), Z = new Float32Array(2 * B), T = new Float32Array(B), Y = new Float32Array(2 * B);
for (let i = 0; i < 2 * B; i++) { Z[i] = 2 * rnd() - 1; Y[i] = 2 * rnd() - 1; }
for (let i = 0; i < B; i++) T[i] = rnd();
function lossOf() { const o = tr.forward(Z, T, B); let s = 0; for (let i = 0; i < 2 * B; i++) s += (o[i] - Y[i]) ** 2; return s / B; }
// analytic gradients: run step() with lr = 0 so weights do not move
tr.step(Z, T, Y, B, 0);
let worst = 0;
for (const [li, L] of tr.layers.entries()) for (const [name, P, G] of [["W", L.W, L.gW], ["b", L.b, L.gb]]) {
  for (const i of [...new Set([0, 3, Math.floor(P.length / 2), P.length - 1])].filter((j) => j < P.length)) {
    const h = 1e-2, keep = P[i];
    P[i] = keep + h; const lp = lossOf(); P[i] = keep - h; const lm = lossOf(); P[i] = keep;
    const fd = (lp - lm) / (2 * h), rel = Math.abs(fd - G[i]) / Math.max(1e-3, Math.abs(fd) + Math.abs(G[i]));
    worst = Math.max(worst, rel);
    if (rel > 2e-2) console.log(`FAIL layer ${li} ${name}[${i}]: analytic ${G[i]} vs numeric ${fd}`);
  }
}
const mlp = tr.toMLP(), v = mlp.velocity(Z, B, T[0], new Float32Array(2 * B));
const T0 = new Float32Array(B).fill(T[0]), o = tr.forward(Z, T0, B);
let fwd = 0; for (let i = 0; i < 2 * B; i++) fwd = Math.max(fwd, Math.abs(v[i] - o[i]));
console.log(`gradient check worst relative error ${worst.toExponential(2)}; trainer vs engine forward max diff ${fwd.toExponential(2)}`);
process.exit(worst < 2e-2 && fwd < 1e-5 ? 0 : 1);
