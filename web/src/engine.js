/* Flow engine: runs the trained velocity networks and the exact Gaussian-mixture field in plain JS.
 *
 * Conventions match stflow/ (Python): time runs from t = 1 (noise) to t = 0 (data), the network
 * predicts v = eps - x, and one Euler step is z <- z - h v(z, t). Points are stored interleaved,
 * [x0, y0, x1, y1, ...], in Float32Arrays.
 */
const FlowEngine = (() => {
  "use strict";

  // ---------- float16 decoding ----------
  function b64ToBytes(b64) {
    if (typeof atob === "function") {
      const s = atob(b64), u = new Uint8Array(s.length);
      for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
      return u;
    }
    return new Uint8Array(Buffer.from(b64, "base64"));
  }
  function halfToFloat(h) {
    const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
    if (e === 0) return s * Math.pow(2, -14) * (f / 1024);
    if (e === 31) return f ? NaN : s * Infinity;
    return s * Math.pow(2, e - 15) * (1 + f / 1024);
  }
  function decodeF16(b64) {
    const bytes = b64ToBytes(b64), n = bytes.length >> 1, out = new Float32Array(n);
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    for (let i = 0; i < n; i++) out[i] = halfToFloat(dv.getUint16(2 * i, true));
    return out;
  }

  // ---------- the velocity MLP ----------
  class MLP {
    static fromArrays({ width, depth, nf, Wz, Wt, b1, hidden, Wo, bo }) {
      const m = Object.create(MLP.prototype);
      Object.assign(m, { width, depth, nf, Wz, Wt, b1, hidden, Wo, bo, cache: new Map(), cap: 0, bufA: null, bufB: null, evals: 0 });
      return m;
    }
    constructor(spec) {
      this.width = spec.width; this.depth = spec.depth; this.nf = spec.n_freq;
      const L = spec.layers;
      this.Wz = decodeF16(L[0].Wz); this.Wt = decodeF16(L[0].Wt); this.b1 = decodeF16(L[0].b);
      this.hidden = [];
      for (let i = 1; i < L.length - 1; i++) this.hidden.push({ W: decodeF16(L[i].W), b: decodeF16(L[i].b) });
      this.Wo = decodeF16(L[L.length - 1].W); this.bo = decodeF16(L[L.length - 1].b);
      this.cache = new Map(); this.cap = 0; this.bufA = null; this.bufB = null;
      this.evals = 0;  // number of (particle, time) network evaluations, for honest cost counting
    }
    timeBias(t) {
      const key = Math.round(t * 1e7);
      let tb = this.cache.get(key);
      if (tb) return tb;
      const H = this.width, nf = this.nf, phi = new Float64Array(2 * nf);
      for (let k = 0; k < nf; k++) { const e = t * Math.PI * (k + 1); phi[k] = Math.sin(e); phi[nf + k] = Math.cos(e); }
      tb = new Float32Array(H);
      for (let o = 0; o < H; o++) {
        let s = this.b1[o]; const r = o * 2 * nf;
        for (let k = 0; k < 2 * nf; k++) s += this.Wt[r + k] * phi[k];
        tb[o] = s;
      }
      if (this.cache.size > 4096) this.cache.clear();
      this.cache.set(key, tb);
      return tb;
    }
    ensure(P) {
      if (this.cap >= P) return;
      this.cap = P; this.bufA = new Float32Array(P * this.width); this.bufB = new Float32Array(P * this.width);
    }
    // out[2p], out[2p+1] = v(Z[2p], Z[2p+1], t), for p < P
    velocity(Z, P, t, out) {
      const H = this.width, tb = this.timeBias(t), Wz = this.Wz;
      this.ensure(P); this.evals += P;
      let A = this.bufA, B = this.bufB;
      for (let p = 0; p < P; p++) {
        const x = Z[2 * p], y = Z[2 * p + 1], base = p * H;
        for (let o = 0; o < H; o++) {
          const s = tb[o] + Wz[2 * o] * x + Wz[2 * o + 1] * y;
          A[base + o] = s / (1 + Math.exp(-s));
        }
      }
      for (const { W, b } of this.hidden) {
        // four particles at a time, so each weight is loaded once per four dot products
        let p = 0;
        for (; p + 3 < P; p += 4) {
          const q0 = p * H, q1 = q0 + H, q2 = q1 + H, q3 = q2 + H;
          for (let o = 0; o < H; o++) {
            const r = o * H; let s0 = b[o], s1 = s0, s2 = s0, s3 = s0;
            for (let k = 0; k < H; k++) {
              const w = W[r + k];
              s0 += w * A[q0 + k]; s1 += w * A[q1 + k]; s2 += w * A[q2 + k]; s3 += w * A[q3 + k];
            }
            B[q0 + o] = s0 / (1 + Math.exp(-s0)); B[q1 + o] = s1 / (1 + Math.exp(-s1));
            B[q2 + o] = s2 / (1 + Math.exp(-s2)); B[q3 + o] = s3 / (1 + Math.exp(-s3));
          }
        }
        for (; p < P; p++) {
          const base = p * H;
          for (let o = 0; o < H; o++) {
            const r = o * H; let s = b[o];
            for (let k = 0; k < H; k++) s += W[r + k] * A[base + k];
            B[base + o] = s / (1 + Math.exp(-s));
          }
        }
        const T = A; A = B; B = T;
      }
      const Wo = this.Wo, b0 = this.bo[0], b1 = this.bo[1];
      for (let p = 0; p < P; p++) {
        const base = p * H; let vx = b0, vy = b1;
        for (let k = 0; k < H; k++) { const a = A[base + k]; vx += Wo[k] * a; vy += Wo[H + k] * a; }
        out[2 * p] = vx; out[2 * p + 1] = vy;
      }
      return out;
    }
  }

  // ---------- exact velocity for an isotropic Gaussian mixture ----------
  class ExactGMM {
    constructor({ means, std, weights }) {
      this.mu = means.map(m => [m[0], m[1]]); this.K = means.length; this.s2 = std * std;
      const w = weights || means.map(() => 1 / means.length), sw = w.reduce((a, b) => a + b, 0);
      this.logw = w.map(v => Math.log(v / sw)); this.evals = 0;
    }
    // posterior over components and per-component E[x | z, k] at a single point
    posterior(zx, zy, t) {
      const s2 = this.s2, sig2 = (1 - t) ** 2 * s2 + t * t, K = this.K;
      const r = new Float64Array(K), ex = [];
      let mx = -Infinity;
      for (let k = 0; k < K; k++) {
        const cx = (1 - t) * this.mu[k][0], cy = (1 - t) * this.mu[k][1];
        r[k] = this.logw[k] - 0.5 * ((zx - cx) ** 2 + (zy - cy) ** 2) / sig2;
        if (r[k] > mx) mx = r[k];
        const g = (1 - t) * s2 / sig2;
        ex.push([this.mu[k][0] + g * (zx - cx), this.mu[k][1] + g * (zy - cy)]);
      }
      let sum = 0;
      for (let k = 0; k < K; k++) { r[k] = Math.exp(r[k] - mx); sum += r[k]; }
      for (let k = 0; k < K; k++) r[k] /= sum;
      return { r, ex, t };
    }
    velocity(Z, P, t, out) {
      this.evals += P;
      const variance = (1 - t) ** 2 * this.s2 + t * t, scale = t - (1 - t) * this.s2;
      for (let p = 0; p < P; p++) {
        const zx = Z[2 * p], zy = Z[2 * p + 1], { r } = this.posterior(zx, zy, t);
        let mx = 0, my = 0;
        for (let k = 0; k < this.K; k++) { mx += r[k] * this.mu[k][0]; my += r[k] * this.mu[k][1]; }
        out[2 * p] = (scale * zx - t * mx) / variance;
        out[2 * p + 1] = (scale * zy - t * my) / variance;
      }
      return out;
    }
  }

  // ---------- samplers ----------
  // positions after every step: Float32Array((K + 1) * 2P), row k = state at t = 1 - k/K
  function eulerPath(f, Z0, P, K) {
    const path = new Float32Array((K + 1) * 2 * P), v = new Float32Array(2 * P), h = 1 / K;
    path.set(Z0.subarray(0, 2 * P), 0);
    let z = Float32Array.from(Z0.subarray(0, 2 * P));
    for (let i = 0; i < K; i++) {
      f.velocity(z, P, 1 - i * h, v);
      for (let j = 0; j < 2 * P; j++) z[j] -= h * v[j];
      path.set(z, (i + 1) * 2 * P);
    }
    return path;
  }
  // Heun (trapezoid): two evaluations per step
  function heunPath(f, Z0, P, K) {
    const path = new Float32Array((K + 1) * 2 * P), v0 = new Float32Array(2 * P), v1 = new Float32Array(2 * P);
    const zp = new Float32Array(2 * P), h = 1 / K;
    path.set(Z0.subarray(0, 2 * P), 0);
    let z = Float32Array.from(Z0.subarray(0, 2 * P));
    for (let i = 0; i < K; i++) {
      const t = 1 - i * h;
      f.velocity(z, P, t, v0);
      for (let j = 0; j < 2 * P; j++) zp[j] = z[j] - h * v0[j];
      f.velocity(zp, P, t - h, v1);
      for (let j = 0; j < 2 * P; j++) z[j] -= 0.5 * h * (v0[j] + v1[j]);
      path.set(z, (i + 1) * 2 * P);
    }
    return path;
  }


  // ---------- training in the browser (flow matching and reflow, plain Adam) ----------
  // Same architecture as stflow.model.VelocityMLP: [z, sin(k pi t), cos(k pi t)] -> SiLU MLP -> v.
  class Trainer {
    constructor({ width = 64, depth = 3, nf = 8, seed = 1 } = {}) {
      this.H = width; this.D = depth; this.nf = nf; this.inDim = 2 + 2 * nf; this.rnd = mulberry32(seed);
      const dims = [this.inDim, ...Array(depth).fill(width), 2];
      this.layers = [];
      for (let l = 0; l < dims.length - 1; l++) {
        const nin = dims[l], nout = dims[l + 1], bound = 1 / Math.sqrt(nin);
        const W = new Float32Array(nout * nin), b = new Float32Array(nout);
        for (let i = 0; i < W.length; i++) W[i] = (2 * this.rnd() - 1) * bound;
        for (let i = 0; i < b.length; i++) b[i] = (2 * this.rnd() - 1) * bound;
        this.layers.push({ W, b, nin, nout, gW: new Float32Array(W.length), gb: new Float32Array(nout),
          mW: new Float32Array(W.length), vW: new Float32Array(W.length), mb: new Float32Array(nout), vb: new Float32Array(nout) });
      }
      this.adamT = 0; this.cap = 0;
    }
    copyWeightsFrom(o) {
      this.layers.forEach((L, i) => { L.W.set(o.layers[i].W); L.b.set(o.layers[i].b); L.mW.fill(0); L.vW.fill(0); L.mb.fill(0); L.vb.fill(0); });
      this.adamT = 0;
    }
    ensure(B) {
      if (this.cap >= B) return;
      this.cap = B;
      this.acts = this.layers.map((L) => ({ x: new Float32Array(B * L.nin), a: new Float32Array(B * L.nout) }));
      this.dA = new Float32Array(B * Math.max(this.H, 2)); this.dX = new Float32Array(B * Math.max(this.H, this.inDim));
    }
    // forward pass on a batch, keeping what backprop needs; returns the output buffer (B x 2)
    forward(Z, T, B) {
      this.ensure(B);
      const nf = this.nf, x0 = this.acts[0].x, d = this.inDim;
      for (let p = 0; p < B; p++) {
        const r = p * d; x0[r] = Z[2 * p]; x0[r + 1] = Z[2 * p + 1];
        for (let k = 0; k < nf; k++) { const e = T[p] * Math.PI * (k + 1); x0[r + 2 + k] = Math.sin(e); x0[r + 2 + nf + k] = Math.cos(e); }
      }
      let out = null;
      this.layers.forEach((L, l) => {
        const { x, a } = this.acts[l], last = l === this.layers.length - 1, W = L.W, b = L.b, nin = L.nin, nout = L.nout;
        const next = last ? null : this.acts[l + 1].x;
        for (let p = 0; p < B; p++) {
          const xi = p * nin, ai = p * nout;
          for (let o = 0; o < nout; o++) {
            let s = b[o]; const r = o * nin;
            for (let k = 0; k < nin; k++) s += W[r + k] * x[xi + k];
            a[ai + o] = s;
            if (!last) next[ai + o] = s / (1 + Math.exp(-s));
          }
        }
        if (last) out = a;
      });
      return out;
    }
    // one Adam step on the flow-matching loss  mean_b || v(z_b, t_b) - y_b ||^2
    step(Z, T, Y, B, lr) {
      const out = this.forward(Z, T, B), nL = this.layers.length;
      let loss = 0;
      let dA = this.dA;
      for (let p = 0; p < B; p++) for (let j = 0; j < 2; j++) {
        const r = out[2 * p + j] - Y[2 * p + j]; loss += r * r; dA[2 * p + j] = (2 * r) / B;
      }
      for (let l = nL - 1; l >= 0; l--) {
        const L = this.layers[l], { x } = this.acts[l], nin = L.nin, nout = L.nout, W = L.W, gW = L.gW, gb = L.gb;
        gW.fill(0); gb.fill(0);
        const dX = this.dX;
        if (l > 0) dX.fill(0, 0, B * nin);
        for (let p = 0; p < B; p++) {
          const xi = p * nin, ai = p * nout;
          for (let o = 0; o < nout; o++) {
            const g = dA[ai + o]; if (g === 0) continue;
            gb[o] += g; const r = o * nin;
            for (let k = 0; k < nin; k++) gW[r + k] += g * x[xi + k];
            if (l > 0) for (let k = 0; k < nin; k++) dX[xi + k] += g * W[r + k];
          }
        }
        if (l > 0) {
          // back through the SiLU of the previous layer: silu'(a) = s (1 + a (1 - s)), s = sigmoid(a)
          const aPrev = this.acts[l - 1].a, n = B * nin, nd = new Float32Array(n);
          for (let i = 0; i < n; i++) { const a = aPrev[i], sg = 1 / (1 + Math.exp(-a)); nd[i] = dX[i] * sg * (1 + a * (1 - sg)); }
          dA = nd;
        }
      }
      this.adamT++;
      const b1 = 0.9, b2 = 0.999, eps = 1e-8, c1 = 1 - Math.pow(b1, this.adamT), c2 = 1 - Math.pow(b2, this.adamT);
      for (const L of this.layers) {
        for (const [P, G, Mm, V] of [[L.W, L.gW, L.mW, L.vW], [L.b, L.gb, L.mb, L.vb]]) {
          for (let i = 0; i < P.length; i++) {
            const g = G[i]; Mm[i] = b1 * Mm[i] + (1 - b1) * g; V[i] = b2 * V[i] + (1 - b2) * g * g;
            P[i] -= (lr * (Mm[i] / c1)) / (Math.sqrt(V[i] / c2) + eps);
          }
        }
      }
      return loss / B;
    }
    toMLP() {
      const H = this.H, nf = this.nf, L0 = this.layers[0], d = this.inDim;
      const Wz = new Float32Array(H * 2), Wt = new Float32Array(H * 2 * nf);
      for (let o = 0; o < H; o++) { Wz[2 * o] = L0.W[o * d]; Wz[2 * o + 1] = L0.W[o * d + 1]; for (let k = 0; k < 2 * nf; k++) Wt[o * 2 * nf + k] = L0.W[o * d + 2 + k]; }
      const hidden = this.layers.slice(1, -1).map((L) => ({ W: Float32Array.from(L.W), b: Float32Array.from(L.b) }));
      const last = this.layers[this.layers.length - 1];
      return MLP.fromArrays({ width: H, depth: this.D, nf, Wz, Wt, b1: Float32Array.from(L0.b), hidden, Wo: Float32Array.from(last.W), bo: Float32Array.from(last.b) });
    }
    exportArrays() { return this.layers.map((L) => ({ W: Float32Array.from(L.W), b: Float32Array.from(L.b) })); }
    importArrays(arr) { arr.forEach((a, i) => { this.layers[i].W.set(a.W); this.layers[i].b.set(a.b); }); }
  }
  function rk4Final(f, Z0, P, K) {
    const n = 2 * P, z = Float32Array.from(Z0), k1 = new Float32Array(n), k2 = new Float32Array(n), k3 = new Float32Array(n), k4 = new Float32Array(n), tmp = new Float32Array(n), h = 1 / K;
    for (let i = 0; i < K; i++) {
      const t = 1 - i * h;
      f.velocity(z, P, t, k1); for (let j = 0; j < n; j++) tmp[j] = z[j] - 0.5 * h * k1[j];
      f.velocity(tmp, P, t - 0.5 * h, k2); for (let j = 0; j < n; j++) tmp[j] = z[j] - 0.5 * h * k2[j];
      f.velocity(tmp, P, t - 0.5 * h, k3); for (let j = 0; j < n; j++) tmp[j] = z[j] - h * k3[j];
      f.velocity(tmp, P, t - h, k4);
      for (let j = 0; j < n; j++) z[j] -= (h / 6) * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]);
    }
    return z;
  }


  // A whole "draw your own data" run: flow matching, reflow pairs, reflow. Call tick(ms) repeatedly;
  // it works for a time budget and reports progress, so it can run in a worker or between frames.
  function createDrawRun(points, { fmSteps = 2000, rfSteps = 1200, width = 64, batch = 256, nPairs = 2048, jitter = 0.06, seed = 1 } = {}) {
    const N = points.length / 2, rnd = mulberry32(seed + 17);
    const gauss = () => Math.sqrt(-2 * Math.log(Math.max(rnd(), 1e-12))) * Math.cos(2 * Math.PI * rnd());
    const fm = new Trainer({ width, seed }), rf = new Trainer({ width, seed: seed + 1 });
    const Z = new Float32Array(2 * batch), T = new Float32Array(batch), Y = new Float32Array(2 * batch);
    const lrAt = (i, n, base) => (i < 100 ? (base * (i + 1)) / 100 : base * 0.5 * (1 + Math.cos((Math.PI * (i - 100)) / Math.max(1, n - 100))));
    let phase = "fm", i = 0, ema = 0, pairsX = null, pairsE = null, fmWeights = null, rfWeights = null;
    function tick(budget) {
      const t0 = Date.now(), out = {};
      while (Date.now() - t0 < budget) {
        if (phase === "fm") {
          for (let p = 0; p < batch; p++) {
            const j = Math.floor(rnd() * N), x = points[2 * j] + jitter * gauss(), y = points[2 * j + 1] + jitter * gauss();
            const ex = gauss(), ey = gauss(), t = rnd();
            Z[2 * p] = (1 - t) * x + t * ex; Z[2 * p + 1] = (1 - t) * y + t * ey; T[p] = t; Y[2 * p] = ex - x; Y[2 * p + 1] = ey - y;
          }
          const l = fm.step(Z, T, Y, batch, lrAt(i, fmSteps, 2e-3)); ema = i ? 0.97 * ema + 0.03 * l : l; i++;
          if (i >= fmSteps) { phase = "pairs"; i = 0; fmWeights = fm.exportArrays(); out.fmWeights = fmWeights; break; }
        } else if (phase === "pairs") {
          pairsE = gaussianNoise(nPairs, seed + 101);
          pairsX = rk4Final(fm.toMLP(), pairsE, nPairs, 16);
          rf.copyWeightsFrom(fm); phase = "rf"; ema = 0; break;
        } else if (phase === "rf") {
          for (let p = 0; p < batch; p++) {
            const j = Math.floor(rnd() * nPairs), x = pairsX[2 * j], y = pairsX[2 * j + 1], ex = pairsE[2 * j], ey = pairsE[2 * j + 1], t = rnd();
            Z[2 * p] = (1 - t) * x + t * ex; Z[2 * p + 1] = (1 - t) * y + t * ey; T[p] = t; Y[2 * p] = ex - x; Y[2 * p + 1] = ey - y;
          }
          const l = rf.step(Z, T, Y, batch, lrAt(i, rfSteps, 1e-3)); ema = i ? 0.97 * ema + 0.03 * l : l; i++;
          if (i >= rfSteps) { phase = "done"; rfWeights = rf.exportArrays(); out.rfWeights = rfWeights; break; }
        } else break;
      }
      return { ...out, phase, step: i, total: phase === "fm" ? fmSteps : phase === "rf" ? rfSteps : 1, loss: ema, done: phase === "done" };
    }
    return { tick };
  }

  // ---------- noise and metrics ----------
  function mulberry32(seed) {
    return function () {
      seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gaussianNoise(P, seed) {
    const rnd = mulberry32(seed), Z = new Float32Array(2 * P);
    for (let i = 0; i < 2 * P; i += 2) {
      const u = Math.max(rnd(), 1e-12), v = rnd(), r = Math.sqrt(-2 * Math.log(u));
      Z[i] = r * Math.cos(2 * Math.PI * v); Z[i + 1] = r * Math.sin(2 * Math.PI * v);
    }
    return Z;
  }
  // sliced 1-Wasserstein between two equal-size clouds, n evenly spaced directions
  function slicedW1(A, B, P, nDir = 64) {
    const a = new Float64Array(P), b = new Float64Array(P);
    let total = 0;
    for (let d = 0; d < nDir; d++) {
      const th = Math.PI * (d + 0.5) / nDir, c = Math.cos(th), s = Math.sin(th);
      for (let p = 0; p < P; p++) { a[p] = c * A[2 * p] + s * A[2 * p + 1]; b[p] = c * B[2 * p] + s * B[2 * p + 1]; }
      a.sort(); b.sort();
      let m = 0;
      for (let p = 0; p < P; p++) m += Math.abs(a[p] - b[p]);
      total += m / P;
    }
    return total / nDir;
  }

  return { decodeF16, MLP, ExactGMM, Trainer, createDrawRun, eulerPath, heunPath, rk4Final, gaussianNoise, slicedW1, mulberry32 };
})();
if (typeof module !== "undefined") module.exports = FlowEngine;
