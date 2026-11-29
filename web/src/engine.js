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
      const tt = Math.max(t, 1e-4), s2 = this.s2, sig2 = (1 - tt) ** 2 * s2 + tt * tt, K = this.K;
      const r = new Float64Array(K), ex = [];
      let mx = -Infinity;
      for (let k = 0; k < K; k++) {
        const cx = (1 - tt) * this.mu[k][0], cy = (1 - tt) * this.mu[k][1];
        r[k] = this.logw[k] - 0.5 * ((zx - cx) ** 2 + (zy - cy) ** 2) / sig2;
        if (r[k] > mx) mx = r[k];
        const g = (1 - tt) * s2 / sig2;
        ex.push([this.mu[k][0] + g * (zx - cx), this.mu[k][1] + g * (zy - cy)]);
      }
      let sum = 0;
      for (let k = 0; k < K; k++) { r[k] = Math.exp(r[k] - mx); sum += r[k]; }
      for (let k = 0; k < K; k++) r[k] /= sum;
      return { r, ex, t: tt };
    }
    velocity(Z, P, t, out) {
      this.evals += P;
      for (let p = 0; p < P; p++) {
        const zx = Z[2 * p], zy = Z[2 * p + 1], { r, ex, t: tt } = this.posterior(zx, zy, t);
        let mx = 0, my = 0;
        for (let k = 0; k < this.K; k++) { mx += r[k] * ex[k][0]; my += r[k] * ex[k][1]; }
        out[2 * p] = (zx - mx) / tt; out[2 * p + 1] = (zy - my) / tt;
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

  return { decodeF16, MLP, ExactGMM, eulerPath, heunPath, gaussianNoise, slicedW1, mulberry32 };
})();
if (typeof module !== "undefined") module.exports = FlowEngine;
