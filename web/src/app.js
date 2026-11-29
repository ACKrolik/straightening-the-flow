/* Straightening the flow: page logic. Depends on FlowEngine (engine.js) and the inline JSON data. */
(() => {
  "use strict";

  // ---------------------------------------------------------------- data & tokens
  const DATA = JSON.parse(document.getElementById("flow-data").textContent);
  const ORDER = DATA.order;
  const root = getComputedStyle(document.documentElement);
  const tok = (n) => root.getPropertyValue(n).trim();
  const COLOR = { fm: tok("--fm"), rf2: tok("--rf"), rf3: tok("--rf3"), ot: tok("--ot"), exact: tok("--exact") };
  const INK = { ink: tok("--ink"), ink2: tok("--ink-2"), ink3: tok("--ink-3"), grid: tok("--grid"), plate: tok("--plate"),
                noise: tok("--noise"), data: tok("--data"), surface: tok("--surface"), hair: tok("--hair") };
  const NAME = { fm: "Flow matching", rf2: "Reflow, once", rf3: "Reflow, twice", ot: "Minibatch OT pairs", exact: "Exact velocity" };
  const MODELS = ["fm", "rf2", "rf3", "ot"];
  const SHORT = { eight: "Gaussians", moons: "Moons", checker: "Checkers", spiral: "Spiral", rings: "Rings" };
  const STEP_CHOICES = DATA.config.euler_k;
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const $ = (id) => document.getElementById(id);
  const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
  const ease = (u) => (u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2);
  const fmt = (x, d = 3) => (x == null || !isFinite(x) ? "n/a" : x.toFixed(d));
  const svgNS = "http://www.w3.org/2000/svg";
  const el = (tag, attrs = {}, parent) => {
    const n = document.createElementNS(svgNS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (parent) parent.appendChild(n);
    return n;
  };

  // ---------------------------------------------------------------- shared state
  const state = { dataset: "eight", steps: 1, solver: "euler" };
  const listeners = [];
  function setState(patch) {
    let changed = false;
    for (const [k, v] of Object.entries(patch)) if (state[k] !== v) { state[k] = v; changed = true; }
    if (changed) listeners.forEach((f) => f(patch));
  }
  const onState = (f) => listeners.push(f);

  // ---------------------------------------------------------------- world <-> canvas
  const R = 3.3; // the plot shows [-R, R]^2
  function fitCanvas(cv) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const r = cv.getBoundingClientRect();
    const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
    if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
    const ctx = cv.getContext("2d");
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    return { ctx, w, h, dpr, sx: (x) => ((x + R) / (2 * R)) * w, sy: (y) => ((R - y) / (2 * R)) * h, px: w / (2 * R) };
  }
  function drawGrid(g) {
    const { ctx, w, h, sx, sy, dpr } = g;
    ctx.fillStyle = INK.plate; ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = INK.grid; ctx.lineWidth = dpr; ctx.beginPath();
    for (let k = -3; k <= 3; k++) {
      const X = Math.round(sx(k)) + 0.5, Y = Math.round(sy(k)) + 0.5;
      ctx.moveTo(X, 0); ctx.lineTo(X, h); ctx.moveTo(0, Y); ctx.lineTo(w, Y);
    }
    ctx.stroke();
    ctx.save();
    ctx.font = `${10 * dpr}px sans-serif`;
    ctx.fillStyle = INK.ink2;
    ctx.textAlign = "center";
    for (const k of [-2, 0, 2]) ctx.fillText(k, sx(k), h - 4 * dpr);
    ctx.textAlign = "left";
    for (const k of [-2, 0, 2]) ctx.fillText(k, 3 * dpr, sy(k) - 2 * dpr);
    ctx.fillText("y", 3 * dpr, 11 * dpr);
    ctx.fillText("x", w - 10 * dpr, h - 4 * dpr);
    ctx.restore();
  }
  const sprites = new Map();
  function dotSprite(color, diameter) {
    const key = `${color}|${diameter.toFixed(2)}`;
    let c = sprites.get(key);
    if (!c) {
      const s = Math.ceil(diameter) + 2; c = document.createElement("canvas"); c.width = c.height = s;
      const x = c.getContext("2d"); x.fillStyle = color; x.beginPath(); x.arc(s / 2, s / 2, diameter / 2, 0, 6.2832); x.fill();
      sprites.set(key, c);
    }
    return c;
  }
  const dataCache = new Map(); // offscreen renderings of the reference data
  function drawData(g, ds, alpha = 1) {
    const key = `${ds}|${g.w}`;
    let off = dataCache.get(key);
    if (!off) {
      off = document.createElement("canvas"); off.width = g.w; off.height = g.h;
      const c = off.getContext("2d"), pts = DATA.datasets[ds].points, r = 1.1 * g.dpr;
      c.fillStyle = INK.data;
      for (const [x, y] of pts) { c.beginPath(); c.arc(g.sx(x), g.sy(y), r, 0, 6.2832); c.fill(); }
      dataCache.set(key, off);
    }
    g.ctx.globalAlpha = alpha; g.ctx.drawImage(off, 0, 0); g.ctx.globalAlpha = 1;
  }

  // ---------------------------------------------------------------- dataset swatches (all linked)
  const swatchGroups = [];
  function makeSwatches(container, only) {
    const names = only || ORDER;
    for (const ds of names) {
      const b = document.createElement("button");
      b.type = "button"; b.className = "swatch"; b.dataset.ds = ds;
      b.setAttribute("aria-pressed", String(ds === state.dataset));
      b.title = DATA.datasets[ds].label;
      const cv = document.createElement("canvas"); cv.width = 92; cv.height = 92;
      const c = cv.getContext("2d"), pts = DATA.datasets[ds].points;
      c.fillStyle = INK.ink2;
      for (let i = 0; i < pts.length; i += 3) {
        const [x, y] = pts[i];
        c.fillRect(((x + 3) / 6) * 92 - 1, ((3 - y) / 6) * 92 - 1, 2, 2);
      }
      const span = document.createElement("span"); span.textContent = SHORT[ds] || DATA.datasets[ds].label;
      b.append(cv, span);
      b.addEventListener("click", () => setState({ dataset: ds }));
      container.appendChild(b);
    }
    swatchGroups.push(container);
  }
  onState((p) => {
    if (!("dataset" in p)) return;
    for (const g of swatchGroups) for (const b of g.children) b.setAttribute("aria-pressed", String(b.dataset.ds === state.dataset));
  });

  // ---------------------------------------------------------------- background workers
  const WORKER_BODY = `
    const models = {};
    self.onmessage = (e) => {
      const m = e.data;
      if (m.type === "ping") { self.postMessage({ pong: true }); return; }
      if (m.type === "load") { models[m.key] = new FlowEngine.MLP(m.spec); return; }
      const f = models[m.key], P = m.P, K = m.K, rows = K + 1, n = 2 * P;
      const Z0 = FlowEngine.gaussianNoise(P, m.seed), path = new Float32Array(rows * n);
      path.set(Z0, 0);
      const z = Float32Array.from(Z0), v = new Float32Array(n), v1 = new Float32Array(n), zp = new Float32Array(n), h = 1 / K;
      let sent = 0, last = performance.now();
      for (let i = 0; i < K; i++) {
        const t = 1 - i * h;
        f.velocity(z, P, t, v);
        if (m.solver === "heun") {
          for (let j = 0; j < n; j++) zp[j] = z[j] - h * v[j];
          f.velocity(zp, P, t - h, v1);
          for (let j = 0; j < n; j++) z[j] -= 0.5 * h * (v[j] + v1[j]);
        } else {
          for (let j = 0; j < n; j++) z[j] -= h * v[j];
        }
        path.set(z, (i + 1) * n);
        const now = performance.now();
        if (now - last > 45 && i < K - 1) {
          const part = path.slice(sent * n, (i + 2) * n);
          self.postMessage({ id: m.id, from: sent, to: i + 2, data: part }, [part.buffer]);
          sent = i + 2; last = now;
        }
      }
      const part = path.slice(sent * n);
      self.postMessage({ id: m.id, from: sent, to: rows, data: part, done: true }, [part.buffer]);
    };`;
  // Each worker runs one job at a time from its own queue, so the paths on screen can jump
  // ahead of background prefetching, and queued work that is no longer wanted is dropped.
  const slots = [];
  const jobs = new Map(), byId = new Map();
  let jobSeq = 0;
  function useMainThread() {
    for (const slot of slots) {
      slot.w.terminate();
      if (slot.current) runOnMain(slot.current);
      for (const job of slot.queue) runOnMain(job);
    }
    slots.length = 0;
    byId.clear();
  }
  try {
    const src = $("engine-src").textContent + "\n" + WORKER_BODY;
    const url = URL.createObjectURL(new Blob([src], { type: "text/javascript" }));
    for (let i = 0; i < 2; i++) {
      const slot = { w: new Worker(url), queue: [], current: null, loaded: new Set() };
      slot.w.onmessage = (e) => {
        const d = e.data;
        if (d.pong) { slot.alive = true; return; }
        const job = byId.get(d.id);
        if (!job) return;
        job.path.set(d.data, d.from * job.n);
        job.ready = d.to;
        if (d.done) { job.done = true; byId.delete(d.id); slot.current = null; pump(slot); }
        job.subs.forEach((f) => f(job));
      };
      slot.w.onerror = (e) => { e.preventDefault(); useMainThread(); };
      slots.push(slot);
    }
    URL.revokeObjectURL(url);
    slots.forEach((s) => s.w.postMessage({ type: "ping" }));
    setTimeout(() => {
      if (slots.every((s) => s.alive)) return;
      useMainThread();
    }, 2500);
  } catch (err) {
    useMainThread();
  }
  // Fallback: integrate on the main thread a few steps per frame so the page stays responsive.
  const mainQueue = [];
  let mainScheduled = false;
  function runOnMain(job) { mainQueue.push(job); if (!mainScheduled) { mainScheduled = true; requestAnimationFrame(mainTick); } }
  function mainTick() {
    mainScheduled = false;
    const job = mainQueue[0];
    if (!job) return;
    if (!job.state) {
      job.state = { f: mainModel(job.key), z: FlowEngine.gaussianNoise(job.P, job.seed), v: new Float32Array(job.n), v1: new Float32Array(job.n), zp: new Float32Array(job.n), i: 0 };
      job.path.set(job.state.z, 0); job.ready = 1;
    }
    const S = job.state, h = 1 / job.K, t0 = performance.now();
    while (S.i < job.K && performance.now() - t0 < 10) {
      const t = 1 - S.i * h;
      S.f.velocity(S.z, job.P, t, S.v);
      if (job.solver === "heun") {
        for (let j = 0; j < job.n; j++) S.zp[j] = S.z[j] - h * S.v[j];
        S.f.velocity(S.zp, job.P, t - h, S.v1);
        for (let j = 0; j < job.n; j++) S.z[j] -= 0.5 * h * (S.v[j] + S.v1[j]);
      } else for (let j = 0; j < job.n; j++) S.z[j] -= h * S.v[j];
      S.i++; job.path.set(S.z, S.i * job.n); job.ready = S.i + 1;
    }
    if (S.i >= job.K) { job.done = true; job.state = null; mainQueue.shift(); }
    if (mainQueue.length && !mainScheduled) { mainScheduled = true; requestAnimationFrame(mainTick); }
  }
  function pump(slot) {
    if (slot.current || !slot.queue.length) return;
    const job = slot.queue.shift(); slot.current = job;
    if (!slot.loaded.has(job.key)) {
      const [ds, m] = job.key.split("/");
      slot.w.postMessage({ type: "load", key: job.key, spec: DATA.datasets[ds].models[m] }); slot.loaded.add(job.key);
    }
    byId.set(job.id, job);
    slot.w.postMessage({ type: "path", id: job.id, key: job.key, K: job.K, P: job.P, seed: job.seed, solver: job.solver });
  }
  const mainModels = new Map();
  function mainModel(key) {
    if (!mainModels.has(key)) { const [ds, m] = key.split("/"); mainModels.set(key, new FlowEngine.MLP(DATA.datasets[ds].models[m])); }
    return mainModels.get(key);
  }
  // Positions of P particles after each of K steps. Urgent jobs go to the front of the queue and
  // evict queued (not yet started) background jobs.
  function requestPath(ds, model, K, { P = 900, seed = 7, solver = "euler", lane = 0, urgent = true } = {}) {
    const key = `${ds}/${model}`, ck = `${key}|${K}|${solver}|${P}|${seed}`;
    const existing = jobs.get(ck);
    if (existing) {
      if (urgent && !existing.done && slots.length) {  // promote a queued job
        const slot = slots[lane % slots.length], i = slot.queue.indexOf(existing);
        if (i > 0) { slot.queue.splice(i, 1); slot.queue.unshift(existing); }
      }
      return existing;
    }
    const n = 2 * P;
    const job = { id: ++jobSeq, ck, key, K, P, n, seed, solver, urgent, rows: K + 1, path: new Float32Array((K + 1) * n), ready: 0, done: false, subs: new Set() };
    jobs.set(ck, job);
    if (slots.length) {
      const slot = slots[lane % slots.length];
      if (urgent) {
        for (const q of slot.queue) jobs.delete(q.ck); // drop stale queued work; it is re-requested if needed
        slot.queue = [job];
      } else slot.queue.push(job);
      pump(slot);
    } else {
      if (urgent) {  // drop queued background jobs that have not started
        for (let i = mainQueue.length - 1; i >= 0; i--) if (!mainQueue[i].urgent && !mainQueue[i].state) { jobs.delete(mainQueue[i].ck); mainQueue.splice(i, 1); }
      }
      runOnMain(job);
    }
    return job;
  }
  const workersIdle = () => slots.every((s) => !s.current && !s.queue.length) && mainQueue.length === 0;

  // ---------------------------------------------------------------- metrics helpers
  const M = (ds) => DATA.metrics[ds];
  const errAt = (ds, model, solver, K) => {
    const m = M(ds).models[model];
    return m ? m[solver][String(K)] : undefined;
  };

  // ================================================================= Figure 1: hero
  const hero = {
    canvases: { fm: $("hero-fm"), rf2: $("hero-rf2") },
    P: 900, seed: 7, u: 0, elapsed: 0, dur: 2000, playing: false, jobs: {}, last: 0, visible: true, scrubbing: false,
  };
  function heroDuration(K) { return 1500 + 1100 * Math.log2(K) / 7; }
  function heroRun(restart = true) {
    const ds = state.dataset, K = state.steps;
    hero.jobs = { fm: requestPath(ds, "fm", K, { P: hero.P, seed: hero.seed, lane: 0 }),
                  rf2: requestPath(ds, "rf2", K, { P: hero.P, seed: hero.seed, lane: 1 }) };
    hero.dur = heroDuration(K);
    if (restart) { hero.elapsed = 0; hero.u = 0; hero.playing = !reduceMotion; if (reduceMotion) hero.u = 1; }
    for (const m of ["fm", "rf2"]) {
      const e = errAt(ds, m, "euler", K);
      $(`hero-read-${m}`).innerHTML = `Sample error <span class="val">${fmt(e)}</span> after ${K} step${K > 1 ? "s" : ""}`;
    }
    $("hero-step-count").textContent = K;
    $("hero-floor").textContent = `For reference, two samples of real data differ by ${fmt(M(ds).floor)} on this dataset.`;
    hero.needsDraw = true;
    prefetchHero();
  }
  function prefetchHero() {
    // warm the cache for neighbouring step counts once the visible job is done
    if (!slots.length) return;
    const ds = state.dataset, i = STEP_CHOICES.indexOf(state.steps);
    const order = [i + 1, i - 1, i + 2, i - 2, i + 3, i + 4, i + 5, i + 6, i + 7, i + 8, i + 9].filter((j) => j >= 0 && j < STEP_CHOICES.length);
    const go = () => {
      if (!slots.length || ds !== state.dataset) return;
      if (!workersIdle()) { prefetchTimer = setTimeout(go, 250); return; }
      for (const j of order) {
        const K = STEP_CHOICES[j];
        if (K > 32 || ds !== state.dataset) continue;
        requestPath(ds, "fm", K, { P: hero.P, seed: hero.seed, lane: 0, urgent: false });
        requestPath(ds, "rf2", K, { P: hero.P, seed: hero.seed, lane: 1, urgent: false });
      }
    };
    clearTimeout(prefetchTimer); prefetchTimer = setTimeout(go, 600);
  }
  let prefetchTimer = 0;
  function drawHeroPanel(model, sProgress) {
    const cv = hero.canvases[model], job = hero.jobs[model];
    const g = fitCanvas(cv), { ctx, dpr } = g;
    drawGrid(g); drawData(g, state.dataset, 0.9);
    if (!job || job.ready === 0) return;
    const K = job.K, P = job.P, n = job.n, path = job.path;
    const sMax = Math.min(K, job.ready - 1);
    const s = Math.min(sProgress * K, sMax), i = Math.floor(s), f = s - i;
    const col = COLOR[model];
    // trails for every third particle
    ctx.strokeStyle = col; ctx.globalAlpha = 0.16; ctx.lineWidth = 1 * dpr; ctx.beginPath();
    for (let p = 0; p < P; p += 3) {
      ctx.moveTo(g.sx(path[2 * p]), g.sy(path[2 * p + 1]));
      for (let k = 1; k <= i; k++) ctx.lineTo(g.sx(path[k * n + 2 * p]), g.sy(path[k * n + 2 * p + 1]));
      if (i < K && f > 0) {
        const a = i * n + 2 * p, b = (i + 1) * n + 2 * p;
        ctx.lineTo(g.sx(path[a] + f * (path[b] - path[a])), g.sy(path[a + 1] + f * (path[b + 1] - path[a + 1])));
      }
    }
    ctx.stroke(); ctx.globalAlpha = 1;
    // particles
    const spr = dotSprite(col, 2.9 * dpr), hd = spr.width / 2;  // stamping a cached dot is far faster than arc()
    for (let p = 0; p < P; p++) {
      const a = i * n + 2 * p;
      let x = path[a], y = path[a + 1];
      if (i < K && f > 0) { const b = (i + 1) * n + 2 * p; x += f * (path[b] - x); y += f * (path[b + 1] - y); }
      ctx.drawImage(spr, g.sx(x) - hd, g.sy(y) - hd);
    }
    $(`hero-status-${model}`).textContent = job.done ? "" : "computing…";
  }
  function heroFrame(now) {
    const dt = hero.last ? Math.min(64, now - hero.last) : 16; hero.last = now;
    if (hero.playing && hero.visible && !hero.scrubbing) {
      const K = state.steps, needRow = Math.min(K, Math.floor(ease(clamp((hero.elapsed + dt) / hero.dur, 0, 1)) * K) + 1);
      const ready = Math.min(hero.jobs.fm.ready, hero.jobs.rf2.ready) - 1;
      if (ready >= needRow || ready >= K) hero.elapsed += dt; // hold the clock while the workers catch up
      hero.u = clamp(hero.elapsed / hero.dur, 0, 1);
      if (hero.u >= 1) hero.playing = false;
      hero.needsDraw = true;
    }
    if (hero.needsDraw && hero.visible) {
      const s = ease(hero.u);
      drawHeroPanel("fm", s); drawHeroPanel("rf2", s);
      $("hero-time").value = String(Math.round(s * 1000));
      $("hero-time-out").textContent = `t = ${(1 - s).toFixed(2)}`;
      $("hero-time").setAttribute("aria-valuetext", `t = ${(1 - s).toFixed(2)}`);
      hero.needsDraw = hero.playing || !(hero.jobs.fm?.done && hero.jobs.rf2?.done);
    }
    requestAnimationFrame(heroFrame);
  }
  function setupHero() {
    makeSwatches($("hero-data"));
    const rulerSvg = $("hero-steps");
    buildRuler(rulerSvg, STEP_CHOICES, () => state.steps, (K) => setState({ steps: K }));
    let rw = rulerSvg.getBoundingClientRect().width;
    new ResizeObserver(() => { const w = rulerSvg.getBoundingClientRect().width; if (Math.abs(w - rw) > 4) { rw = w; buildRuler(rulerSvg, STEP_CHOICES, () => state.steps, (K) => setState({ steps: K })); } }).observe(rulerSvg);
    $("hero-replay").addEventListener("click", () => { heroRun(true); hero.u = 0; hero.playing = true; hero.scrubbing = false; });
    const tIn = $("hero-time");
    tIn.addEventListener("input", () => {
      hero.playing = false; hero.scrubbing = true;
      const s = tIn.value / 1000; // s is the eased progress; invert ease numerically
      let lo = 0, hi = 1;
      for (let it = 0; it < 30; it++) { const mid = (lo + hi) / 2; if (ease(mid) < s) lo = mid; else hi = mid; }
      hero.u = lo; hero.elapsed = lo * hero.dur; hero.needsDraw = true;
    });
    tIn.addEventListener("change", () => { hero.scrubbing = false; });
    onState((p) => { if ("dataset" in p || "steps" in p) heroRun(true); });
    new IntersectionObserver((es) => { hero.visible = es[0].isIntersecting; if (hero.visible) hero.needsDraw = true; }, { rootMargin: "100px" }).observe($("fig-hero"));
    new ResizeObserver(() => { dataCache.clear(); hero.needsDraw = true; }).observe($("hero-fm"));
    heroRun(true);
    requestAnimationFrame(heroFrame);
  }

  // ---------------------------------------------------------------- the steps ruler
  function buildRuler(svg, values, get, set) {
    const W = Math.round(svg.getBoundingClientRect().width) || 300, H = 44, x0 = 12, x1 = W - 14, base = 15;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.innerHTML = "";
    const lmax = Math.log2(values[values.length - 1]);
    const X = (v) => x0 + ((x1 - x0) * Math.log2(v)) / lmax;
    el("line", { class: "base", x1: x0, x2: x1, y1: base, y2: base }, svg);
    for (let v = 1; v <= values[values.length - 1]; v *= 2)
      for (let k = 1; k < 2 && v * 2 <= values[values.length - 1]; k++) {
        for (let q = 1; q < 4; q++) { const vv = v * (1 + q / 4); el("line", { class: "minor", x1: X(vv), x2: X(vv), y1: base, y2: base + 4 }, svg); }
      }
    const labels = [];
    for (const v of values) {
      el("line", { class: "tick", x1: X(v), x2: X(v), y1: base, y2: base + 8 }, svg);
      const t = el("text", { x: X(v), y: base + 22 }, svg); t.textContent = v; labels.push(t);
    }
    const hand = el("path", { class: "hand", d: "M -6 -9 L 6 -9 L 0 0 Z" }, svg);
    const update = () => {
      const v = get();
      hand.setAttribute("transform", `translate(${X(v)},${base - 1})`);
      labels.forEach((t, i) => {
        const selected = values[i] === v;
        t.classList.toggle("on", selected);
        const regularTick = W >= 350 || Number.isInteger(Math.log2(values[i]));
        const labelGap = (String(values[i]).length + String(v).length) * 3.5 + 4;
        const hasRoom = Math.abs(X(values[i]) - X(v)) >= labelGap;
        t.style.display = selected || (regularTick && hasRoom) ? "" : "none";
      });
      svg.setAttribute("aria-valuenow", v); svg.setAttribute("aria-valuetext", `${v} step${v > 1 ? "s" : ""}`);
      svg.setAttribute("aria-valuemin", values[0]); svg.setAttribute("aria-valuemax", values[values.length - 1]);
    };
    const pick = (clientX) => {
      const r = svg.getBoundingClientRect(), x = ((clientX - r.left) / r.width) * W;
      let best = values[0], bd = Infinity;
      for (const v of values) { const d = Math.abs(X(v) - x); if (d < bd) { bd = d; best = v; } }
      if (best !== get()) set(best);
    };
    svg._update = update;
    svg._pick = pick;
    if (svg._wired) { update(); return; }
    svg._wired = true;
    let drag = false;
    svg.addEventListener("pointerdown", (e) => { drag = true; svg.setPointerCapture(e.pointerId); svg._pick(e.clientX); });
    svg.addEventListener("pointermove", (e) => { if (drag) svg._pick(e.clientX); });
    svg.addEventListener("lostpointercapture", () => { drag = false; });
    svg.addEventListener("keydown", (e) => {
      const i = values.indexOf(get());
      if (e.key === "ArrowRight" || e.key === "ArrowUp") { set(values[Math.min(values.length - 1, i + 1)]); e.preventDefault(); }
      if (e.key === "ArrowLeft" || e.key === "ArrowDown") { set(values[Math.max(0, i - 1)]); e.preventDefault(); }
      if (e.key === "Home") { set(values[0]); e.preventDefault(); }
      if (e.key === "End") { set(values[values.length - 1]); e.preventDefault(); }
    });
    onState(() => svg._update()); update();
  }

  // ================================================================= Figure 2: training pairs
  const pairs = { t: 0.6, playing: false, start: 0, needsDraw: true, visible: false };
  function drawPairs(which, cv) {
    const g = fitCanvas(cv), { ctx, dpr } = g, ds = DATA.datasets[state.dataset];
    drawGrid(g);
    const [E, X] = which === "ind" ? ds.pairs_independent : ds.pairs_reflow;
    const N = Math.min(400, E.length), t = pairs.t, col = which === "ind" ? COLOR.fm : COLOR.rf2;
    ctx.strokeStyle = col; ctx.globalAlpha = 0.17; ctx.lineWidth = dpr; ctx.beginPath();
    for (let i = 0; i < N; i++) { ctx.moveTo(g.sx(E[i][0]), g.sy(E[i][1])); ctx.lineTo(g.sx(X[i][0]), g.sy(X[i][1])); }
    ctx.stroke(); ctx.globalAlpha = 1;
    const r = 1.5 * dpr;
    ctx.fillStyle = INK.noise;
    for (let i = 0; i < N; i++) { ctx.beginPath(); ctx.arc(g.sx(E[i][0]), g.sy(E[i][1]), r * 0.8, 0, 6.2832); ctx.fill(); }
    ctx.fillStyle = INK.ink3;
    for (let i = 0; i < N; i++) { ctx.beginPath(); ctx.arc(g.sx(X[i][0]), g.sy(X[i][1]), r * 0.8, 0, 6.2832); ctx.fill(); }
    ctx.fillStyle = INK.ink;
    for (let i = 0; i < N; i++) {
      const x = (1 - t) * X[i][0] + t * E[i][0], y = (1 - t) * X[i][1] + t * E[i][1];
      ctx.beginPath(); ctx.arc(g.sx(x), g.sy(y), r * 1.25, 0, 6.2832); ctx.fill();
    }
  }
  function pairsReadouts() {
    const pm = M(state.dataset).pairs;
    const pct = (v) => (v === 0 ? "0%" : v < 1e-4 ? `${(100 * v).toFixed(4)}%` : v < 0.01 ? `${(100 * v).toFixed(3)}%` : `${(100 * v).toFixed(1)}%`);
    const line = (k) => `<span class="val">${pct(pm[k].conflicts)}</span> of line pairs conflict. ` +
      `${pct(pm[k].crossing_fraction)} cross somewhere in the plane.`;
    $("pairs-read-ind").innerHTML = line("independent");
    $("pairs-read-rf").innerHTML = line("reflow");
  }
  function pairsFrame(now) {
    if (pairs.playing) {
      const u = clamp((now - pairs.start) / 4200, 0, 1);
      pairs.t = 1 - ease(u);
      if (u >= 1) { pairs.playing = false; $("pairs-play").textContent = "Play"; }
      pairs.needsDraw = true;
    }
    if (pairs.needsDraw && pairs.visible) {
      drawPairs("ind", $("pairs-ind")); drawPairs("rf", $("pairs-rf"));
      $("pairs-time").value = String(Math.round(pairs.t * 1000));
      $("pairs-time-out").textContent = `t = ${pairs.t.toFixed(2)}`;
      pairs.needsDraw = pairs.playing;
    }
    requestAnimationFrame(pairsFrame);
  }
  function setupPairs() {
    makeSwatches($("pairs-data"));
    $("pairs-play").addEventListener("click", () => {
      if (pairs.playing) { pairs.playing = false; $("pairs-play").textContent = "Play"; return; }
      pairs.start = performance.now(); pairs.playing = true; $("pairs-play").textContent = "Pause";
      if (reduceMotion) { pairs.playing = false; pairs.t = 0; pairs.needsDraw = true; $("pairs-play").textContent = "Play"; }
    });
    $("pairs-time").addEventListener("input", (e) => { pairs.playing = false; $("pairs-play").textContent = "Play"; pairs.t = e.target.value / 1000; pairs.needsDraw = true; });
    onState((p) => { if ("dataset" in p) { pairsReadouts(); pairs.needsDraw = true; } });
    new IntersectionObserver((es) => { pairs.visible = es[0].isIntersecting; pairs.needsDraw = true; }, { rootMargin: "100px" }).observe($("fig-pairs"));
    new ResizeObserver(() => { pairs.needsDraw = true; }).observe($("pairs-ind"));
    pairsReadouts();
    requestAnimationFrame(pairsFrame);
  }

  // ================================================================= Figure 3: the exact field probe
  const gmm = new FlowEngine.ExactGMM(DATA.gmm.eight);
  const probe = { z: [0.55, -0.75], t: 1, playing: false, needsDraw: true, drag: false, visible: false };
  function exactPath(z0, t0, tEnd, steps) {
    const pts = [[z0[0], z0[1], t0]], z = new Float32Array([z0[0], z0[1]]), v = new Float32Array(2), h = (t0 - tEnd) / steps;
    for (let i = 0; i < steps; i++) {
      const t = t0 - i * h; gmm.velocity(z, 1, t, v);
      z[0] -= h * v[0]; z[1] -= h * v[1]; pts.push([z[0], z[1], t - h]);
    }
    return pts;
  }
  function drawProbe() {
    const cv = $("probe"), g = fitCanvas(cv), { ctx, dpr } = g;
    drawGrid(g);
    const t = probe.t, s2 = gmm.s2, sig = Math.sqrt((1 - t) ** 2 * s2 + t * t);
    // the data blurred to time t: each component is N((1-t) mu_k, sig^2 I)
    ctx.globalAlpha = 0.2;
    for (const mu of gmm.mu) {
      const cx = g.sx((1 - t) * mu[0]), cy = g.sy((1 - t) * mu[1]), rr = 2 * sig * g.px;
      const grd = ctx.createRadialGradient(cx, cy, 0, cx, cy, rr);
      grd.addColorStop(0, INK.ink3); grd.addColorStop(1, "transparent");
      ctx.fillStyle = grd; ctx.beginPath(); ctx.arc(cx, cy, rr, 0, 6.2832); ctx.fill();
    }
    ctx.globalAlpha = 1;
    const [zx, zy] = probe.z, post = gmm.posterior(zx, zy, t), tt = post.t;
    // training lines through z, one per component, weighted by posterior
    for (let k = 0; k < gmm.K; k++) {
      const [xk, yk] = post.ex[k], ex = (zx - (1 - tt) * xk) / tt, ey = (zy - (1 - tt) * yk) / tt;
      ctx.strokeStyle = INK.ink2; ctx.globalAlpha = 0.06 + 0.8 * post.r[k]; ctx.lineWidth = (0.8 + 1.4 * post.r[k]) * dpr;
      ctx.beginPath(); ctx.moveTo(g.sx(xk), g.sy(yk)); ctx.lineTo(g.sx(ex), g.sy(ey)); ctx.stroke();
      ctx.fillStyle = INK.ink2; ctx.beginPath(); ctx.arc(g.sx(xk), g.sy(yk), (1.5 + 4 * post.r[k]) * dpr, 0, 6.2832); ctx.fill();
    }
    ctx.globalAlpha = 1;
    // exact path through z, backwards to t = 0 (strong) and forwards to t = 1 (faint)
    const down = exactPath(probe.z, t, 0, 400), up = t < 1 ? exactPath(probe.z, t, 1, 400) : [];
    ctx.strokeStyle = COLOR.fm; ctx.lineWidth = 1.2 * dpr; ctx.globalAlpha = 0.45; ctx.beginPath();
    up.forEach(([x, y], i) => (i ? ctx.lineTo(g.sx(x), g.sy(y)) : ctx.moveTo(g.sx(x), g.sy(y)))); ctx.stroke();
    ctx.globalAlpha = 1; ctx.lineWidth = 2.2 * dpr; ctx.beginPath();
    down.forEach(([x, y], i) => (i ? ctx.lineTo(g.sx(x), g.sy(y)) : ctx.moveTo(g.sx(x), g.sy(y)))); ctx.stroke();
    const end = down[down.length - 1];
    ctx.fillStyle = COLOR.fm; ctx.beginPath(); ctx.arc(g.sx(end[0]), g.sy(end[1]), 4 * dpr, 0, 6.2832); ctx.fill();
    // one Euler step lands on the posterior mean
    let mx = 0, my = 0;
    for (let k = 0; k < gmm.K; k++) { mx += post.r[k] * post.ex[k][0]; my += post.r[k] * post.ex[k][1]; }
    ctx.strokeStyle = INK.ink; ctx.lineWidth = 1.5 * dpr; ctx.setLineDash([5 * dpr, 4 * dpr]);
    ctx.beginPath(); ctx.moveTo(g.sx(zx), g.sy(zy)); ctx.lineTo(g.sx(mx), g.sy(my)); ctx.stroke(); ctx.setLineDash([]);
    const X = g.sx(mx), Y = g.sy(my), a = 5 * dpr;
    ctx.lineWidth = 2 * dpr; ctx.beginPath(); ctx.moveTo(X - a, Y - a); ctx.lineTo(X + a, Y + a); ctx.moveTo(X + a, Y - a); ctx.lineTo(X - a, Y + a); ctx.stroke();
    // the probe handle
    ctx.fillStyle = INK.surface; ctx.strokeStyle = INK.ink; ctx.lineWidth = 2 * dpr;
    ctx.beginPath(); ctx.arc(g.sx(zx), g.sy(zy), 7 * dpr, 0, 6.2832); ctx.fill(); ctx.stroke();
    // side panel
    let H = 0; for (const r of post.r) if (r > 1e-12) H -= r * Math.log(r);
    $("probe-eff").textContent = `${Math.exp(H).toFixed(1)} of 8 clusters`;
    const bars = $("probe-weights").children;
    for (let k = 0; k < gmm.K; k++) bars[k].style.height = `${Math.max(2, 100 * post.r[k])}%`;
    const miss = Math.hypot(end[0] - mx, end[1] - my);
    $("probe-time").value = String(Math.round(t * 1000));
    $("probe-time-out").textContent = `t = ${t.toFixed(2)}`;
    $("probe-text").innerHTML = t === 1
      ? `At <i>t</i> = 1, all eight clusters are equally likely. One Euler step lands at the center of the ring. Following the field to <i>t</i> = 0 ends <span class="num">${miss.toFixed(2)}</span> units from the center.`
      : `One Euler step lands at the conditional mean (${mx.toFixed(2)}, ${my.toFixed(2)}). Following the field ends at (${end[0].toFixed(2)}, ${end[1].toFixed(2)}), <span class="num">${miss.toFixed(2)}</span> units away.`;
  }
  function probeFrame() {
    if (probe.playing) {
      const dtT = 0.006; // advance along the exact path
      if (probe.t <= 0.021) { probe.playing = false; $("probe-play").textContent = "Follow the exact path"; }
      else {
        const z = new Float32Array(probe.z), v = new Float32Array(2), h = Math.min(dtT, probe.t - 0.02), sub = 6;
        for (let i = 0; i < sub; i++) { gmm.velocity(z, 1, probe.t - (i * h) / sub, v); z[0] -= (h / sub) * v[0]; z[1] -= (h / sub) * v[1]; }
        probe.z = [z[0], z[1]]; probe.t -= h;
      }
      probe.needsDraw = true;
    }
    if (probe.needsDraw && probe.visible) { drawProbe(); probe.needsDraw = probe.playing; }
    requestAnimationFrame(probeFrame);
  }
  function setupProbe() {
    const wb = $("probe-weights"); for (let k = 0; k < 8; k++) wb.appendChild(document.createElement("span"));
    const cv = $("probe");
    const toWorld = (e) => { const r = cv.getBoundingClientRect(); return [((e.clientX - r.left) / r.width) * 2 * R - R, R - ((e.clientY - r.top) / r.height) * 2 * R]; };
    cv.addEventListener("pointerdown", (e) => { probe.drag = true; probe.playing = false; $("probe-play").textContent = "Follow the exact path"; cv.setPointerCapture(e.pointerId); probe.z = toWorld(e).map((v) => clamp(v, -R, R)); probe.needsDraw = true; });
    cv.addEventListener("pointermove", (e) => { if (probe.drag) { probe.z = toWorld(e).map((v) => clamp(v, -R, R)); probe.needsDraw = true; } });
    cv.addEventListener("lostpointercapture", () => { probe.drag = false; });
    cv.tabIndex = 0;
    cv.addEventListener("keydown", (e) => {
      const d = 0.1, k = { ArrowLeft: [-d, 0], ArrowRight: [d, 0], ArrowUp: [0, d], ArrowDown: [0, -d] }[e.key];
      if (k) { probe.z = [clamp(probe.z[0] + k[0], -R, R), clamp(probe.z[1] + k[1], -R, R)]; probe.needsDraw = true; e.preventDefault(); }
    });
    $("probe-time").addEventListener("input", (e) => { probe.playing = false; $("probe-play").textContent = "Follow the exact path"; probe.t = e.target.value / 1000; probe.needsDraw = true; });
    $("probe-play").addEventListener("click", () => {
      if (probe.playing) { probe.playing = false; $("probe-play").textContent = "Follow the exact path"; return; }
      if (probe.t <= 0.021) { probe.t = 1; probe.z = [0.55, -0.75]; }
      probe.playing = !reduceMotion; $("probe-play").textContent = "Pause"; probe.needsDraw = true;
      if (reduceMotion) { const p = exactPath(probe.z, probe.t, 0.02, 300).pop(); probe.z = [p[0], p[1]]; probe.t = 0.02; $("probe-play").textContent = "Follow the exact path"; }
    });
    $("probe-reset").addEventListener("click", () => { probe.playing = false; $("probe-play").textContent = "Follow the exact path"; probe.t = 1; probe.z = [0.55, -0.75]; probe.needsDraw = true; });
    new IntersectionObserver((es) => { probe.visible = es[0].isIntersecting; probe.needsDraw = true; }, { rootMargin: "100px" }).observe($("fig-probe"));
    new ResizeObserver(() => { probe.needsDraw = true; }).observe(cv);
    requestAnimationFrame(probeFrame);
  }

  // ================================================================= charts (Figures 4 and 5)
  const seriesDash = { fm: "none", rf2: "10 4", rf3: "0.3 4", ot: "7 4 0.3 4", exact: "3 4" };
  function seriesKey(k) {
    return `<svg class="series-key" width="30" height="10" viewBox="0 0 30 10" aria-hidden="true" focusable="false"><path d="M1 5h28" fill="none" stroke="${COLOR[k]}" stroke-width="2.5" stroke-linecap="round" stroke-dasharray="${seriesDash[k]}"/></svg>`;
  }
  function legend(container, keys, hidden, onToggle, reference) {
    const signature = keys.join(" ");
    if (container.dataset.keys !== signature) {
      container.replaceChildren();
      container.dataset.keys = signature;
      for (const k of keys) {
        const b = document.createElement("button");
        b.type = "button";
        b.dataset.model = k;
        b.innerHTML = `${seriesKey(k)}${NAME[k]}`;
        b.onclick = () => { if (hidden.has(k)) hidden.delete(k); else hidden.add(k); onToggle(); };
        container.appendChild(b);
      }
      const note = document.createElement("span");
      note.className = "chart-reference";
      container.appendChild(note);
    }
    for (const b of container.querySelectorAll("button")) b.setAttribute("aria-pressed", String(!hidden.has(b.dataset.model)));
    const note = container.lastElementChild;
    note.hidden = !reference;
    note.textContent = reference || "";
  }

  // Use the actual sampled budgets or logged updates for both pointer and keyboard inspection.
  function inspectChart(svg, { values, X, left, right, top, bottom, tip, read, select }) {
    const cross = el("line", { class: "cross", y1: top, y2: bottom, opacity: 0 }, svg);
    const hit = el("rect", { x: left, y: top, width: right - left, height: bottom - top, fill: "transparent" }, svg);
    svg.setAttribute("tabindex", "0");
    svg.setAttribute("role", "slider");
    svg.setAttribute("aria-valuemin", values[0]);
    svg.setAttribute("aria-valuemax", values.at(-1));
    svg.setAttribute("aria-description", "Use the arrow keys to inspect values." + (select ? " Press Enter to use this step count in Figure 1." : ""));
    tip.setAttribute("aria-hidden", "true");
    let index = 0;

    function display(i, visible = true) {
      index = clamp(i, 0, values.length - 1);
      const value = values[index], details = read(value, index);
      svg.setAttribute("aria-valuenow", value);
      svg.setAttribute("aria-valuetext", [details.title, ...details.rows.map((row) => `${row.name} ${row.value}`)].join(", "));
      tip.style.opacity = visible ? "1" : "0";
      cross.setAttribute("opacity", visible ? 1 : 0);
      if (!visible) return;
      tip.innerHTML = `<b>${details.title}</b>` + details.rows.map((row) =>
        `<div class="r"><span>${row.key ? seriesKey(row.key) : ""}${row.name}</span><span>${row.value}</span></div>`).join("");
      const position = X(value);
      cross.setAttribute("x1", position); cross.setAttribute("x2", position);
      const width = svg.getBoundingClientRect().width;
      const px = position * width / svg.viewBox.baseVal.width;
      tip.style.left = `${Math.max(0, Math.min(px + 12, width - tip.offsetWidth))}px`;
    }
    function nearest(clientX) {
      const r = svg.getBoundingClientRect(), pos = (clientX - r.left) * svg.viewBox.baseVal.width / r.width;
      return values.reduce((best, value, i) => Math.abs(X(value) - pos) < Math.abs(X(values[best]) - pos) ? i : best, 0);
    }
    const hide = () => { tip.style.opacity = "0"; cross.setAttribute("opacity", 0); };
    hit.onpointermove = (e) => display(nearest(e.clientX));
    hit.onpointerleave = hide;
    if (select) hit.style.cursor = "pointer";
    hit.onclick = (e) => { display(nearest(e.clientX)); if (select) select(index); };
    svg.onfocus = () => display(index);
    svg.onblur = hide;
    svg.onkeydown = (e) => {
      switch (e.key) {
        case "ArrowLeft": case "ArrowDown": display(index - 1); break;
        case "ArrowRight": case "ArrowUp": display(index + 1); break;
        case "Home": display(0); break;
        case "End": display(values.length - 1); break;
        case "Escape": hide(); break;
        case "Enter": case " ": if (!select) return; select(index); break;
        default: return;
      }
      e.preventDefault();
    };
    display(0, document.activeElement === svg);
  }
  function logTicks(lo, hi) {
    const out = [];
    for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++)
      for (const m of [1, 2, 5]) { const v = m * Math.pow(10, e); if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v); }
    return out;
  }
  const tickLabel = (v) => (v >= 1 ? String(+v.toFixed(0)) : String(+v.toPrecision(1)));

  // charts are drawn in CSS pixels, so text stays 12px at any width
  const chartWidth = (svg) => Math.max(260, Math.round(svg.parentElement.getBoundingClientRect().width) || 980);
  function redrawOnResize(svg, draw) {
    let w = chartWidth(svg);
    new ResizeObserver(() => { const nw = chartWidth(svg); if (Math.abs(nw - w) > 8) { w = nw; draw(); } }).observe(svg.parentElement);
  }

  // ---------- Figure 5: error vs evaluations
  const stepsHidden = new Set();
  function drawStepsChart() {
    const svg = $("steps-chart"), ds = state.dataset, solver = state.solver, met = M(ds);
    const W = chartWidth(svg), narrow = W < 640, H = narrow ? 330 : 400, ml = narrow ? 50 : 64, mr = narrow ? 14 : 28, mt = 18, mb = 52;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.innerHTML = "";
    const keys = [...MODELS, ...(met.models.exact ? ["exact"] : [])];
    legend($("steps-legend"), keys, stepsHidden, drawStepsChart, `Two real samples · ${fmt(met.floor)}`);
    const Ks = DATA.config[solver === "euler" ? "euler_k" : "heun_k"], mult = solver === "euler" ? 1 : 2;
    const xs = Ks.map((k) => k * mult);
    let lo = met.floor * 0.7, hi = 0;
    for (const k of keys) for (const K of Ks) { const v = met.models[k][solver][String(K)]; hi = Math.max(hi, v); lo = Math.min(lo, v * 0.85); }
    hi *= 1.25;
    const xmax = xs.at(-1), X = (v) => ml + ((W - ml - mr) * Math.log2(v)) / Math.log2(xmax);
    const Y = (v) => mt + ((H - mt - mb) * (Math.log10(hi) - Math.log10(v))) / (Math.log10(hi) - Math.log10(lo));
    const grid = el("g", { class: "grid" }, svg), axis = el("g", { class: "axis" }, svg);
    el("line", { class: "floorline", x1: ml, x2: W - mr, y1: Y(met.floor), y2: Y(met.floor) }, svg);
    for (const v of logTicks(lo, hi)) {
      el("line", { x1: ml, x2: W - mr, y1: Y(v), y2: Y(v) }, grid);
      const t = el("text", { x: ml - 8, y: Y(v) + 4, "text-anchor": "end" }, axis); t.textContent = tickLabel(v);
    }
    for (let v = 1; v <= xmax; v *= 2) {
      el("line", { x1: X(v), x2: X(v), y1: mt, y2: H - mb }, grid);
      if (!narrow || [1, 4, 16, 64, xmax].includes(v)) {
        const t = el("text", { x: X(v), y: H - mb + 18, "text-anchor": narrow && v === xmax ? "end" : "middle" }, axis); t.textContent = v;
      }
    }
    el("line", { x1: ml, x2: W - mr, y1: H - mb, y2: H - mb }, axis);
    const xt = el("text", { class: "title", x: (ml + W - mr) / 2, y: H - 10, "text-anchor": "middle" }, svg);
    xt.textContent = solver === "euler" ? "velocity evaluations (1 per Euler step)" : "velocity evaluations (2 per Heun step)";
    const yt = el("text", { class: "title", x: 14, y: (mt + H - mb) / 2, transform: `rotate(-90 14 ${(mt + H - mb) / 2})`, "text-anchor": "middle" }, svg);
    yt.textContent = "sample error (sliced Wasserstein)";
    for (const k of keys) {
      if (stepsHidden.has(k)) continue;
      const pts = Ks.map((K, i) => [X(xs[i]), Y(met.models[k][solver][String(K)])]);
      el("path", { class: "series", d: "M" + pts.map((q) => q.join(",")).join("L"), stroke: COLOR[k], "stroke-dasharray": seriesDash[k] }, svg);
      for (const [cx, cy] of pts) el("circle", { class: "dot", cx, cy, r: 4, fill: COLOR[k] }, svg);
    }
    inspectChart(svg, {
      values: xs, X, left: ml, right: W - mr, top: mt, bottom: H - mb, tip: $("steps-tip"),
      read: (value, i) => ({
        title: `${value} evaluation${value === 1 ? "" : "s"} · ${Ks[i]} ${solver === "heun" ? "Heun" : "Euler"} step${Ks[i] === 1 ? "" : "s"}`,
        rows: keys.filter((k) => !stepsHidden.has(k)).map((k) => ({
          key: k, name: NAME[k], value: fmt(met.models[k][solver][Ks[i]]),
        })),
      }),
      select: (i) => {
        setState({ steps: Ks[i] });
        flash(`Figure 1 now uses ${Ks[i]} Euler step${Ks[i] === 1 ? "" : "s"}.`);
      },
    });
    stepsTable(keys, Ks, xs, solver, met);
    geomTable();
  }
  let flashTimer = 0;
  function flash(msg) {
    let n = $("steps-flash");
    if (!n) { n = document.createElement("div"); n.id = "steps-flash"; n.className = "status"; n.setAttribute("role", "status"); $("steps-chart").parentElement.after(n); }
    n.textContent = msg; clearTimeout(flashTimer); flashTimer = setTimeout(() => (n.textContent = ""), 3500);
  }
  function stepsTable(keys, Ks, xs, solver, met) {
    const container = $("steps-table");
    container.setAttribute("role", "region");
    container.setAttribute("aria-label", "Sample errors by evaluation budget");
    container.tabIndex = 0;
    let h = `<table class="budget-table"><caption>${DATA.datasets[state.dataset].label} · ${solver === "heun" ? "Heun" : "Euler"} sampler</caption><thead><tr><th scope="col" class="row-label">Evaluations</th>${keys.map((k) => `<th scope="col">${NAME[k]}</th>`).join("")}</tr></thead><tbody>`;
    Ks.forEach((K, i) => { h += `<tr><th scope="row" class="row-label">${xs[i]}</th>${keys.map((k) => `<td>${fmt(met.models[k][solver][K])}</td>`).join("")}</tr>`; });
    container.innerHTML = h + "</tbody></table>";
  }
  function geomTable() {
    const ds = state.dataset, met = M(ds), keys = [...MODELS, ...(met.models.exact ? ["exact"] : [])];
    const evals = DATA.config.n_pairs * DATA.config.pair_rk4_steps * 4;
    const extra = { fm: "None", rf2: `${(evals / 1e6).toFixed(0)}M evaluations`, rf3: `${(2 * evals / 1e6).toFixed(0)}M evaluations`, ot: "Assignment per batch", exact: "—" };
    const container = $("geom-table");
    container.setAttribute("role", "region");
    container.setAttribute("aria-label", "Path geometry, sample error and training cost by model");
    container.tabIndex = 0;
    let h = `<table class="geometry-table"><caption>${DATA.datasets[ds].label} · Euler sampler</caption><colgroup span="1"></colgroup><colgroup span="2"></colgroup><colgroup span="3"></colgroup><colgroup span="2"></colgroup><thead><tr>
      <th scope="col" rowspan="2" class="row-label">Model</th>
      <th scope="colgroup" colspan="2">Path geometry</th><th scope="colgroup" colspan="3">Sample error</th><th scope="colgroup" colspan="2">Training cost</th>
      </tr><tr><th scope="col">Extra length</th><th scope="col">Straightness</th><th scope="col">1 step</th><th scope="col">4 steps</th><th scope="col">128 steps</th><th scope="col">This round</th><th scope="col" class="pair-cost">Pairing to date</th></tr></thead><tbody>`;
    for (const k of keys) {
      const m = met.models[k];
      const excess = 100 * m.excess_length;
      const length = excess > 0 && excess < 0.1 ? excess.toPrecision(1) : excess.toFixed(1);
      h += `<tr><th scope="row" class="row-label">${NAME[k]}</th>` +
        `<td>${length}%</td><td>${m.straightness.toFixed(4)}</td><td>${fmt(m.euler[1])}</td><td>${fmt(m.euler[4])}</td><td>${fmt(m.euler[128])}</td>` +
        `<td>${m.train_seconds == null ? "—" : `${m.train_seconds.toFixed(0)} s`}</td><td class="pair-cost">${extra[k]}</td></tr>`;
    }
    container.innerHTML = h + "</tbody></table>";
  }
  function setupSteps() {
    makeSwatches($("steps-data"));
    for (const b of $("steps-solver").children) b.addEventListener("click", () => {
      setState({ solver: b.dataset.v });
      for (const c of $("steps-solver").children) c.setAttribute("aria-pressed", String(c.dataset.v === state.solver));
    });
    onState((p) => { if ("dataset" in p || "solver" in p) drawStepsChart(); });
    drawStepsChart(); redrawOnResize($("steps-chart"), drawStepsChart);
  }

  // ---------- Figure 4: training loss
  const lossHidden = new Set();
  function drawLossChart() {
    const svg = $("loss-chart"), ds = state.dataset, logs = DATA.logs[ds], met = M(ds);
    const W = chartWidth(svg), narrow = W < 640, H = narrow ? 300 : 360, ml = narrow ? 50 : 64, mr = narrow ? 14 : 28, mt = 18, mb = 52;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.innerHTML = "";
    legend($("loss-legend"), MODELS, lossHidden, drawLossChart, met.irreducible_loss && `Estimated minimum · ${met.irreducible_loss.toFixed(2)}`);
    let lo = Infinity, hi = 0, smax = 0;
    for (const k of MODELS) { for (const v of logs[k].loss) { lo = Math.min(lo, v); hi = Math.max(hi, v); } smax = Math.max(smax, logs[k].step[logs[k].step.length - 1]); }
    if (met.irreducible_loss) hi = Math.max(hi, met.irreducible_loss);
    lo *= 0.7; hi *= 1.5;
    const X = (s) => ml + ((W - ml - mr) * s) / smax;
    const Y = (v) => mt + ((H - mt - mb) * (Math.log10(hi) - Math.log10(v))) / (Math.log10(hi) - Math.log10(lo));
    const grid = el("g", { class: "grid" }, svg), axis = el("g", { class: "axis" }, svg);
    const lt = logTicks(lo, hi), lead = (v) => Math.round(v / Math.pow(10, Math.floor(Math.log10(v) + 1e-9)));
    for (const v of lt.filter((v) => lt.length < 9 || lead(v) === 1)) {
      el("line", { x1: ml, x2: W - mr, y1: Y(v), y2: Y(v) }, grid);
      const t = el("text", { x: ml - 8, y: Y(v) + 4, "text-anchor": "end" }, axis); t.textContent = tickLabel(v);
    }
    for (let s = 0; s <= smax; s += narrow ? 2000 : 1000) {
      const anchor = narrow && s === smax ? "end" : "middle";
      const t = el("text", { x: X(s), y: H - mb + 18, "text-anchor": anchor }, axis); t.textContent = s.toLocaleString("en-US");
    }
    el("line", { x1: ml, x2: W - mr, y1: H - mb, y2: H - mb }, axis);
    const xt = el("text", { class: "title", x: (ml + W - mr) / 2, y: H - 10, "text-anchor": "middle" }, svg); xt.textContent = "training step";
    const yt = el("text", { class: "title", x: 14, y: (mt + H - mb) / 2, transform: `rotate(-90 14 ${(mt + H - mb) / 2})`, "text-anchor": "middle" }, svg);
    yt.textContent = "training loss (log scale)";
    if (met.irreducible_loss) {
      const y = Y(met.irreducible_loss);
      el("line", { x1: ml, x2: W - mr, y1: y, y2: y, stroke: INK.ink, "stroke-width": 1.3, "stroke-dasharray": "6 5" }, svg);
    }
    for (const k of MODELS) {
      if (lossHidden.has(k)) continue;
      const L = logs[k], d = L.step.map((s, i) => `${i ? "L" : "M"}${X(s).toFixed(1)},${Y(L.loss[i]).toFixed(1)}`).join("");
      el("path", { class: "series", d, stroke: COLOR[k], "stroke-dasharray": seriesDash[k] }, svg);
      const last = L.loss.length - 1;
      el("circle", { class: "dot", cx: X(L.step[last]), cy: Y(L.loss[last]), r: 4, fill: COLOR[k] }, svg);
    }
    const updates = [...new Set(MODELS.flatMap((k) => logs[k].step))].sort((a, b) => a - b);
    inspectChart(svg, {
      values: updates, X, left: ml, right: W - mr, top: mt, bottom: H - mb, tip: $("loss-tip"),
      read: (step) => ({
        title: `Training update ${step.toLocaleString("en-US")}`,
        rows: MODELS.filter((k) => !lossHidden.has(k)).map((k) => {
          const log = logs[k], j = log.step.indexOf(step);
          const loss = log.loss[j];
          const value = j < 0 ? (step > log.step.at(-1) ? "ended" : "—") : Number(loss.toPrecision(3)).toString();
          return { key: k, name: NAME[k], value };
        }),
      }),
    });
  }
  function setupLoss() {
    makeSwatches($("loss-data"));
    onState((p) => { if ("dataset" in p) drawLossChart(); });
    drawLossChart(); redrawOnResize($("loss-chart"), drawLossChart);
  }


  // ================================================================= Figure 6: draw your own data
  const DRAW_WORKER = `
    self.onmessage = (e) => {
      const run = FlowEngine.createDrawRun(e.data.points, e.data.opts);
      let st;
      do { st = run.tick(150); self.postMessage(st); } while (!st.done);
    };`;
  const drawS = { points: [], fm: null, rf: null, K: 1, running: false, noise: null, cache: {} };
  const DRAW_OPTS = { fmSteps: 3200, rfSteps: 1800, width: 64, batch: 128, seed: 3 };
  function smileyPoints() {
    const r = FlowEngine.mulberry32(11), pts = [];
    const g = () => Math.sqrt(-2 * Math.log(Math.max(r(), 1e-12))) * Math.cos(2 * Math.PI * r());
    for (let i = 0; i < 700; i++) { const a = 2 * Math.PI * r(); pts.push(2.2 * Math.cos(a) + 0.05 * g(), 2.2 * Math.sin(a) + 0.05 * g()); }
    for (const cx of [-0.8, 0.8]) for (let i = 0; i < 160; i++) pts.push(cx + 0.13 * g(), 0.75 + 0.2 * g());
    for (let i = 0; i < 380; i++) { const a = Math.PI * (1.15 + 0.7 * r()); pts.push(1.3 * Math.cos(a) + 0.05 * g(), 0.05 + 1.3 * Math.sin(a) + 0.05 * g()); }
    return pts;
  }
  function drawInput() {
    const g = fitCanvas($("draw-in")), { ctx, dpr } = g;
    drawGrid(g);
    const spr = dotSprite(INK.ink2, 2.4 * dpr), hd = spr.width / 2, P = drawS.points;
    for (let i = 0; i < P.length; i += 2) ctx.drawImage(spr, g.sx(P[i]) - hd, g.sy(P[i + 1]) - hd);
    const n = P.length / 2;
    $("draw-read-in").innerHTML = n ? `<span class="val">${n.toLocaleString("en-US")}</span> points. ` +
      (drawS.running ? "Training on this drawing." : n < 20 ? "Add at least 20 points to train." : "Drag to add points.") : "Drag to draw at least 20 points.";
    $("draw-train").disabled = drawS.running || n < 20;
    $("draw-clear").disabled = $("draw-smile").disabled = drawS.running;
    $("draw-in").setAttribute("aria-disabled", String(drawS.running));
  }
  function sampleDataPoints(n, seed) {
    const r = FlowEngine.mulberry32(seed), P = drawS.points, N = P.length / 2, out = new Float32Array(2 * n);
    const g = () => Math.sqrt(-2 * Math.log(Math.max(r(), 1e-12))) * Math.cos(2 * Math.PI * r());
    for (let i = 0; i < n; i++) { const j = Math.floor(r() * N); out[2 * i] = P[2 * j] + 0.06 * g(); out[2 * i + 1] = P[2 * j + 1] + 0.06 * g(); }
    return out;
  }
  function drawResult(which) {
    const model = drawS[which], cv = $(`draw-${which}`), g = fitCanvas(cv), { ctx, dpr } = g;
    drawGrid(g);
    const P = drawS.points, dspr = dotSprite(INK.data, 2.2 * dpr), dh = dspr.width / 2;
    for (let i = 0; i < P.length; i += 2) ctx.drawImage(dspr, g.sx(P[i]) - dh, g.sy(P[i + 1]) - dh);
    if (!model) return;
    const K = drawS.K, n = 700, key = `${which}|${K}`;
    let path = drawS.cache[key];
    if (!path) { path = FlowEngine.eulerPath(model, drawS.noise, n, K); drawS.cache[key] = path; }
    const col = which === "fm" ? COLOR.fm : COLOR.rf2, N2 = 2 * n;
    ctx.strokeStyle = col; ctx.globalAlpha = 0.16; ctx.lineWidth = dpr; ctx.beginPath();
    for (let p = 0; p < n; p += 3) {
      ctx.moveTo(g.sx(path[2 * p]), g.sy(path[2 * p + 1]));
      for (let k = 1; k <= K; k++) ctx.lineTo(g.sx(path[k * N2 + 2 * p]), g.sy(path[k * N2 + 2 * p + 1]));
    }
    ctx.stroke(); ctx.globalAlpha = 1;
    const spr = dotSprite(col, 2.9 * dpr), hd = spr.width / 2, end = path.subarray(K * N2);
    for (let p = 0; p < n; p++) ctx.drawImage(spr, g.sx(end[2 * p]) - hd, g.sy(end[2 * p + 1]) - hd);
    const err = FlowEngine.slicedW1(end, sampleDataPoints(n, 21), n), floor = FlowEngine.slicedW1(sampleDataPoints(n, 22), sampleDataPoints(n, 23), n);
    $(`draw-read-${which}`).innerHTML = `Sample error <span class="val">${fmt(err)}</span> after ${K} step${K > 1 ? "s" : ""}. Real vs. real: ${fmt(floor)}.`;
  }
  function redrawResults() { drawResult("fm"); drawResult("rf"); }
  function trainerFromWeights(w) { const tr = new FlowEngine.Trainer({ width: DRAW_OPTS.width }); tr.importArrays(w); return tr.toMLP(); }
  function onProgress(st) {
    const label = { fm: "Training flow matching", pairs: "Building reflow pairs from its outputs", rf: "Training the reflowed model", done: "Done" }[st.phase];
    const frac = st.phase === "fm" ? 0.62 * (st.step / st.total) : st.phase === "pairs" ? 0.62 : st.phase === "rf" ? 0.66 + 0.34 * (st.step / st.total) : 1;
    $("draw-bar").style.width = `${(100 * frac).toFixed(1)}%`;
    $("draw-status").textContent = st.done ? "Done. Change the number of steps to compare." :
      `${label}${st.phase === "fm" || st.phase === "rf" ? `, step ${st.step.toLocaleString("en-US")} of ${st.total.toLocaleString("en-US")}, loss ${st.loss.toFixed(3)}` : ""}`;
    if (st.fmWeights) { drawS.fm = trainerFromWeights(st.fmWeights); drawS.cache = {}; drawResult("fm"); }
    if (st.rfWeights) { drawS.rf = trainerFromWeights(st.rfWeights); drawS.cache = {}; drawResult("rf"); }
    if (st.done) { drawS.running = false; drawInput(); $("draw-train").textContent = "Train again"; }
  }
  function startTraining() {
    if (drawS.running || drawS.points.length < 40) return;
    drawS.running = true; drawS.fm = drawS.rf = null; drawS.cache = {};
    drawInput(); redrawResults();
    $("draw-bar").style.width = "0%"; $("draw-status").textContent = "Training flow matching…";
    $("draw-read-fm").textContent = "Training…"; $("draw-read-rf").textContent = "Waiting for flow matching…";
    const pts = Float32Array.from(drawS.points);
    try {
      const src = $("engine-src").textContent + "\n" + DRAW_WORKER;
      const url = URL.createObjectURL(new Blob([src], { type: "text/javascript" }));
      let w;
      try { w = new Worker(url); } finally { URL.revokeObjectURL(url); }
      const fallback = () => {
        clearTimeout(timer);
        w.onmessage = w.onerror = null;
        w.terminate();
        runDrawOnMain(pts);
      };
      const timer = setTimeout(fallback, 3000);
      w.onerror = (e) => { e.preventDefault(); fallback(); };
      w.onmessage = (e) => { clearTimeout(timer); onProgress(e.data); if (e.data.done) w.terminate(); };
      w.postMessage({ points: pts, opts: DRAW_OPTS });
    } catch (err) { runDrawOnMain(pts); }
  }
  function runDrawOnMain(pts) {
    const run = FlowEngine.createDrawRun(pts, DRAW_OPTS);
    const tick = () => { const st = run.tick(14); onProgress(st); if (!st.done) requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
  }
  function setupDraw() {
    drawS.points = smileyPoints(); drawS.noise = FlowEngine.gaussianNoise(700, 5);
    const cv = $("draw-in");
    const clearFit = () => {
      drawS.fm = drawS.rf = null; drawS.cache = {};
      $("draw-read-fm").textContent = $("draw-read-rf").textContent = "Not trained yet.";
      $("draw-train").textContent = "Train"; $("draw-bar").style.width = "0%";
      $("draw-status").textContent = drawS.points.length >= 40 ? "Ready to train on your data." : "Draw at least 20 points or choose Smiley.";
    };
    const add = (e) => {
      const r = cv.getBoundingClientRect(), x = ((e.clientX - r.left) / r.width) * 2 * R - R, y = R - ((e.clientY - r.top) / r.height) * 2 * R;
      for (let i = 0; i < 4; i++) {
        const a = Math.random() * 2 * Math.PI, d = 0.12 * Math.sqrt(Math.random());
        drawS.points.push(clamp(x + d * Math.cos(a), -3, 3), clamp(y + d * Math.sin(a), -3, 3));
      }
      clearFit();
      drawInput();
    };
    let down = false;
    cv.addEventListener("pointerdown", (e) => { if (drawS.running) return; down = true; cv.setPointerCapture(e.pointerId); add(e); redrawResults(); });
    cv.addEventListener("pointermove", (e) => { if (down && !drawS.running) add(e); });
    cv.addEventListener("lostpointercapture", () => { down = false; redrawResults(); });
    $("draw-clear").addEventListener("click", () => { drawS.points = []; clearFit(); drawInput(); redrawResults(); });
    $("draw-smile").addEventListener("click", () => { drawS.points = smileyPoints(); clearFit(); drawInput(); redrawResults(); });
    $("draw-train").addEventListener("click", startTraining);
    for (const b of $("draw-steps").children) b.addEventListener("click", () => {
      drawS.K = +b.dataset.v;
      for (const c of $("draw-steps").children) c.setAttribute("aria-pressed", String(c === b));
      redrawResults();
    });
    const observer = new ResizeObserver(() => { drawInput(); redrawResults(); });
    for (const canvas of [cv, $("draw-fm"), $("draw-rf")]) observer.observe(canvas);
    drawInput(); redrawResults();
  }

  function setupContents() {
    const contents = $("contents");
    const desktop = matchMedia("(min-width: 1180px)");
    const links = [...contents.querySelectorAll("nav a[href^='#']")];
    const targets = links.map((link) => $(link.hash.slice(1)));
    let current = links.findIndex((link) => link.hasAttribute("aria-current"));
    let frame = 0;

    function update() {
      frame = 0;
      const readingLine = Math.min(120, innerHeight * 0.2);
      let index = 0;
      for (let i = 1; i < targets.length; i++) {
        if (targets[i].getBoundingClientRect().top > readingLine) break;
        index = i;
      }
      if (scrollY + innerHeight >= document.documentElement.scrollHeight - 2) index = links.length - 1;
      if (index === current) return;
      if (current >= 0) links[current].removeAttribute("aria-current");
      links[index].setAttribute("aria-current", "location");
      current = index;
    }
    function scheduleUpdate() {
      if (!frame) frame = requestAnimationFrame(update);
    }
    function setLayout() {
      contents.open = desktop.matches;
      scheduleUpdate();
    }
    contents.querySelector("nav").addEventListener("click", (e) => {
      if (!desktop.matches && e.target.closest("a")) contents.open = false;
    });
    desktop.addEventListener("change", setLayout);
    window.addEventListener("scroll", scheduleUpdate, { passive: true });
    window.addEventListener("resize", scheduleUpdate);
    new ResizeObserver(scheduleUpdate).observe(document.body);
    setLayout();
  }

  // ---------------------------------------------------------------- boot
  setupHero();
  setupPairs();
  setupProbe();
  setupLoss();
  setupSteps();
  setupDraw();
  setupContents();
})();
