// Build the single self-contained HTML page: node web/build.mjs  (run from the repository root or web/)
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import katex from "katex";

const WEB = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(WEB, "..");
const read = (p) => fs.readFileSync(path.resolve(ROOT, p), "utf8");
const json = (p) => JSON.parse(read(p));

// ---------- data ----------
const meta = json("web/data/meta.json");
const config = json("results/config.json");
const order = meta.order.filter((d) => fs.existsSync(path.resolve(ROOT, `results/${d}.json`)));
const metrics = {}, datasets = {}, logs = {};
for (const d of order) {
  metrics[d] = json(`results/${d}.json`);
  datasets[d] = json(`web/data/${d}.json`);
  logs[d] = {};
  for (const m of ["fm", "rf2", "rf3", "ot"]) {
    const L = json(`results/logs/${d}_${m}.json`);
    logs[d][m] = { step: L.step, loss: L.loss.map((v) => +v.toPrecision(4)) };
  }
}
const derived = { pair_evals_each: config.pair_rk4_steps * 4, pair_evals_total_m: (config.n_pairs * config.pair_rk4_steps * 4) / 1e6 };
for (const d of order) {
  const m = metrics[d].models, target = m.rf2.euler["1"];
  const match = config.euler_k.find((k) => m.fm.euler[String(k)] <= target);
  derived[d] = {
    fm_steps_to_match: match ?? null,
    onestep_ratio: m.fm.euler["1"] / m.rf2.euler["1"],
    reflow_one_in: metrics[d].pairs.reflow.conflicts > 0 ? Math.round(1 / metrics[d].pairs.reflow.conflicts / 1000) * 1000 : null,
  };
}
for (const d of order) {
  derived[d].ot_slowdown = metrics[d].models.ot.train_seconds / metrics[d].models.fm.train_seconds;
  derived[d].heun_ratio = metrics[d].models.fm.heun["1"] / metrics[d].models.rf2.euler["1"];
}
const fmx = order.map((d) => metrics[d].models.fm.excess_length), rfx = order.map((d) => metrics[d].models.rf2.excess_length);
derived.max_excess = Math.max(...fmx);
derived.max_rf2_excess = Math.max(...rfx);
const others = order.filter((d) => d !== "eight").map((d) => derived[d].onestep_ratio);
derived.min_ratio = Math.min(...others); derived.max_ratio = Math.max(...others);
const ctx = { ...metrics, config, derived };

// ---------- template ----------
function lookup(key) {
  let v = ctx;
  for (const part of key.split(".")) {
    if (v == null || !(part in v)) throw new Error(`missing template value: ${key}`);
    v = v[part];
  }
  return v;
}
function format(v, f) {
  if (v == null) throw new Error(`null value for format ${f}`);
  if (/^f\d$/.test(f)) return v.toFixed(+f[1]);
  if (/^pct\d$/.test(f)) return `${(100 * v).toFixed(+f[3])}%`;
  if (f === "x0") return `${Math.round(v)} times`;
  if (f === "int") return Math.round(v).toLocaleString("en-US");
  if (f === "x0") return `${Math.round(v)} times`;
  throw new Error(`unknown format ${f}`);
}
let html = read("web/src/index.html");
html = html.replace(/\{\{([\w.]+):(\w+)\}\}/g, (_, key, f) => format(lookup(key), f));
if (/\{\{/.test(html)) throw new Error("unfilled template value");

// ---------- math ----------
const kopts = { throwOnError: true, strict: "ignore", output: "html" };
html = html.replace(/\$\$([\s\S]+?)\$\$/g, (_, tex) => katex.renderToString(tex, { ...kopts, displayMode: true }));
html = html.replace(/\$([^$\n]+?)\$/g, (_, tex) => katex.renderToString(tex, kopts));

// ---------- fonts ----------
const b64 = (p) => fs.readFileSync(path.resolve(WEB, p)).toString("base64");
const charis = [["400", "normal"], ["400", "italic"], ["700", "normal"], ["700", "italic"]].map(([w, s]) =>
  `@font-face{font-family:"Charis SIL";font-style:${s};font-weight:${w};font-display:swap;src:url(data:font/woff2;base64,${b64(`node_modules/@fontsource/charis-sil/files/charis-sil-latin-${w}-${s}.woff2`)}) format("woff2")}`).join("\n");
const keep = new Set(["Main-Regular", "Main-Italic", "Main-Bold", "Math-Italic", "AMS-Regular", "Caligraphic-Regular", "Size1-Regular", "Size2-Regular", "Size3-Regular", "Size4-Regular"]);
let kcss = fs.readFileSync(path.resolve(WEB, "node_modules/katex/dist/katex.min.css"), "utf8");
kcss = kcss.replace(/@font-face\{[^}]*\}/g, (rule) => {
  const m = rule.match(/url\(fonts\/KaTeX_([\w-]+)\.woff2\)/);
  if (!m || !keep.has(m[1])) return "";
  const data = b64(`node_modules/katex/dist/fonts/KaTeX_${m[1]}.woff2`);
  return rule.replace(/src:[^;}]*/, `src:url(data:font/woff2;base64,${data}) format("woff2")`);
});

// ---------- assemble ----------
const DATA = { order, datasets, metrics, logs, config, gmm: meta.gmm };
const dataStr = JSON.stringify(DATA).replace(/<\//g, "<\\/");
const engine = read("web/src/engine.js");
const app = read("web/src/app.js");
for (const [name, s] of [["engine", engine], ["app", app]]) if (s.includes("</script")) throw new Error(`${name} contains </script`);
const put = (s, mark, val) => s.replace(mark, () => val);
html = put(html, "/*@FONTS*/", charis);
html = put(html, "/*@KATEX_CSS*/", kcss);
html = put(html, "/*@CSS*/", read("web/src/style.css"));
html = put(html, "/*@DATA*/", dataStr);
html = put(html, "/*@ENGINE_TEXT*/", engine);
html = put(html, "/*@ENGINE*/", engine);
html = put(html, "/*@APP*/", app);

fs.mkdirSync(path.resolve(ROOT, "web/dist"), { recursive: true });
fs.mkdirSync(path.resolve(ROOT, "docs"), { recursive: true });
fs.writeFileSync(path.resolve(ROOT, "web/dist/straightening-the-flow.html"), html);
fs.writeFileSync(path.resolve(ROOT, "docs/index.html"), html);
console.log(`built web/dist/straightening-the-flow.html (${(html.length / 1e6).toFixed(2)} MB, datasets: ${order.join(", ")})`);
