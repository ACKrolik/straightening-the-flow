// node tests/parity.test.js <web_data_dir> <fixture.json>
// Checks that the browser engine reproduces PyTorch to float32 accuracy.
const fs = require("fs");
const E = require("../web/src/engine.js");
const [webDir, fixturePath] = process.argv.slice(2);
const fx = JSON.parse(fs.readFileSync(fixturePath, "utf8"));
const spec = JSON.parse(fs.readFileSync(`${webDir}/${fx.dataset}.json`, "utf8"));
const Z = Float32Array.from(fx.z), P = Z.length / 2;
let worst = 0, fails = 0;
function cmp(label, got, want, tol) {
  let m = 0;
  for (let i = 0; i < want.length; i++) m = Math.max(m, Math.abs(got[i] - want[i]) / (1 + Math.abs(want[i])));
  worst = Math.max(worst, m);
  const ok = m < tol; if (!ok) fails++;
  console.log(`${ok ? "ok  " : "FAIL"} ${label.padEnd(28)} max rel err ${m.toExponential(2)}`);
}
for (const [key, ref] of Object.entries(fx.models)) {
  const net = new E.MLP(spec.models[key]);
  for (const t of fx.times) cmp(`${key} v(z, t=${t})`, net.velocity(Z, P, t, new Float32Array(2 * P)), ref.velocity[String(t)], 1e-4);
  const e4 = E.eulerPath(net, Z, P, 4); cmp(`${key} euler 4 steps`, e4.subarray(4 * 2 * P), ref.euler4, 1e-4);
  const h3 = E.heunPath(net, Z, P, 3); cmp(`${key} heun 3 steps`, h3.subarray(3 * 2 * P), ref.heun3, 1e-4);
}
if (fx.exact) {
  const ex = new E.ExactGMM(fx.exact.gmm);
  for (const t of Object.keys(fx.exact.velocity)) cmp(`exact v(z, t=${t})`, ex.velocity(Z, P, +t, new Float32Array(2 * P)), fx.exact.velocity[t], 1e-4);
  cmp("exact v(z, t=0)", ex.velocity(Z, P, 0, new Float32Array(2 * P)), Z.map(x => -x), 1e-7);
}
console.log(fails ? `${fails} FAILED (worst ${worst.toExponential(2)})` : `all passed (worst ${worst.toExponential(2)})`);
process.exit(fails ? 1 : 0);
