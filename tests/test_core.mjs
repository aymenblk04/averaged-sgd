// node --test tests/
import test from "node:test";
import assert from "node:assert/strict";
import { problem, simulate, rate, lemma, sgd, rng, STAR, FRAMES } from "../docs/core.js";

const set = { N: 2000, c: 10, flat: 1, decreasing: false, start: [0, 0] };

test("STAR is the minimiser and mu its smallest curvature", () => {
  for (const flat of [1, 0.4]) {
    const pb = problem(flat), h = 1e-3, [a, b] = STAR; let low = Infinity;
    for (let k = 0; k < 360; k++) { const u = k * Math.PI / 180, e = pb.excess(a + h * Math.cos(u), b + h * Math.sin(u)); assert.ok(e > 0); low = Math.min(low, 2 * e / h ** 2); }
    assert.ok(Math.abs(low / pb.mu - 1) < 0.01, `${low} ${pb.mu}`);
  }
});

test("the average is that of theta_0, ..., theta_{n-1}", () => {
  const pb = problem(1), N = 50, seen = [[0, 0]], marks = Array.from({ length: N }, (_, i) => i + 1);
  sgd(pb, { ...set, N }, rng(1), marks, (i, a, b, ma) => { const s = seen.reduce((t, p) => t + p[0], 0) / seen.length; assert.ok(Math.abs(s - ma) < 1e-12); seen.push([a, b]); });
  assert.equal(seen.length, N + 1);
});

test("the two ways to compute the mean excess risk agree", () => {
  const s = simulate(set, 3), r = rate(set, 2000, 1000, 5);
  assert.equal(s.frames.length, FRAMES); assert.equal(s.evals.at(-1), 2000); assert.equal(s.path.at(-1)[0], 2000);
  assert.ok(Math.abs(s.avg.at(-1) / r.average - 1) < 0.2); assert.ok(Math.abs(s.last.at(-1) / r.last - 1) < 0.2);
});

test("lemma: the bound holds under the condition", () => {
  let held = 0;
  for (let star = -2.5; star <= 2.5; star += 0.1) for (let t = -6; t <= 6; t += 0.05) { const l = lemma(t, star); if (l.ratio <= 0.75) { held++; assert.ok(l.excess <= l.bound + 1e-12); } }
  assert.ok(held > 500); const far = lemma(6, 2.5); assert.ok(far.excess < 1);
  const bad = lemma(-6, 2.5); assert.ok(bad.ratio > 0.75);
});
