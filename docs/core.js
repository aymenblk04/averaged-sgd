/* Logistic regression with two parameters, whose risk is exact, and stochastic gradient descent.
   x is uniform on K fixed points with |x| <= R = 1, and P(y = 1 | x) = sigmoid(<STAR, x>).
   Expectations are finite sums: the risk f, its minimiser STAR and the curvature mu carry no sampling error. */
export const STAR = [1.41, -1.41], K = 600;
export const sig = u => 1 / (1 + Math.exp(-u));
const lse = u => (u > 30 ? u : Math.log1p(Math.exp(u))); // log(1 + e^u)

export function rng(seed) { // mulberry32: uniform numbers in [0, 1)
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

const BASE = (() => { let s = 7; const u = () => (s = (s * 16807) % 2147483647) / 2147483647; return Array.from({ length: K }, () => { const r = Math.sqrt(u()), a = 2 * Math.PI * u(); return [r * Math.cos(a), r * Math.sin(a)]; }); })();

export function problem(flat) { // flat in (0, 1] shrinks the second coordinate of x, which lowers mu
  const X = new Float64Array(2 * K), P = new Float64Array(K); let h = 0, k = 0, l = 0;
  BASE.forEach(([x, y], i) => { y *= flat; X[2 * i] = x; X[2 * i + 1] = y; const p = (P[i] = sig(STAR[0] * x + STAR[1] * y)), w = p * (1 - p) / K; h += w * x * x; k += w * x * y; l += w * y * y; });
  const risk = (a, b) => { let s = 0; for (let i = 0; i < K; i++) { const u = a * X[2 * i] + b * X[2 * i + 1]; s += P[i] * lse(-u) + (1 - P[i]) * lse(u); } return s / K; };
  const best = risk(...STAR);
  return { X, P, mu: (h + l) / 2 - Math.hypot((h - l) / 2, k), excess: (a, b) => Math.max(risk(a, b) - best, 0) };
}

/* gamma_n = c / (2 R^2 sqrt(N)) for the constant step, 1 / (c mu n) for the decreasing one.
   One pass over N observations from start. see(n, last, average) is called after observation n when n is in marks (increasing).
   The average after n observations is that of theta_0, ..., theta_{n-1}, as in the theorem. */
export function sgd(pb, { N, c, decreasing, start }, rand, marks, see) {
  const { X, P } = pb, g = c / (2 * Math.sqrt(N)), d = 1 / (c * pb.mu); let [a, b] = start, ma = 0, mb = 0, m = 0;
  for (let n = 1; n <= N; n++) {
    ma += (a - ma) / n; mb += (b - mb) / n;
    const i = (rand() * K) | 0, x = X[2 * i], y = X[2 * i + 1], e = (decreasing ? d / n : g) * (sig(a * x + b * y) - (rand() < P[i] ? 1 : 0));
    a -= e * x; b -= e * y;
    while (m < marks.length && marks[m] === n) see(m++, a, b, ma, mb);
  }
}

export const RUNS = 300, FRAMES = 420, PATH = 1500;
const spaced = (N, k, f) => { const s = []; for (let i = 0; i < k; i++) { const n = Math.max(1, Math.round(f(i / (k - 1)))); if (n !== s.at(-1)) s.push(n); } return s; };

export function simulate(set, seed) { // RUNS independent runs, for the picture and for the mean excess risk
  const pb = problem(set.flat), { N } = set, frames = Array.from({ length: FRAMES }, (_, i) => Math.max(1, Math.round(N * (i / (FRAMES - 1)) ** 2))), evals = spaced(N, 56, u => N ** u);
  const F = new Float32Array(RUNS * FRAMES * 4), last = Array(evals.length).fill(0), avg = Array(evals.length).fill(0), path = [], fine = new Set(spaced(N, PATH, u => u * N));
  const marks = [...new Set([...frames, ...evals, ...fine])].sort((p, q) => p - q), where = marks.map(n => ({ e: evals.indexOf(n), f: [], p: fine.has(n) }));
  { const at = new Map(marks.map((n, i) => [n, i])); frames.forEach((n, i) => where[at.get(n)].f.push(i)); }
  for (let r = 0; r < RUNS; r++) sgd(pb, set, rng(seed * 1009 + r), marks, (m, a, b, ma, mb) => {
    const w = where[m]; if (w.e >= 0) { last[w.e] += pb.excess(a, b) / RUNS; avg[w.e] += pb.excess(ma, mb) / RUNS; }
    for (const i of w.f) F.set([a, b, ma, mb], (r * FRAMES + i) * 4);
    if (r === 0 && w.p) path.push([marks[m], a, b, ma, mb]);
  });
  return { set, mu: pb.mu, start: pb.excess(...set.start), frames, F, evals, last, avg, path };
}

export function rate(set, N, runs, seed) { // mean excess risk after N observations: last iterate, average
  const pb = problem(set.flat); let l = 0, m = 0;
  for (let r = 0; r < runs; r++) sgd(pb, { ...set, N }, rng(seed * 7919 + N * 31 + r), [N], (_, a, b, ma, mb) => { l += pb.excess(a, b); m += pb.excess(ma, mb); });
  return { N, last: l / runs, average: m / runs };
}

/* The key lemma with one parameter, x = R = 1: f(t) = p log(1 + e^-t) + (1 - p) log(1 + e^t), minimal at star. */
export function lemma(t, star) {
  const p = sig(star), mu = p * (1 - p), f = u => p * lse(-u) + (1 - p) * lse(u), g = Math.abs(sig(t) - p);
  return { mu, ratio: g / mu, excess: Math.max(f(t) - f(star), 0), bound: 2 * g * g / mu };
}
