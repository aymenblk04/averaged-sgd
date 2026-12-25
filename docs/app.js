import { createScene } from "./scene.js";
import { C } from "./theme.js";
import { STAR, FRAMES, problem, lemma, sig } from "./core.js";
const $ = id => document.getElementById(id), still = matchMedia("(prefers-reduced-motion: reduce)").matches, clamp = (v, a, b) => Math.max(a, Math.min(b, v)), int = n => Math.round(n).toLocaleString("en"), minus = s => String(s).replace("-", "−");
const LENGTH = 11; // seconds of a run
const set = { N: 5000, c: 10, flat: 1, decreasing: false, guess: 1, start: [0, 0] };
const options = () => ({ N: set.N, c: set.decreasing ? set.guess : set.c, flat: set.flat, decreasing: set.decreasing, start: set.start });
const power = v => { let e = Math.floor(Math.log10(v)), m = (v / 10 ** e).toFixed(1); if (m === "10.0") { m = "1.0"; e++; } return [m, e]; };
const sci = v => { if (v >= 0.001) return v.toPrecision(2); const [m, e] = power(v); return `${m} × 10<sup>${minus(e)}</sup>`; };
const times = (v, d = 1) => (v < 10 ? v.toFixed(d).replace(/\.0$/, "") : Math.round(v));

// ------------------------------------------------------------------ charts
const poly = (pts, color, width = 2, extra = "") => `<polyline points="${pts.map(p => p.map(v => v.toFixed(1)).join()).join(" ")}" fill="none" stroke="${color}" stroke-width="${width}" stroke-linejoin="round" ${extra}/>`;
const label = (x, y, t, color, anchor = "start", cls = "b") => `<text class="${cls}" x="${x}" y="${y}" text-anchor="${anchor}" ${color ? `style="fill:${color}"` : ""}>${t}</text>`;
function logAxes(svg, x0, x1, lo, hi, title) {
  const w = svg.clientWidth, h = svg.clientHeight, m = { l: 46, r: 12, t: 12, b: 42 }, X = v => m.l + Math.log(v / x0) / Math.log(x1 / x0) * (w - m.l - m.r), Y = v => m.t + Math.log(hi / clamp(v, lo, hi)) / Math.log(hi / lo) * (h - m.t - m.b); let o = "";
  for (let e = Math.ceil(Math.log10(lo) - 1e-9); e <= Math.log10(hi) + 1e-9; e++) o += `<line x1="${m.l}" x2="${w - m.r}" y1="${Y(10 ** e)}" y2="${Y(10 ** e)}" stroke="${C.grid}"/><text x="${m.l - 8}" y="${Y(10 ** e) + 4}" text-anchor="end">10<tspan dy="-5" font-size="9">${minus(e)}</tspan></text>`;
  const step = w < 330 && x1 / x0 > 3000 ? 2 : 1; for (let e = Math.ceil(Math.log10(x0) - 1e-9), i = 0; e <= Math.log10(x1) + 1e-9; e++, i++) if (i % step === 0) o += `<text x="${X(10 ** e)}" y="${h - m.b + 18}" text-anchor="middle">${int(10 ** e)}</text>`;
  return { w, h, m, X, Y, o: o + `<text x="${w - m.r}" y="${h - 4}" text-anchor="end">${title}</text>` };
}
const decades = v => [10 ** Math.floor(Math.log10(Math.min(...v))), 10 ** Math.ceil(Math.log10(Math.max(...v)))];

// ------------------------------------------------------------------ the run on screen
let run = null, clock = 0, paused = false, job = 0, seed = 1, axes = null, shown = -1;
const scene = createScene($("scene"), s => { set.start = s; launch(); }), worker = new Worker("worker.js", { type: "module" }), live = new Worker("worker.js", { type: "module" });
let flat = null;
function launch() {
  labels(); if (flat !== set.flat) { flat = set.flat; scene.setProblem(problem(flat)); }
  document.body.classList.toggle("is-last", set.decreasing); $("verdict").textContent = "computing 300 runs"; worker.postMessage({ id: ++job, kind: "run", set: options(), seed });
}
worker.onmessage = ({ data }) => { if (data.id !== job) return; run = data.r; clock = still ? LENGTH : 0; shown = -1; scene.setRun(run, run.set.start); drawCurve(); $("verdict").textContent = ""; };
const value = (list, n) => { const E = run.evals; let i = 0; while (i < E.length - 2 && E[i + 1] < n) i++; const u = clamp(Math.log(n / E[i]) / Math.log(E[i + 1] / E[i]), 0, 1); return Math.exp(Math.log(list[i]) * (1 - u) + Math.log(list[i + 1]) * u); };
function headline(n) {
  const v = value(run.set.decreasing ? run.last : run.avg, n); $("err").innerHTML = v >= 0.001 ? v.toPrecision(2) : (([m, e]) => `${m}<small> × 10<sup>${minus(e)}</sup></small>`)(power(v)); $("count").textContent = `after ${int(n)} ${n === 1 ? "observation" : "observations"}`;
}
function finish() {
  const a = run.avg.at(-1), l = run.last.at(-1), s = run.set;
  $("verdict").innerHTML = s.decreasing ? `The average is not used here: this step is made for the last point.` : a < l ? `<b>${times(l / a)} times lower</b> than the current point, at ${sci(l)}` : `<b>${times(a / l)} times higher</b> than the current point, at ${sci(l)}`;
}
function drawCurve() {
  const all = [...run.last, ...(run.set.decreasing ? [] : run.avg)], [lo, hi] = decades(all), a = axes = logAxes($("curve"), 1, run.set.N, lo, hi, "observations"), pts = v => run.evals.map((n, i) => [a.X(n), a.Y(v[i])]);
  $("curve").innerHTML = `<clipPath id="clip"><rect id="clipRect" x="0" y="0" width="0" height="${a.h}"/></clipPath>` + a.o + `<g clip-path="url(#clip)">${poly(pts(run.last), C.last)}${run.set.decreasing ? "" : poly(pts(run.avg), C.avg, 2.6)}</g>`;
}
function drawScope(n) {
  const c = $("scope"), d = Math.min(devicePixelRatio || 1, 2), w = c.clientWidth, h = c.clientHeight; if (c.width !== Math.round(w * d) || c.height !== Math.round(h * d)) { c.width = Math.round(w * d); c.height = Math.round(h * d); }
  const x = c.getContext("2d"); x.setTransform(d, 0, 0, d, 0, 0); x.clearRect(0, 0, w, h); const P = run.path, all = P.map(p => p[1]), lo = Math.max(Math.min(STAR[0], run.set.start[0], ...all), -2), hi = Math.min(Math.max(STAR[0], run.set.start[0], ...all), 4), X = k => 4 + k / run.set.N * (w - 34), Y = v => 16 + (hi - v) / (hi - lo) * (h - 36);
  x.setLineDash([5, 5]); x.strokeStyle = C.ink; x.globalAlpha = 0.6; x.lineWidth = 1; x.beginPath(); x.moveTo(0, Y(STAR[0])); x.lineTo(w, Y(STAR[0])); x.stroke(); x.setLineDash([]); x.globalAlpha = 1;
  let k = 0; while (k < P.length && P[k][0] <= n) k++;
  for (const [i, color, width, on] of [[1, C.last, 1.3, true], [3, C.avg, 2.8, !run.set.decreasing]]) { if (!on || !k) continue; x.strokeStyle = color; x.lineWidth = width; x.shadowColor = color; x.shadowBlur = i === 3 ? 12 : 0; x.lineJoin = "round"; x.beginPath(); x.moveTo(X(0), Y(run.set.start[0])); for (let j = 0; j < k; j++) x.lineTo(X(P[j][0]), Y(P[j][i])); x.stroke(); x.shadowBlur = 0; x.beginPath(); x.arc(X(P[k - 1][0]), Y(P[k - 1][i]), 4, 0, 7); x.fillStyle = color; x.fill(); }
}
const tag = (el, a, b) => { const p = scene.screen(a, b); el.hidden = !p; if (p) el.style.transform = `translate(${p[0].toFixed(1)}px,${p[1].toFixed(1)}px)`; };
let before = 0, onScreen = true; new IntersectionObserver(([e]) => { onScreen = e.isIntersecting; }).observe($("scene"));
function frame(now) {
  requestAnimationFrame(frame); const past = (now - before) / 1000, dt = Math.min(0.05, past); before = now; if (!onScreen) return;
  if (run) { if (!paused && clock < LENGTH) clock = Math.min(LENGTH, clock + Math.min(0.5, past)); const t = clock / LENGTH * (FRAMES - 1);
    if (t !== shown) { const i = Math.floor(t), n = Math.max(1, run.frames[i] + (t - i) * ((run.frames[i + 1] ?? run.frames[i]) - run.frames[i])); scene.setTime(t, n); headline(n); drawScope(n); $("clipRect").setAttribute("width", axes.X(n) + 1); if (clock === LENGTH) finish(); shown = t; } }
  scene.render(dt, !paused && !still); tag($("tagMin"), ...STAR); tag($("tagStart"), ...set.start);
}

// ------------------------------------------------------------------ controls
function labels() {
  $("N").value = Math.log10(set.N); $("oN").textContent = int(set.N); $("c").value = Math.log2(set.c); $("oC").textContent = Math.abs(set.c - 1) < 0.01 ? "that of the theorem" : `${times(set.c)} × the theorem`;
  $("guess").value = Math.log2(set.guess); $("oGuess").textContent = Math.abs(set.guess - 1) < 0.01 ? "exact" : `${times(set.guess)} × the true one`; $("flat").value = set.flat; $("oMu").textContent = problem(set.flat).mu.toFixed(3);
  $("rowC").hidden = set.decreasing; $("rowGuess").hidden = !set.decreasing; document.querySelector(`[name=method][value=${set.decreasing ? "decreasing" : "constant"}]`).checked = true;
}
let wait; const later = () => { labels(); clearTimeout(wait); wait = setTimeout(() => { launch(); if (tab === "live") liveRates(); }, 160); };
const near = (v, list) => list.find(p => Math.abs(Math.log(v / p)) < 0.06) ?? v; // the slider stops on round values
$("N").oninput = e => { const n = 10 ** +e.target.value, p = 10 ** Math.floor(Math.log10(n) - 1); set.N = Math.round(n / p / 5) * 5 * p; later(); };
$("c").oninput = e => { set.c = near(2 ** +e.target.value, [1, 10, 100]); later(); };
$("guess").oninput = e => { set.guess = near(2 ** +e.target.value, [1, 10]); later(); };
$("flat").oninput = e => { set.flat = +e.target.value; later(); };
for (const r of document.querySelectorAll("[name=method]")) r.onchange = () => { set.decreasing = r.value === "decreasing"; later(); };
$("controls").onsubmit = e => e.preventDefault();
$("again").onclick = () => { seed++; launch(); };
$("replay").onclick = () => { if (run) { clock = still ? LENGTH : 0; shown = -1; $("verdict").textContent = ""; setPaused(false); } };
const setPaused = p => { paused = p; $("pause").setAttribute("aria-pressed", p); $("pause").textContent = p ? "Play" : "Pause"; }; $("pause").onclick = () => setPaused(!paused);

// ------------------------------------------------------------------ experiments
const base = { N: 5000, c: 10, flat: 1, decreasing: false, guess: 1, start: [0, 0] };
const ROUTES = [
  ["The average settles, the points do not", "The step is constant, so the current points never stop moving around the minimum. The averages gather on it.", [["Run", {}], ["50,000 observations", { N: 50000 }]]],
  ["The step of the theorem", "The proof asks for a step 10 times smaller than the one above. The average is then held back by the memory of its start, and the current point does better.", [["Run", { c: 1 }]]],
  ["Much too large a step", "The points jump around the whole valley. The average still finds the minimum.", [["100 × the theorem", { c: 100, N: 50000 }]]],
  ["A flat valley", "One direction is almost flat: the curvature μ is about 8 times smaller. The algorithm is the same, but it needs more observations.", [["5,000", { flat: 0.3 }], ["50,000 observations", { flat: 0.3, N: 50000 }]]],
  ["The classical step", "The step 1/(μn) does very well when μ is known. With a μ 10 times too large, it moves more and more slowly and stays far from the minimum.", [["μ exact", { decreasing: true, N: 50000 }], ["μ 10 times too large", { decreasing: true, guess: 10, N: 50000 }]]],
];
$("routes").innerHTML = ROUTES.map(([t, d, b], i) => `<li><h3>${t}</h3><p>${d}</p><div class="go">${b.map(([n], j) => `<button type="button" data-go="${i},${j}">${n}</button>`).join("")}</div></li>`).join("");
$("routes").onclick = e => { const k = e.target.dataset.go; if (!k) return; const [i, j] = k.split(","); Object.assign(set, base, ROUTES[i][2][j][1]); setPaused(false); launch(); if (tab === "live") liveRates(); scrollTo({ top: 0, behavior: still ? "auto" : "smooth" }); };

// ------------------------------------------------------------------ rates
const TABS = {
  ten: ["Step × 10", "Step 10 times larger than in the theorem. The average follows the slope −1, the current point only −1/2. At 300,000 observations, the average is 22 times better."],
  one: ["Step of the theorem", "The average starts slowly, then speeds up to a slope close to −1. But the current point is better up to 300,000 observations. The theorem gives an upper bound, so this does not contradict it."],
  mu: ["Step 1/(μn)", "With the exact μ, this step is very bad at first, then slightly better than the average. With a μ 10 times too large, it is about 380 times worse at 300,000 observations."],
  live: ["Your settings", ""],
};
let tab = "ten", study = null, liveJob = 0, points = [];
$("rateTabs").innerHTML = Object.entries(TABS).map(([k, [n]]) => `<button type="button" data-tab="${k}">${n}</button>`).join("");
$("rateTabs").onclick = e => { if (!e.target.dataset.tab) return; tab = e.target.dataset.tab; tab === "live" ? liveRates() : drawRates(); };
const SIZES = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384];
function liveRates() { points = []; liveJob++; drawRates(); live.postMessage({ id: liveJob, kind: "rate", set: options(), seed: 1, N: SIZES[0] }); }
live.onmessage = ({ data }) => { if (data.id !== liveJob || tab !== "live") return; points.push(data.r); drawRates(); if (points.length < SIZES.length) live.postMessage({ id: liveJob, kind: "rate", set: options(), seed: 1, N: SIZES[points.length] }); };
function drawRates() {
  for (const b of $("rateTabs").children) b.setAttribute("aria-pressed", b.dataset.tab === tab); if (!study) return;
  const S = (k, name, color, dash) => ({ name, color, dash, pts: study[k] }), series = { ten: () => [S("last,10", "current point", C.last), S("average,10", "average", C.avg)], one: () => [S("last,1", "current point", C.last), S("average,1", "average", C.avg)],
    mu: () => [S("decreasing,10", "μ 10 times too large", C.last, "5 5"), S("decreasing,1", "exact μ", C.last), S("average,10", "average, step × 10", C.avg)],
    live: () => [{ name: "current point", color: C.last, pts: points.map(p => [p.N, p.last]) }, ...(set.decreasing ? [] : [{ name: "average", color: C.avg, pts: points.map(p => [p.N, p.average]) }])] }[tab]();
  const all = series.flatMap(s => s.pts.map(p => p[1])), svg = $("chartRate"), [lo, hi] = tab === "live" ? decades(all.length ? all : [0.002, 0.05]) : [1e-6, 1], a = tab === "live" ? logAxes(svg, 50, 20000, lo, hi, "observations N") : logAxes(svg, 80, 400000, 1e-6, 1, "observations N"); let o = a.o;
  for (const s of series) { o += poly(s.pts.map(p => [a.X(p[0]), a.Y(p[1])]), s.color, 2.2, s.dash ? `stroke-dasharray="${s.dash}"` : "") + s.pts.map(p => `<circle cx="${a.X(p[0])}" cy="${a.Y(p[1])}" r="4" fill="${s.color}"/><circle cx="${a.X(p[0])}" cy="${a.Y(p[1])}" r="13" fill="transparent"><title>${s.name}, N = ${int(p[0])}: ${p[1].toPrecision(2)}</title></circle>`).join(""); }
  series.forEach((s, i) => { const y = a.h - a.m.b - 14 - (series.length - 1 - i) * 21; o += `<line x1="${a.m.l + 12}" x2="${a.m.l + 34}" y1="${y - 4}" y2="${y - 4}" stroke="${s.color}" stroke-width="2.4" ${s.dash ? 'stroke-dasharray="5 5"' : ""}/>` + label(a.m.l + 42, y, s.name, s.color); });
  svg.innerHTML = o;
  const slope = p => minus((Math.log(p.at(-1)[1] / p.at(-4)[1]) / Math.log(p.at(-1)[0] / p.at(-4)[0])).toFixed(2));
  $("capRate").textContent = tab !== "live" ? TABS[tab][1] : points.length < SIZES.length ? `Computing 100 runs for each N with the settings of the page: ${points.length} of ${SIZES.length}.` : `The two-parameter problem above with your step and curvature, 100 runs per point. Slope over the last four points: ${series.map(s => `${slope(s.pts)} for the ${s.name}`).reverse().join(", ")}.`;
}
fetch("results.json").then(r => r.json()).then(r => { study = r; drawRates(); });

// ------------------------------------------------------------------ the key lemma, one parameter
function drawLemma() {
  const t = +$("theta").value, s = +$("star").value, L = lemma(t, s), svg = $("chartLemma"), w = svg.clientWidth, h = svg.clientHeight, X = u => 40 + (u + 6) / 12 * (w - 52), Y = v => h - 42 - v / 0.27 * (h - 66), U = Array.from({ length: 241 }, (_, i) => -6 + i / 20), curv = u => sig(u) * (1 - sig(u)); let o = "";
  $("oTheta").textContent = minus(t.toFixed(2)); $("oStar").textContent = minus(s.toFixed(1)); const ok = U.filter(u => lemma(u, s).ratio <= 0.75), [x0, x1] = [X(ok[0]), X(ok.at(-1))];
  o += `<rect x="${x0}" y="${Y(0.27)}" width="${x1 - x0}" height="${Y(0) - Y(0.27)}" fill="${C.avg}" opacity=".12"/>` + label(clamp((x0 + x1) / 2, 100, w - 70), 14, "condition true", C.mute, "middle", "");
  for (const v of [0, 0.1, 0.2]) o += `<line x1="40" x2="${w - 12}" y1="${Y(v)}" y2="${Y(v)}" stroke="${C.grid}"/><text x="32" y="${Y(v) + 4}" text-anchor="end">${v}</text>`; for (let u = -6; u <= 6; u += 2) o += `<text x="${X(u)}" y="${h - 22}" text-anchor="middle">${minus(u)}</text>`;
  o += `<text x="${w - 12}" y="${h - 4}" text-anchor="end">parameter θ</text><line x1="${X(s)}" x2="${X(s)}" y1="${Y(0)}" y2="${Y(L.mu)}" stroke="${C.ink}" stroke-dasharray="2 4"/>` + label(X(s) + 6, Y(0.008), "θ*", C.ink);
  o += poly(U.map(u => [X(u), Y(L.mu * Math.exp(-Math.abs(u - s)))]), C.ink, 1.6, 'stroke-dasharray="5 5"') + poly(U.map(u => [X(u), Y(curv(u))]), C.avg, 2.6) + `<circle cx="${X(t)}" cy="${Y(curv(t))}" r="6" fill="${C.last}"/>`; svg.innerHTML = o;
  const holds = L.ratio <= 0.75, row = (a, v) => `<tr><th scope="row">${a}</th><td>${v}</td></tr>`; $("lemmaTable").innerHTML = row("Curvature at the minimum, μ", L.mu.toFixed(3)) + row("Condition |f′(θ)| / μ, at most 0.75", L.ratio.toFixed(2)) + row("Excess risk f(θ) − f(θ*)", L.excess.toFixed(4)) + row("Bound 2 f′(θ)² / μ", L.bound.toFixed(4));
  $("capLemma").textContent = holds ? "The condition holds, and the bound is above the excess risk, as the lemma says." : L.excess > L.bound ? "The condition fails, and here the bound is false: the gradient no longer tells how far we are." : "The condition fails: the lemma says nothing here, although the bound happens to hold.";
}
$("theta").oninput = $("star").oninput = drawLemma; $("fails").onclick = () => { $("star").value = 2.5; $("theta").value = 6; drawLemma(); };

let width = 0; const resized = () => { scene.resize(); if (run) { drawCurve(); shown = -1; } if (innerWidth !== width) { width = innerWidth; drawRates(); drawLemma(); } };
scene.resize(); resized(); addEventListener("resize", resized); document.fonts.ready.then(() => { width = 0; resized(); }); launch(); requestAnimationFrame(frame);
