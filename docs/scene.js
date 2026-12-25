/* The risk in 3D: the two parameters are the horizontal plane, the excess risk is the height.
   Threads are level lines. Each run has two points on the surface: its current point and the average of its path. */
import { WebGLRenderer, Scene, PerspectiveCamera, Group, Points, LineSegments, BufferGeometry, BufferAttribute, ShaderMaterial, AdditiveBlending, NormalBlending, Color, Vector2, Vector3, EffectComposer, RenderPass, UnrealBloomPass, OutputPass } from "./vendor/three.js";
import { C } from "./theme.js";
import { STAR, RUNS, FRAMES, rng } from "./core.js";

const RIM = 2.9, SCALE = 1.95 / RIM, HEIGHT = 7.2, SINK = 0.62, HALF = [1.95, 1.4]; // radius shown in parameter units, then scene units
const RAYS = 120, RINGS = 44, LEVELS = 15, DUST = 5200, TAIL = 9, TOP = 0.24;
const uniforms = { uPx: { value: 1 } };
const material = (vertexShader, fragmentShader, blending = AdditiveBlending) => new ShaderMaterial({ uniforms, vertexShader, fragmentShader, transparent: true, depthWrite: false, depthTest: false, blending });
const DEPTH = "d = clamp((-p.z - 5.2) / 3.2, 0., 1.);";
const pointMat = material(`
  attribute vec4 tint; attribute float size; uniform float uPx; varying vec4 c; varying float d;
  void main() { vec4 p = modelViewMatrix * vec4(position, 1.); c = tint; ${DEPTH} gl_Position = projectionMatrix * p; gl_PointSize = max(1.5, size * uPx / -p.z); }`, `
  varying vec4 c; varying float d; void main() { float r = length(gl_PointCoord - .5) * 2.; if (r > 1.) discard; gl_FragColor = vec4(c.rgb * c.a * (smoothstep(.5, .36, r) + .22 * pow(1. - r, 2.)) * mix(1., .5, d), 1.); }`);
const swarmMat = material(`
  attribute vec4 tint; attribute float size; uniform float uPx; varying vec4 c;
  void main() { vec4 p = modelViewMatrix * vec4(position, 1.); c = tint; gl_Position = projectionMatrix * p; gl_PointSize = max(2.5, size * uPx / -p.z); }`, `
  varying vec4 c; void main() { float r = length(gl_PointCoord - .5) * 2.; if (r > 1. || c.a <= 0.) discard; float a = c.a * (smoothstep(.62, .46, r) + .16 * pow(1. - r, 2.)); gl_FragColor = vec4(c.rgb, min(a, 1.)); }`, NormalBlending); // opaque, so that a crowd keeps its colour
const haloMat = material(`
  attribute vec4 tint; attribute float size; uniform float uPx; varying vec4 c;
  void main() { vec4 p = modelViewMatrix * vec4(position, 1.); c = tint; gl_Position = projectionMatrix * p; gl_PointSize = size * 7. * uPx / -p.z; }`, `
  varying vec4 c; void main() { float r = length(gl_PointCoord - .5) * 2.; if (r > 1.) discard; gl_FragColor = vec4(c.rgb * c.a * .022 * pow(1. - r, 2.), 1.); }`);
const lineMat = material(`
  attribute vec4 tint; varying vec4 c; varying float d; void main() { vec4 p = modelViewMatrix * vec4(position, 1.); c = tint; ${DEPTH} gl_Position = projectionMatrix * p; }`, `
  varying vec4 c; varying float d; void main() { gl_FragColor = vec4(c.rgb * c.a * mix(1., .4, d), 1.); }`);
const pathMat = material(lineMat.vertexShader, `
  varying vec4 c; varying float d; void main() { gl_FragColor = vec4(c.rgb, c.a * mix(1., .5, d)); }`, NormalBlending);
const geometry = (n, sized) => { const g = new BufferGeometry(); g.setAttribute("position", new BufferAttribute(new Float32Array(n * 3), 3)); g.setAttribute("tint", new BufferAttribute(new Float32Array(n * 4), 4)); if (sized) g.setAttribute("size", new BufferAttribute(new Float32Array(n), 1)); return g; };
const fresh = g => { for (const a of Object.values(g.attributes)) a.needsUpdate = true; };

export function createScene(canvas, onPick) {
  const gl = new WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" }); gl.setClearColor(new Color(C.bg).convertSRGBToLinear(), 1); // the output pass encodes the background a second time
  const scene = new Scene(), cam = new PerspectiveCamera(34, 1, 0.1, 50), world = new Group(); scene.add(world);
  const composer = new EffectComposer(gl); composer.renderTarget1.samples = composer.renderTarget2.samples = 4; composer.addPass(new RenderPass(scene, cam)); composer.addPass(new UnrealBloomPass(new Vector2(1, 1), 0.34, 0.5, 0.55)); composer.addPass(new OutputPass());
  const colors = { last: new Color(C.last), avg: new Color(C.avg), dust: new Color(C.dust), white: new Color(1, 1, 1) };
  let w = 1, h = 1, spin = 0.55, tilt = 0.5, table = null, run = null, trace = 0;
  const add = (Kind, g, m) => { const o = new Kind(g, m); o.frustumCulled = false; world.add(o); return g; };
  const dust = add(Points, geometry(DUST, true), pointMat), level = add(LineSegments, geometry(LEVELS * RAYS * 2), lineMat);
  const tails = add(LineSegments, geometry(RUNS * 2 * TAIL * 2), pathMat), trail = { last: add(LineSegments, geometry(3000), pathMat), avg: add(LineSegments, geometry(3000), pathMat) };
  const swarm = add(Points, geometry(RUNS * 2 + 2, true), swarmMat);
  { const o = new Points(swarm, haloMat); o.frustumCulled = false; o.renderOrder = -1; world.add(o); }
  const spots = (() => { const u = rng(11); return Array.from({ length: DUST }, () => { const r = RIM * Math.sqrt(u()), a = 2 * Math.PI * u(); return [STAR[0] + r * Math.cos(a), STAR[1] + r * Math.sin(a)]; }); })();

  // height of the surface, read in a table computed once per problem; null outside the disc
  const height = (a, b) => {
    const x = a - STAR[0], y = b - STAR[1], r = Math.hypot(x, y) / RIM * RINGS; if (!(r < RINGS)) return null;
    const t = ((Math.atan2(y, x) / (2 * Math.PI) + 1) % 1) * RAYS, i = Math.floor(t) % RAYS, j = Math.floor(r), u = t - Math.floor(t), v = r - j, T = table, k = (i + 1) % RAYS;
    return ((T[i][j] * (1 - u) + T[k][j] * u) * (1 - v) + (T[i][j + 1] * (1 - u) + T[k][j + 1] * u) * v) ** 2; // the table holds square roots, almost linear along a ray
  };
  const put = (g, i, a, b, c, f, size) => { // one vertex at the parameter (a, b)
    const e = height(a, b), P = g.attributes.position.array, T = g.attributes.tint.array; P[i * 3] = (a - STAR[0]) * SCALE; P[i * 3 + 1] = (e || 0) * HEIGHT - SINK; P[i * 3 + 2] = -(b - STAR[1]) * SCALE;
    T[i * 4] = c.r; T[i * 4 + 1] = c.g; T[i * 4 + 2] = c.b; T[i * 4 + 3] = e === null ? 0 : f; if (size !== undefined) g.attributes.size.array[i] = size; return e !== null;
  };
  const joined = (g, i) => { const T = g.attributes.tint.array; if (!T[i * 4 + 3] || !T[i * 4 + 7]) T[i * 4 + 3] = T[i * 4 + 7] = 0; }; // a segment that leaves the disc is not drawn

  function setProblem(pb) {
    table = Array.from({ length: RAYS }, (_, i) => { const a = i / RAYS * 2 * Math.PI; return Array.from({ length: RINGS + 1 }, (_, j) => Math.sqrt(pb.excess(STAR[0] + RIM * j / RINGS * Math.cos(a), STAR[1] + RIM * j / RINGS * Math.sin(a)))); });
    const u = rng(5); spots.forEach(([a, b], i) => { const r = Math.hypot(a - STAR[0], b - STAR[1]) / RIM; put(dust, i, a, b, colors.dust, 0.42 * (1 - r ** 5) * (0.35 + 0.65 * u()), 0.022); }); fresh(dust);
    for (let l = 0; l < LEVELS; l++) { const v = Math.sqrt(TOP) * (l + 1) / LEVELS; // level v^2, the same for every problem
      const at = T => { for (let j = 0; j < RINGS; j++) if (T[j + 1] >= v) return (j + (v - T[j]) / (T[j + 1] - T[j])) * RIM / RINGS; return null; }, R = table.map(at);
      for (let i = 0; i < RAYS; i++) [i, (i + 1) % RAYS].forEach((k, s) => { const r = R[k] ?? RIM * 2, a = k / RAYS * 2 * Math.PI, o = (l * RAYS + i) * 2 + s; put(level, o, STAR[0] + Math.min(r, RIM * 0.9999) * Math.cos(a), STAR[1] + Math.min(r, RIM * 0.9999) * Math.sin(a), colors.dust, r > RIM ? 0 : 0.5 * (1 - (r / RIM) ** 8)); if (s) joined(level, o - 1); }); }
    fresh(level); run = null; for (const g of [swarm, tails, trail.last, trail.avg]) { g.attributes.tint.array.fill(0); fresh(g); }
  }
  function setRun(r, start) {
    run = r; const { path } = r, L = [[...start, ...start], ...path.map(p => p.slice(1))];
    for (const [k, o, f] of [["last", 0, r.set.decreasing ? 0.5 : 0.35], ["avg", 2, r.set.decreasing ? 0 : 1]]) { const g = trail[k]; for (let i = 0; i < 1500; i++) { const p = L[Math.min(i, L.length - 1)], q = L[Math.min(i + 1, L.length - 1)]; put(g, 2 * i, p[o], p[o + 1], colors[k], f); put(g, 2 * i + 1, q[o], q[o + 1], colors[k], f); joined(g, 2 * i); } fresh(g); }
    put(swarm, RUNS, ...STAR, colors.white, 1, 0.1); put(swarm, RUNS + 1, ...start, colors.white, 0.5, 0.08);
  }
  function setTime(t, n) { // t in [0, FRAMES - 1], n observations read
    if (!run) return; const F = run.F, both = !run.set.decreasing;
    const at = (r, s, o) => { const i = Math.floor(s), u = s - i, p = (r * FRAMES + i) * 4 + o, q = i + 1 < FRAMES ? p + 4 : p; return [F[p] * (1 - u) + F[q] * u, F[p + 1] * (1 - u) + F[q + 1] * u]; };
    for (let r = 0; r < RUNS; r++) for (const [o, c, k] of [[0, colors.last, 0], [2, colors.avg, 1]]) {
      const main = r === 0, on = k === 0 || both, p = at(r, t, o); put(swarm, r + k * (RUNS + 2), ...p, c, on ? (main ? 1 : 0.62) : 0, main ? 0.1 : 0.038);
      let q = p; for (let j = 0; j < TAIL; j++) { const e = at(r, Math.max(0, t - (j + 1) * 0.8), o), i = (r * 2 + k) * TAIL * 2 + j * 2, f = on && !main ? 0.2 * (1 - j / TAIL) : 0; put(tails, i, ...q, c, f); put(tails, i + 1, ...e, c, f * (1 - 1 / TAIL)); joined(tails, i); q = e; }
    }
    fresh(swarm); fresh(tails); trace = 0; while (trace < run.path.length && run.path[trace][0] <= n) trace++;
    trail.last.setDrawRange(0, trace * 2); trail.avg.setDrawRange(0, trace * 2);
  }
  function resize() { // the free part of the canvas is what the panels leave: CSS variables --free-left, --free-right, --free-top, --free-bottom, in px
    const b = canvas.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2), css = getComputedStyle(canvas), px = n => parseFloat(css.getPropertyValue(n)) || 0; if (!b.width) return; w = b.width; h = b.height;
    gl.setPixelRatio(dpr); gl.setSize(w, h, false); composer.setPixelRatio(dpr); composer.setSize(w, h); cam.aspect = w / h; cam.position.z = 6.8;
    const l = px("--free-left"), r = px("--free-right"), low = px("--free-bottom"), high = px("--free-top"), fw = w - l - r, fh = h - low - high, t = Math.tan(cam.fov * Math.PI / 360), [hx, hy] = HALF;
    cam.zoom = Math.min(6.8 * t / (hy * 1.12) * (fh / h), 6.8 * t * cam.aspect / (hx * 1.16) * (fw / w));
    cam.setViewOffset(w, h, -(l - r) / 2 - px("--shift-x"), (low - high) / 2 - px("--shift-y"), w, h); cam.updateProjectionMatrix(); uniforms.uPx.value = h * dpr * cam.zoom / (2 * t);
  }
  const q = new Vector3(), screen = (a, b) => { const e = height(a, b); if (e === null) return null; q.set((a - STAR[0]) * SCALE, e * HEIGHT - SINK, -(b - STAR[1]) * SCALE).applyMatrix4(world.matrixWorld).project(cam); return [(q.x + 1) / 2 * w, (1 - q.y) / 2 * h]; };
  function render(dt, moving) { if (!drag && moving) spin += dt * 0.07; world.rotation.set(tilt, spin, 0); world.updateMatrixWorld(); composer.render(dt); }
  let drag = null;
  canvas.addEventListener("pointerdown", e => { drag = { x: e.clientX, y: e.clientY, spin, tilt, moved: 0 }; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", e => { if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.moved = Math.max(drag.moved, Math.hypot(dx, dy)); spin = drag.spin + dx * 0.006; tilt = Math.max(0.12, Math.min(1.5, drag.tilt + dy * 0.006)); });
  canvas.addEventListener("pointercancel", () => { drag = null; });
  canvas.addEventListener("pointerup", e => { const d = drag; drag = null; if (!d || d.moved > 5 || !table) return; const b = canvas.getBoundingClientRect(), x = e.clientX - b.left, y = e.clientY - b.top; let best = null;
    for (const s of spots) { const p = screen(...s), r = Math.hypot(p[0] - x, p[1] - y); if (r < 22 && (!best || r < best.r)) best = { r, s }; } if (best) onPick(best.s); });
  return { setProblem, setRun, setTime, resize, render, screen };
}
