import { simulate, rate } from "./core.js";
onmessage = ({ data: { id, kind, set, seed, N } }) => {
  if (kind === "run") { const r = simulate(set, seed); postMessage({ id, kind, r }, [r.F.buffer]); }
  else postMessage({ id, kind, r: rate(set, N, 100, seed) });
};
