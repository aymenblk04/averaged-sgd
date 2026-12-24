"""Excess risk against N: averaged SGD, last iterate, and steps 1/(mu n)."""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from problem import R, Logistic, sgd

NS, REPS = (100, 300, 1000, 3000, 10000, 30000, 100000, 300000), 200


def run(job):
    kind, c, N = job
    pb, rng = Logistic(), np.random.default_rng([int(10 * c), N, kind == "constant"])
    if kind == "constant":                         # gamma = c / (2 R^2 sqrt(N))
        last, avg = sgd(pb, N, REPS, rng, lambda n: c / (2 * R**2 * np.sqrt(N)))
        res = [("average", avg), ("last", last)]
    else:                                          # gamma_n = 1 / (c mu n)
        res = [("decreasing", sgd(pb, N, REPS, rng, lambda n: 1 / (c * pb.mu * n))[0])]
    out = []
    for name, th in res:
        e = pb.excess(th)
        out.append(dict(method=name, c=c, N=N, excess=f"{e.mean():.4e}", se=f"{e.std(ddof=1) / np.sqrt(REPS):.1e}"))
    return out


if __name__ == "__main__":
    jobs = [(k, c, n) for n in NS[::-1] for k, c in (("constant", 1), ("constant", 10), ("decreasing", 1), ("decreasing", 10))]
    with ProcessPoolExecutor() as ex:
        rows = [r for rs in ex.map(run, jobs) for r in rs]
    rows.sort(key=lambda r: (r["method"], r["c"], r["N"]))
    with open(Path(__file__).parent / "results" / "rates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("mu =", Logistic().mu)
    for r in rows:
        print(*r.values())
