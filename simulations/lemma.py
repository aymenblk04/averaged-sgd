"""Numerical check of the key lemma: if R|grad f(theta)|/mu <= 3/4,
then f(theta) - f(theta*) <= 2 |grad f(theta)|^2 / mu."""
import csv
from pathlib import Path

import numpy as np

from problem import R, Logistic

rng, rows = np.random.default_rng(0), []
for flat in (1.0, 0.45, 0.2):
    pb = Logistic(flat=flat)
    u = rng.standard_normal((4000, pb.d))
    u[:2000, :-1] *= 0.05                      # half of the directions close to the flattest one
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    th = pb.star + u * 10 ** rng.uniform(-2, 3, (4000, 1))
    g = np.linalg.norm(pb.grad(th), axis=1)
    for a, b in zip(R * g / pb.mu, pb.excess(th) / (2 * g**2 / pb.mu)):
        rows.append((round(pb.mu, 5), f"{a:.4e}", f"{b:.4e}"))
with open(Path(__file__).parent / "results" / "lemma.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(("mu", "condition", "ratio"))
    w.writerows(rows)
a = np.array(rows, float)
ok = a[:, 1] <= 0.75
print("condition true:", ok.sum(), "points, largest ratio", a[ok, 2].max())
print("condition false:", (~ok).sum(), "points, bound violated for", (a[~ok, 2] > 1).sum(),
      "| smallest condition value among violations", a[(a[:, 2] > 1), 1].min() if (a[:, 2] > 1).any() else None)
