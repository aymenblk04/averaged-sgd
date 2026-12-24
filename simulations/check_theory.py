"""Numerical check of the inequalities proved in theory/analysis.pdf, and of the
quadratic model of its section 7 against the simulated excess risks."""
import csv
from pathlib import Path

import numpy as np

from problem import R, Logistic, sigmoid

HERE = Path(__file__).parent
pb = Logistic()
delta = np.linalg.norm(pb.star)                       # theta_0 = 0
D = R**2 * delta**2 + 0.25
C = D + 5 * np.sqrt(D) + 1


def moments(N, reps, seed):
    """Second moments of A_N, of grad f(average), and of the gap of Lemma 6."""
    rng, g = np.random.default_rng(seed), 1 / (2 * R**2 * np.sqrt(N))
    th = np.zeros((reps, pb.d))
    s_th, s_f, s_g = np.zeros_like(th), np.zeros(reps), np.zeros_like(th)
    for _ in range(N):
        s_th += th
        s_f += pb.excess(th)
        s_g += pb.grad(th)
        i = rng.integers(pb.K, size=reps)
        x, y = pb.x[i], rng.random(reps) < pb.p[i]
        th = th - g * (sigmoid((th * x).sum(1)) - y)[:, None] * x
    avg, A = s_th / N, s_f / N
    G = pb.grad(avg)
    gap = np.linalg.norm(G - s_g / N, axis=1)
    lemma6 = R * (A - pb.excess(avg))
    return dict(N=N, risk=pb.excess(avg).mean(), convex_bound=D / np.sqrt(N),
                A_l2=np.sqrt((A**2).mean()), A_bound=(D + np.sqrt(D)) / np.sqrt(N),
                grad_l2=np.sqrt((G**2).sum(1).mean()), grad_bound=R * C / np.sqrt(N),
                worst_lemma6=(gap / lemma6).max(), fast_bound=10 / 3 * C**2 * R**2 / (pb.mu * N))


def quadratic(c, N):
    """Exact excess risks of the average and of the last iterate in the quadratic model."""
    H = (pb.x * (pb.p * (1 - pb.p))[:, None]).T @ pb.x / pb.K
    h, U = np.linalg.eigh(H)
    b, g = U.T @ pb.star, c / (2 * R**2 * np.sqrt(N))
    r = 1 - g * h
    j = np.arange(1, N)[:, None]
    avg = 0.5 * (h * ((1 - r**N) / (g * h * N) * b) ** 2).sum() + 0.5 * ((1 - r ** (N - j)) ** 2).sum() / N**2
    last = 0.5 * (h * r ** (2 * N) * b**2).sum() + 0.5 * g * (h / (2 - g * h) * (1 - r ** (2 * N))).sum()
    return avg, last, h, b


if __name__ == "__main__":
    print(f"D = {D:.3f}, C = {C:.2f}, mu = {pb.mu:.4f}")
    rows = [moments(N, 40, N) for N in (100, 1000, 4000)]
    for r in rows:
        print({k: float(f"{v:.3g}") for k, v in r.items()})
        assert r["risk"] <= min(r["convex_bound"], r["fast_bound"]) and r["A_l2"] <= r["A_bound"]
        assert r["grad_l2"] <= r["grad_bound"] and r["worst_lemma6"] <= 1
    sim = {(r["method"], int(r["c"]), int(r["N"])): float(r["excess"]) for r in csv.DictReader(open(HERE / "results" / "rates.csv"))}
    out = []
    for c in (1, 10):
        for N in (100, 1000, 10000, 100000, 300000):
            a, l, h, b = quadratic(c, N)
            out.append((c, N, f"{a:.3e}", f"{sim['average', c, N]:.3e}", f"{l:.3e}", f"{sim['last', c, N]:.3e}"))
            print(*out[-1])
    B, tr = (b**2 / h).sum(), h.sum()
    for c in (1, 10):
        print("c =", c, "bias constant", 2 * R**4 * B / c**2, "variance constant", pb.d / 2, "last", c * tr / (8 * R**2),
              "crossover N", (8 * R**2 / (c * tr) * (2 * R**4 * B / c**2 + pb.d / 2)) ** 2)
    with open(HERE / "results" / "quadratic_model.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("c", "N", "average_model", "average_simulated", "last_model", "last_simulated"))
        w.writerows(out)
