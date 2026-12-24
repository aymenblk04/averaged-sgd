"""Figures and animation of the README, from the files in results/."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from problem import Logistic, sigmoid

HERE = Path(__file__).parent
OUT = HERE.parent / "figures"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})


def rates():
    rows = list(csv.DictReader(open(HERE / "results" / "rates.csv")))
    get = lambda m, c: np.array([(float(r["N"]), float(r["excess"]), float(r["se"])) for r in rows
                                 if r["method"] == m and int(r["c"]) == c]).T
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3), sharey=True)
    panels = [("Step of the theorem", [("average", 1, BLUE, "Average"), ("last", 1, ORANGE, "Last iterate")]),
              ("Step 10 times larger", [("average", 10, BLUE, "Average"), ("last", 10, ORANGE, "Last iterate")]),
              ("Average, or steps that need μ", [("average", 10, BLUE, "Average, step ×10"),
               ("decreasing", 1, INK, "1/(μn), exact μ"), ("decreasing", 10, "#999999", "1/(μn), μ taken 10× too large")])]
    for ax, (title, curves) in zip(axes, panels):
        for m, c, col, lab in curves:
            n, e, s = get(m, c)
            ax.errorbar(n, e, yerr=1.96 * s, color=col, marker="o", ms=5, lw=2, capsize=2, label=lab)
        n = np.array([1e4, 3e5])
        ax.plot(n, 4e-5 * (n / 3e5) ** -1.0 * .35, ls=":", color=MUTED, lw=1.2)
        ax.annotate("slope −1", (2.2e4, 1.15e-4), color=MUTED, fontsize=9, ha="right")
        ax.set(xscale="log", yscale="log", xlabel="number of observations N", ylim=(8e-6, 1))
        ax.set_title(title, loc="left", fontsize=12)
        ax.grid(color=GRID, lw=.7)
        ax.set_axisbelow(True)
        ax.legend(loc="upper right", fontsize=9.5)
    axes[0].set_ylabel("excess risk  E f(θ) − f(θ*)")
    fig.tight_layout()
    fig.savefig(OUT / "rates.png", dpi=170)


def lemma():
    a = np.array(list(csv.reader(open(HERE / "results" / "lemma.csv")))[1:], float)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ok = a[:, 1] <= .75
    ax.axvspan(1e-6, .75, color=BLUE, alpha=.07, lw=0)
    ax.scatter(a[ok, 1], a[ok, 2], s=4, color=BLUE, label="condition satisfied", rasterized=True)
    ax.scatter(a[~ok, 1], a[~ok, 2], s=4, color=ORANGE, label="condition not satisfied", rasterized=True)
    ax.axhline(1, color=INK, lw=1.2)
    ax.annotate("above this line, the bound is false", (1.6e-3, 1.2), fontsize=10)
    ax.set(xscale="log", yscale="log", xlim=(1e-3, a[:, 1].max() * 1.6), ylim=(3e-3, a[:, 2].max() * 2),
           xlabel="R‖∇f(θ)‖ / μ   (the lemma asks for at most 3/4)", ylabel="excess risk ÷ bound of the lemma")
    ax.grid(color=GRID, lw=.7)
    ax.set_axisbelow(True)
    ax.legend(markerscale=4, loc="upper left", bbox_to_anchor=(0, .97))
    fig.tight_layout()
    fig.savefig(OUT / "lemma.png", dpi=170)


def model():
    """Simulated excess risks (points) against the quadratic model of theory/analysis.pdf (lines)."""
    from check_theory import quadratic
    rows = list(csv.DictReader(open(HERE / "results" / "rates.csv")))
    N = np.unique(np.geomspace(100, 3e5, 40).astype(int))
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), sharey=True)
    for ax, c, title in zip(axes, (1, 10), ("Step of the theorem", "Step 10 times larger")):
        q = np.array([quadratic(c, n)[:2] for n in N])
        for k, m, col, lab in ((0, "average", BLUE, "Average"), (1, "last", ORANGE, "Last iterate")):
            p = np.array([(float(r["N"]), float(r["excess"])) for r in rows if r["method"] == m and int(r["c"]) == c])
            ax.plot(N, q[:, k], color=col, lw=2, label=lab + ", model")
            ax.plot(*p.T, "o", color=col, ms=6, mec="white", mew=1, label=lab + ", simulated")
        ax.set(xscale="log", yscale="log", xlabel="number of observations N")
        ax.set_title(title, loc="left", fontsize=12)
        ax.grid(color=GRID, lw=.7)
        ax.set_axisbelow(True)
        ax.legend(loc="lower left", fontsize=9)
    axes[0].set_ylabel("excess risk")
    fig.tight_layout()
    fig.savefig(OUT / "model.png", dpi=170)


def animation(N=2000, c=10, frames=90):
    pb, rng = Logistic(d=2, K=1500, seed=1), np.random.default_rng(5)
    th, path, g = np.zeros(2), [np.zeros(2)], c / (2 * np.sqrt(N))
    for _ in range(N):
        i = rng.integers(pb.K)
        th = th - g * (sigmoid(th @ pb.x[i]) - (rng.random() < pb.p[i])) * pb.x[i]
        path.append(th)
    path = np.array(path)
    avg = np.cumsum(path[:-1], 0) / np.arange(1, N + 1)[:, None]
    ea, el = pb.excess(avg), pb.excess(path[1:])
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 4.1), dpi=85, gridspec_kw={"width_ratios": [1.05, 1]})
    lo, hi = path.min(0) - .3, path.max(0) + .3
    X, Y = np.meshgrid(np.linspace(lo[0], hi[0], 70), np.linspace(lo[1], hi[1], 70))
    Z = pb.excess(np.column_stack([X.ravel(), Y.ravel()])).reshape(X.shape)
    a.contour(X, Y, Z, levels=np.geomspace(5e-4, Z.max(), 11), colors="#c9d3de", linewidths=.9)
    a.plot(*pb.star, "*", ms=15, color=INK, zorder=5)
    a.annotate("θ*", pb.star, xytext=(9, 7), textcoords="offset points", fontsize=12)
    a.set(xticks=[], yticks=[], title="")
    a.set_title("Averaged SGD, one observation at a time", loc="left", fontsize=11)
    l1, = a.plot([], [], color=ORANGE, lw=.7, alpha=.75)
    l2, = a.plot([], [], color=BLUE, lw=2.6)
    p1, = a.plot([], [], "o", color=ORANGE, ms=6)
    p2, = a.plot([], [], "o", color=BLUE, ms=8)
    n = np.arange(1, N + 1)
    b.set(xscale="log", yscale="log", xlim=(1, N), ylim=(max(ea.min(), 1e-5) * .5, el.max() * 2), xlabel="observations used")
    b.set_title("excess risk", loc="left", fontsize=11)
    b.grid(color=GRID, lw=.7)
    m1, = b.plot([], [], color=ORANGE, lw=.9, alpha=.8, label="last iterate")
    m2, = b.plot([], [], color=BLUE, lw=2.4, label="average")
    b.legend(loc="lower left")
    fig.tight_layout()
    ks = np.unique(np.geomspace(2, N, frames).astype(int))
    ks = np.r_[ks, [N] * 22]

    def draw(k):
        l1.set_data(*path[: k + 1].T), l2.set_data(*avg[:k].T)
        p1.set_data(*path[k : k + 1].T), p2.set_data(*avg[k - 1 : k].T)
        m1.set_data(n[:k], el[:k]), m2.set_data(n[:k], ea[:k])
        return l1, l2, p1, p2, m1, m2

    FuncAnimation(fig, draw, frames=ks).save(OUT / "averaging.gif", writer=PillowWriter(fps=14))
    print("final excess risk: average", ea[-1], "last", el[-1])


if __name__ == "__main__":
    rates()
    lemma()
    model()
    animation()
