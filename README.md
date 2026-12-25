# Averaged stochastic gradient descent

Can an algorithm that reads each observation once learn at the best rate, without knowing how curved the problem is?

**[Open the interactive demo](https://aymenblk04.github.io/averaged-sgd/)**

[![300 runs of stochastic gradient descent in a valley, and the averages of their paths](docs/preview.png)](https://aymenblk04.github.io/averaged-sgd/)

*The demo: 300 runs go down the same risk. Orange: where each run is now. Blue: the average of its path.
You choose the step, the curvature, the number of observations and the starting point.*

This repository illustrates a theorem of Francis Bach (2014) on logistic regression, with an
interactive demo, simulations and a [complete proof](theory/analysis.pdf).
It extends a presentation I gave of the article in a course on high-dimensional learning.

![Path of stochastic gradient descent and of its average, with the excess risk](figures/averaging.gif)

*One run with 2,000 observations and a step 10 times larger than in the theorem. Orange: the current point. Blue: the average of all
points so far. The star is the minimum.*

## 1. The theorem

- $(x, y)$ is an observation, with $\lVert x \rVert \le R$ and $y \in \{-1, 1\}$.
- $f(\theta) = \mathbb{E} \log(1 + e^{-y \langle \theta, x \rangle})$ is the **risk** of the parameter $\theta$, and $\theta_{\ast}$ its minimiser.
- $\mu > 0$ is the smallest eigenvalue of the Hessian $\nabla^2 f(\theta_{\ast})$: the **curvature at the minimum**.
- $g_n$ is the gradient of the loss of the $n$-th observation at $\theta_{n-1}$.

The algorithm uses $N$ observations, once each, with a constant step $\gamma$, and returns the average $\bar\theta_N$:

$$\theta_n = \theta_{n-1} - \gamma g_n, \qquad \gamma = \frac{1}{2R^2\sqrt{N}}, \qquad \bar\theta_N = \frac{1}{N}\sum_{k=0}^{N-1} \theta_k.$$

**Theorem (Bach, 2014).** Up to a factor that depends on $R \lVert \theta_0 - \theta_{\ast} \rVert$,

$$\mathbb{E} f(\bar\theta_N) - f(\theta_{\ast}) \lesssim \min\left(\frac{1}{\sqrt{N}},\ \frac{R^2}{\mu N}\right).$$

The step does not use $\mu$: the algorithm **adapts** to the curvature. The classical step $1/(\mu n)$ needs to know it, and
assumes that $f$ is strongly convex everywhere, which is false for logistic regression.

## 2. Simulations

Everything is simulated from a known model, so $\theta_{\ast}$, $\mu$ and the excess risk $f(\theta) - f(\theta_{\ast})$ are exact.
Dimension 5, $R = 1$, $\mu = 0.026$, 200 runs per point; bars are 95% Monte Carlo errors.

![Excess risk against the number of observations for several step sizes](figures/rates.png)

- **Left, step of the theorem.** The average speeds up from a slow start to a slope close to −1. But the last iterate is better up to
  $N = 300{,}000$: the average is slow to forget the starting point. This does not contradict the theorem, which gives an upper bound.
- **Middle, step 10 times larger.** The average follows the slope −1 and the last iterate only −1/2. At $N = 300{,}000$, the average
  is 22 times better.
- **Right, cost of not knowing** $\mu$. With the exact $\mu$, the step $1/(\mu n)$ is very bad at first, then slightly better than the average. With a
  value 10 times too large, it is about 380 times worse than the average at $N = 300{,}000$.

## 3. The key lemma

**Lemma.** If $R \lVert \nabla f(\theta) \rVert / \mu \le 3/4$, then $f(\theta) - f(\theta_{\ast}) \le 2 \lVert \nabla f(\theta) \rVert^2 / \mu$.

A small gradient means a small excess risk, using the curvature at $\theta_{\ast}$ only. The reason is that the curvature of the logistic
loss cannot collapse: along a segment, it decreases at most exponentially (self-concordance).

![Ratio of the excess risk to the bound of the lemma, for 12,000 points](figures/lemma.png)

Among 12,000 points $\theta$, the bound holds for the 3,356 that satisfy the condition, with a ratio of at most 0.27.
Without the condition it can be false, by a factor of up to about 90: some condition is needed, but 3/4 is cautious: the first failure
appears at 3.5 in this experiment.

## 4. Mathematical analysis

**[Read the complete proof (PDF, 7 pages)](theory/analysis.pdf)**

The note proves the theorem line by line, in expectation and with explicit constants. With $D = R^2 \lVert \theta_0 - \theta_{\ast} \rVert^2 + 1/4$ and $C = D + 5\sqrt{D} + 1$:

$$\mathbb{E} f(\bar\theta_N) - f(\theta_{\ast}) \le \min\left(\frac{D}{\sqrt{N}},\ \frac{10}{3} \frac{C^2 R^2}{\mu N}\right).$$

| Step | What is proved |
|---|---|
| Classical result | Rate $1/n$ with the step $1/(\mu n)$, and why its assumption fails for logistic regression |
| Key lemma | A small gradient gives a small excess risk, using the curvature at the minimum only |
| Convex bound | Rate $1/\sqrt{N}$, without curvature |
| Role of the average | The gradient at the average is of order $1/\sqrt{N}$: noises average out, steps telescope, self-concordance controls the rest |
| Fast rate | Key lemma when the gradient is small, Cauchy–Schwarz otherwise |
| Average or last iterate | Exact excess risks of both in a quadratic model |

The last step explains the simulations. The average divides the noise by $N$, but it forgets the starting point only like $1/N$. With the
step of the theorem, that memory is 99% of its limiting error in our example, and the model puts the crossover with the last iterate near $N = 2 \times 10^8$.

![Excess risk in the quadratic model and in the simulations](figures/model.png)

*Lines: exact formulas of the quadratic model, nothing is fitted. Points: simulated logistic regression.*

## 5. Reproduce

```bash
pip install -r requirements.txt
```

```bash
python simulations/rates.py
```

```bash
python simulations/lemma.py
```

```bash
python simulations/check_theory.py
```

```bash
python simulations/figures.py
```

To open the demo locally, then to test its computations (Node 22):

```bash
python -m http.server -d docs
```

```bash
node --test tests/test_core.mjs
```

| Path | Content |
|---|---|
| `docs/` | Interactive demo: `core.js` computes, `scene.js` draws in 3D, `app.js` is the page |
| `simulations/site.py` | Writes the results of the study for the demo |
| `simulations/problem.py` | Logistic regression with exact risk, and the algorithm |
| `simulations/check_theory.py` | Numerical check of each inequality of the note, and the quadratic model |
| `theory/` | Proofs, PDF and LaTeX source |
| `simulations/results/` | Numbers behind the figures |

## 6. Limitations

- One simulated problem in dimension 5; the factor 10 on the step was chosen for this problem.
- The step depends on $N$, which must be fixed in advance.
- The bounds hold but are far from tight: the theorem gives a rate, not a good estimate of the error.

## Reference

F. Bach, [Adaptivity of averaged stochastic gradient descent to local strong convexity for logistic regression](https://jmlr.org/papers/v15/bach14a.html), *Journal of Machine Learning Research* 15, 2014.
