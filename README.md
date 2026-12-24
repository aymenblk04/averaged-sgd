# Averaged stochastic gradient descent

Can an algorithm that reads each observation once learn at the best rate, without knowing how curved the problem is?

**[Open the interactive demo](https://aymenblk04.github.io/averaged-sgd/)**

This repository illustrates a theorem of Francis Bach (2014) on logistic regression, with an
interactive demo and simulations that test the theorem and its key lemma.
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

## 4. Reproduce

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
python simulations/figures.py
```

| Path | Content |
|---|---|
| `docs/index.html` | Interactive demo, one file, nothing to install |
| `simulations/problem.py` | Logistic regression with exact risk, and the algorithm |
| `simulations/results/` | Numbers behind the figures |

## 5. Limitations

- One simulated problem in dimension 5; the factor 10 on the step was chosen for this problem.
- The step depends on $N$, which must be fixed in advance.
- The simulations illustrate the theorem; they do not prove it.

## Reference

F. Bach, [Adaptivity of averaged stochastic gradient descent to local strong convexity for logistic regression](https://jmlr.org/papers/v15/bach14a.html), *Journal of Machine Learning Research* 15, 2014.
