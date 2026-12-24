"""Logistic regression whose risk f, minimiser theta* and curvature mu are exact.

x is uniform on K fixed points with |x| <= R = 1, and P(y=1|x) = sigmoid(<theta*, x>).
Expectations are finite sums, so f(theta) and its gradient carry no sampling error,
and theta* is the exact minimiser."""
import numpy as np

R = 1.0


def sigmoid(u):
    return 0.5 * (1 + np.tanh(u / 2))


class Logistic:
    def __init__(self, d=5, flat=1.0, K=3000, seed=0):
        """flat in (0, 1] shrinks the last coordinate of x, which lowers mu."""
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((K, d))
        x *= rng.random((K, 1)) ** (1 / d) / np.linalg.norm(x, axis=1, keepdims=True)
        x[:, -1] *= flat
        self.x, self.d, self.K = x, d, K
        self.star = np.where(np.arange(d) % 2 == 0, 1.0, -1.0) * 2 / np.sqrt(d)
        self.p = sigmoid(x @ self.star)
        H = (x * (self.p * (1 - self.p))[:, None]).T @ x / K
        self.mu = np.linalg.eigvalsh(H)[0]
        self.fstar = self.risk(self.star[None])[0]

    def risk(self, theta):
        """Exact f for each row of theta."""
        u = theta @ self.x.T
        return (np.logaddexp(0, -u) * self.p + np.logaddexp(0, u) * (1 - self.p)).mean(1)

    def grad(self, theta):
        """Exact gradient of f for each row of theta."""
        return (sigmoid(theta @ self.x.T) - self.p) @ self.x / self.K

    def excess(self, theta):
        return self.risk(theta) - self.fstar


def sgd(pb, N, reps, rng, step):
    """One pass over N observations, reps runs in parallel, from theta_0 = 0.
    step(n) is the step size at iteration n = 1..N.
    Returns the last iterate theta_N and the average of theta_0, ..., theta_{N-1}."""
    th, mean = np.zeros((reps, pb.d)), np.zeros((reps, pb.d))
    for n in range(1, N + 1):
        mean += (th - mean) / n
        i = rng.integers(pb.K, size=reps)
        x, y = pb.x[i], rng.random(reps) < pb.p[i]
        th = th - step(n) * (sigmoid(np.einsum("ij,ij->i", th, x)) - y)[:, None] * x
    return th, mean
