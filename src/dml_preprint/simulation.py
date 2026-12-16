"""Five benchmark data-generating processes and exact overlap population truths."""

from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import softmax

from .estimation import CONTRASTS

SCENARIOS: list[str] = [
    "randomized",
    "observed_confounding",
    "weak_overlap",
    "collider",
    "hidden_confounder",
]


def probability(x: np.ndarray, u: Any, scenario: str) -> np.ndarray:
    """Compute multinomial regime assignment probabilities for a scenario."""
    x1, x2 = x[:, 0], x[:, 1]
    logits = np.zeros((len(x), 4))
    if scenario in ("observed_confounding", "weak_overlap", "hidden_confounder"):
        logits[:, 1] = 0.5 * x1
        logits[:, 2] = -0.5 * x2
        logits[:, 3] = 0.5 * x1 - 0.5 * x2
    if scenario == "weak_overlap":
        logits[:, 3] += -3.0 - 2.0 * x1
    if scenario == "hidden_confounder":
        logits[:, 3] += u
    return softmax(logits, axis=1)


def mean_functions(x: np.ndarray) -> np.ndarray:
    """Return conditional mean potential outcomes m(X) in order (00, 10, 01, 11)."""
    a, b, z = x[:, 0], x[:, 1], x[:, 2]
    f = 1.0 + a + b * b + 0.5 * z
    alpha = 1.0 + 0.5 * a
    beta = 0.5 - 0.5 * b
    tau = 0.5 + a - b + 0.5 * a * b
    return np.column_stack([f, f + alpha, f + beta, f + alpha + beta + tau])


def generate(n: int, seed: int, scenario: str) -> dict[str, np.ndarray]:
    """Generate a synthetic sample of size n under one of the five scenarios."""
    rng = np.random.default_rng(seed)
    x = np.column_stack([rng.uniform(-1, 1, (n, 2)), rng.binomial(1, 0.5, n)])
    u = rng.normal(size=n)
    eps = rng.normal(size=n)
    nu = rng.normal(size=n)
    p = probability(x, u, scenario)
    # Last cumsum column may round slightly below 1, so slice [:3].
    d = (rng.uniform(size=n)[:, None] > np.cumsum(p, axis=1)[:, :3]).sum(1)
    mu = mean_functions(x)
    kappa = int(scenario in ("collider", "hidden_confounder"))
    mu_full = mu + kappa * u[:, None]
    y = mu_full[np.arange(n), d] + eps
    collider = (d == 3) + u + nu
    return {
        "x": x,
        "u": u,
        "d": d,
        "y": y,
        "p": p,
        "mu": mu_full,
        "collider": collider,
        "tau": mu @ CONTRASTS["interaction"],
    }


def overlap_truth(scenario: str, contrast: str = "interaction", order: int = 100) -> float:
    """Compute exact overlap-weighted target contrast theta_h via Gauss-Legendre quadrature."""
    q, w = leggauss(order)
    a, b = np.meshgrid(q, q)
    wa, wb = np.meshgrid(w, w)
    x = np.column_stack([a.ravel(), b.ravel(), np.zeros(order * order)])
    weights = (wa * wb).ravel() / 4.0
    p = probability(x, 0, scenario)
    h = 1.0 / (1.0 / p).sum(1)
    tau = mean_functions(x) @ CONTRASTS[contrast]
    return float(np.sum(weights * h * tau) / np.sum(weights * h))
