"""Four-regime AIPW signals; nuisance predictions must be out of fold.

Order is (00, 10, 01, 11). This module does not fit nuisance models,
silently clip probabilities, or provide BLP/GATES/inference.
"""

from math import fsum, isclose, isfinite

REGIMES = ((0, 0), (1, 0), (0, 1), (1, 1))


def _four_finite(values, name):
    values = tuple(float(v) for v in values)
    if len(values) != 4 or not all(isfinite(v) for v in values):
        raise ValueError(f"{name} must contain four finite numbers")
    return values


def aipw_signal(y, a, b, mu, propensity):
    """Return four regime signals for one observed outcome.

    mu and propensity contain predictions in REGIMES order. Every
    probability must be positive and their sum must equal one. Very small
    positive probabilities are retained: overlap must be diagnosed upstream.
    """
    y = float(y)
    if not isfinite(y):
        raise ValueError("y must be finite")
    if a not in (0, 1) or b not in (0, 1):
        raise ValueError("a and b must be binary")
    means = _four_finite(mu, "mu")
    probs = _four_finite(propensity, "propensity")
    if any(p <= 0 or p > 1 for p in probs):
        raise ValueError("all regime probabilities must be in (0, 1]")
    if not isclose(fsum(probs), 1.0, rel_tol=0.0, abs_tol=1e-10):
        raise ValueError("regime probabilities must sum to one")
    observed = REGIMES.index((a, b))
    result = list(means)
    result[observed] += (y - means[observed]) / probs[observed]
    if not all(isfinite(v) for v in result):
        raise ValueError("non-finite signal: inspect outcome and overlap")
    return tuple(result)


def interaction_signal(phi):
    """phi_11 - phi_10 - phi_01 + phi_00 (additive scale)."""
    p00, p10, p01, p11 = _four_finite(phi, "phi")
    return fsum((p11, -p10, -p01, p00))


def joint_signal(phi):
    """phi_11 - phi_00."""
    p00, _, _, p11 = _four_finite(phi, "phi")
    return p11 - p00
