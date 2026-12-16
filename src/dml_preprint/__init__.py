"""Four-regime AIPW/DML and honest CDDF inference for two binary treatments.

Modules:
    scores: Scalar reference AIPW signals and contrast functionals.
    estimation: Cross-fitted nuisance estimation, Neyman-orthogonal overlap
        weighting, overlap diagnostics, and honest BLP/GATES heterogeneity tests.
    simulation: Five benchmark Monte Carlo data-generating processes.
    ari: Reproducible single-strain wrapper and vectorized backend for Multiagent_ARI.
"""

from .scores import REGIMES, aipw_signal, interaction_signal, joint_signal

__all__ = [
    "REGIMES",
    "aipw_signal",
    "interaction_signal",
    "joint_signal",
]
