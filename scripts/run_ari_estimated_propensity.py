#!/usr/bin/env python3
"""Estimated-propensity DML and overlap ablation on Multiagent_ARI weak-overlap data.

Uses the frozen data_processed/ari_observed_weak.csv (n = 200 scenarios) and
tables/ari_reference.csv without modifying any frozen primary result files.
"""

import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dml_preprint.estimation import CONTRASTS, average, crossfit, diagnostics, overlap, signals

XCOL = ["alpha", "lmbd", "baseline_teen", "baseline_old", "initial"]


def main() -> None:
    obs = pd.read_csv(ROOT / "data_processed/ari_observed_weak.csv")
    ref = pd.read_csv(ROOT / "tables/ari_reference.csv")

    x = obs[XCOL].to_numpy()
    d = obs["D"].to_numpy()
    y = obs["Y"].to_numpy()
    p_true = obs[["p0", "p1", "p2", "p3"]].to_numpy()
    h_true = 1.0 / (1.0 / p_true).sum(1)
    ref_arms = ref[["mu0", "mu1", "mu2", "mu3"]].to_numpy()

    mu_est, e_est, _ = crossfit(x, d, y, kind="ridge", known_p=None, seed=821002)
    phi_est = signals(y, d, mu_est, e_est)
    diag = diagnostics(d, e_est)

    rows = []
    for cn, cc in CONTRASTS.items():
        t_vec = ref_arms @ cc
        ref_pop = float(t_vec.mean())
        ref_ow = float(np.sum(h_true * t_vec) / h_true.sum())

        rows.append(
            {
                "assignment": "weak_estimated_propensity",
                "target": "population",
                "estimator": "population_dml",
                "contrast": cn,
                "reference": ref_pop,
                **average(phi_est, cc),
                **diag,
            }
        )
        rows.append(
            {
                "assignment": "weak_estimated_propensity",
                "target": "overlap",
                "estimator": "overlap_naive",
                "contrast": cn,
                "reference": ref_ow,
                **overlap(y, d, mu_est, e_est, cc, known=True),
                **diag,
            }
        )
        rows.append(
            {
                "assignment": "weak_estimated_propensity",
                "target": "overlap",
                "estimator": "overlap_corrected",
                "contrast": cn,
                "reference": ref_ow,
                **overlap(y, d, mu_est, e_est, cc, known=False),
                **diag,
            }
        )

    out = pd.DataFrame(rows)
    out_path = ROOT / "tables/ari_estimated_propensity.csv"
    out.to_csv(out_path, index=False)
    print(out[["contrast", "estimator", "target", "estimate", "se", "lo", "hi", "reference"]].to_string(index=False))


if __name__ == "__main__":
    main()
