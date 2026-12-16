#!/usr/bin/env python3
"""Monte Carlo orthogonality ablation on the weak_overlap DGP.

Compares naive plug-in overlap-weighted AIPW (using known=True with estimated
propensities) against the Neyman-orthogonal corrected overlap estimator
(known=False, multiplying the regression contrast by h(e)^2 / e_D^2). Both
estimators target the exact same harmonic-mean overlap estimand theta_h.
"""

import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import argparse
import json
from pathlib import Path
import sys
import time

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dml_preprint.estimation import CONTRASTS, overlap, regressor
from dml_preprint.simulation import generate, overlap_truth

LEARNER_CONFIGS: list[tuple[str, int, int]] = [
    ("logistic_c1", 500, 500),
    ("logistic_c1", 1000, 500),
    ("logistic_c1", 2000, 500),
    ("logistic_c005", 1000, 500),
    ("logistic_c002", 1000, 500),
    ("hgb_propensity", 1000, 250),
]

LEARNER_INDEX = {
    "logistic_c1": 0,
    "logistic_c005": 1,
    "logistic_c002": 2,
    "hgb_propensity": 3,
}


def build_propensity_model(learner: str, seed: int):
    """Instantiate the propensity classifier for the given ablation arm."""
    if learner == "logistic_c1":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1500))
    if learner == "logistic_c005":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=1500))
    if learner == "logistic_c002":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.02, max_iter=1500))
    if learner == "hgb_propensity":
        return HistGradientBoostingClassifier(
            max_iter=40,
            max_leaf_nodes=12,
            learning_rate=0.05,
            min_samples_leaf=30,
            l2_regularization=2.0,
            random_state=seed,
        )
    raise ValueError(f"Unknown propensity learner: {learner}")


def run_one(learner: str, n: int, rep: int, truths: dict[str, float]) -> list[dict]:
    """Run one Monte Carlo replication comparing naive vs corrected overlap-DML."""
    seed = 4_100_000_000 + LEARNER_INDEX[learner] * 10_000_000 + n * 1000 + rep
    z = generate(n, seed, "weak_overlap")
    x, d, y = z["x"], z["d"], z["y"]
    base = {
        "propensity_learner": learner,
        "n": n,
        "rep": rep,
        "seed": seed,
    }

    if np.bincount(d, minlength=4).min() < 5:
        return [{**base, "error": "ValueError('Fewer than 5 observations in rare regime')"}]

    try:
        mu = np.empty((n, 4))
        e = np.empty((n, 4))
        splitter = StratifiedKFold(5, shuffle=True, random_state=seed)
        for f, (tr, te) in enumerate(splitter.split(np.zeros(n), d)):
            for j in range(4):
                idx = tr[d[tr] == j]
                model = regressor("poly", seed + f + j)
                model.fit(x[idx], y[idx])
                mu[te, j] = model.predict(x[te])
            p_model = build_propensity_model(learner, seed + f)
            p_model.fit(x[tr], d[tr])
            e[te] = p_model.predict_proba(x[te])

        if np.any(e <= 0) or not np.allclose(e.sum(1), 1.0):
            return [{**base, "error": "ValueError('Zero or non-normalized propensity predicted')"}]

        rows: list[dict] = []
        for cn, c_vec in CONTRASTS.items():
            truth = truths[cn]
            for method, known_flag in [("naive_overlap", True), ("corrected_overlap", False)]:
                res = overlap(y, d, mu, e, c_vec, known=known_flag)
                rows.append(
                    {
                        **base,
                        "method": method,
                        "contrast": cn,
                        "truth": truth,
                        **res,
                        "error": None,
                    }
                )
        return rows
    except Exception as err:
        return [{**base, "error": repr(err)}]


def summarize_ablation(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate bias, RMSE, empirical coverage, and CI length per configuration."""
    fail_counts = (
        df[df.error.notna()]
        .groupby(["propensity_learner", "n"])
        .size()
        .to_dict()
    )
    ok = df[df.error.isna()].copy()
    group_cols = ["propensity_learner", "n", "method", "contrast"]

    rows = []
    for key, g in ok.groupby(group_cols):
        err = g.estimate - g.truth
        cover = (g.lo <= g.truth) & (g.hi >= g.truth)
        r_ok = len(g)
        failed = int(fail_counts.get((key[0], key[1]), 0))
        rows.append(
            {
                "propensity_learner": key[0],
                "n": int(key[1]),
                "method": key[2],
                "contrast": key[3],
                "R": r_ok,
                "failed": failed,
                "truth": float(g.truth.iloc[0]),
                "bias": float(err.mean()),
                "bias_mcse": float(err.std(ddof=1) / np.sqrt(r_ok)),
                "rmse": float(np.sqrt(np.mean(err * err))),
                "coverage": float(cover.mean()),
                "coverage_mcse": float(np.sqrt(cover.mean() * (1.0 - cover.mean()) / r_ok)),
                "ci_length": float((g.hi - g.lo).mean()),
                "mean_se": float(g.se.mean()),
                "empirical_sd": float(g.estimate.std(ddof=1)),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    raw_path = ROOT / "output/results/overlap_ablation.csv"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    truths = {cn: overlap_truth("weak_overlap", cn) for cn in CONTRASTS}

    if args.summarize_only:
        df = pd.read_csv(raw_path, low_memory=False)
        elapsed = 0.0
    else:
        if raw_path.exists() and not args.overwrite:
            raise SystemExit(f"Refusing to overwrite {raw_path}; pass --overwrite to rerun.")
        jobs = [
            (learner, n, rep)
            for learner, n, reps in LEARNER_CONFIGS
            for rep in range(reps)
        ]
        start = time.perf_counter()
        results = Parallel(n_jobs=args.jobs, verbose=5)(
            delayed(run_one)(learner, n, rep, truths) for learner, n, rep in jobs
        )
        df = pd.DataFrame([row for batch in results for row in batch])
        df.to_csv(raw_path, index=False)
        elapsed = time.perf_counter() - start

    failures = df[df.error.notna()]
    failures.to_csv(ROOT / "tables/overlap_ablation_failures.csv", index=False)

    summary = summarize_ablation(df)
    summary.to_csv(ROOT / "tables/overlap_ablation_summary.csv", index=False)

    meta = {
        "seconds": elapsed,
        "jobs": sum(r for _, _, r in LEARNER_CONFIGS),
        "rows": len(df),
        "failed_runs": int(len(failures)),
        "truths": truths,
        "configs": [
            {"propensity_learner": l, "n": n, "reps": r}
            for l, n, r in LEARNER_CONFIGS
        ],
    }
    raw_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(summary[summary.contrast == "interaction"].to_string(index=False))


if __name__ == "__main__":
    main()
