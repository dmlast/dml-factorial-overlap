"""Four-regime Double/Debiased Machine Learning and honest CDDF inference.

Regimes are ordered as (00, 10, 01, 11), encoded as D = A + 2*B in {0, 1, 2, 3}.
Propensities are never silently clipped; low-overlap regimes are flagged via
effective sample size (ESS) diagnostics and handled with Neyman-orthogonal
overlap weighting.
"""

from typing import Any, Optional

import numpy as np
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

CONTRASTS: dict[str, np.ndarray] = {
    "interaction": np.array([1.0, -1.0, -1.0, 1.0]),
    "joint": np.array([-1.0, 0.0, 0.0, 1.0]),
}


def take(x: Any, i: Any) -> Any:
    """Index into either a pandas DataFrame/Series or a NumPy array."""
    return x.iloc[i] if hasattr(x, "iloc") else x[i]


def regressor(kind: str = "ridge", seed: int = 0, binary: bool = False):
    """Build an outcome regression pipeline for a given learner specification."""
    if kind == "boost":
        return make_pipeline(
            SimpleImputer(add_indicator=True),
            HistGradientBoostingRegressor(
                max_iter=100,
                max_leaf_nodes=15,
                learning_rate=0.05,
                min_samples_leaf=30,
                l2_regularization=1,
                random_state=seed,
            ),
        )
    steps: list[Any] = [SimpleImputer(add_indicator=True), StandardScaler()]
    if kind == "poly":
        steps.append(PolynomialFeatures(2, include_bias=False))
    alpha = 1.0 if kind == "ridge" else 0.01
    return make_pipeline(*steps, Ridge(alpha=alpha))


def fit_predict(
    X: Any,
    d: Any,
    y: Any,
    Xtest: Any,
    kind: str = "ridge",
    known_p: Optional[Any] = None,
    seed: int = 0,
    binary: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit arm-specific outcome models and propensity model on train, predict on test."""
    d_arr = np.asarray(d)
    y_arr = np.asarray(y)
    n_test = len(Xtest)
    if set(np.unique(d_arr)) != set(range(4)):
        raise ValueError("Missing one or more treatment regimes in training fold")

    mu = np.empty((n_test, 4))
    for j in range(4):
        idx = np.flatnonzero(d_arr == j)
        model = regressor(kind, seed + j, binary)
        model.fit(take(X, idx), y_arr[idx])
        mu[:, j] = model.predict(Xtest)

    if binary:
        mu = np.clip(mu, 0, 1)

    if known_p is not None:
        e = np.broadcast_to(np.asarray(known_p), (n_test, 4)).copy()
    else:
        propensity_model = make_pipeline(
            SimpleImputer(add_indicator=True),
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=1500),
        )
        propensity_model.fit(X, d_arr)
        e = propensity_model.predict_proba(Xtest)

    if np.any(e <= 0) or not np.allclose(e.sum(1), 1):
        raise ValueError("Invalid propensity probabilities: must be strictly positive and sum to 1")
    return mu, e


def crossfit(
    X: Any,
    d: Any,
    y: Any,
    kind: str = "ridge",
    known_p: Optional[Any] = None,
    seed: int = 20261016,
    k: int = 5,
    binary: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute K-fold stratified out-of-fold outcome and propensity predictions."""
    d_arr = np.asarray(d)
    y_arr = np.asarray(y)
    if np.bincount(d_arr, minlength=4).min() < k:
        raise ValueError("Fewer than K observations in at least one treatment regime")

    mu = np.empty((len(y_arr), 4))
    e = np.empty_like(mu)
    fold = np.full(len(y_arr), -1)

    splitter = StratifiedKFold(k, shuffle=True, random_state=seed)
    for f, (tr, te) in enumerate(splitter.split(np.zeros(len(y_arr)), d_arr)):
        assert not np.intersect1d(tr, te).size
        mu[te], e[te] = fit_predict(
            take(X, tr),
            d_arr[tr],
            y_arr[tr],
            take(X, te),
            kind,
            known_p,
            seed + f,
            binary,
        )
        fold[te] = f
    return mu, e, fold


def signals(y: Any, d: Any, mu: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Construct the 4-regime AIPW pseudo-outcome matrix of shape (n, 4)."""
    y_arr = np.asarray(y)
    d_arr = np.asarray(d, dtype=int)
    if mu.shape != e.shape or mu.shape != (len(y_arr), 4):
        raise ValueError("Shape mismatch between y, mu, and e")
    if (
        not np.isfinite(mu).all()
        or not np.isfinite(y_arr).all()
        or not np.isfinite(e).all()
        or np.any(e <= 0)
        or not np.allclose(e.sum(1), 1)
    ):
        raise ValueError("Non-finite inputs or invalid propensity probabilities")

    phi = mu.copy()
    idx = np.arange(len(y_arr))
    phi[idx, d_arr] += (y_arr - mu[idx, d_arr]) / e[idx, d_arr]
    return phi


def summarize(
    value: float,
    influence: Any,
    alpha: float = 0.05,
    clusters: Optional[Any] = None,
) -> dict[str, Any]:
    """Compute Wald confidence interval and two-sided p-value from influence values."""
    inf_arr = np.asarray(influence)
    n = len(inf_arr)
    if clusters is None:
        se = np.std(inf_arr, ddof=1) / np.sqrt(n)
    else:
        _, idx = np.unique(clusters, return_inverse=True)
        n_clusters = idx.max() + 1
        if n_clusters < 2:
            raise ValueError("At least two clusters are required for cluster-robust inference")
        cluster_sums = np.bincount(idx, weights=inf_arr - inf_arr.mean())
        se = np.sqrt(n_clusters / (n_clusters - 1) * np.sum(cluster_sums * cluster_sums) / n**2)

    z = norm.ppf(1 - alpha / 2)
    p_val = float(2 * norm.sf(abs(value / se))) if se > 0 else float(value == 0)
    return {
        "estimate": float(value),
        "se": float(se),
        "lo": float(value - z * se),
        "hi": float(value + z * se),
        "p": p_val,
        "n": n,
    }


def average(phi: np.ndarray, c: np.ndarray) -> dict[str, Any]:
    """Estimate the population average contrast c' E[Y(.)] from AIPW signals."""
    v = phi @ c
    return summarize(v.mean(), v - v.mean())


def overlap(
    y: Any,
    d: Any,
    mu: np.ndarray,
    e: np.ndarray,
    c: np.ndarray,
    known: bool = False,
) -> dict[str, Any]:
    """Estimate the harmonic-mean overlap-weighted contrast theta_h.

    When ``known=False`` (estimated propensities), applies the Neyman-orthogonal
    correction multiplying the regression contrast by h(e)^2 / e_D^2 so the
    first-order Gateaux derivative with respect to e vanishes.
    """
    phi = signals(y, d, mu, e) @ c
    h = 1.0 / (1.0 / e).sum(1)
    if known:
        theta = np.sum(h * phi) / h.sum()
        influence = h * (phi - theta) / h.mean()
    else:
        tau = mu @ c
        ed = e[np.arange(len(d)), d]
        w = h * h / (ed * ed)
        theta = np.sum(h * (phi - tau) + w * tau) / w.sum()
        influence = (h * (phi - tau) + w * (tau - theta)) / w.mean()
    return summarize(theta, influence)


def diagnostics(d: Any, e: np.ndarray) -> dict[str, float]:
    """Compute propensity tail diagnostics and regime-specific effective sample sizes."""
    h = 1.0 / (1.0 / e).sum(1)
    out: dict[str, float] = {
        "min_e": float(e.min()),
        "p01_e11": float(np.quantile(e[:, 3], 0.01)),
        "median_e11": float(np.median(e[:, 3])),
        "fraction_e11_lt_01": float(np.mean(e[:, 3] < 0.01)),
        "mean_h": float(h.mean()),
    }
    for j in range(4):
        w = h[d == j] / e[d == j, j]
        out[f"ess{j}"] = float(w.sum() ** 2 / (w @ w)) if len(w) else 0.0
    return out


def heterogeneity(
    phi: Any,
    s: Any,
    cuts: Any,
    clusters: Optional[Any] = None,
) -> dict[str, Any]:
    """Estimate honest BLP slope and tertile GATES on an independent sample."""
    phi_arr = np.asarray(phi)
    s_arr = np.asarray(s)
    z = s_arr - s_arr.mean()
    var_s = np.mean(z * z)
    out: dict[str, Any] = {
        "mean": summarize(phi_arr.mean(), phi_arr - phi_arr.mean(), clusters=clusters),
    }
    if var_s < 1e-14:
        return {**out, "status": "degenerate_proxy"}

    slope = np.mean(z * (phi_arr - phi_arr.mean())) / var_s
    inf_blp = z * (phi_arr - phi_arr.mean() - slope * z) / var_s
    out["blp"] = summarize(slope, inf_blp, clusters=clusters)

    if len(np.unique(cuts)) < 2:
        return {**out, "status": "coincident_cutoffs"}

    groups = np.searchsorted(cuts, s_arr, side="left")
    ifs = []
    gates = []
    for j in range(3):
        mask = groups == j
        if mask.sum() < 2:
            return {**out, "status": "empty_or_singleton_group"}
        val = phi_arr[mask].mean()
        ig = mask * (phi_arr - val) / mask.mean()
        ifs.append(ig)
        row = summarize(val, ig, alpha=0.05 / 3, clusters=clusters)
        row["count"] = int(mask.sum())
        gates.append(row)

    out["gates"] = gates
    out["gap"] = summarize(
        gates[2]["estimate"] - gates[0]["estimate"],
        ifs[2] - ifs[0],
        clusters=clusters,
    )
    p_vals = np.array([out["blp"]["p"], out["gap"]["p"]])
    order = np.argsort(p_vals)
    adjust = np.minimum(1, np.maximum.accumulate(p_vals[order] * [2, 1]))
    inv = np.argsort(order)
    out["holm_p_blp"], out["holm_p_gap"] = map(float, adjust[inv])
    out["status"] = "ok"
    out["cutoffs"] = list(map(float, cuts))
    return out


def honest_hte(
    X: Any,
    d: Any,
    y: Any,
    kind: str = "ridge",
    known_p: Optional[Any] = None,
    seed: int = 20261016,
    c: Optional[np.ndarray] = None,
    binary: bool = False,
    clusters: Optional[Any] = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the full 50/50 split honest CDDF BLP/GATES pipeline for four regimes."""
    if c is None:
        c = CONTRASTS["interaction"]
    d_arr = np.asarray(d)
    y_arr = np.asarray(y)
    idx = np.arange(len(y_arr))
    aux, main = train_test_split(idx, test_size=0.5, random_state=seed, stratify=d_arr)

    mu_aux, e_aux, fold = crossfit(
        take(X, aux),
        d_arr[aux],
        y_arr[aux],
        kind,
        known_p,
        seed,
        binary=binary,
    )
    pseudo = signals(y_arr[aux], d_arr[aux], mu_aux, e_aux) @ c

    proxy = make_pipeline(
        SimpleImputer(add_indicator=True),
        RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=max(20, len(aux) // 30),
            max_features=0.8,
            random_state=seed,
            n_jobs=1,
        ),
    )
    proxy.fit(take(X, aux), pseudo)
    cuts = np.quantile(proxy.predict(take(X, aux)), [1 / 3, 2 / 3], method="inverted_cdf")

    s_main = proxy.predict(take(X, main))
    mu_main, e_main = fit_predict(
        take(X, aux),
        d_arr[aux],
        y_arr[aux],
        take(X, main),
        kind,
        known_p,
        seed,
        binary,
    )
    phi_main = signals(y_arr[main], d_arr[main], mu_main, e_main) @ c

    main_clusters = None if clusters is None else np.asarray(clusters)[main]
    out = heterogeneity(phi_main, s_main, cuts, main_clusters)
    out["seed"] = seed
    out["aux_n"] = len(aux)
    details = {
        "aux": aux,
        "main": main,
        "proxy": s_main,
        "phi": phi_main,
        "cuts": cuts,
        "fold": fold,
        "proxy_model": proxy,
    }
    return out, details
