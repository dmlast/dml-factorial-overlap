#!/usr/bin/env python3
"""Build and execute the three illustrated English Jupyter notebooks in notebooks/:
  - notebooks/01_methodology_and_orthogonality.ipynb
  - notebooks/02_monte_carlo_and_honest_cddf.ipynb
  - notebooks/03_clinical_ist_and_epidemic_ari.ipynb

Every code cell is executed and all matplotlib figures are embedded inline as
base64 image/png outputs so GitHub's notebook renderer displays all plots.
"""

import base64
import contextlib
import io
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(exist_ok=True)


def execute_cells(cells_spec: list[tuple[str, str]]) -> dict:
    """Execute notebook cells sequentially and capture stdout + PNG figures."""
    ns: dict = {}
    nb_cells: list[dict] = []
    exec_count = 0

    for cell_type, source in cells_spec:
        lines = [line + "\n" for line in source.splitlines()]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")

        if cell_type == "markdown":
            nb_cells.append(
                {
                    "cell_type": "markdown",
                    "metadata": {},
                    "source": lines,
                }
            )
            continue

        exec_count += 1
        outputs: list[dict] = []
        buf = io.StringIO()

        def _capture_show(*_args, **_kwargs):
            for fig_num in plt.get_fignums():
                fig = plt.figure(fig_num)
                png_buf = io.BytesIO()
                fig.savefig(png_buf, format="png", dpi=140, bbox_inches="tight", facecolor="white")
                plt.close(fig)
                b64 = base64.b64encode(png_buf.getvalue()).decode("ascii")
                outputs.append(
                    {
                        "output_type": "display_data",
                        "data": {
                            "image/png": b64,
                            "text/plain": ["<Figure>"],
                        },
                        "metadata": {},
                    }
                )

        plt.show = _capture_show
        with contextlib.redirect_stdout(buf):
            exec(compile(source, f"<cell-{exec_count}>", "exec"), ns)

        if plt.get_fignums():
            _capture_show()

        text = buf.getvalue()
        if text:
            txt_lines = [line + "\n" for line in text.splitlines()]
            outputs.insert(
                0,
                {
                    "name": "stdout",
                    "output_type": "stream",
                    "text": txt_lines,
                },
            )

        nb_cells.append(
            {
                "cell_type": "code",
                "execution_count": exec_count,
                "metadata": {},
                "outputs": outputs,
                "source": lines,
            }
        )

    return {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def notebook_01() -> list[tuple[str, str]]:
    return [
        (
            "markdown",
            r"""# Notebook 01: Four-Regime DML, Double Robustness, & Theorem 1 (Overlap Orthogonality)

This notebook walks through the theoretical foundations and empirical ablation from [`paper/dml_factorial_overlap.pdf`](../paper/dml_factorial_overlap.pdf):
1. **Four-regime potential outcomes & contrast geometry** (`dml_preprint.scores`)
2. **Mixed-bias double robustness identity** ($\mathrm{bias} \propto (\hat{e}_j - p_j)(\hat{\mu}_j - m_j)$)
3. **Why naive overlap weighting breaks Neyman orthogonality** (Exact Counterexample 1)
4. **Anatomy of weak overlap** ($1/e_{11}$ blowup vs. bounded $h(e)/e_{11}$ and $\mathrm{ESS}_j$)
5. **2,750-replication Theorem 1 ablation** (`tables/overlap_ablation_summary.csv`)

![Pipeline Architecture](../figures/media/pipeline_diagram.png)""",
        ),
        (
            "code",
            r"""import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path('..').resolve() if (Path('..') / 'src').exists() else Path('.').resolve()
sys.path.insert(0, str(ROOT / 'src'))

from dml_preprint.scores import REGIMES, aipw_signal, interaction_signal, joint_signal
from dml_preprint.estimation import CONTRASTS, average, crossfit, diagnostics, overlap, signals
from dml_preprint.simulation import generate, overlap_truth

TEAL, PURPLE, OCHRE, SLATE, CRIMSON = '#0B6E75', '#6D4C9E', '#D4802A', '#4A5568', '#C43E3E'
plt.rcParams.update({'figure.dpi': 120, 'axes.spines.top': False, 'axes.spines.right': False})

phi = aipw_signal(y=11.0, a=1, b=1, mu=[1.0, 3.0, 4.0, 10.0], propensity=[0.25]*4)
print('4-regime AIPW signal:', phi)
print('Joint contrast (11 - 00):', joint_signal(phi))
print('Additive interaction (11 - 10 - 01 + 00):', interaction_signal(phi))""",
        ),
        (
            "markdown",
            r"""## 1. Mixed-Bias Double Robustness Surface

By **Lemma 1**, for any nuisance guesses $(\mu, e)$ with $e_j(X) > 0$:

$$\mathbb{E}[\phi_j(Z; \mu, e) \mid X] - m_j(X) = \frac{e_j(X) - p_j(X)}{e_j(X)}\bigl(\mu_j(X) - m_j(X)\bigr)$$

Below we evaluate the exact finite-support bias across a 2D grid of outcome errors $\Delta\mu$ and propensity errors $\Delta e$: notice the crisp zero-bias cross along both axes!""",
        ),
        (
            "code",
            r"""p_true = np.array([0.15, 0.25, 0.35, 0.25])
m_true = np.array([2.0, 3.0, 4.0, 6.0])
dmu_grid = np.linspace(-2.0, 2.0, 41)
de_grid = np.linspace(-0.15, 0.15, 41)

bias_mat = np.zeros((len(dmu_grid), len(de_grid)))
for i, dmu in enumerate(dmu_grid):
    for j, de in enumerate(de_grid):
        e_vec = p_true + np.array([0.0, 0.0, -de, de])
        mu_vec = m_true + np.array([0.0, 0.0, 0.0, dmu])
        exp_phi = np.zeros(4)
        for k, (a, b) in enumerate(REGIMES):
            exp_phi += p_true[k] * np.array(aipw_signal(m_true[k], a, b, mu_vec, e_vec))
        bias_mat[i, j] = interaction_signal(exp_phi) - interaction_signal(m_true)

fig, ax = plt.subplots(figsize=(6.8, 4.5))
im = ax.imshow(bias_mat, origin='lower', aspect='auto',
               extent=[de_grid[0], de_grid[-1], dmu_grid[0], dmu_grid[-1]],
               cmap='RdBu_r', vmin=-1.5, vmax=1.5)
ax.axhline(0, color='#0F172A', ls='--', lw=1.2, label=r'Correct outcome $\mu = m$')
ax.axvline(0, color=TEAL, ls=':', lw=1.4, label=r'Correct propensity $e = p$')
fig.colorbar(im, ax=ax, label='Exact Interaction Bias')
ax.set_xlabel(r'Propensity Error $\Delta e_{11} = e_{11} - p_{11}$')
ax.set_ylabel(r'Outcome Error $\Delta\mu_{11} = \mu_{11} - m_{11}$')
ax.set_title('Double Robustness: Bias Vanishes Along Either Axis')
ax.legend(loc='upper left', fontsize=8.5, frameon=True, facecolor='white')
plt.tight_layout()
plt.show()""",
        ),
        (
            "markdown",
            r"""## 2. Theorem 1: Why Naive Overlap Weighting Fails Orthogonality

![Theorem 1 Animation](../figures/media/orthogonality_correction.gif)

Let's verify **Example 1** (the exact two-point finite-support counterexample from Appendix A) directly in Python and plot the Gateaux perturbation curve.""",
        ),
        (
            "code",
            r"""P = ((0.1, 0.2, 0.3, 0.4), (0.25, 0.25, 0.25, 0.25))
M = ((2.0, 3.0, 4.0, 6.0), (1.0, 2.0, 3.0, 7.0))
C = (1.0, -1.0, -1.0, 1.0)
h = lambda e: 1.0 / sum(1.0 / v for v in e)
c_dot = lambda m: sum(a * b for a, b in zip(C, m))
theta_h = sum(h(p) * c_dot(m) for p, m in zip(P, M)) / sum(h(p) for p in P)

def moment(t, corrected):
    tot = 0.0
    for x_i, (p, m) in enumerate(zip(P, M)):
        v = (0.02, -0.02, 0.0, 0.0) if x_i == 0 else (0.0, 0.0, 0.0, 0.0)
        e = tuple(a + t * b for a, b in zip(p, v))
        for d in range(4):
            psi = h(e) * (c_dot(m) - theta_h)
            if corrected:
                psi += (c_dot(m) - theta_h) * (h(e)**2 / e[d]**2 - h(e))
            tot += 0.5 * p[d] * psi
    return tot

ts = np.linspace(-0.8, 0.8, 121)
naive_vals = [moment(t, False) * 1e3 for t in ts]
corr_vals = [moment(t, True) * 1e3 for t in ts]
eps = 1e-5
slope_naive = (moment(eps, False) - moment(-eps, False)) / (2 * eps)
slope_corr = (moment(eps, True) - moment(-eps, True)) / (2 * eps)
print(f'Exact theta_h = {theta_h:.5f}')
print(f'Naive derivative at t=0:     {slope_naive:+.6f}')
print(f'Corrected derivative at t=0: {slope_corr:+.12f}')

fig, ax = plt.subplots(figsize=(6.8, 4.0))
ax.plot(ts, naive_vals, color=CRIMSON, lw=2.2, label=f'Naive overlap-AIPW (slope={slope_naive:+.6f})')
ax.plot(ts, corr_vals, color=TEAL, lw=2.4, label=f'Corrected overlap-DML (slope={slope_corr:+.1e})')
ax.axhline(0, color='#64748B', ls=':', lw=1)
ax.axvline(0, color='#64748B', ls=':', lw=1)
ax.scatter([0, 0], [0, 0], color='#0F172A', zorder=5)
ax.set_xlabel('Propensity Perturbation $t$ ($e = p + tv$)')
ax.set_ylabel(r'Expected Moment $\mathbb{E}[\psi] \times 10^3$')
ax.set_title('Two-Point Counterexample: First-Order Derivative Cancellation')
ax.legend(frameon=True, facecolor='white')
ax.grid(alpha=0.25)
plt.tight_layout()
plt.show()""",
        ),
        (
            "markdown",
            r"""## 3. Weak-Overlap Anatomy: Unbounded IPW vs. Bounded Overlap Weights & ESS""",
        ),
        (
            "code",
            r"""z = generate(n=1000, seed=42, scenario='weak_overlap')
x, d, y = z['x'], z['d'], z['y']
mu, e, _ = crossfit(x, d, y, kind='poly', known_p=None, seed=42)
diag = diagnostics(d, e)

ipw_w = 1.0 / e[d == 3, 3]
h_all = 1.0 / (1.0 / e).sum(1)
ow_w = h_all[d == 3] / e[d == 3, 3]
ess_vals = [diag[f'ess{j}'] for j in range(4)]
raw_counts = np.bincount(d, minlength=4)

fig, axs = plt.subplots(1, 3, figsize=(12.0, 3.7))
axs[0].hist(e[:, 3], bins=30, color=PURPLE, alpha=0.75, edgecolor='white')
axs[0].set_xlabel(r'Estimated $\hat{e}_{11}(X)$')
axs[0].set_ylabel('Count')
axs[0].set_title(f'A. Joint-Arm Propensity ($n_{{11}}={raw_counts[3]}$)')

axs[1].scatter(e[d == 3, 3], ipw_w, color=CRIMSON, alpha=0.75, s=28, label=r'IPW $1/\hat{e}_{11}$ (unbounded)')
axs[1].scatter(e[d == 3, 3], ow_w, color=TEAL, alpha=0.85, s=28, marker='s', label=r'Overlap $h(\hat{e})/\hat{e}_{11} \leq 1$')
axs[1].set_yscale('log')
axs[1].set_xlabel(r'Estimated $\hat{e}_{11}(X)$ in Arm $(1,1)$')
axs[1].set_ylabel('Observation Weight (log scale)')
axs[1].set_title('B. Weight Explosion vs. Bounded Overlap')
axs[1].legend(fontsize=8)

x_arms = np.arange(4)
axs[2].bar(x_arms - 0.18, raw_counts, 0.35, color='#CBD5E1', label='Raw count $n_j$')
axs[2].bar(x_arms + 0.18, ess_vals, 0.35, color=[TEAL, TEAL, TEAL, PURPLE], label=r'Effective $\mathrm{ESS}_j$')
axs[2].set_xticks(x_arms, ['(0,0)', '(1,0)', '(0,1)', '(1,1)'])
axs[2].set_ylabel('Sample Size')
axs[2].set_title(rf"C. Effective Sample Size ($\mathrm{{ESS}}_{{11}}={diag['ess3']:.1f}$)")
axs[2].legend(fontsize=8)
for ax in axs:
    ax.grid(alpha=0.2)
plt.tight_layout()
plt.show()""",
        ),
        (
            "markdown",
            r"""## 4. Full 2,750-Replication Theorem 1 Ablation (`tables/overlap_ablation_summary.csv`)""",
        ),
        (
            "code",
            r"""abl = pd.read_csv(ROOT / 'tables/overlap_ablation_summary.csv')
sub = abl[abl.contrast == 'interaction'].copy()
arms = [
    ('logistic_c1', 500, 'Logit C=1\nn=500'),
    ('logistic_c1', 1000, 'Logit C=1\nn=1,000'),
    ('logistic_c1', 2000, 'Logit C=1\nn=2,000'),
    ('logistic_c005', 1000, 'Logit 0.05\nn=1,000'),
    ('logistic_c002', 1000, 'Logit 0.02\nn=1,000'),
    ('hgb_propensity', 1000, 'Boosted\nn=1,000'),
]
naive = pd.DataFrame([sub[(sub.propensity_learner == l) & (sub.n == n) & (sub.method == 'naive_overlap')].iloc[0] for l, n, _ in arms])
corr = pd.DataFrame([sub[(sub.propensity_learner == l) & (sub.n == n) & (sub.method == 'corrected_overlap')].iloc[0] for l, n, _ in arms])

fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.0))
xp = np.arange(len(arms))
axs[0].bar(xp - 0.18, naive.rmse, 0.35, color=CRIMSON, alpha=0.85, label='Naive Overlap-AIPW')
axs[0].bar(xp + 0.18, corr.rmse, 0.35, color=TEAL, alpha=0.90, label='Corrected Overlap-DML')
axs[0].set_xticks(xp, [a[2] for a in arms], fontsize=8)
axs[0].set_ylabel(r'RMSE (target $\theta_h = 0.197$)')
axs[0].set_title('A. RMSE Across 6 Ablation Arms (2,750 Replications)')
axs[0].legend()
axs[0].grid(axis='y', alpha=0.25)

axs[1].errorbar(xp - 0.1, naive.coverage, yerr=1.96*naive.coverage_mcse, fmt='o', color=CRIMSON, capsize=4, label='Naive Overlap-AIPW')
axs[1].errorbar(xp + 0.1, corr.coverage, yerr=1.96*corr.coverage_mcse, fmt='s', color=TEAL, capsize=4, label='Corrected Overlap-DML')
axs[1].axhline(0.95, color='#0F172A', ls=':', label='Nominal 0.95')
axs[1].set_xticks(xp, [a[2] for a in arms], fontsize=8)
axs[1].set_ylim(0.60, 1.02)
axs[1].set_ylabel('95% CI Empirical Coverage')
axs[1].set_title('B. Coverage Stability Under Propensity Shrinkage')
axs[1].legend(loc='lower left')
axs[1].grid(axis='y', alpha=0.25)
plt.tight_layout()
plt.show()
print(sub[['propensity_learner', 'n', 'method', 'R', 'bias', 'rmse', 'coverage']].to_string(index=False))""",
        ),
    ]


def notebook_02() -> list[tuple[str, str]]:
    return [
        (
            "markdown",
            r"""# Notebook 02: Monte Carlo Benchmarks, Identification Traps, & Honest CDDF

This notebook explores the $7{,}500$-sample Monte Carlo benchmark and $400$-replication honest HTE suite:
1. **Weak-overlap collapse vs. overlap recovery**
2. **Irreparable identification traps** (post-treatment collider & hidden confounding)
3. **Poly vs. Gradient Boosting sensitivity** across all five scenarios
4. **Heavy-tailed finite-sample error distributions** in weak overlap
5. **Honest CDDF (BLP & GATES)** contrasting heterogeneous vs. constant-interaction DGPs

| Weak Overlap Collapse | Confounding vs. Collider Trap | Honest 50/50 CDDF Split |
| :---: | :---: | :---: |
| ![Weak Overlap](../figures/media/weak_overlap_collapse.gif) | ![Collider Trap](../figures/media/collider_vs_dml.gif) | ![Honest CDDF](../figures/media/honest_cddf_split.gif) |""",
        ),
        (
            "code",
            r"""import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path('..').resolve() if (Path('..') / 'src').exists() else Path('.').resolve()
sys.path.insert(0, str(ROOT / 'src'))

from dml_preprint.estimation import honest_hte
from dml_preprint.simulation import generate

TEAL, PURPLE, OCHRE, SLATE, CRIMSON = '#0B6E75', '#6D4C9E', '#D4802A', '#4A5568', '#C43E3E'
plt.rcParams.update({'figure.dpi': 120, 'axes.spines.top': False, 'axes.spines.right': False})

mc_poly = pd.read_csv(ROOT / 'tables/mc_final_poly_summary.csv')
mc_gbm = pd.read_csv(ROOT / 'tables/mc_sensitivity_boost_summary.csv')
print('Loaded MC summary rows:', len(mc_poly), '(poly),', len(mc_gbm), '(boost)')""",
        ),
        (
            "markdown",
            r"""## 1. Polynomial Ridge vs. Gradient Boosting Sensitivity ($n = 1{,}000$)""",
        ),
        (
            "code",
            r"""specs = [
    ('Randomized', 'randomized', 'dml'),
    ('Observed conf.', 'observed_confounding', 'dml'),
    ('Weak (Std. DML)', 'weak_overlap', 'dml'),
    ('Weak (Overlap)', 'weak_overlap', 'dml_overlap'),
    ('Collider (+C)', 'collider', 'collider_adjusted'),
    ('Hidden conf.', 'hidden_confounder', 'dml'),
]
p_sub = pd.DataFrame([mc_poly[(mc_poly.n==1000)&(mc_poly.scenario==s)&(mc_poly.method==m)&(mc_poly.contrast=='interaction')].iloc[0] for _, s, m in specs])
g_sub = pd.DataFrame([mc_gbm[(mc_gbm.n==1000)&(mc_gbm.scenario==s)&(mc_gbm.method==m)&(mc_gbm.contrast=='interaction')].iloc[0] for _, s, m in specs])

xp = np.arange(len(specs))
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.0))
axs[0].bar(xp - 0.18, p_sub.bias, 0.35, color=TEAL, alpha=0.88, label='Poly Ridge (500 reps)')
axs[0].bar(xp + 0.18, g_sub.bias, 0.35, color=PURPLE, alpha=0.82, label='Gradient Boosting (100 reps)')
axs[0].axhline(0, color='#0F172A', lw=0.9)
axs[0].set_ylabel('Empirical Bias')
axs[0].set_title('A. Bias: Polynomial vs. Boosted Outcome Learners')
axs[0].legend(fontsize=8)

axs[1].bar(xp - 0.18, p_sub.rmse, 0.35, color=TEAL, alpha=0.88, label='Poly Ridge (500 reps)')
axs[1].bar(xp + 0.18, g_sub.rmse, 0.35, color=PURPLE, alpha=0.82, label='Gradient Boosting (100 reps)')
axs[1].set_yscale('log')
axs[1].set_ylabel('RMSE (log scale)')
axs[1].set_title('B. RMSE Across Learners & Identification Regimes')
axs[1].legend(fontsize=8)

for ax in axs:
    ax.set_xticks(xp, [lbl for lbl, _, _ in specs], rotation=18, ha='right', fontsize=8)
    ax.grid(axis='y', alpha=0.25)
plt.tight_layout()
plt.show()""",
        ),
        (
            "markdown",
            r"""## 2. Heavy-Tailed Error Anatomy in Weak Overlap ($500$ Replications, $n=1{,}000$)""",
        ),
        (
            "code",
            r"""raw = pd.read_csv(ROOT / 'output/results/mc_final_poly.csv', low_memory=False)
wo = raw[(raw.scenario == 'weak_overlap') & (raw.n == 1000) & (raw.contrast == 'interaction') & raw.error.isna()]
err_std = (wo[wo.method == 'dml'].estimate - 0.5).to_numpy()
err_ow = (wo[wo.method == 'dml_overlap'].estimate - wo[wo.method == 'dml_overlap'].truth.iloc[0]).to_numpy()

print(f'Standard DML: median |err|={np.median(np.abs(err_std)):.3f}, p95 |err|={np.quantile(np.abs(err_std), 0.95):.3f}, max |err|={np.max(np.abs(err_std)):.2f}')
print(f'Overlap-DML:  median |err|={np.median(np.abs(err_ow)):.3f}, p95 |err|={np.quantile(np.abs(err_ow), 0.95):.3f}, max |err|={np.max(np.abs(err_ow)):.2f}')

fig, axs = plt.subplots(1, 2, figsize=(11.2, 3.8))
axs[0].hist(np.clip(err_std, -6, 6), bins=36, color=CRIMSON, alpha=0.72, edgecolor='white', label='Standard DML (clipped at +/-6 for display)')
axs[0].hist(err_ow, bins=24, color=TEAL, alpha=0.78, edgecolor='white', label='Corrected Overlap-DML')
axs[0].axvline(0, color='#0F172A', ls='--')
axs[0].set_xlabel(r'Estimation Error ($\hat{\theta} - \theta$)')
axs[0].set_ylabel('Replications')
axs[0].set_title('A. Finite-Sample Error Distribution')
axs[0].legend(fontsize=8)

s_abs = np.sort(np.abs(err_std))
o_abs = np.sort(np.abs(err_ow))
q = np.linspace(0, 1, len(s_abs))
axs[1].plot(q * 100, s_abs, color=CRIMSON, lw=2.0, label=r'Standard DML $|\mathrm{error}|$')
axs[1].plot(q * 100, o_abs, color=TEAL, lw=2.0, label=r'Corrected Overlap-DML $|\mathrm{error}|$')
axs[1].set_yscale('log')
axs[1].set_xlabel('Replication Percentile (%)')
axs[1].set_ylabel('Absolute Error (log scale)')
axs[1].set_title('B. Tail Quantile Profile (Outliers up to 93.6)')
axs[1].legend(fontsize=8)
for ax in axs:
    ax.grid(alpha=0.25)
plt.tight_layout()
plt.show()""",
        ),
        (
            "markdown",
            r"""## 3. Live Honest CDDF Walkthrough: Heterogeneous vs. Constant Null ($n = 2{,}000$)""",
        ),
        (
            "code",
            r"""z_het = generate(2000, 20261016, 'observed_confounding')
h_het, d_het = honest_hte(z_het['x'], z_het['d'], z_het['y'], kind='poly', seed=20261016)

z_null = generate(2000, 20261016, 'randomized')
z_null['y'] -= (z_null['d'] == 3) * (z_null['tau'] - 0.5)
h_null, d_null = honest_hte(z_null['x'], z_null['d'], z_null['y'], kind='poly', known_p=[0.25]*4, seed=20261016)

fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.0), sharey=True)
for ax, res, title, col in [
    (axs[0], h_het, f"A. True Heterogeneity (Holm p={h_het['holm_p_gap']:.4f})", TEAL),
    (axs[1], h_null, f"B. Constant Effect Null (Holm p={h_null['holm_p_gap']:.3f})", PURPLE),
]:
    g = res['gates']
    est = np.array([r['estimate'] for r in g])
    lo = np.array([r['lo'] for r in g])
    hi = np.array([r['hi'] for r in g])
    ax.errorbar([1, 2, 3], est, yerr=[est - lo, hi - est], fmt='o', color=col, capsize=6, lw=1.8, markersize=7)
    ax.axhline(0.5, color='#0F172A', ls='--', lw=1.0, label=r'Mean $\theta_{\mathrm{int}} = 0.5$')
    ax.set_xticks([1, 2, 3], ['Tertile 1', 'Tertile 2', 'Tertile 3'])
    ax.set_title(title)
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(axis='y', alpha=0.25)
axs[0].set_ylabel('GATES Interaction Estimate (95% Bonferroni CI)')
plt.tight_layout()
plt.show()""",
        ),
        (
            "markdown",
            r"""## 4. HTE Monte Carlo Verification Summary (`tables/hte_mc_summary.csv`)""",
        ),
        (
            "code",
            r"""hte_sum = pd.read_csv(ROOT / 'tables/hte_mc_summary.csv')
blp = hte_sum[hte_sum.parameter == 'blp'].set_index('scenario')
gap = hte_sum[hte_sum.parameter == 'gap'].set_index('scenario')
scens = ['randomized', 'observed_confounding', 'weak_overlap', 'constant']
s_lbl = ['Randomized', 'Observed\nconf.', 'Weak\noverlap', 'Constant\n(null)']

xp = np.arange(len(scens))
fig, axs = plt.subplots(1, 2, figsize=(11.0, 3.8))
axs[0].errorbar(xp - 0.12, blp.loc[scens, 'coverage'], yerr=1.96*blp.loc[scens, 'coverage_mcse'], fmt='o', color=TEAL, capsize=4, label=r'BLP slope $\beta$')
axs[0].errorbar(xp + 0.12, gap.loc[scens, 'coverage'], yerr=1.96*gap.loc[scens, 'coverage_mcse'], fmt='s', color=PURPLE, capsize=4, label=r'GATES gap $\Delta\gamma$')
axs[0].axhline(0.95, color='#0F172A', ls=':')
axs[0].set_ylim(0.65, 1.03)
axs[0].set_ylabel('95% CI Coverage')
axs[0].set_title('A. Honest Coverage (100 Reps, $n=2{,}000$)')
axs[0].legend(loc='lower left', fontsize=8)

axs[1].bar(xp - 0.16, blp.loc[scens, 'holm_reject_rate']*100, 0.32, color=TEAL, alpha=0.88, label=r'BLP $\beta=0$')
axs[1].bar(xp + 0.16, gap.loc[scens, 'holm_reject_rate']*100, 0.32, color=PURPLE, alpha=0.85, label=r'GATES $\Delta\gamma=0$')
axs[1].axhline(5.0, color=CRIMSON, ls='--', lw=1.1, label='Nominal 5% alpha')
axs[1].set_ylabel('Holm Rejection Rate (%)')
axs[1].set_title('B. Detection Power & Type-I Error Control')
axs[1].legend(fontsize=8)

for ax in axs:
    ax.set_xticks(xp, s_lbl)
    ax.grid(axis='y', alpha=0.25)
plt.tight_layout()
plt.show()""",
        ),
    ]


def notebook_03() -> list[tuple[str, str]]:
    return [
        (
            "markdown",
            r"""# Notebook 03: Clinical (International Stroke Trial) & Epidemiological (`Multiagent_ARI`) Applications

This notebook visualizes the complete empirical findings from both domain studies:
1. **International Stroke Trial ($N = 19{,}435$, $467$ hospitals):** $2 \times 2$ risk surface, sensitivity forest plot (both Joint & Interaction), honest GATES, and $50$-split stability.
2. **`Multiagent_ARI` Agent-Based Simulator ($4{,}000$ agents, $200$ city scenarios $\times$ $5$ replicates):** Vaccination attack rates, Balanced vs. Weak-Overlap (known & estimated propensity) DML vs. simulation reference, and stochastic MCSE noise diagnostics.""",
        ),
        (
            "code",
            r"""import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path('..').resolve() if (Path('..') / 'src').exists() else Path('.').resolve()
TEAL, PURPLE, OCHRE, SLATE, CRIMSON = '#0B6E75', '#6D4C9E', '#D4802A', '#4A5568', '#C43E3E'
plt.rcParams.update({'figure.dpi': 120, 'axes.spines.top': False, 'axes.spines.right': False})

ist_desc = pd.read_csv(ROOT / 'tables/ist_descriptive.csv')
ist_eff = pd.read_csv(ROOT / 'tables/ist_effects.csv')
ist_hte = json.loads((ROOT / 'output/results/ist_hte.json').read_text())['primary']['ordinary']
ist_splits = pd.read_csv(ROOT / 'tables/ist_repeated_splits.csv')
print('IST total patients:', int(ist_desc.n.sum()), '| 50 repeated splits loaded:', len(ist_splits))""",
        ),
        (
            "markdown",
            r"""## 1. IST $2 \times 2$ Factorial Risk Landscape""",
        ),
        (
            "code",
            r"""arms = ['(0,0)\nNeither', '(1,0)\nAspirin only', '(0,1)\nHeparin only', '(1,1)\nBoth']
fig, axs = plt.subplots(1, 2, figsize=(10.8, 3.8))
axs[0].bar(range(4), ist_desc.risk14 * 100, color=[SLATE, TEAL, OCHRE, PURPLE], alpha=0.88)
axs[0].set_ylim(7.5, 10.0)
axs[0].set_xticks(range(4), arms)
axs[0].set_ylabel('14-Day Mortality Risk (%)')
axs[0].set_title('A. 14-Day Mortality Across Factorial Arms')
for i, v in enumerate(ist_desc.risk14 * 100):
    axs[0].text(i, v + 0.06, f'{v:.2f}%', ha='center', fontsize=8.5, fontweight='semibold')

axs[1].bar(range(4), ist_desc.death_depend6 * 100, color=[SLATE, TEAL, OCHRE, PURPLE], alpha=0.88)
axs[1].set_ylim(58, 66)
axs[1].set_xticks(range(4), arms)
axs[1].set_ylabel('6-Month Death or Dependency (%)')
axs[1].set_title('B. 6-Month Death / Dependency Across Arms')
for i, v in enumerate(ist_desc.death_depend6 * 100):
    axs[1].text(i, v + 0.15, f'{v:.2f}%', ha='center', fontsize=8.5, fontweight='semibold')

for ax in axs:
    ax.grid(axis='y', alpha=0.25)
plt.tight_layout()
plt.show()""",
        ),
        (
            "markdown",
            r"""## 2. IST Full-Sample Joint Effect & Additive Interaction Across All 6 Specifications""",
        ),
        (
            "code",
            r"""specs = [
    ('primary', 'boost', 'Primary (Boosting)'),
    ('ridge', 'ridge', 'Ridge regression'),
    ('estimated_propensity', 'boost', 'Estimated propensities'),
    ('primary', 'boost_hospital_cluster', 'Hospital-clustered SE'),
    ('low_dose', 'boost', 'Low-dose heparin*'),
    ('six_month', 'boost', '6-month endpoint*'),
]
fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.0), sharey=True)
y_pos = np.arange(len(specs))
for ax, cn, col, title in [
    (axs[0], 'joint', TEAL, 'A. Joint Effect (Aspirin + Heparin vs. Neither)'),
    (axs[1], 'interaction', PURPLE, 'B. Additive Interaction (Synergy / Antagonism)'),
]:
    rows = [ist_eff[(ist_eff.label==l)&(ist_eff.method==m)&(ist_eff.contrast==cn)].iloc[0] for l, m, _ in specs]
    df_c = pd.DataFrame(rows)
    est = df_c.estimate * 100
    lo = (df_c.estimate - df_c.lo) * 100
    hi = (df_c.hi - df_c.estimate) * 100
    ax.errorbar(est, y_pos, xerr=[lo, hi], fmt='o', color=col, capsize=4, lw=1.6)
    ax.axvline(0, color='#475569', ls=':', lw=1.1)
    ax.set_xlabel('Risk Difference, pp (95% CI)')
    ax.set_title(title)
    ax.grid(axis='x', alpha=0.25)
axs[0].set_yticks(y_pos, [lbl for _, _, lbl in specs])
axs[0].invert_yaxis()
plt.tight_layout()
plt.show()""",
        ),
        (
            "markdown",
            r"""## 3. IST Honest GATES & 50-Split Stability""",
        ),
        (
            "code",
            r"""fig, axs = plt.subplots(1, 3, figsize=(12.2, 3.7))
g = ist_hte['gates']
g_est = np.array([x['estimate'] for x in g]) * 100
g_lo = np.array([x['lo'] for x in g]) * 100
g_hi = np.array([x['hi'] for x in g]) * 100
axs[0].errorbar([1, 2, 3], g_est, yerr=[g_est-g_lo, g_hi-g_est], fmt='s', color=PURPLE, capsize=5, lw=1.6)
axs[0].axhline(0, color='#64748B', ls=':')
axs[0].set_xticks([1, 2, 3], [f"T1\n(n={g[0]['count']:,})", f"T2\n(n={g[1]['count']:,})", f"T3\n(n={g[2]['count']:,})"])
axs[0].set_ylabel('Interaction, pp (95% Bonf.)')
axs[0].set_title('A. Primary Held-Out GATES')

axs[1].hist(ist_splits.gap * 100, bins=14, color=TEAL, alpha=0.85, edgecolor='white')
axs[1].axvline(ist_hte['gap']['estimate']*100, color='#0F172A', ls='--', lw=1.5, label=f"Primary ({ist_hte['gap']['estimate']*100:.2f} pp)")
axs[1].axvline(ist_splits.gap.median()*100, color=OCHRE, ls='-.', lw=1.5, label=f'Median ({ist_splits.gap.median()*100:.2f} pp)')
axs[1].set_xlabel(r'GATES Gap ($\hat{\gamma}_3 - \hat{\gamma}_1$), pp')
axs[1].set_ylabel('Splits (out of 50)')
axs[1].set_title('B. 50-Split GATES Gap Distribution')
axs[1].legend(fontsize=7.6)

min_p = np.sort(ist_splits[['holm_p_blp', 'holm_p_gap']].min(axis=1))
axs[2].plot(min_p, np.linspace(1/50, 1, 50), color=PURPLE, lw=2.0, marker='o', markersize=3)
axs[2].axvline(0.05, color=CRIMSON, ls='--', lw=1.2, label=f'Alpha=0.05 (min p={min_p[0]:.3f})')
axs[2].set_xlabel('Minimum Holm p-value per Split')
axs[2].set_ylabel('Empirical CDF')
axs[2].set_title('C. 0/50 Splits Reject Homogeneity')
axs[2].legend(fontsize=8)
for ax in axs:
    ax.grid(alpha=0.2)
plt.tight_layout()
plt.show()""",
        ),
        (
            "markdown",
            r"""## 4. `Multiagent_ARI` Simulator: Reference Attack Rates & DML vs. Overlap Recovery""",
        ),
        (
            "code",
            r"""ari_ref = pd.read_csv(ROOT / 'tables/ari_reference.csv')
ari_eff = pd.read_csv(ROOT / 'tables/ari_effects.csv')
ari_est = pd.read_csv(ROOT / 'tables/ari_estimated_propensity.csv')

arm_means = [ari_ref[f'mu{j}'].mean() * 100 for j in range(4)]
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.0))
axs[0].bar(range(4), arm_means, color=[SLATE, TEAL, OCHRE, PURPLE], alpha=0.88)
axs[0].set_xticks(range(4), ['(0,0) Base', '(1,0) +20pp\nTeens', '(0,1) +20pp\nOlder 60+', '(1,1) Both\nGroups'])
axs[0].set_ylabel('Mean Annual Attack Rate (%)')
axs[0].set_title('A. Reference Attack Rates (200 Scenarios x 4 Reps)')
for i, v in enumerate(arm_means):
    axs[0].text(i, v + 0.6, f'{v:.2f}%', ha='center', fontsize=8.5, fontweight='semibold')
axs[0].set_ylim(0, 54)
axs[0].grid(axis='y', alpha=0.25)

rows_cmp = [
    ('Balanced: Standard DML', ari_eff[(ari_eff.assignment=='balanced')&(ari_eff.target=='population')&(ari_eff.contrast=='joint')].iloc[0], TEAL),
    ('Weak (known p): Standard', ari_eff[(ari_eff.assignment=='weak')&(ari_eff.target=='population')&(ari_eff.contrast=='joint')].iloc[0], CRIMSON),
    ('Weak (known p): Overlap', ari_eff[(ari_eff.assignment=='weak')&(ari_eff.target=='overlap')&(ari_eff.contrast=='joint')].iloc[0], PURPLE),
    ('Weak (est. e): Standard', ari_est[(ari_est.estimator=='population_dml')&(ari_est.contrast=='joint')].iloc[0], OCHRE),
    ('Weak (est. e): Naive OW', ari_est[(ari_est.estimator=='overlap_naive')&(ari_est.contrast=='joint')].iloc[0], CRIMSON),
    ('Weak (est. e): Corrected OW', ari_est[(ari_est.estimator=='overlap_corrected')&(ari_est.contrast=='joint')].iloc[0], TEAL),
]
yp = np.arange(len(rows_cmp))
for idx, (lbl, r, col) in enumerate(rows_cmp):
    est = r.estimate * 100
    axs[1].errorbar(est, idx, xerr=[[est - r.lo*100], [r.hi*100 - est]], fmt='o', color=col, capsize=4, lw=1.6)
    axs[1].scatter([r.reference*100], [idx], marker='D', color='#0F172A', s=32, zorder=5, label='Sim. Reference' if idx == 0 else None)
axs[1].axvline(0, color='#64748B', ls=':')
axs[1].set_yticks(yp, [x[0] for x in rows_cmp], fontsize=8.2)
axs[1].invert_yaxis()
axs[1].set_xlabel('Joint Vaccination Effect on Attack Rate, pp (95% CI)')
axs[1].set_title('B. Joint Effect vs. Simulation Reference (Diamonds)')
axs[1].legend(loc='lower left', fontsize=8)
axs[1].grid(axis='x', alpha=0.25)
plt.tight_layout()
plt.show()""",
        ),
        (
            "markdown",
            r"""## 5. `Multiagent_ARI`: Why Honest CDDF Refrains from Subgroup Discovery in Stochastic Epidemics""",
        ),
        (
            "code",
            r"""ari_scores = pd.read_csv(ROOT / 'tables/ari_hte_scores.csv')
sorted_ref = ari_ref.sort_values('reference_interaction').reset_index(drop=True)

fig, axs = plt.subplots(1, 2, figsize=(11.4, 3.9))
axs[0].fill_between(sorted_ref.index,
                    (sorted_ref.reference_interaction - 1.96*sorted_ref.reference_mcse)*100,
                    (sorted_ref.reference_interaction + 1.96*sorted_ref.reference_mcse)*100,
                    color=PURPLE, alpha=0.22, label='Scenario 95% MCSE band')
axs[0].plot(sorted_ref.index, sorted_ref.reference_interaction*100, color=PURPLE, lw=1.8, label='Sorted reference $R_s$')
axs[0].axhline(0, color='#64748B', ls=':')
axs[0].set_xlabel('City Scenario Rank (1 to 200)')
axs[0].set_ylabel('Interaction $R_s$, pp')
axs[0].set_title('A. Within-Scenario Noise (Med. MCSE = 6.84 pp)')
axs[0].legend(loc='upper left', fontsize=8)

for assign, col, lbl in [('balanced', TEAL, 'Balanced (Spearman 0.023)'), ('weak', OCHRE, 'Weak overlap (Spearman -0.004)')]:
    sub = ari_scores[ari_scores.assignment == assign]
    axs[1].scatter(sub.S*100, sub.reference*100, alpha=0.55, s=20, color=col, label=lbl)
axs[1].axhline(0, color='#64748B', ls=':')
axs[1].set_xlabel('Out-of-Sample RF Proxy $S(X)$, pp')
axs[1].set_ylabel('Noisy Simulation Reference $R_s$, pp')
axs[1].set_title('B. Out-of-Sample Proxy vs. Reference')
axs[1].legend(fontsize=8)
for ax in axs:
    ax.grid(alpha=0.2)
plt.tight_layout()
plt.show()""",
        ),
    ]


def main() -> None:
    specs = [
        ("01_methodology_and_orthogonality.ipynb", notebook_01()),
        ("02_monte_carlo_and_honest_cddf.ipynb", notebook_02()),
        ("03_clinical_ist_and_epidemic_ari.ipynb", notebook_03()),
    ]
    for filename, cells in specs:
        nb = execute_cells(cells)
        out_path = NB_DIR / filename
        out_path.write_text(json.dumps(nb, indent=1) + "\n")
        n_imgs = sum(
            1
            for c in nb["cells"]
            for o in c.get("outputs", [])
            if "image/png" in o.get("data", {})
        )
        print(f"Built & executed {out_path.relative_to(ROOT)} ({len(nb['cells'])} cells, {n_imgs} inline PNG plots)")


if __name__ == "__main__":
    main()
