# Double/Debiased Machine Learning and Honest Heterogeneity Inference for Factorial Treatments Under Weak Overlap

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-0B6E75.svg)](pyproject.toml)
[![Working Paper PDF](https://img.shields.io/badge/Working%20Paper-PDF%20(27%20pp.)-6D4C9E.svg)](paper/dml_factorial_overlap.pdf)
[![Notebooks](https://img.shields.io/badge/Notebooks-3%20Illustrated-D4802A.svg)](notebooks/)
[![Tests](https://img.shields.io/badge/Unit%20Tests-Passing-2E7D32.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-4A5568.svg)](LICENSE)

> **Working Paper:** [`paper/dml_factorial_overlap.pdf`](paper/dml_factorial_overlap.pdf) — *Double/Debiased Machine Learning and Honest Heterogeneity Inference for Factorial Treatments Under Weak Overlap* (Dmitry A. Lastovetsky, ITMO University).

<p align="center">
  <img src="figures/media/pipeline_diagram.png" alt="Four-Regime DML/CDDF and Overlap Orthogonality Pipeline" width="96%">
</p>

---

## Overview

Multi-component interventions with two binary treatments $(A, B) \in \{0, 1\}^2$ induce four assignment regimes—$(0,0)$, $(1,0)$, $(0,1)$, and $(1,1)$—and raise three distinct causal questions:
1. **Joint effect** $\theta_{\mathrm{joint}} = \mathbb{E}[m_{11}(X) - m_{00}(X)]$ (combined intervention vs. neither);
2. **Additive interaction** $\theta_{\mathrm{int}} = \mathbb{E}[m_{11}(X) - m_{10}(X) - m_{01}(X) + m_{00}(X)]$ (synergy or antagonism beyond the sum of standalone effects);
3. **Subgroup heterogeneity** across pre-treatment covariates $X$ via honest sample-split **BLP** and **GATES** inference (CDDF).

Extending single-treatment DML/CDDF to four regimes exposes a sharp finite-sample vulnerability when the joint cell $(1,1)$ is rare (**weak overlap**). Inverse-probability residuals blow up standard DML variance, while simply plugging harmonic overlap weights $h(e) = (\sum_j e_j^{-1})^{-1}$ into AIPW scores **breaks Neyman orthogonality** whenever propensities $e(X)$ are estimated by machine learning.

We derive and implement the **Neyman-orthogonal overlap-weighted estimating score** (`src/dml_preprint/estimation.py`):

$$\psi_h(Z; \theta_h, \mu, e) = h\bigl(e(X)\bigr)\,c_D\,\frac{Y - \mu_D(X)}{e_D(X)} + \bigl(c^\top\mu(X) - \theta_h\bigr)\frac{h\bigl(e(X)\bigr)^2}{e_D(X)^2}$$

which restores zero first-order Gateaux derivative in both outcome $\mu$ and propensity $e$, pairs estimation with regime-specific **effective sample size** ($\mathrm{ESS}_j$) diagnostics (without silent propensity clipping), and integrates cleanly with $5$-fold stratified cross-fitting and $50/50$ split honest CDDF inference.

---

## Visual Tour of Key Results

### 1. Why Weak Overlap Breaks Standard DML — and How Overlap-DML Stabilizes Inference
As joint-arm prevalence collapses ($\delta \to -3.3$), $\mathrm{ESS}_{11}$ drops below $20$ and standard DML confidence intervals explode due to $1/\hat{e}_{11}$ leverage, while **Corrected Overlap-DML** remains tight and centered on $\theta_h(\delta)$.

<p align="center">
  <img src="figures/media/weak_overlap_collapse.gif" alt="Weak Overlap Collapse vs Corrected Overlap-DML" width="90%">
</p>

### 2. Visual Proof of Theorem 1: Naive Overlap Weighting Fails Orthogonality; $h(e)^2 / e_D^2$ Restores It
On the exact two-point counterexample (left), naive plug-in overlap weighting retains a non-zero first-order derivative ($-0.001955$) at $t = 0$, whereas the corrected score flattens the tangent to $0.000000$. Across $2{,}750$ empirical weak-overlap replications (right), the correction cuts RMSE by $2\times$–$6.3\times$ and prevents bias under propensity regularization.

<p align="center">
  <img src="figures/media/orthogonality_correction.gif" alt="Theorem 1 Orthogonality Correction" width="90%">
</p>

### 3. What DML Fixes vs. Cannot Fix: Observed Confounding vs. Collider Trap
Cross-fitting and Neyman orthogonality eliminate observed confounding (left) and match the oracle as $n$ grows, but conditioning on a post-treatment collider $C$ (right) locks onto the wrong limit ($-0.500$ bias) and drives $95\%$ CI coverage down to $2.0\%$ at $n=2{,}000$.

<p align="center">
  <img src="figures/media/collider_vs_dml.gif" alt="Observed Confounding vs Collider Bias" width="90%">
</p>

### 4. Honest 50/50 CDDF Split: Detecting Real Synergy vs. Blocking Noise in IST
Training the random-forest proxy $S(X)$ on auxiliary half $\mathcal{A}$ and testing BLP/GATES on held-out half $\mathcal{M}$ recovers monotonic tertile effects in heterogeneous simulations (left, Holm $p < 0.001$) while rejecting $0/50$ splits in the International Stroke Trial ($N = 19{,}435$, right, min Holm $p = 0.124$).

<p align="center">
  <img src="figures/media/honest_cddf_split.gif" alt="Honest 50/50 CDDF Split" width="90%">
</p>

---

## Interactive Illustrated Notebooks

Every notebook is fully executed with **embedded inline plots** viewable directly on GitHub:

| Notebook | Topics & Inline Figures |
| :--- | :--- |
| [`notebooks/01_methodology_and_orthogonality.ipynb`](notebooks/01_methodology_and_orthogonality.ipynb) | 4-regime AIPW, mixed-bias double robustness heatmap, exact two-point counterexample, weak-overlap $\mathrm{ESS}_j$ anatomy, and $2{,}750$-rep Theorem 1 ablation plots |
| [`notebooks/02_monte_carlo_and_honest_cddf.ipynb`](notebooks/02_monte_carlo_and_honest_cddf.ipynb) | 5-scenario Monte Carlo benchmark (`poly` vs. `boost`), heavy-tailed outlier quantiles, live honest CDDF walkthrough (heterogeneous vs. null), and HTE power/coverage charts |
| [`notebooks/03_clinical_ist_and_epidemic_ari.ipynb`](notebooks/03_clinical_ist_and_epidemic_ari.ipynb) | IST $2\times 2$ risk landscape, 6-spec joint & interaction forest plots, 50-split CDF, `Multiagent_ARI` attack rates, estimated-propensity overlap recovery, and MCSE noise diagnostics |

---

## Empirical Highlights

### 1. Monte Carlo Benchmark & Orthogonality Ablation ($7{,}500 + 2{,}750$ Replications)

<p align="center">
  <img src="figures/mc_bias_rmse.png" alt="Monte Carlo Bias and RMSE Across 5 Scenarios" width="90%">
</p>

| Study / Scenario | Target | Estimator | Bias | RMSE | 95% Coverage | Source |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| Randomized ($n=1{,}000$) | $0.500$ | Standard DML (`poly`) | $-0.006$ | $0.130$ | $0.950$ | [`tables/mc_final_poly_summary.csv`](tables/mc_final_poly_summary.csv) |
| Observed confounding ($n=1{,}000$) | $0.500$ | Standard DML (`poly`) | $+0.004$ | $0.129$ | $0.964$ | [`tables/mc_final_poly_summary.csv`](tables/mc_final_poly_summary.csv) |
| Weak overlap ($2.4\%$ arm-$11$, $n=1{,}000$) | $0.500$ | Standard DML (`poly`) | $+0.167$ | $5.613$ | $0.844$ | [`tables/mc_final_poly_summary.csv`](tables/mc_final_poly_summary.csv) |
| Weak overlap ($n=1{,}000$) | $0.197$ | **Corrected Overlap-DML** | $+0.007$ | **$0.294$** | **$0.936$** | [`tables/mc_final_poly_summary.csv`](tables/mc_final_poly_summary.csv) |
| Ablation: Logit $C=1.0$ ($n=500$) | $0.197$ | Naive vs. **Corrected Overlap** | $+0.141$ vs. **$+0.045$** | $3.345$ vs. **$0.533$** | $0.907$ vs. **$0.924$** | [`tables/overlap_ablation_summary.csv`](tables/overlap_ablation_summary.csv) |
| Ablation: Logit $C=0.02$ ($n=1{,}000$) | $0.197$ | Naive vs. **Corrected Overlap** | $+0.286$ vs. **$+0.009$** | $1.138$ vs. **$0.314$** | $0.732$ vs. **$0.908$** | [`tables/overlap_ablation_summary.csv`](tables/overlap_ablation_summary.csv) |
| Ablation: Boosted Trees ($n=1{,}000$) | $0.197$ | Naive vs. **Corrected Overlap** | $+0.080$ vs. **$+0.004$** | $0.842$ vs. **$0.289$** | $0.932$ vs. $0.908$ | [`tables/overlap_ablation_summary.csv`](tables/overlap_ablation_summary.csv) |
| Collider bias ($+C$, $n=1{,}000$) | $0.500$ | DML + post-treatment $C$ | $-0.495$ | $0.525$ | $0.210$ | [`tables/mc_final_poly_summary.csv`](tables/mc_final_poly_summary.csv) |
| Hidden confounder ($U$ omitted, $n=1{,}000$) | $0.500$ | Standard DML (`poly`) | $+0.846$ | $0.864$ | $0.002$ | [`tables/mc_final_poly_summary.csv`](tables/mc_final_poly_summary.csv) |

### 2. Clinical Application: International Stroke Trial ($N = 19{,}435$, $467$ Hospitals)

<p align="center">
  <img src="figures/ist_effects_gates.png" alt="IST Effects and Honest GATES" width="90%">
</p>

- **Joint effect (aspirin + heparin vs. neither, 14-day mortality):** $-0.545$ pp ($95\%$ CI $[-1.615, 0.524]$ pp, $p = 0.318$).
- **Additive interaction:** $-0.154$ pp ($95\%$ CI $[-1.676, 1.368]$ pp, $p = 0.843$), ruling out large synergies/antagonisms above $1.7$ pp across Gradient Boosting, Ridge, estimated-propensity, hospital-clustered SE, low-dose heparin, and 6-month death/dependency specifications ([`tables/ist_effects.csv`](tables/ist_effects.csv)).
- **Honest CDDF Heterogeneity:** Neither BLP ($\hat{\beta} = 0.447$, Holm $p = 0.472$) nor tertile GATES ($\widehat{\Delta\gamma} = 3.454$ pp, Holm $p = 0.472$) detects subgroup interaction heterogeneity across the primary split or $50$ additional stratified splits (minimum Holm $p = 0.124$, [`tables/ist_repeated_splits.csv`](tables/ist_repeated_splits.csv)).

### 3. Epidemiological Application: `Multiagent_ARI` Simulator ($4{,}000$ Agents, $200$ Scenarios $\times$ $5$ Replicates)

<p align="center">
  <img src="figures/ari_results.png" alt="Multiagent_ARI GATES and Reference Distribution" width="90%">
</p>

- Cluster-level causal formulation resolves within-city herd-immunity interference (`numeric_run` vectorized NumPy backend matches upstream transitions identically across $28/28$ control runs).
- Under both balanced ($p_j \equiv 0.25$) and weak-overlap ($24/200$ scenarios in arm $(1,1)$, $\mathrm{ESS}_{11} = 22.4$) $+20$ pp adolescent/older-adult vaccination policies, all $95\%$ confidence intervals cover the independent $4$-replicate simulation references ([`tables/ari_effects.csv`](tables/ari_effects.csv), [`tables/ari_estimated_propensity.csv`](tables/ari_estimated_propensity.csv)).
- With estimated propensities under weak overlap, **Corrected Overlap-DML** narrows CI width by $24\%$ on interaction ($\mathrm{SE} = 4.21$ vs. $5.53$ pp) and sharpens the joint effect to $-7.75$ pp ($[-13.47, -2.02]$ vs. naive $[-14.48, +2.89]$).

---

## Repository Structure

```text
.
├── paper/
│   ├── dml_factorial_overlap.pdf      # Compiled English working paper (27 pages)
│   ├── references.bib                 # Unified English BibTeX bibliography
│   └── en/                            # Modular English LaTeX source & auto-generated tables
├── figures/
│   ├── media/                         # Hero pipeline diagram & 4 animated GIFs
│   └── *.{pdf,png}                    # Publication-grade static figures for paper & README
├── notebooks/
│   ├── 01_methodology_and_orthogonality.ipynb
│   ├── 02_monte_carlo_and_honest_cddf.ipynb
│   └── 03_clinical_ist_and_epidemic_ari.ipynb
├── src/dml_preprint/
│   ├── scores.py                      # Scalar 4-regime AIPW reference signals
│   ├── estimation.py                  # Cross-fitting, overlap-DML, ESS, honest BLP/GATES
│   ├── simulation.py                  # Five benchmark DGPs & Gauss-Legendre overlap truths
│   └── ari.py                         # Multiagent_ARI wrapper & vectorized NumPy backend
├── scripts/
│   ├── run_monte_carlo.py             # 7,500-sample MC + GBM sensitivity
│   ├── run_overlap_ablation.py        # 2,750-rep Theorem 1 orthogonality ablation
│   ├── run_hte_mc.py                  # Honest BLP/GATES MC verification
│   ├── run_ist.py                     # International Stroke Trial analysis & 50 splits
│   ├── run_ari.py                     # Multiagent_ARI simulation ensemble
│   ├── analyze_ari.py                 # ARI population, overlap & CDDF evaluation
│   ├── run_ari_estimated_propensity.py# ARI estimated-propensity overlap ablation
│   ├── make_en_figures.py             # Publication-grade static English figures
│   ├── make_github_visuals.py         # Hero pipeline banner & 4 animated GIFs
│   ├── build_en_notebooks.py          # Execute & embed PNGs in all 3 English notebooks
│   ├── build_en_paper_assets.py       # Auto-generate LaTeX macros & booktabs tables
│   └── verify_reproduction.py         # Deterministic seed-level reproduction check
├── tables/                            # Authoritative CSV summary tables
├── configs/                           # Frozen experiment designs & seed specifications
├── tests/                             # Unit tests (identities, estimation, integrity)
├── Makefile                           # Build, test, figure, visual, notebook, & paper targets
├── pyproject.toml                     # PEP 621 package configuration
└── REPRODUCE.md                       # Step-by-step reproduction instructions
```

---

## Quickstart

```sh
# 1. Install package & pinned dependencies
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-build-isolation

# 2. Run all unit, derivation-identity, artifact, media, notebook, and paper tests
make test

# 3. Regenerate paper figures, GitHub GIFs/diagram, notebooks, and working paper PDF
make figures
make visuals
make notebooks
make paper
```

For full data-fetching (IST v2 SHA-256 verification and `Multiagent_ARI` pinned commit `01288b5`) and end-to-end experiment reruns, see [`REPRODUCE.md`](REPRODUCE.md).

---

## Citation

```bibtex
@misc{lastovetsky2026dmloverlap,
  author       = {Lastovetsky, Dmitry A.},
  title        = {Double/Debiased Machine Learning and Honest Heterogeneity Inference for Factorial Treatments Under Weak Overlap},
  year         = {2026},
  institution  = {ITMO University, Institute of Mathematics},
  note         = {Working Paper and Reproducible Python Package \texttt{dml\_preprint}}
}
```

## License

Code in `src/`, `scripts/`, and `tests/` is released under the [MIT License](LICENSE). External datasets retain their upstream licenses (IST v2 under ODC-By in `data_raw/ist/LICENSE.txt`).
