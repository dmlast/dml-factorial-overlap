#!/usr/bin/env python3
"""Generate GitHub visual showcase assets in figures/media/:
  - pipeline_diagram.png         (Hero 4-regime DML/CDDF + Overlap workflow)
  - weak_overlap_collapse.gif    (Standard DML blowup vs. Corrected Overlap-DML)
  - orthogonality_correction.gif (Theorem 1: exact slope & empirical ablation)
  - collider_vs_dml.gif          (Observed confounding vs. irreparable collider bias)
  - honest_cddf_split.gif        (50/50 split BLP/GATES: synthetic HTE vs. IST null)
"""

import io
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import softmax
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "figures/media"
MEDIA.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))

from dml_preprint.estimation import CONTRASTS, average, crossfit, diagnostics, honest_hte, overlap, signals
from dml_preprint.simulation import generate, mean_functions, overlap_truth

TEAL = "#0B6E75"
PURPLE = "#6D4C9E"
OCHRE = "#D4802A"
SLATE = "#4A5568"
CRIMSON = "#C43E3E"
DARK = "#0F172A"
BG_LIGHT = "#F8FAFC"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "semibold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def fig_to_pil(fig: plt.Figure, dpi: int = 115) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    return img.convert("P", palette=Image.ADAPTIVE, colors=128)


def save_gif(frames: list[Image.Image], durations: list[int], path: Path) -> None:
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    size_kb = path.stat().st_size / 1024.0
    print(f"Saved {path.relative_to(ROOT)} ({len(frames)} frames, {size_kb:.1f} KB)")


def draw_pipeline_diagram() -> None:
    fig, ax = plt.subplots(figsize=(12.0, 5.6), dpi=240)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    ax.text(
        6.0,
        5.32,
        "Four-Regime Double/Debiased ML & Honest CDDF Under Weak Overlap",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color=DARK,
    )
    ax.text(
        6.0,
        4.98,
        "End-to-end pipeline separating population inference, overlap diagnostics (ESS), Neyman-orthogonal overlap correction, and honest subgroup testing",
        ha="center",
        va="center",
        fontsize=9.0,
        color=SLATE,
    )

    def box(x, y, w, h, title, body, edge=TEAL, fill="#F4FAFA", title_color=TEAL):
        rect = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            linewidth=1.5,
            edgecolor=edge,
            facecolor=fill,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2,
            y + h - 0.24,
            title,
            ha="center",
            va="top",
            fontsize=9.3,
            fontweight="bold",
            color=title_color,
        )
        ax.text(
            x + w / 2,
            y + h / 2 - 0.14,
            body,
            ha="center",
            va="center",
            fontsize=8.2,
            color=DARK,
            linespacing=1.35,
        )

    def arrow(x1, y1, x2, y2, color=SLATE):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", lw=1.6, color=color),
        )

    # Row 1: Data -> Cross-Fitting -> Overlap Audit
    box(
        0.35,
        3.45,
        3.25,
        1.12,
        "1. Pre-Treatment Data",
        "$(X_i, D_i, Y_i),\\; D = A + 2B \\in \\{00, 10, 01, 11\\}$\nStrict pre-treatment covariates (no colliders)",
        edge=TEAL,
        fill="#F2F9F9",
        title_color=TEAL,
    )
    box(
        4.35,
        3.45,
        3.30,
        1.12,
        "2. Stratified 5-Fold Cross-Fitting",
        "Out-of-fold $\\hat{\\mu}_j(X)$ & $\\hat{e}_j(X)$\nNo silent propensity clipping",
        edge=TEAL,
        fill="#F2F9F9",
        title_color=TEAL,
    )
    box(
        8.40,
        3.45,
        3.25,
        1.12,
        "3. Overlap Support Audit",
        "Harmonic weight $h(e) = (\\sum_j e_j^{-1})^{-1}$\nDiagnose rare arm via $\\mathrm{ESS}_{11}$",
        edge=PURPLE,
        fill="#F6F3FB",
        title_color=PURPLE,
    )
    arrow(3.68, 4.01, 4.27, 4.01)
    arrow(7.73, 4.01, 8.32, 4.01)

    # Branch lines from Box 3 down to 4a and 4b
    ax.plot([10.02, 10.02], [3.38, 3.05], lw=1.6, color=SLATE)
    ax.plot([3.02, 10.02], [3.05, 3.05], lw=1.6, color=SLATE)
    arrow(3.02, 3.05, 3.02, 2.75, color=TEAL)
    arrow(8.98, 3.05, 8.98, 2.75, color=PURPLE)
    ax.text(4.65, 3.16, "Adequate overlap (high $\\mathrm{ESS}_{11}$)", fontsize=8.0, color=TEAL, fontweight="semibold")
    ax.text(9.12, 2.86, "Weak overlap ($\\mathrm{ESS}_{11} \\ll n/4$)", fontsize=8.0, color=PURPLE, fontweight="semibold")

    # Row 2: 4a Standard DML | 4b Corrected Overlap-DML
    box(
        0.35,
        1.45,
        5.35,
        1.22,
        "4a. Population Contrast (Standard AIPW-DML)",
        "$\\phi_j = \\mu_j(X) + \\frac{1\\{D=j\\}}{e_j(X)}(Y - \\mu_j(X))$\nJoint $\\hat{\\theta}_{\\mathrm{joint}} = \\bar{\\phi}_{11}-\\bar{\\phi}_{00}$, Interaction $\\hat{\\theta}_{\\mathrm{int}} = \\bar{\\phi}_{11}-\\bar{\\phi}_{10}-\\bar{\\phi}_{01}+\\bar{\\phi}_{00}$",
        edge=TEAL,
        fill="#F2F9F9",
        title_color=TEAL,
    )
    box(
        6.30,
        1.45,
        5.35,
        1.22,
        "4b. Neyman-Orthogonal Overlap-DML (Theorem 1)",
        "$\\psi_h = h(e)\\,c_D\\frac{Y - \\mu_D}{e_D} + (c^\\top\\mu - \\theta_h)\\frac{h(e)^2}{e_D^2}$\nRestores zero Gateaux derivative in $(\\mu, e)$; targets $\\theta_h$",
        edge=PURPLE,
        fill="#F6F3FB",
        title_color=PURPLE,
    )

    # Row 3: Honest CDDF
    arrow(3.02, 1.38, 3.02, 1.08, color=SLATE)
    arrow(8.98, 1.38, 8.98, 1.08, color=SLATE)
    box(
        0.35,
        0.12,
        11.30,
        0.90,
        "5. Honest Heterogeneity Inference (50/50 Stratified CDDF Split)  |  Three Validation Pillars",
        "Auxiliary half $\\mathcal{A}$: train RF proxy $S(X)$ & tertiles  $\\rightarrow$  Main half $\\mathcal{M}$: BLP slope $\\beta$ & GATES $(\\gamma_1,\\gamma_2,\\gamma_3)$ (Bonferroni + Holm)\nValidated across:  [1] 7,500 + 2,750 MC Reps   [2] International Stroke Trial (N = 19,435)   [3] Multiagent_ARI (4,000 agents, 200 scenarios)",
        edge=SLATE,
        fill=BG_LIGHT,
        title_color=DARK,
    )

    out = MEDIA / "pipeline_diagram.png"
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out.relative_to(ROOT)} ({out.stat().st_size/1024:.1f} KB)")


def make_weak_overlap_gif() -> None:
    # Deterministic smooth base draws so shifting delta transitions smoothly
    rng = np.random.default_rng(202612)
    n = 1000
    x = np.column_stack([rng.uniform(-1, 1, (n, 2)), rng.binomial(1, 0.5, n)])
    eps = rng.normal(size=n)
    u_choice = rng.uniform(size=n)
    mu_true = mean_functions(x)
    tau_true = mu_true @ CONTRASTS["interaction"]
    x1, x2 = x[:, 0], x[:, 1]

    # Grid of shifts delta from 0.0 (moderate/balanced) to -3.5 (severe weak overlap)
    deltas_motion = np.linspace(0.0, -3.3, 18)
    deltas = list(deltas_motion) + list(deltas_motion[::-1][1:-1])
    # Add dwell frames at delta=0.0 and delta=-3.3
    schedule = [(0.0, 750)] + [(d, 100) for d in deltas_motion[1:-1]] + [(-3.3, 950)] + [(d, 100) for d in deltas_motion[::-1][1:-1]]

    # Precompute metrics smoothly along the sweep
    records = []
    for delta, dur in schedule:
        logits = np.zeros((n, 4))
        logits[:, 1] = 0.5 * x1
        logits[:, 2] = -0.5 * x2
        logits[:, 3] = 0.5 * x1 - 0.5 * x2 + delta - 1.5 * x1 * (abs(delta) / 3.3)
        p = softmax(logits, axis=1)
        d = (u_choice[:, None] > np.cumsum(p, axis=1)[:, :3]).sum(1)
        y = mu_true[np.arange(n), d] + eps

        # Exact overlap truth on this grid sample's covariates
        h_true = 1.0 / (1.0 / p).sum(1)
        theta_h = float(np.sum(h_true * tau_true) / np.sum(h_true))
        # Use quick 5-fold poly crossfit if arm counts >= 5
        if np.bincount(d, minlength=4).min() >= 5:
            mu_hat, e_hat, _ = crossfit(x, d, y, kind="poly", known_p=None, seed=101)
            diag = diagnostics(d, e_hat)
            phi = signals(y, d, mu_hat, e_hat)
            res_std = average(phi, CONTRASTS["interaction"])
            res_ow = overlap(y, d, mu_hat, e_hat, CONTRASTS["interaction"], known=False)
        else:
            diag = diagnostics(d, p)
            res_std = {"estimate": np.nan, "lo": np.nan, "hi": np.nan, "se": np.nan}
            res_ow = {"estimate": np.nan, "lo": np.nan, "hi": np.nan, "se": np.nan}

        records.append(
            {
                "delta": delta,
                "dur": dur,
                "p11": p[:, 3],
                "ess11": diag["ess3"],
                "n11": int((d == 3).sum()),
                "theta_h": theta_h,
                "std": res_std,
                "ow": res_ow,
            }
        )

    frames = []
    durations = []
    bins = np.linspace(0, 0.42, 32)
    hist_deltas = [r["delta"] for r in records]
    for i, rec in enumerate(records):
        fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.1))

        # Left: P(D=11 | X) density + ESS gauge
        axs[0].hist(
            rec["p11"],
            bins=bins,
            density=True,
            color=PURPLE if rec["ess11"] < 50 else TEAL,
            alpha=0.65,
            edgecolor="white",
            lw=0.6,
        )
        axs[0].axvline(0.05, color=CRIMSON, ls=":", lw=1.1)
        axs[0].set_xlim(0, 0.42)
        axs[0].set_ylim(0, 38)
        axs[0].set_xlabel("True Joint-Arm Propensity $p_{11}(X)$")
        axs[0].set_ylabel("Density")
        status_col = CRIMSON if rec["ess11"] < 50 else TEAL
        status_txt = "WEAK OVERLAP ALERT!" if rec["ess11"] < 50 else "Adequate Overlap"
        axs[0].set_title(f"A. Joint-Arm Collapse ($\\delta = {rec['delta']:.1f}$, $n_{{11}} = {rec['n11']}/1{{,}}000$)")
        axs[0].text(
            0.96,
            0.92,
            f"$\\mathrm{{ESS}}_{{11}} = {rec['ess11']:.1f}$\n{status_txt}",
            transform=axs[0].transAxes,
            ha="right",
            va="top",
            fontsize=9.0,
            fontweight="bold",
            color=status_col,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF5F5" if rec["ess11"] < 50 else "#F0FDF9", edgecolor=status_col),
        )
        axs[0].grid(alpha=0.2)

        # Right: Trajectory of 95% CI width & estimates along sweep up to current frame
        sub = records[: i + 1] if i <= 17 else records[:18]
        ds = [r["delta"] for r in sub]
        std_lo = [r["std"]["lo"] for r in sub]
        std_hi = [r["std"]["hi"] for r in sub]
        std_est = [r["std"]["estimate"] for r in sub]
        ow_lo = [r["ow"]["lo"] for r in sub]
        ow_hi = [r["ow"]["hi"] for r in sub]
        ow_est = [r["ow"]["estimate"] for r in sub]
        th_h = [r["theta_h"] for r in sub]

        axs[1].fill_between(ds, std_lo, std_hi, color=CRIMSON, alpha=0.18, label="Standard DML 95% CI")
        axs[1].plot(ds, std_est, color=CRIMSON, lw=1.8, label="Standard DML $\\hat{\\theta}_{\\mathrm{int}}$")
        axs[1].fill_between(ds, ow_lo, ow_hi, color=TEAL, alpha=0.25, label="Corrected Overlap-DML 95% CI")
        axs[1].plot(ds, ow_est, color=TEAL, lw=2.0, label="Corrected Overlap-DML $\\hat{\\theta}_h$")
        axs[1].plot(ds, th_h, color=PURPLE, ls="--", lw=1.2, label="Overlap Target $\\theta_h(\\delta)$")
        axs[1].axhline(0.500, color=SLATE, ls=":", lw=1.0, label="Population Truth $\\theta_{\\mathrm{int}} = 0.50$")
        axs[1].scatter([rec["delta"]], [rec["std"]["estimate"]], color=CRIMSON, s=42, zorder=6)
        axs[1].scatter([rec["delta"]], [rec["ow"]["estimate"]], color=TEAL, s=42, zorder=6)

        axs[1].set_xlim(0.1, -3.4)
        axs[1].set_ylim(-2.2, 3.2)
        axs[1].set_xlabel("Joint-Arm Logit Shift $\\delta$ (Left $\\to$ Right = Rarer Arm)")
        axs[1].set_ylabel("Interaction Estimate & 95% CI")
        axs[1].set_title("B. Standard DML Variance Explosion vs. Overlap Recovery")
        axs[1].legend(loc="lower left", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92)
        axs[1].grid(alpha=0.2)

        fig.suptitle("Why Weak Overlap Breaks Standard DML — and How Overlap-DML Stabilizes Inference", fontsize=11.0, fontweight="bold", color=DARK)
        fig.tight_layout()
        frames.append(fig_to_pil(fig, dpi=110))
        durations.append(rec["dur"])

    save_gif(frames, durations, MEDIA / "weak_overlap_collapse.gif")


def make_orthogonality_gif() -> None:
    # Left panel: Exact 2-point finite-support moment curve from Appendix A (Example 1)
    p_states = ((0.1, 0.2, 0.3, 0.4), (0.25, 0.25, 0.25, 0.25))
    m_states = ((2.0, 3.0, 4.0, 6.0), (1.0, 2.0, 3.0, 7.0))
    c_vec = (1.0, -1.0, -1.0, 1.0)

    def h_fn(e):
        return 1.0 / sum(1.0 / v for v in e)

    def c_fn(m):
        return sum(c * v for c, v in zip(c_vec, m))

    theta_ex = sum(h_fn(p) * c_fn(m) for p, m in zip(p_states, m_states)) / sum(h_fn(p) for p in p_states)

    def moment(t: float, corrected: bool) -> float:
        total = 0.0
        for x_idx, (p, m) in enumerate(zip(p_states, m_states)):
            v = (0.02, -0.02, 0.0, 0.0) if x_idx == 0 else (0.0, 0.0, 0.0, 0.0)
            e = tuple(a + t * b for a, b in zip(p, v))
            for d in range(4):
                psi = h_fn(e) * (c_fn(m) - theta_ex)
                if corrected:
                    psi += (c_fn(m) - theta_ex) * (h_fn(e) ** 2 / e[d] ** 2 - h_fn(e))
                total += 0.5 * p[d] * psi
        return total

    ts = np.linspace(-0.8, 0.8, 161)
    naive_curve = np.array([moment(t, False) for t in ts]) * 1000.0  # x10^-3 for readability
    corr_curve = np.array([moment(t, True) for t in ts]) * 1000.0

    # Right panel: Real empirical ablation data at n=1000
    abl_raw = pd.read_csv(ROOT / "output/results/overlap_ablation.csv", low_memory=False)
    abl_sum = pd.read_csv(ROOT / "tables/overlap_ablation_summary.csv")
    arms = [
        ("logistic_c1", "Logistic ($C = 1.0$)"),
        ("logistic_c005", "Logistic ($C = 0.05$)"),
        ("logistic_c002", "Logistic ($C = 0.02$)"),
        ("hgb_propensity", "Boosted Trees (HGB)"),
    ]

    # Build KDEs on [-1.5, 2.2] for each arm
    x_grid = np.linspace(-1.2, 2.0, 240)
    kdes = {}
    stats_lookup = {}
    for learner, title in arms:
        sub_raw = abl_raw[(abl_raw.propensity_learner == learner) & (abl_raw.n == 1000) & (abl_raw.contrast == "interaction") & abl_raw.error.isna()]
        n_vals = sub_raw[sub_raw.method == "naive_overlap"]["estimate"].to_numpy()
        c_vals = sub_raw[sub_raw.method == "corrected_overlap"]["estimate"].to_numpy()
        kdes[learner] = (gaussian_kde(n_vals)(x_grid), gaussian_kde(c_vals)(x_grid))
        sn = abl_sum[(abl_sum.propensity_learner == learner) & (abl_sum.n == 1000) & (abl_sum.method == "naive_overlap") & (abl_sum.contrast == "interaction")].iloc[0]
        sc = abl_sum[(abl_sum.propensity_learner == learner) & (abl_sum.n == 1000) & (abl_sum.method == "corrected_overlap") & (abl_sum.contrast == "interaction")].iloc[0]
        stats_lookup[learner] = (sn, sc, title)

    # Create smooth frames stepping across t_marker and interpolating across learners
    frame_specs = []
    t_positions = np.linspace(-0.6, 0.6, 24)
    for idx_step, t_val in enumerate(t_positions):
        arm_pos = (idx_step / (len(t_positions) - 1)) * (len(arms) - 1)
        arm_lo = min(int(np.floor(arm_pos)), len(arms) - 2)
        alpha = arm_pos - arm_lo
        frame_specs.append((t_val, arm_lo, alpha, 110))
    # Pause cleanly at t=0 and strong regularization C=0.02 (arm 2) and HGB (arm 3)
    frame_specs.insert(12, (0.0, 2, 0.0, 1200))
    frame_specs.append((0.0, 2, 1.0, 1100))

    frames = []
    durations = []
    for t_val, arm_lo, alpha, dur in frame_specs:
        fig, axs = plt.subplots(1, 2, figsize=(10.6, 4.1))

        # Left panel: Moment curve + tangent at t_val
        axs[0].plot(ts, naive_curve, color=CRIMSON, lw=2.0, label="Naive Overlap-AIPW (non-orthogonal)")
        axs[0].plot(ts, corr_curve, color=TEAL, lw=2.2, label="Corrected Overlap-DML (Theorem 1)")
        axs[0].axhline(0, color="#94A3B8", ls=":", lw=1.0)
        axs[0].axvline(0, color="#94A3B8", ls=":", lw=1.0)

        y_n = moment(t_val, False) * 1000.0
        y_c = moment(t_val, True) * 1000.0
        slope_n = (moment(t_val + 1e-4, False) - moment(t_val - 1e-4, False)) / 2e-4 * 1000.0
        slope_c = (moment(t_val + 1e-4, True) - moment(t_val - 1e-4, True)) / 2e-4 * 1000.0
        seg = np.array([-0.28, 0.28])
        axs[0].plot(t_val + seg, y_n + slope_n * seg, color=DARK, lw=1.5, ls="--")
        axs[0].plot(t_val + seg, y_c + slope_c * seg, color=TEAL, lw=1.5, ls="--")
        axs[0].scatter([t_val, t_val], [y_n, y_c], color=[CRIMSON, TEAL], s=50, zorder=6)

        axs[0].set_xlim(-0.8, 0.8)
        axs[0].set_ylim(-2.5, 2.2)
        axs[0].set_xlabel("Propensity Perturbation $t$ ($e = p + tv$)")
        axs[0].set_ylabel("Population Moment $\\mathbb{E}[\\psi] \\times 10^3$")
        axs[0].set_title("A. Exact Moment Derivative (Example 1, $t=0$)")
        axs[0].text(
            0.04,
            0.12,
            f"Slope at $t={t_val:+.2f}$:\nNaive = {slope_n/1000:+.6f}\nCorrected = {slope_c/1000:+.6f}",
            transform=axs[0].transAxes,
            fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_LIGHT, edgecolor="#CBD5E1"),
        )
        axs[0].legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white")
        axs[0].grid(alpha=0.2)

        # Right panel: Empirical estimate density from 2,750-rep ablation
        l1 = arms[arm_lo][0]
        l2 = arms[arm_lo + 1][0]
        kn = (1 - alpha) * kdes[l1][0] + alpha * kdes[l2][0]
        kc = (1 - alpha) * kdes[l1][1] + alpha * kdes[l2][1]
        active_arm = l1 if alpha < 0.5 else l2
        sn, sc, arm_title = stats_lookup[active_arm]

        axs[1].fill_between(x_grid, kn, color=CRIMSON, alpha=0.28, label="Naive Overlap-AIPW")
        axs[1].plot(x_grid, kn, color=CRIMSON, lw=1.7)
        axs[1].fill_between(x_grid, kc, color=TEAL, alpha=0.34, label="Corrected Overlap-DML")
        axs[1].plot(x_grid, kc, color=TEAL, lw=2.0)
        axs[1].axvline(0.19652, color=DARK, ls="--", lw=1.3, label="True $\\theta_{h,\\mathrm{int}} = 0.197$")
        axs[1].set_xlim(-1.0, 1.8)
        axs[1].set_ylim(0, 1.72)
        axs[1].set_xlabel("Interaction Estimate $\\hat{\\theta}_h$ ($n=1{,}000$, weak overlap)")
        axs[1].set_ylabel("Empirical Density")
        axs[1].set_title(f"B. Empirical Ablation: {arm_title}")
        axs[1].text(
            0.03,
            0.96,
            f"Naive: Bias={sn.bias:+.3f}, RMSE={sn.rmse:.3f}, Cov={sn.coverage:.3f}\n"
            f"Corr.: Bias={sc.bias:+.3f}, RMSE={sc.rmse:.3f}, Cov={sc.coverage:.3f}",
            transform=axs[1].transAxes,
            ha="left",
            va="top",
            fontsize=7.4,
            bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_LIGHT, edgecolor="#CBD5E1"),
        )
        axs[1].legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white")
        axs[1].grid(alpha=0.2)

        fig.suptitle("Theorem 1: Naive Overlap Weighting Fails Orthogonality; $h(e)^2 / e_D^2$ Restores It", fontsize=11.0, fontweight="bold", color=DARK)
        fig.tight_layout()
        frames.append(fig_to_pil(fig, dpi=110))
        durations.append(dur)

    save_gif(frames, durations, MEDIA / "orthogonality_correction.gif")


def make_collider_gif() -> None:
    mc_sum = pd.read_csv(ROOT / "tables/mc_final_poly_summary.csv")
    n_grid = [500, 1000, 2000]

    # Precompute smooth sample trajectory on fixed 2,000-unit datasets
    z_obs = generate(2000, 777, "observed_confounding")
    z_col = generate(2000, 888, "collider")

    sub_ns = [250, 400, 500, 750, 1000, 1400, 2000]
    pts = []
    for nv in sub_ns:
        # Observed confounding: unadjusted vs DML
        d_o, y_o, x_o = z_obs["d"][:nv], z_obs["y"][:nv], z_obs["x"][:nv]
        means_o = np.array([y_o[d_o == j].mean() for j in range(4)])
        infl_o = sum(CONTRASTS["interaction"][j] * (d_o == j) * (y_o - means_o[j]) / np.mean(d_o == j) for j in range(4))
        from dml_preprint.estimation import summarize
        r_unadj = summarize(means_o @ CONTRASTS["interaction"], infl_o)
        mu_o, e_o, _ = crossfit(x_o, d_o, y_o, kind="poly", known_p=None, seed=777)
        r_dml_o = average(signals(y_o, d_o, mu_o, e_o), CONTRASTS["interaction"])

        # Collider: valid X vs invalid (X, C)
        d_c, y_c, x_c, col_c = z_col["d"][:nv], z_col["y"][:nv], z_col["x"][:nv], z_col["collider"][:nv]
        mu_cv, e_cv, _ = crossfit(x_c, d_c, y_c, kind="poly", known_p=[0.25] * 4, seed=888)
        r_col_val = average(signals(y_c, d_c, mu_cv, e_cv), CONTRASTS["interaction"])
        xc_bad = np.column_stack([x_c, col_c])
        mu_cb, e_cb, _ = crossfit(xc_bad, d_c, y_c, kind="poly", known_p=None, seed=888)
        r_col_bad = average(signals(y_c, d_c, mu_cb, e_cb), CONTRASTS["interaction"])

        # Nearest MC coverage from 500-rep frozen summary
        n_snap = min(n_grid, key=lambda g: abs(g - nv))
        cov_obs = mc_sum[(mc_sum.scenario == "observed_confounding") & (mc_sum.n == n_snap) & (mc_sum.method == "dml") & (mc_sum.contrast == "interaction")].iloc[0].coverage
        cov_unadj = mc_sum[(mc_sum.scenario == "observed_confounding") & (mc_sum.n == n_snap) & (mc_sum.method == "unadjusted") & (mc_sum.contrast == "interaction")].iloc[0].coverage
        cov_col_val = mc_sum[(mc_sum.scenario == "collider") & (mc_sum.n == n_snap) & (mc_sum.method == "dml") & (mc_sum.contrast == "interaction")].iloc[0].coverage
        cov_col_bad = mc_sum[(mc_sum.scenario == "collider") & (mc_sum.n == n_snap) & (mc_sum.method == "collider_adjusted") & (mc_sum.contrast == "interaction")].iloc[0].coverage

        pts.append(
            {
                "n": nv,
                "n_snap": n_snap,
                "unadj": r_unadj,
                "dml_obs": r_dml_o,
                "col_val": r_col_val,
                "col_bad": r_col_bad,
                "cov": (cov_obs, cov_unadj, cov_col_val, cov_col_bad),
            }
        )

    frames = []
    durations = []
    for k in range(len(pts)):
        cur = pts[: k + 1]
        ns = [p["n"] for p in cur]
        last = cur[-1]
        fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.1), sharey=True)

        # Left: Observed confounding
        axs[0].fill_between(ns, [p["unadj"]["lo"] for p in cur], [p["unadj"]["hi"] for p in cur], color=OCHRE, alpha=0.22, label="Unadjusted 95% CI")
        axs[0].plot(ns, [p["unadj"]["estimate"] for p in cur], color=OCHRE, lw=1.7, ls="--", marker="D", markersize=4, label="Unadjusted")
        axs[0].fill_between(ns, [p["dml_obs"]["lo"] for p in cur], [p["dml_obs"]["hi"] for p in cur], color=TEAL, alpha=0.25, label="DML ($X$) 95% CI")
        axs[0].plot(ns, [p["dml_obs"]["estimate"] for p in cur], color=TEAL, lw=2.0, marker="o", markersize=4, label="Standard DML ($X$)")
        axs[0].axhline(0.50, color=DARK, lw=1.2, ls="-", label="True $\\theta_{\\mathrm{int}} = 0.50$")
        axs[0].set_title(f"A. Observed Confounding ($n = {last['n']:,}$)")
        axs[0].text(
            0.97,
            0.05,
            f"500-rep Coverage ($n={last['n_snap']:,}$):\nDML ($X$): {last['cov'][0]:.3f}  |  Unadj.: {last['cov'][1]:.3f}",
            transform=axs[0].transAxes,
            ha="right",
            va="bottom",
            fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_LIGHT, edgecolor=TEAL),
        )
        axs[0].legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white")

        # Right: Post-treatment collider
        axs[1].fill_between(ns, [p["col_val"]["lo"] for p in cur], [p["col_val"]["hi"] for p in cur], color=TEAL, alpha=0.22, label="Valid DML ($X$) 95% CI")
        axs[1].plot(ns, [p["col_val"]["estimate"] for p in cur], color=TEAL, lw=1.8, marker="o", markersize=4, label="Valid DML ($X$)")
        axs[1].fill_between(ns, [p["col_bad"]["lo"] for p in cur], [p["col_bad"]["hi"] for p in cur], color=CRIMSON, alpha=0.25, label="Collider DML ($X, C$) 95% CI")
        axs[1].plot(ns, [p["col_bad"]["estimate"] for p in cur], color=CRIMSON, lw=2.0, marker="X", markersize=5, label="Collider DML ($X, C$)")
        axs[1].axhline(0.50, color=DARK, lw=1.2, ls="-", label="True $\\theta_{\\mathrm{int}} = 0.50$")
        axs[1].axhline(0.00, color=CRIMSON, lw=1.0, ls=":", label="Collider Limit ($0.00$)")
        axs[1].set_title(f"B. Post-Treatment Collider Trap ($n = {last['n']:,}$)")
        axs[1].text(
            0.97,
            0.05,
            f"500-rep Coverage ($n={last['n_snap']:,}$):\nValid ($X$): {last['cov'][2]:.3f}  |  +Collider: {last['cov'][3]:.3f}",
            transform=axs[1].transAxes,
            ha="right",
            va="bottom",
            fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF5F5", edgecolor=CRIMSON),
        )
        axs[1].legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white")

        for ax in axs:
            ax.set_xlim(200, 2100)
            ax.set_ylim(-0.65, 1.30)
            ax.set_xlabel("Sample Size ($n$)")
            ax.grid(alpha=0.2)
        axs[0].set_ylabel("Additive Interaction Estimate & 95% CI")

        fig.suptitle("What DML Fixes vs. Cannot Fix: Confounding Removal vs. Collider Collapse", fontsize=11.0, fontweight="bold", color=DARK)
        fig.tight_layout()
        frames.append(fig_to_pil(fig, dpi=110))
        durations.append(1200 if last["n"] in (500, 1000, 2000) else 350)

    # Hold final frame cleanly before looping
    durations[-1] = 1800
    save_gif(frames, durations, MEDIA / "collider_vs_dml.gif")


def make_honest_cddf_gif() -> None:
    # Synthetic heterogeneous MC (n=2000) vs IST 50 splits
    z_mc = generate(2000, 20261016, "observed_confounding")
    hte_mc, det_mc = honest_hte(z_mc["x"], z_mc["d"], z_mc["y"], kind="poly", seed=20261016)

    ist_splits = pd.read_csv(ROOT / "tables/ist_repeated_splits.csv")
    ist_primary = json.loads((ROOT / "output/results/ist_hte.json").read_text())["primary"]["ordinary"]

    # Build 12 clean step frames:
    # Frames 0-3: Show MC Auxiliary Discovery -> Held-out GATES tertiles (significant!)
    # Frames 4-15: Cycle through IST splits showing GATES tertiles + Holm p-value (null!)
    frames = []
    durations = []

    mc_gates = hte_mc["gates"]
    mc_est = [g["estimate"] for g in mc_gates]
    mc_lo = [g["lo"] for g in mc_gates]
    mc_hi = [g["hi"] for g in mc_gates]

    ist_prim_est = [g["estimate"] * 100 for g in ist_primary["gates"]]
    ist_prim_lo = [g["lo"] * 100 for g in ist_primary["gates"]]
    ist_prim_hi = [g["hi"] * 100 for g in ist_primary["gates"]]

    split_indices = [0, 3, 7, 12, 18, 24, 30, 36, 42, 47]
    for step_idx in range(len(split_indices) + 2):
        fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.1))

        # Left panel: Synthetic heterogeneous MC (always crisp reference)
        if step_idx == 0:
            # Show auxiliary proxy training highlight
            axs[0].scatter(
                det_mc["proxy"][:250],
                det_mc["phi"][:250],
                alpha=0.35,
                s=16,
                color=TEAL,
                label="Held-out signals $\\hat{\\phi}_{\\mathrm{int}}$ ($\\mathcal{M}$)",
            )
            xs_line = np.linspace(det_mc["proxy"].min(), det_mc["proxy"].max(), 50)
            axs[0].plot(xs_line, hte_mc["mean"]["estimate"] + hte_mc["blp"]["estimate"] * (xs_line - det_mc["proxy"].mean()), color=DARK, lw=2.0, label=f"BLP $\\hat{{\\beta}} = {hte_mc['blp']['estimate']:.2f}$")
            axs[0].set_xlabel("Frozen Proxy Score $S(X)$ from Half $\\mathcal{A}$")
            axs[0].set_ylabel("Honest Pseudo-Outcome $\\hat{\\phi}_{\\mathrm{int}}$ ($\\mathcal{M}$)")
            axs[0].set_title("A. Synthetic HTE: Honest BLP Projection ($\\mathcal{M}$)")
            axs[0].legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white")
            axs[0].text(0.97, 0.06, f"Holm $p = {hte_mc['holm_p_blp']:.4f}$\nHeterogeneity detected!", transform=axs[0].transAxes, ha="right", va="bottom", fontsize=8.5, fontweight="bold", color=TEAL, bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0FDF9", edgecolor=TEAL))
        else:
            axs[0].errorbar(
                [1, 2, 3],
                mc_est,
                yerr=[np.array(mc_est) - np.array(mc_lo), np.array(mc_hi) - np.array(mc_est)],
                fmt="o",
                color=TEAL,
                capsize=6,
                lw=1.8,
                markersize=7,
            )
            axs[0].axhline(0, color="#64748B", ls=":", lw=1.0)
            axs[0].set_xticks([1, 2, 3], ["Tertile 1\n(Low $S$)", "Tertile 2\n(Mid $S$)", "Tertile 3\n(High $S$)"])
            axs[0].set_ylabel("GATES Interaction Estimate (95% Bonferroni)")
            axs[0].set_ylim(-1.0, 2.2)
            axs[0].set_title("A. Synthetic HTE: Honest GATES ($n = 2{,}000$)")
            axs[0].text(
                0.97,
                0.06,
                f"$\\widehat{{\\Delta\\gamma}} = {hte_mc['gap']['estimate']:.2f}$ (Holm $p < 0.001$)\nTrue heterogeneity cleanly detected",
                transform=axs[0].transAxes,
                ha="right",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color=TEAL,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0FDF9", edgecolor=TEAL),
            )
        axs[0].grid(alpha=0.2)

        # Right panel: IST clinical trial across primary + repeated splits
        if step_idx < 2:
            g_est, g_lo, g_hi = ist_prim_est, ist_prim_lo, ist_prim_hi
            title_r = "B. IST Trial ($N = 19{,}435$): Primary Split"
            hp = ist_primary["holm_p_gap"]
            gap_v = ist_primary["gap"]["estimate"] * 100
        else:
            srow = ist_splits.iloc[split_indices[step_idx - 2]]
            g_est = [srow.g0 * 100, srow.g1 * 100, srow.g2 * 100]
            # Approximate Bonferroni width using primary SE scale for split visualization
            prim_half = [100 * (g["hi"] - g["lo"]) / 2 for g in ist_primary["gates"]]
            g_lo = [v - w for v, w in zip(g_est, prim_half)]
            g_hi = [v + w for v, w in zip(g_est, prim_half)]
            title_r = f"B. IST Trial: Repeated Split #{split_indices[step_idx - 2] + 1}/50"
            hp = min(srow.holm_p_blp, srow.holm_p_gap)
            gap_v = srow.gap * 100

        axs[1].errorbar(
            [1, 2, 3],
            g_est,
            yerr=[np.array(g_est) - np.array(g_lo), np.array(g_hi) - np.array(g_est)],
            fmt="s",
            color=PURPLE,
            capsize=6,
            lw=1.8,
            markersize=7,
        )
        axs[1].axhline(0, color="#64748B", ls=":", lw=1.0)
        axs[1].set_xticks([1, 2, 3], ["Tertile 1", "Tertile 2", "Tertile 3"])
        axs[1].set_ylabel("Interaction on 14d Mortality, pp (95% Bonf.)")
        axs[1].set_ylim(-9.5, 8.5)
        axs[1].set_title(title_r)
        axs[1].text(
            0.97,
            0.06,
            f"$\\widehat{{\\Delta\\gamma}} = {gap_v:+.2f}$ pp  |  Min Holm $p = {hp:.3f}$\n0/50 splits reject null (min $p = 0.124$)",
            transform=axs[1].transAxes,
            ha="right",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=PURPLE,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F6F3FB", edgecolor=PURPLE),
        )
        axs[1].grid(alpha=0.2)

        fig.suptitle("Honest 50/50 CDDF Split: Finding Real Synergy vs. Blocking Noise in IST", fontsize=11.0, fontweight="bold", color=DARK)
        fig.tight_layout()
        frames.append(fig_to_pil(fig, dpi=110))
        durations.append(1300 if step_idx in (0, 1, len(split_indices) + 1) else 500)

    save_gif(frames, durations, MEDIA / "honest_cddf_split.gif")


def main() -> None:
    draw_pipeline_diagram()
    make_weak_overlap_gif()
    make_orthogonality_gif()
    make_collider_gif()
    make_honest_cddf_gif()


if __name__ == "__main__":
    main()
