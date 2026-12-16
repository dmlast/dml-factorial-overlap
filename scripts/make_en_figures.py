#!/usr/bin/env python3
"""Generate publication-grade English figures (PDF + 300-DPI PNG) in figures/."""

import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))

from dml_preprint.simulation import generate

# Unified colorblind-safe palette
TEAL = "#0B6E75"
PURPLE = "#6D4C9E"
OCHRE = "#D4802A"
SLATE = "#4A5568"
CRIMSON = "#C43E3E"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "semibold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG_DIR / f"{name}.pdf")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300)
    plt.close(fig)


def plot_mc_bias_rmse() -> None:
    df = pd.read_csv(ROOT / "tables/mc_final_poly_summary.csv")
    df = df[(df.contrast == "interaction") & (df.n == 1000)].copy()

    scenarios = [
        "randomized",
        "observed_confounding",
        "weak_overlap",
        "collider",
        "hidden_confounder",
    ]
    scen_labels = [
        "Randomized\n(Valid ID)",
        "Observed\nConfounding",
        "Weak\nOverlap",
        "Collider\nBias",
        "Hidden\nConfounder",
    ]
    x_pos = np.arange(len(scenarios))

    methods = [
        ("unadjusted", "Unadjusted contrast", OCHRE, "D", -0.18),
        ("dml", "Standard DML (poly)", TEAL, "o", -0.06),
        ("oracle", "Oracle AIPW", SLATE, "^", 0.06),
        ("dml_overlap", "Overlap-DML (vs. $\\theta_h$)", PURPLE, "s", 0.18),
        ("collider_adjusted", "DML + collider $C$", CRIMSON, "X", 0.18),
    ]

    fig, axs = plt.subplots(1, 2, figsize=(11.2, 4.3), sharex=True)
    for ax in axs:
        ax.axvspan(1.5, 2.5, color="#F3EFFA", alpha=0.75, zorder=0)
        ax.axvspan(2.5, 4.5, color="#FDF2F2", alpha=0.75, zorder=0)
        ax.axvline(1.5, color="#CBD5E1", lw=0.9, ls="--", zorder=1)
        ax.axvline(2.5, color="#CBD5E1", lw=0.9, ls="--", zorder=1)
        ax.grid(axis="y", alpha=0.25, zorder=0)

    for method, label, color, marker, offset in methods:
        sub = df[df.method == method].set_index("scenario").reindex(scenarios)
        valid = sub["bias"].notna().to_numpy()
        xs = x_pos[valid] + offset
        axs[0].scatter(
            xs,
            sub.loc[valid, "bias"],
            color=color,
            marker=marker,
            s=58,
            label=label,
            zorder=4,
            edgecolors="white",
            linewidths=0.5,
        )
        axs[1].scatter(
            xs,
            sub.loc[valid, "rmse"],
            color=color,
            marker=marker,
            s=58,
            label=label,
            zorder=4,
            edgecolors="white",
            linewidths=0.5,
        )

    axs[0].axhline(0, color="#1E293B", lw=0.8, ls="-", zorder=2)
    axs[0].set_ylabel("Empirical Bias")
    axs[0].set_title("A. Bias across identification regimes ($n = 1{,}000$)")
    axs[0].set_ylim(-1.42, 1.15)
    axs[0].legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92)

    axs[1].set_yscale("log")
    axs[1].set_ylabel("RMSE (log scale)")
    axs[1].set_title("B. Root Mean Squared Error ($n = 1{,}000$, 500 reps)")
    axs[1].annotate(
        "19$\\times$ RMSE drop\n(5.61 $\\to$ 0.29)",
        xy=(2.18, 0.305),
        xytext=(1.15, 0.62),
        fontsize=7.8,
        color=PURPLE,
        fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PURPLE, lw=0.9),
    )

    for ax in axs:
        ax.set_xticks(x_pos, scen_labels)
        ax.set_xlim(-0.5, 4.5)

    axs[0].text(0.5, 1.04, "Valid ID", ha="center", fontsize=8, color=TEAL, fontweight="semibold")
    axs[0].text(2.0, 1.04, "Rare Arm", ha="center", fontsize=8, color=PURPLE, fontweight="semibold")
    axs[0].text(3.5, 1.04, "Invalid ID", ha="center", fontsize=8, color=CRIMSON, fontweight="semibold")

    fig.tight_layout()
    save_fig(fig, "mc_bias_rmse")


def plot_mc_coverage_length() -> None:
    df = pd.read_csv(ROOT / "tables/mc_final_poly_summary.csv")
    df = df[df.contrast == "interaction"].copy()

    series = [
        ("randomized", "dml", "Randomized (Standard DML)", TEAL, "o", "-"),
        ("observed_confounding", "dml", "Observed confounding (Standard DML)", OCHRE, "^", "-"),
        ("weak_overlap", "dml", "Weak overlap (Standard DML)", CRIMSON, "D", "-"),
        ("weak_overlap", "dml_overlap", "Weak overlap (Corrected Overlap-DML, vs. $\\theta_h$)", PURPLE, "s", "--"),
    ]

    fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.2))
    for scen, meth, label, color, marker, ls in series:
        sub = df[(df.scenario == scen) & (df.method == meth)].sort_values("n")
        axs[0].errorbar(
            sub.n,
            sub.coverage,
            yerr=1.96 * sub.coverage_mcse,
            color=color,
            marker=marker,
            ls=ls,
            lw=1.6,
            capsize=3.5,
            label=label,
        )
        axs[1].plot(
            sub.n,
            sub.ci_length,
            color=color,
            marker=marker,
            ls=ls,
            lw=1.6,
            label=label,
        )

    axs[0].axhline(0.95, color="#1E293B", ls=":", lw=1.1, label="Nominal 0.95")
    axs[0].set_ylim(0.76, 1.01)
    axs[0].set_ylabel("Empirical 95% CI Coverage")
    axs[0].set_title("A. Coverage ($\\pm 1.96\\,\\mathrm{MCSE}$, 500 replications)")
    axs[0].legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)

    axs[1].set_yscale("log")
    axs[1].set_ylabel("Mean 95% CI Width (log scale)")
    axs[1].set_title("B. Average Interval Width vs. Sample Size")

    for ax in axs:
        ax.set_xlabel("Sample Size ($n$)")
        ax.set_xticks([500, 1000, 2000])
        ax.grid(alpha=0.25)

    fig.tight_layout()
    save_fig(fig, "mc_coverage_length")


def plot_mc_overlap_ablation() -> None:
    df = pd.read_csv(ROOT / "tables/overlap_ablation_summary.csv")
    df = df[df.contrast == "interaction"].copy()

    arms = [
        ("logistic_c1", 500, "Logit ($C=1$)\n$n=500$"),
        ("logistic_c1", 1000, "Logit ($C=1$)\n$n=1{,}000$"),
        ("logistic_c1", 2000, "Logit ($C=1$)\n$n=2{,}000$"),
        ("logistic_c005", 1000, "Logit ($0.05$)\n$n=1{,}000$"),
        ("logistic_c002", 1000, "Logit ($0.02$)\n$n=1{,}000$"),
        ("hgb_propensity", 1000, "Boosted\n$n=1{,}000$"),
    ]
    x = np.arange(len(arms))
    labels = [a[2] for a in arms]

    def extract(method: str) -> pd.DataFrame:
        rows = []
        for learner, n_val, _ in arms:
            row = df[
                (df.propensity_learner == learner)
                & (df.n == n_val)
                & (df.method == method)
            ].iloc[0]
            rows.append(row)
        return pd.DataFrame(rows).reset_index(drop=True)

    naive = extract("naive_overlap")
    corr = extract("corrected_overlap")

    fig, axs = plt.subplots(1, 2, figsize=(11.8, 4.3), sharex=True)
    width = 0.34

    axs[0].bar(x - width / 2, naive.rmse, width, color=CRIMSON, alpha=0.85, label="Naive overlap-AIPW (RMSE)")
    axs[0].bar(x + width / 2, corr.rmse, width, color=TEAL, alpha=0.90, label="Corrected overlap-DML (RMSE)")
    axs[0].scatter(x - width / 2, naive.bias.abs(), color="#1E293B", marker="o", s=26, zorder=5, label="$|\\mathrm{Bias}|$ (Naive)")
    axs[0].scatter(x + width / 2, corr.bias.abs(), color=OCHRE, marker="D", s=26, zorder=5, label="$|\\mathrm{Bias}|$ (Corrected)")
    axs[0].set_ylabel("RMSE / Absolute Bias (target $\\theta_h = 0.197$)")
    axs[0].set_title("A. Estimation Error: Naive vs. Neyman-Orthogonal Overlap")
    axs[0].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.6)
    axs[0].grid(axis="y", alpha=0.25)

    axs[1].errorbar(
        x - 0.10,
        naive.coverage,
        yerr=1.96 * naive.coverage_mcse,
        fmt="o",
        color=CRIMSON,
        capsize=4,
        lw=1.4,
        label="Naive overlap-AIPW",
    )
    axs[1].errorbar(
        x + 0.10,
        corr.coverage,
        yerr=1.96 * corr.coverage_mcse,
        fmt="s",
        color=TEAL,
        capsize=4,
        lw=1.4,
        label="Corrected overlap-DML",
    )
    axs[1].axhline(0.95, color="#1E293B", ls=":", lw=1.1, label="Nominal 0.95")
    axs[1].set_ylim(0.55, 1.02)
    axs[1].set_ylabel("Empirical 95% CI Coverage")
    axs[1].set_title("B. 95% CI Coverage Across Propensity Specifications")
    axs[1].legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)
    axs[1].grid(axis="y", alpha=0.25)

    for ax in axs:
        ax.axvline(2.5, color="#CBD5E1", lw=0.9, ls="--")
        ax.set_xticks(x, labels, fontsize=7.8)

    fig.tight_layout()
    save_fig(fig, "mc_overlap_ablation")


def plot_mc_overlap_diagnostics() -> None:
    df = pd.read_csv(ROOT / "tables/mc_final_poly_summary.csv")
    df = df[(df.contrast == "interaction") & (df.method == "dml")].copy()

    z_obs = generate(20000, 818, "observed_confounding")["p"]
    z_weak = generate(20000, 818, "weak_overlap")["p"]
    h_obs = 1.0 / (1.0 / z_obs).sum(1)
    h_weak = 1.0 / (1.0 / z_weak).sum(1)

    fig, axs = plt.subplots(1, 3, figsize=(11.4, 3.7))

    # Panel A: True P(D=11 | X) without negative-axis artifact
    axs[0].axvline(0.25, color=TEAL, lw=2.0, ls="-", label="Randomized (point mass at 0.25)")
    axs[0].hist(
        z_obs[:, 3],
        bins=np.linspace(0, 0.44, 36),
        density=True,
        histtype="stepfilled",
        alpha=0.22,
        color=OCHRE,
        edgecolor=OCHRE,
        lw=1.3,
        label="Observed confounding",
    )
    axs[0].hist(
        z_weak[:, 3],
        bins=np.linspace(0, 0.44, 48),
        density=True,
        histtype="stepfilled",
        alpha=0.28,
        color=PURPLE,
        edgecolor=PURPLE,
        lw=1.3,
        label="Weak overlap",
    )
    axs[0].set_xlim(0, 0.44)
    axs[0].set_xlabel("True $p_{11}(X) = P(D = 11 \\mid X)$")
    axs[0].set_ylabel("Density")
    axs[0].set_title("A. Rare-Arm Propensity Distribution")
    axs[0].legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white")
    axs[0].grid(alpha=0.2)

    # Panel B: Harmonic overlap weight h(X)
    axs[1].axvline(0.0625, color=TEAL, lw=2.0, ls="-", label="Randomized ($h = 1/16$)")
    axs[1].hist(
        h_obs,
        bins=np.linspace(0, 0.068, 36),
        density=True,
        histtype="stepfilled",
        alpha=0.22,
        color=OCHRE,
        edgecolor=OCHRE,
        lw=1.3,
        label="Observed confounding",
    )
    axs[1].hist(
        h_weak,
        bins=np.linspace(0, 0.068, 36),
        density=True,
        histtype="stepfilled",
        alpha=0.28,
        color=PURPLE,
        edgecolor=PURPLE,
        lw=1.3,
        label="Weak overlap",
    )
    axs[1].set_xlim(0, 0.068)
    axs[1].set_xlabel("True Overlap Weight $h(X)$")
    axs[1].set_ylabel("Density")
    axs[1].set_title("B. Harmonic Overlap Weight $h(X)$")
    axs[1].grid(alpha=0.2)

    # Panel C: Median ESS_11
    for scen, label, color, marker in [
        ("randomized", "Randomized", TEAL, "o"),
        ("observed_confounding", "Observed confounding", OCHRE, "^"),
        ("weak_overlap", "Weak overlap", PURPLE, "s"),
    ]:
        sub = df[df.scenario == scen].sort_values("n")
        axs[2].plot(sub.n, sub.median_ess11, marker=marker, color=color, lw=1.7, label=label)
    axs[2].set_xlabel("Sample Size ($n$)")
    axs[2].set_ylabel("Median $\\mathrm{ESS}_{11}$")
    axs[2].set_title("C. Effective Sample Size in Arm $(1,1)$")
    axs[2].set_xticks([500, 1000, 2000])
    axs[2].legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white")
    axs[2].grid(alpha=0.25)

    fig.tight_layout()
    save_fig(fig, "mc_overlap_diagnostics")


def plot_ist_effects_gates() -> None:
    df = pd.read_csv(ROOT / "tables/ist_effects.csv")
    hte = json.loads((ROOT / "output/results/ist_hte.json").read_text())["primary"]["ordinary"]

    order = ["primary", "ridge", "estimated_propensity", "low_dose", "six_month"]
    labels = {
        "primary": "Primary (Gradient Boosting)",
        "ridge": "Ridge regression outcomes",
        "estimated_propensity": "Estimated propensities",
        "low_dose": "Low-dose heparin only*",
        "six_month": "6-month death/dependency*",
    }
    sub = df[(df.contrast == "interaction") & (~df.method.str.contains("cluster"))].set_index("label").reindex(order)

    fig, axs = plt.subplots(1, 2, figsize=(11.2, 4.2))
    y_pos = np.arange(len(order))
    est = 100.0 * sub.estimate
    err_lo = 100.0 * (sub.estimate - sub.lo)
    err_hi = 100.0 * (sub.hi - sub.estimate)

    axs[0].errorbar(
        est,
        y_pos,
        xerr=[err_lo, err_hi],
        fmt="o",
        color=TEAL,
        capsize=4,
        lw=1.5,
        markersize=6,
    )
    axs[0].axvline(0, color="#475569", ls=":", lw=1.0)
    axs[0].set_yticks(y_pos, [labels[k] for k in order])
    axs[0].invert_yaxis()
    axs[0].set_xlabel("Additive Interaction, pp (95% CI)")
    axs[0].set_title("A. Full-Sample Interaction & Sensitivity (*modified target)")
    axs[0].grid(axis="x", alpha=0.2)

    gates = hte["gates"]
    g_est = np.array([g["estimate"] for g in gates]) * 100.0
    g_lo = np.array([g["lo"] for g in gates]) * 100.0
    g_hi = np.array([g["hi"] for g in gates]) * 100.0
    axs[1].errorbar(
        [1, 2, 3],
        g_est,
        yerr=[g_est - g_lo, g_hi - g_est],
        fmt="s",
        color=PURPLE,
        capsize=6,
        lw=1.6,
        markersize=6,
    )
    axs[1].axhline(0, color="#475569", ls=":", lw=1.0)
    axs[1].set_xticks(
        [1, 2, 3],
        [f"Tertile {i + 1}\n($n={g['count']:,}$)" for i, g in enumerate(gates)],
    )
    axs[1].set_ylabel("Interaction Effect on Risk, pp")
    axs[1].set_title("B. Honest GATES (Simultaneous 95% Bonferroni CIs)")
    axs[1].text(
        0.97,
        0.05,
        f"BLP $\\hat{{\\beta}} = {hte['blp']['estimate']:.3f}$ (Holm $p = {hte['holm_p_blp']:.3f}$)\n"
        f"$\\widehat{{\\Delta\\gamma}} = {hte['gap']['estimate']*100:.2f}$ pp (Holm $p = {hte['holm_p_gap']:.3f}$)",
        transform=axs[1].transAxes,
        ha="right",
        va="bottom",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )
    axs[1].grid(axis="y", alpha=0.2)

    fig.tight_layout()
    save_fig(fig, "ist_effects_gates")


def plot_ist_split_stability() -> None:
    reps = pd.read_csv(ROOT / "tables/ist_repeated_splits.csv")
    hte = json.loads((ROOT / "output/results/ist_hte.json").read_text())["primary"]["ordinary"]

    fig, axs = plt.subplots(1, 2, figsize=(10.6, 3.6))

    axs[0].hist(reps.blp, bins=14, color=TEAL, alpha=0.88, edgecolor="white", lw=0.6)
    axs[0].axvline(0, color="#64748B", ls=":", lw=1.0, label="Null ($0$)")
    axs[0].axvline(
        hte["blp"]["estimate"],
        color="#0F172A",
        ls="--",
        lw=1.4,
        label=f"Primary split ({hte['blp']['estimate']:.3f})",
    )
    axs[0].axvline(
        reps.blp.median(),
        color=OCHRE,
        ls="-.",
        lw=1.4,
        label=f"Median ({reps.blp.median():.3f})",
    )
    axs[0].set_xlabel("Honest BLP Slope ($\\hat{\\beta}$)")
    axs[0].set_ylabel("Number of Splits (out of 50)")
    axs[0].set_title("A. BLP Slope Across 50 Stratified 50/50 Splits")
    axs[0].legend(fontsize=7.6, frameon=True, facecolor="white")
    axs[0].grid(axis="y", alpha=0.2)

    gap_pp = reps.gap * 100.0
    primary_gap_pp = hte["gap"]["estimate"] * 100.0
    axs[1].hist(gap_pp, bins=14, color=PURPLE, alpha=0.88, edgecolor="white", lw=0.6)
    axs[1].axvline(0, color="#64748B", ls=":", lw=1.0, label="Null ($0$ pp)")
    axs[1].axvline(
        primary_gap_pp,
        color="#0F172A",
        ls="--",
        lw=1.4,
        label=f"Primary split ({primary_gap_pp:.2f} pp)",
    )
    axs[1].axvline(
        gap_pp.median(),
        color=OCHRE,
        ls="-.",
        lw=1.4,
        label=f"Median ({gap_pp.median():.2f} pp)",
    )
    axs[1].set_xlabel("GATES Top-Minus-Bottom Gap ($\\hat{\\gamma}_3 - \\hat{\\gamma}_1$, pp)")
    axs[1].set_ylabel("Number of Splits")
    axs[1].set_title("B. GATES Contrast Across 50 Splits (min Holm $p = 0.124$)")
    axs[1].legend(fontsize=7.6, frameon=True, facecolor="white")
    axs[1].grid(axis="y", alpha=0.2)

    fig.tight_layout()
    save_fig(fig, "ist_split_stability")


def plot_ari_results() -> None:
    hte = json.loads((ROOT / "output/results/ari_hte.json").read_text())
    ref = pd.read_csv(ROOT / "tables/ari_reference.csv")

    fig, axs = plt.subplots(1, 3, figsize=(11.6, 3.8))
    for ax, key, title in zip(
        axs[:2],
        ["balanced", "weak"],
        ["A. Balanced Assignment (GATES)", "B. Weak-Overlap Assignment (GATES)"],
    ):
        q = hte[key]
        g = q["gates"]
        rg = q["reference"]["gates"]
        est = np.array([x["estimate"] for x in g]) * 100.0
        lo = np.array([x["lo"] for x in g]) * 100.0
        hi = np.array([x["hi"] for x in g]) * 100.0
        truth = np.array([x["estimate"] for x in rg]) * 100.0

        ax.errorbar(
            np.arange(3) - 0.08,
            est,
            yerr=[est - lo, hi - est],
            fmt="o",
            color=TEAL,
            capsize=4,
            lw=1.5,
            label="DML (95% Bonferroni CI)",
        )
        ax.plot(
            np.arange(3) + 0.08,
            truth,
            "s",
            color=OCHRE,
            markersize=6,
            label="Simulation reference (4 reps)",
        )
        ax.set_xticks(range(3), ["Low $S$", "Middle $S$", "High $S$"])
        ax.axhline(0, color="#64748B", ls=":", lw=1.0)
        ax.set_title(title)
        ax.set_ylabel("Interaction Effect, pp")
        ax.grid(axis="y", alpha=0.2)

    axs[0].legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white")

    axs[2].hist(ref.reference_interaction * 100.0, bins=18, color=PURPLE, alpha=0.86, edgecolor="white", lw=0.6)
    axs[2].axvline(0, color="#64748B", ls=":", lw=1.0)
    axs[2].axvline(
        ref.reference_interaction.mean() * 100.0,
        color=OCHRE,
        ls="--",
        lw=1.4,
        label=f"Mean = {ref.reference_interaction.mean()*100:.2f} pp",
    )
    axs[2].set_xlabel("Reference Interaction $R_s$, pp")
    axs[2].set_ylabel("Scenarios (out of 200)")
    axs[2].set_title("C. Reference Interaction Distribution")
    axs[2].legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white")
    axs[2].grid(axis="y", alpha=0.2)

    fig.tight_layout()
    save_fig(fig, "ari_results")


def plot_ari_ranking() -> None:
    hte = json.loads((ROOT / "output/results/ari_hte.json").read_text())
    scores = pd.read_csv(ROOT / "tables/ari_hte_scores.csv")

    fig, axs = plt.subplots(1, 2, figsize=(10.6, 3.8))
    titles = {
        "balanced": "A. Balanced Assignment",
        "weak": "B. Weak-Overlap Assignment",
    }
    for ax, key in zip(axs, ["balanced", "weak"]):
        sub = scores[scores.assignment == key]
        ax.scatter(
            sub.S * 100.0,
            sub.reference * 100.0,
            alpha=0.65,
            s=22,
            color=TEAL,
            edgecolors="white",
            linewidths=0.3,
        )
        ax.axhline(0, color="#64748B", lw=0.8, ls=":")
        ax.set_xlabel("Out-of-Sample Proxy Score $S(X)$, pp")
        ax.set_ylabel("Noisy Simulation Reference $R_s$, pp")
        rho = hte[key]["rank_correlation"]
        r_p = hte[key]["pearson_correlation"]
        ax.set_title(f"{titles[key]} (Spearman $\\rho = {rho:.3f}$, $r = {r_p:.3f}$)")
        ax.grid(alpha=0.2)

    fig.tight_layout()
    save_fig(fig, "ari_ranking")


def main() -> None:
    plot_mc_bias_rmse()
    plot_mc_coverage_length()
    plot_mc_overlap_ablation()
    plot_mc_overlap_diagnostics()
    plot_ist_effects_gates()
    plot_ist_split_stability()
    plot_ari_results()
    plot_ari_ranking()
    print("Generated 8 English PDF+PNG figure pairs in figures/")


if __name__ == "__main__":
    main()
