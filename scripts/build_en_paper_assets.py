#!/usr/bin/env python3
"""Generate paper/en/generated/numbers.tex and LaTeX tables from frozen & new CSV/JSON outputs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "paper/en/generated"
GEN.mkdir(parents=True, exist_ok=True)


def fmt(v: float, d: int = 3) -> str:
    return f"${v:.{d}f}$"


def fmt_ci(lo: float, hi: float, d: int = 3) -> str:
    return f"$[{lo:.{d}f},\\, {hi:.{d}f}]$"


def build_numbers() -> dict[str, str]:
    mc = pd.read_csv(ROOT / "tables/mc_final_poly_summary.csv")
    mc_raw = pd.read_csv(ROOT / "output/results/mc_final_poly.csv", low_memory=False)
    mc_gbm = pd.read_csv(ROOT / "tables/mc_sensitivity_boost_summary.csv")
    hte_mc = pd.read_csv(ROOT / "tables/hte_mc_summary.csv")
    ablation = pd.read_csv(ROOT / "tables/overlap_ablation_summary.csv")
    ist_eff = pd.read_csv(ROOT / "tables/ist_effects.csv")
    ist_desc = pd.read_csv(ROOT / "tables/ist_descriptive.csv")
    ist_hte = json.loads((ROOT / "output/results/ist_hte.json").read_text())
    ist_splits = pd.read_csv(ROOT / "tables/ist_repeated_splits.csv")
    ist_bounds = pd.read_csv(ROOT / "tables/ist_missing_bounds.csv")
    ari_eff = pd.read_csv(ROOT / "tables/ari_effects.csv")
    ari_est = pd.read_csv(ROOT / "tables/ari_estimated_propensity.csv")
    ari_hte = json.loads((ROOT / "output/results/ari_hte.json").read_text())
    ari_ref = pd.read_csv(ROOT / "tables/ari_reference.csv")

    macros: dict[str, str] = {}

    def mc_row(scen: str, n: int, meth: str, contrast: str = "interaction") -> pd.Series:
        return mc[
            (mc.scenario == scen)
            & (mc.n == n)
            & (mc.method == meth)
            & (mc.contrast == contrast)
        ].iloc[0]

    # MC truths and primary n=1000 values
    macros["OWtruthInt"] = f"{mc_row('weak_overlap', 1000, 'dml_overlap', 'interaction').truth:.3f}"
    macros["OWtruthJoint"] = f"{mc_row('weak_overlap', 1000, 'dml_overlap', 'joint').truth:.3f}"

    for key, scen, n_val, meth in [
        ("MCrandDML", "randomized", 1000, "dml"),
        ("MCrandUnadj", "randomized", 1000, "unadjusted"),
        ("MCobsDML", "observed_confounding", 1000, "dml"),
        ("MCobsUnadj", "observed_confounding", 1000, "unadjusted"),
        ("MCobsOracle", "observed_confounding", 1000, "oracle"),
        ("MCweakDML", "weak_overlap", 1000, "dml"),
        ("MCweakDMLfive", "weak_overlap", 500, "dml"),
        ("MCweakDMLtwo", "weak_overlap", 2000, "dml"),
        ("MCweakOracle", "weak_overlap", 1000, "oracle"),
        ("MCweakOW", "weak_overlap", 1000, "dml_overlap"),
        ("MCweakOWfive", "weak_overlap", 500, "dml_overlap"),
        ("MCweakOWtwo", "weak_overlap", 2000, "dml_overlap"),
        ("MCcolDML", "collider", 1000, "dml"),
        ("MCcolAdj", "collider", 1000, "collider_adjusted"),
        ("MCcolAdjFive", "collider", 500, "collider_adjusted"),
        ("MCcolAdjTwo", "collider", 2000, "collider_adjusted"),
        ("MChidDML", "hidden_confounder", 1000, "dml"),
    ]:
        r = mc_row(scen, n_val, meth)
        macros[key + "Bias"] = f"{r.bias:.3f}"
        macros[key + "RMSE"] = f"{r.rmse:.3f}"
        macros[key + "Cov"] = f"{r.coverage:.3f}"
        macros[key + "CIlen"] = f"{r.ci_length:.3f}"
        if pd.notna(r.median_ess11):
            macros[key + "ESS"] = f"{r.median_ess11:.1f}"

    wo_err = (
        mc_raw[
            (mc_raw.scenario == "weak_overlap")
            & (mc_raw.n == 1000)
            & (mc_raw.method == "dml")
            & (mc_raw.contrast == "interaction")
            & mc_raw.error.isna()
        ]["estimate"]
        - 0.5
    ).abs()
    macros["MCweakMedAE"] = f"{wo_err.median():.2f}"
    macros["MCweakMaxAE"] = f"{wo_err.max():.1f}"

    # Ablation highlights
    def abl_row(learner: str, n_val: int, meth: str, contrast: str = "interaction") -> pd.Series:
        return ablation[
            (ablation.propensity_learner == learner)
            & (ablation.n == n_val)
            & (ablation.method == meth)
            & (ablation.contrast == contrast)
        ].iloc[0]

    for tag, learner, n_val in [
        ("AblLogOne", "logistic_c1", 1000),
        ("AblLogFive", "logistic_c1", 500),
        ("AblLogTwo", "logistic_c1", 2000),
        ("AblCzeroTwo", "logistic_c002", 1000),
        ("AblHGB", "hgb_propensity", 1000),
    ]:
        rn = abl_row(learner, n_val, "naive_overlap")
        rc = abl_row(learner, n_val, "corrected_overlap")
        macros[tag + "NaiveRMSE"] = f"{rn.rmse:.3f}"
        macros[tag + "NaiveBias"] = f"{rn.bias:.3f}"
        macros[tag + "NaiveCov"] = f"{rn.coverage:.3f}"
        macros[tag + "CorrRMSE"] = f"{rc.rmse:.3f}"
        macros[tag + "CorrBias"] = f"{rc.bias:.3f}"
        macros[tag + "CorrCov"] = f"{rc.coverage:.3f}"

    # IST numbers (in percentage points)
    for label, prefix in [
        ("primary", "ISTprim"),
        ("ridge", "ISTridge"),
        ("estimated_propensity", "ISTestp"),
        ("low_dose", "ISTlow"),
        ("six_month", "ISTsix"),
    ]:
        for cn, ctag in [("interaction", "Int"), ("joint", "Joint")]:
            r = ist_eff[(ist_eff.label == label) & (ist_eff.contrast == cn) & (~ist_eff.method.str.contains("cluster"))].iloc[0]
            macros[prefix + ctag] = f"{100 * r.estimate:.3f}"
            macros[prefix + ctag + "SE"] = f"{100 * r.se:.3f}"
            macros[prefix + ctag + "Lo"] = f"{100 * r.lo:.3f}"
            macros[prefix + ctag + "Hi"] = f"{100 * r.hi:.3f}"
            macros[prefix + ctag + "P"] = f"{r.p:.3f}"
        rc = ist_eff[(ist_eff.label == label) & (ist_eff.contrast == "interaction") & (ist_eff.method.str.contains("cluster"))].iloc[0]
        macros[prefix + "IntClLo"] = f"{100 * rc.lo:.3f}"
        macros[prefix + "IntClHi"] = f"{100 * rc.hi:.3f}"

    prim_hte = ist_hte["primary"]["ordinary"]
    macros["ISTblpEst"] = f"{prim_hte['blp']['estimate']:.3f}"
    macros["ISTblpLo"] = f"{prim_hte['blp']['lo']:.3f}"
    macros["ISTblpHi"] = f"{prim_hte['blp']['hi']:.3f}"
    macros["ISTblpP"] = f"{prim_hte['blp']['p']:.3f}"
    macros["ISTblpHolmP"] = f"{prim_hte['holm_p_blp']:.3f}"
    macros["ISTgapEst"] = f"{100 * prim_hte['gap']['estimate']:.3f}"
    macros["ISTgapLo"] = f"{100 * prim_hte['gap']['lo']:.3f}"
    macros["ISTgapHi"] = f"{100 * prim_hte['gap']['hi']:.3f}"
    macros["ISTgapP"] = f"{prim_hte['gap']['p']:.3f}"
    macros["ISTgapHolmP"] = f"{prim_hte['holm_p_gap']:.3f}"

    words = {0: "Zero", 1: "One", 2: "Two", 3: "Three"}
    for k, g in enumerate(prim_hte["gates"], start=1):
        w = words[k]
        macros[f"ISTgate{w}Est"] = f"{100 * g['estimate']:.3f}"
        macros[f"ISTgate{w}Lo"] = f"{100 * g['lo']:.3f}"
        macros[f"ISTgate{w}Hi"] = f"{100 * g['hi']:.3f}"
        macros[f"ISTgate{w}N"] = f"{g['count']:,}"

    macros["ISTsplitsMinHolmP"] = f"{ist_splits[['holm_p_blp', 'holm_p_gap']].min(axis=1).min():.3f}"
    macros["ISTsplitsMedHolmPblp"] = f"{ist_splits.holm_p_blp.median():.3f}"
    macros["ISTsplitsMedHolmPgap"] = f"{ist_splits.holm_p_gap.median():.3f}"
    macros["ISTsplitsMedBLP"] = f"{ist_splits.blp.median():.3f}"
    macros["ISTsplitsMedGap"] = f"{100 * ist_splits.gap.median():.3f}"

    b14 = ist_bounds[(ist_bounds.outcome == "death14") & (ist_bounds.contrast == "interaction")].iloc[0]
    macros["ISTboundLo"] = f"{100 * b14.lower:.3f}"
    macros["ISTboundHi"] = f"{100 * b14.upper:.3f}"

    # ARI numbers (in percentage points)
    for j in range(4):
        macros[f"ARIrefArm{words[j]}"] = f"{100 * ari_ref[f'mu{j}'].mean():.2f}"
    macros["ARIrefInt"] = f"{100 * ari_ref.reference_interaction.mean():.3f}"
    macros["ARIrefJoint"] = f"{100 * (ari_ref.mu3 - ari_ref.mu0).mean():.3f}"
    macros["ARIrefSD"] = f"{100 * ari_ref.reference_interaction.std():.3f}"
    macros["ARImedMCSE"] = f"{100 * ari_ref.reference_mcse.median():.3f}"
    macros["ARIvarRatio"] = f"{(ari_ref.reference_mcse ** 2).mean() / ari_ref.reference_interaction.var():.2f}"

    for assign, target, contrast, tag in [
        ("balanced", "population", "joint", "ARIbalPopJoint"),
        ("balanced", "population", "interaction", "ARIbalPopInt"),
        ("weak", "population", "joint", "ARIweakPopJoint"),
        ("weak", "population", "interaction", "ARIweakPopInt"),
        ("weak", "overlap", "joint", "ARIweakOWJoint"),
        ("weak", "overlap", "interaction", "ARIweakOWInt"),
    ]:
        r = ari_eff[(ari_eff.assignment == assign) & (ari_eff.target == target) & (ari_eff.contrast == contrast)].iloc[0]
        macros[tag + "Est"] = f"{100 * r.estimate:.3f}"
        macros[tag + "Lo"] = f"{100 * r.lo:.3f}"
        macros[tag + "Hi"] = f"{100 * r.hi:.3f}"
        macros[tag + "Ref"] = f"{100 * r.reference:.3f}"
        macros[tag + "Width"] = f"{100 * (r.hi - r.lo):.1f}"

    macros["ARIweakOWIntNarrow"] = f"{(100 * (ari_eff[(ari_eff.assignment=='weak') & (ari_eff.target=='population') & (ari_eff.contrast=='interaction')].iloc[0].hi - ari_eff[(ari_eff.assignment=='weak') & (ari_eff.target=='population') & (ari_eff.contrast=='interaction')].iloc[0].lo)) - (100 * (ari_eff[(ari_eff.assignment=='weak') & (ari_eff.target=='overlap') & (ari_eff.contrast=='interaction')].iloc[0].hi - ari_eff[(ari_eff.assignment=='weak') & (ari_eff.target=='overlap') & (ari_eff.contrast=='interaction')].iloc[0].lo)):.1f}"

    for est_name, contrast, tag in [
        ("overlap_naive", "interaction", "ARIestNaiveInt"),
        ("overlap_corrected", "interaction", "ARIestCorrInt"),
        ("overlap_naive", "joint", "ARIestNaiveJoint"),
        ("overlap_corrected", "joint", "ARIestCorrJoint"),
    ]:
        r = ari_est[(ari_est.estimator == est_name) & (ari_est.contrast == contrast)].iloc[0]
        macros[tag + "Est"] = f"{100 * r.estimate:.3f}"
        macros[tag + "Lo"] = f"{100 * r.lo:.3f}"
        macros[tag + "Hi"] = f"{100 * r.hi:.3f}"
        macros[tag + "SE"] = f"{100 * r.se:.3f}"

    macros["ARIbalRho"] = f"{ari_hte['balanced']['rank_correlation']:.3f}"
    macros["ARIweakRho"] = f"{ari_hte['weak']['rank_correlation']:.3f}"
    macros["ARIbalHolmP"] = f"{ari_hte['balanced']['holm_p_gap']:.3f}"
    macros["ARIweakHolmP"] = f"{ari_hte['weak']['holm_p_gap']:.3f}"

    lines = [
        f"\\newcommand{{\\{k}}}{{\\ensuremath{{{v}}}}}"
        for k, v in sorted(macros.items())
    ]
    (GEN / "numbers.tex").write_text("\n".join(lines) + "\n")
    return macros


def build_tables() -> None:
    mc = pd.read_csv(ROOT / "tables/mc_final_poly_summary.csv")
    mc_gbm = pd.read_csv(ROOT / "tables/mc_sensitivity_boost_summary.csv")
    hte_mc = pd.read_csv(ROOT / "tables/hte_mc_summary.csv")
    ablation = pd.read_csv(ROOT / "tables/overlap_ablation_summary.csv")
    ist_desc = pd.read_csv(ROOT / "tables/ist_descriptive.csv")
    ist_eff = pd.read_csv(ROOT / "tables/ist_effects.csv")
    ist_vars = pd.read_csv(ROOT / "tables/ist_variable_map.csv")
    ist_bounds = pd.read_csv(ROOT / "tables/ist_missing_bounds.csv")
    ari_eff = pd.read_csv(ROOT / "tables/ari_effects.csv")
    ari_est = pd.read_csv(ROOT / "tables/ari_estimated_propensity.csv")
    ari_sens = pd.read_csv(ROOT / "tables/ari_sensitivity.csv")

    # 1. tab_mc_main.tex
    rows = []
    specs = [
        ("1. Randomized", "randomized", "dml", "$0.500$"),
        ("2. Observed confounding", "observed_confounding", "dml", "$0.500$"),
        ("3. Weak overlap (Standard DML)", "weak_overlap", "dml", "$0.500$"),
        ("3. Weak overlap (Overlap-DML)", "weak_overlap", "dml_overlap", "$0.197$"),
        ("4. Collider, valid adjustment $X$", "collider", "dml", "$0.500$"),
        ("4. Collider, invalid adjustment $(X, C)$", "collider", "collider_adjusted", "$0.500$"),
        ("5. Hidden confounder $U$ omitted", "hidden_confounder", "dml", "$0.500$"),
    ]
    for label, scen, meth, target_str in specs:
        r = mc[(mc.n == 1000) & (mc.scenario == scen) & (mc.method == meth) & (mc.contrast == "interaction")].iloc[0]
        rows.append(
            f"{label} & {target_str} & {fmt(r.bias)} & {fmt(r.rmse)} & {fmt(r.coverage)} & {fmt(r.coverage_mcse)} & {fmt(r.ci_length)} \\\\"
        )
    (GEN / "tab_mc_main.tex").write_text(
        "\\begin{table}[tbp]\n"
        "\\centering\n"
        "\\caption{Monte Carlo performance for additive interaction at $n = 1{,}000$ ($500$ replications).}\n"
        "\\label{tab:mc-main}\n"
        "\\small\n"
        "\\begin{tabular}{@{}lrrrrrr@{}}\n"
        "\\toprule\n"
        "Scenario & Target & Bias & RMSE & Coverage & MCSE & CI Width \\\\\n"
        "\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\par\\smallskip\\raggedright\\footnotesize\\textit{Notes:} Polynomial Ridge outcome learners (\\texttt{poly}) and multinomial logistic propensities with $5$-fold stratified cross-fitting (known $1/4$ propensities in Scenarios~1 and~4 valid adjustment). Overlap-DML targets the harmonic-mean overlap estimand $\\theta_{h,\\mathrm{int}} = 0.197$; MCSE is the Monte Carlo standard error of empirical $95\\%$ coverage.\n"
        "\\end{table}\n"
    )

    # 2. tab_overlap_ablation.tex
    abl_arms = [
        ("logistic_c1", 500, "Logistic ($C=1.0$)", "$500$"),
        ("logistic_c1", 1000, "Logistic ($C=1.0$)", "$1{,}000$"),
        ("logistic_c1", 2000, "Logistic ($C=1.0$)", "$2{,}000$"),
        ("logistic_c005", 1000, "Logistic ($C=0.05$)", "$1{,}000$"),
        ("logistic_c002", 1000, "Logistic ($C=0.02$)", "$1{,}000$"),
        ("hgb_propensity", 1000, "Hist. Gradient Boosting", "$1{,}000$"),
    ]
    rows = []
    for learner, n_val, l_label, n_str in abl_arms:
        rn = ablation[(ablation.propensity_learner == learner) & (ablation.n == n_val) & (ablation.method == "naive_overlap") & (ablation.contrast == "interaction")].iloc[0]
        rc = ablation[(ablation.propensity_learner == learner) & (ablation.n == n_val) & (ablation.method == "corrected_overlap") & (ablation.contrast == "interaction")].iloc[0]
        rows.append(
            f"{l_label} & {n_str} & {int(rn.R)} & "
            f"{fmt(rn.bias)} & {fmt(rn.rmse)} & {fmt(rn.coverage)} & "
            f"{fmt(rc.bias)} & {fmt(rc.rmse)} & {fmt(rc.coverage)} \\\\"
        )
    (GEN / "tab_overlap_ablation.tex").write_text(
        "\\begin{table}[tbp]\n"
        "\\centering\n"
        "\\caption{Orthogonality ablation under weak overlap: Naive plug-in overlap-AIPW vs.\\ Corrected Neyman-orthogonal overlap-DML (both targeting $\\theta_{h,\\mathrm{int}} = 0.197$).}\n"
        "\\label{tab:overlap-ablation}\n"
        "\\footnotesize\n"
        "\\setlength{\\tabcolsep}{4.5pt}\n"
        "\\begin{tabular}{@{}lrrrrrrrr@{}}\n"
        "\\toprule\n"
        " & & & \\multicolumn{3}{c}{Naive Overlap-AIPW} & \\multicolumn{3}{c}{Corrected Overlap-DML} \\\\\n"
        "\\cmidrule(lr){4-6} \\cmidrule(lr){7-9}\n"
        "Propensity Learner & $n$ & $R_{\\mathrm{ok}}$ & Bias & RMSE & Cov. & Bias & RMSE & Cov. \\\\\n"
        "\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\par\\smallskip\\raggedright\\footnotesize\\textit{Notes:} At $n=500$, $3$ of $500$ replications failed the minimum $K=5$ rare-arm count check without silent clipping ($R_{\\mathrm{ok}} = 497$); all $n \\in \\{1{,}000, 2{,}000\\}$ arms achieved $100\\%$ completion ($500$ or $250$ reps).\n"
        "\\end{table}\n"
    )

    # 3. tab_hte_mc.tex
    hte_labels = {
        "randomized": "Randomized",
        "observed_confounding": "Observed confounding",
        "weak_overlap": "Weak overlap",
        "constant": "Constant effect ($\\beta = 0$)",
    }
    rows = []
    for scen in hte_labels:
        blp = hte_mc[(hte_mc.scenario == scen) & (hte_mc.parameter == "blp")].iloc[0]
        gap = hte_mc[(hte_mc.scenario == scen) & (hte_mc.parameter == "gap")].iloc[0]
        rows.append(
            f"{hte_labels[scen]} & {fmt(blp.coverage, 2)} & {fmt(blp.rmse)} & {fmt(blp.holm_reject_rate, 2)} & "
            f"{fmt(gap.coverage, 2)} & {fmt(gap.rmse)} & {fmt(gap.holm_reject_rate, 2)} \\\\"
        )
    (GEN / "tab_hte_mc.tex").write_text(
        "\\begin{table}[tbp]\n"
        "\\centering\n"
        "\\caption{Verification of honest BLP and GATES heterogeneity inference ($n = 2{,}000$, $100$ replications).}\n"
        "\\label{tab:hte-mc}\n"
        "\\small\n"
        "\\begin{tabular}{@{}lrrrrrr@{}}\n"
        "\\toprule\n"
        " & \\multicolumn{3}{c}{BLP Slope ($\\beta$)} & \\multicolumn{3}{c}{GATES Top--Bottom ($\\Delta\\gamma$)} \\\\\n"
        "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}\n"
        "Scenario & Cov. & RMSE & Rej. ($\\alpha=0.05$) & Cov. & RMSE & Rej. ($\\alpha=0.05$) \\\\\n"
        "\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\par\\smallskip\\raggedright\\footnotesize\\textit{Notes:} Rejection rates use step-down Holm adjustment across BLP and $\\Delta\\gamma$. Coverage is evaluated against the projection truth of each replication's auxiliary random forest $S(X)$ on an independent $20{,}000$-unit sample.\n"
        "\\end{table}\n"
    )

    # 4. tab_ist_desc.tex
    arm_names = {
        0: "$(0,0)$ Neither",
        1: "$(1,0)$ Aspirin only",
        2: "$(0,1)$ Heparin only",
        3: "$(1,1)$ Aspirin + Heparin",
    }
    rows = []
    for _, r in ist_desc.iterrows():
        rows.append(
            f"{arm_names[int(r.D)]} & ${int(r.n):,}$ & ${int(r.known14):,}$ & ${int(r.deaths14):,}$ & "
            f"{fmt(100 * r.risk14, 2)} & {fmt(100 * r.death_depend6, 2)} & {fmt(r.age, 1)} \\\\"
        )
    (GEN / "tab_ist_desc.tex").write_text(
        "\\begin{table}[tbp]\n"
        "\\centering\n"
        "\\caption{Baseline balance and observed outcomes across the four factorial arms of the International Stroke Trial.}\n"
        "\\label{tab:ist-desc}\n"
        "\\footnotesize\n"
        "\\setlength{\\tabcolsep}{4.5pt}\n"
        "\\begin{tabular}{@{}lrrrrrr@{}}\n"
        "\\toprule\n"
        "Regime $(A, B)$ & Assigned $n$ & Known 14d & Deaths & 14d Risk (\\%) & 6m Dep./Death (\\%) & Age \\\\\n"
        "\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\par\\smallskip\\raggedright\\footnotesize\\textit{Notes:} Computed from IST version~2 ($N = 19{,}435$). Two patients lack 14-day survival status ($n = 19{,}433$ complete); $150$ lack 6-month death/dependency status ($n = 19{,}285$ complete).\n"
        "\\end{table}\n"
    )

    # 5. tab_ist_effects.tex
    ist_specs = [
        ("primary", "boost", "Primary (Gradient Boosting)"),
        ("ridge", "ridge", "Ridge regression outcome model"),
        ("estimated_propensity", "boost", "Estimated multinomial propensities"),
        ("primary", "boost_hospital_cluster", "Hospital-clustered SE ($467$ clusters)"),
        ("low_dose", "boost", "Low-dose heparin only ($n=14{,}577$)*"),
        ("six_month", "boost", "6-month death or dependency ($n=19{,}285$)*"),
    ]
    rows = []
    for lbl, meth, desc in ist_specs:
        ri = ist_eff[(ist_eff.label == lbl) & (ist_eff.method == meth) & (ist_eff.contrast == "interaction")].iloc[0]
        rj = ist_eff[(ist_eff.label == lbl) & (ist_eff.method == meth) & (ist_eff.contrast == "joint")].iloc[0]
        rows.append(
            f"{desc} & {fmt(100 * rj.estimate)} & {fmt_ci(100 * rj.lo, 100 * rj.hi)} & "
            f"{fmt(100 * ri.estimate)} & {fmt_ci(100 * ri.lo, 100 * ri.hi)} \\\\"
        )
    (GEN / "tab_ist_effects.tex").write_text(
        "\\begin{table}[tbp]\n"
        "\\centering\n"
        "\\caption{International Stroke Trial: Joint effect and additive interaction estimates (percentage points).}\n"
        "\\label{tab:ist-effects}\n"
        "\\footnotesize\n"
        "\\setlength{\\tabcolsep}{4.5pt}\n"
        "\\begin{tabular}{@{}lrrrr@{}}\n"
        "\\toprule\n"
        " & \\multicolumn{2}{c}{Joint Effect $\\hat{\\theta}_{\\mathrm{joint}}$} & \\multicolumn{2}{c}{Additive Interaction $\\hat{\\theta}_{\\mathrm{int}}$} \\\\\n"
        "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}\n"
        "Specification & Est. (pp) & $95\\%$ CI & Est. (pp) & $95\\%$ CI \\\\\n"
        "\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\par\\smallskip\\raggedright\\footnotesize\\textit{Notes:} Negative values indicate reduced mortality or dependency risk. Rows marked with * alter the clinical estimand (restricting heparin to $5{,}000$ IU vs.\\ none, or evaluating $6$-month death/dependency).\n"
        "\\end{table}\n"
    )

    # 6. tab_ari_effects.tex
    rows = []
    ari_rows_spec = [
        ("Balanced ($p_j \\equiv 0.25$)", "Standard DML", "joint", ari_eff[(ari_eff.assignment == "balanced") & (ari_eff.target == "population") & (ari_eff.contrast == "joint")].iloc[0]),
        ("Balanced ($p_j \\equiv 0.25$)", "Standard DML", "interaction", ari_eff[(ari_eff.assignment == "balanced") & (ari_eff.target == "population") & (ari_eff.contrast == "interaction")].iloc[0]),
        ("Weak overlap (known $p$)", "Standard DML", "joint", ari_eff[(ari_eff.assignment == "weak") & (ari_eff.target == "population") & (ari_eff.contrast == "joint")].iloc[0]),
        ("Weak overlap (known $p$)", "Overlap-DML", "joint", ari_eff[(ari_eff.assignment == "weak") & (ari_eff.target == "overlap") & (ari_eff.contrast == "joint")].iloc[0]),
        ("Weak overlap (known $p$)", "Standard DML", "interaction", ari_eff[(ari_eff.assignment == "weak") & (ari_eff.target == "population") & (ari_eff.contrast == "interaction")].iloc[0]),
        ("Weak overlap (known $p$)", "Overlap-DML", "interaction", ari_eff[(ari_eff.assignment == "weak") & (ari_eff.target == "overlap") & (ari_eff.contrast == "interaction")].iloc[0]),
        ("Weak overlap (est.\\ $\\hat{e}$)", "Standard DML", "joint", ari_est[(ari_est.estimator == "population_dml") & (ari_est.contrast == "joint")].iloc[0]),
        ("Weak overlap (est.\\ $\\hat{e}$)", "Naive Overlap", "joint", ari_est[(ari_est.estimator == "overlap_naive") & (ari_est.contrast == "joint")].iloc[0]),
        ("Weak overlap (est.\\ $\\hat{e}$)", "Corrected Overlap", "joint", ari_est[(ari_est.estimator == "overlap_corrected") & (ari_est.contrast == "joint")].iloc[0]),
        ("Weak overlap (est.\\ $\\hat{e}$)", "Standard DML", "interaction", ari_est[(ari_est.estimator == "population_dml") & (ari_est.contrast == "interaction")].iloc[0]),
        ("Weak overlap (est.\\ $\\hat{e}$)", "Naive Overlap", "interaction", ari_est[(ari_est.estimator == "overlap_naive") & (ari_est.contrast == "interaction")].iloc[0]),
        ("Weak overlap (est.\\ $\\hat{e}$)", "Corrected Overlap", "interaction", ari_est[(ari_est.estimator == "overlap_corrected") & (ari_est.contrast == "interaction")].iloc[0]),
    ]
    for policy, meth, cn, r in ari_rows_spec:
        cn_tex = "$\\theta_{\\mathrm{joint}}$" if cn == "joint" else "$\\theta_{\\mathrm{int}}$"
        rows.append(
            f"{policy} & {meth} & {cn_tex} & {fmt(100 * r.estimate)} & {fmt_ci(100 * r.lo, 100 * r.hi)} & {fmt(100 * r.reference)} \\\\"
        )
    (GEN / "tab_ari_effects.tex").write_text(
        "\\begin{table}[tbp]\n"
        "\\centering\n"
        "\\caption{Multiagent\\_ARI: Estimated vaccination effects vs.\\ independent $4$-replicate simulation reference (pp).}\n"
        "\\label{tab:ari-effects}\n"
        "\\footnotesize\n"
        "\\setlength{\\tabcolsep}{4pt}\n"
        "\\begin{tabular}{@{}lllrrr@{}}\n"
        "\\toprule\n"
        "Assignment Policy & Estimator & Parameter & Est. (pp) & $95\\%$ CI & Reference (pp) \\\\\n"
        "\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\par\\smallskip\\raggedright\\footnotesize\\textit{Notes:} Estimated on replicate~$0$ across $200$ city scenarios ($4{,}000$ residents each, $365$-day horizon) using $5$-fold cross-fitted Ridge outcome learners. Reference columns average independent replicates $1$--$4$ under the corresponding population or harmonic overlap weights.\n"
        "\\end{table}\n"
    )

    # 7. Appendix C: tab_mc_full_appendix.tex
    app_rows = []
    for scen_label, scen, meth in [
        ("Randomized", "randomized", "dml"),
        ("Observed conf.", "observed_confounding", "dml"),
        ("Weak overlap (Std.)", "weak_overlap", "dml"),
        ("Weak overlap (Overlap)", "weak_overlap", "dml_overlap"),
        ("Collider (valid $X$)", "collider", "dml"),
        ("Collider (+ $C$)", "collider", "collider_adjusted"),
        ("Hidden conf.", "hidden_confounder", "dml"),
    ]:
        for n_val in (500, 1000, 2000):
            r = mc[(mc.scenario == scen) & (mc.n == n_val) & (mc.method == meth) & (mc.contrast == "interaction")].iloc[0]
            ess_str = f"${r.median_ess11:.1f}$" if pd.notna(r.median_ess11) else "---"
            app_rows.append(
                f"{scen_label} & ${n_val}$ & {int(r.R)} & {fmt(r.bias)} & {fmt(r.rmse)} & {fmt(r.coverage)} & {fmt(r.ci_length)} & {ess_str} \\\\"
            )
    # Add GBM sensitivity at n=1000
    app_rows.append("\\midrule")
    for scen_label, scen, meth in [
        ("GBM: Randomized", "randomized", "dml"),
        ("GBM: Observed conf.", "observed_confounding", "dml"),
        ("GBM: Weak overlap (Std.)", "weak_overlap", "dml"),
        ("GBM: Weak overlap (Overlap)", "weak_overlap", "dml_overlap"),
        ("GBM: Collider (+ $C$)", "collider", "collider_adjusted"),
        ("GBM: Hidden conf.", "hidden_confounder", "dml"),
    ]:
        r = mc_gbm[(mc_gbm.scenario == scen) & (mc_gbm.n == 1000) & (mc_gbm.method == meth) & (mc_gbm.contrast == "interaction")].iloc[0]
        ess_str = f"${r.median_ess11:.1f}$" if pd.notna(r.median_ess11) else "---"
        app_rows.append(
            f"{scen_label} & $1000$ & {int(r.R)} & {fmt(r.bias)} & {fmt(r.rmse)} & {fmt(r.coverage)} & {fmt(r.ci_length)} & {ess_str} \\\\"
        )
    (GEN / "tab_mc_full_appendix.tex").write_text(
        "\\begin{table}[tbp]\n"
        "\\centering\n"
        "\\caption{Full Monte Carlo grid across $n \\in \\{500, 1{,}000, 2{,}000\\}$ and Gradient Boosting sensitivity ($n=1{,}000$, $100$ replications).}\n"
        "\\label{tab:mc-full}\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{4pt}\n"
        "\\begin{tabular}{@{}lrrrrrrr@{}}\n"
        "\\toprule\n"
        "Scenario / Estimator & $n$ & $R_{\\mathrm{ok}}$ & Bias & RMSE & Coverage & CI Width & Med.\\ $\\ESS_{11}$ \\\\\n"
        "\\midrule\n"
        + "\n".join(app_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )

    # 8. Appendix C: tab_ist_covariates.tex
    desc_map = {
        "AGE": "Age (years)",
        "RDELAY": "Hours from symptom onset to randomization",
        "RSBP": "Systolic blood pressure at entry (mmHg)",
        "RCONSC": "Consciousness level (fully alert / drowsy / unconscious)",
        "SEX": "Sex",
        "RSLEEP": "Symptoms noted on waking",
        "RATRIAL": "Atrial fibrillation",
        "RCT": "CT scan performed prior to randomization",
        "RVISINF": "Infarct visible on baseline CT",
        "RHEP24": "Heparin within 24h prior to randomization",
        "RASP3": "Aspirin within 3 days prior to randomization",
        "RDEF1": "Face neurological deficit",
        "RDEF2": "Arm/hand neurological deficit",
        "RDEF3": "Leg/foot neurological deficit",
        "RDEF4": "Dysphasia",
        "RDEF5": "Hemianopia",
        "RDEF6": "Visuospatial disorder",
        "RDEF7": "Brainstem/cerebellar signs",
        "RDEF8": "Other neurological deficit",
        "STYPE": "Oxfordshire clinical stroke subtype",
    }
    cov_rows = []
    for _, r in ist_vars.iterrows():
        cov_rows.append(
            f"\\texttt{{{r.field}}} & {desc_map.get(r.field, '')} & Pre-randomization & ${int(r.missing):,}$ \\\\"
        )
    (GEN / "tab_ist_covariates.tex").write_text(
        "\\begin{table}[tbp]\n"
        "\\centering\n"
        "\\caption{Pre-treatment covariates ($p = 20$ baseline fields) included in IST adjustment sets.}\n"
        "\\label{tab:ist-covs}\n"
        "\\scriptsize\n"
        "\\begin{tabular}{@{}lllr@{}}\n"
        "\\toprule\n"
        "IST Field & Clinical Description & Timing & Missing ($N=19{,}435$) \\\\\n"
        "\\midrule\n"
        + "\n".join(cov_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\par\\smallskip\\raggedright\\footnotesize\\textit{Notes:} Categorical missingness is encoded as an explicit \\texttt{MISSING} level and continuous predictors receive missingness indicators inside the cross-fitting pipeline. Worst-case Manski-type finite-sample bounds for the $2$ missing $14$-day outcomes shift the unadjusted interaction contrast only across $[-0.737, -0.696]$ pp.\n"
        "\\end{table}\n"
    )

    # 9. Appendix C: tab_ari_sensitivity.tex
    sens_labels = {
        ("ari_final_common.csv", 0.2): "Primary ($+20$ pp, CRN coupling)",
        ("ari_sensitivity_common.csv", 0.1): "Low increment ($+10$ pp, CRN coupling)",
        ("ari_sensitivity_common.csv", 0.3): "High increment ($+30$ pp, CRN coupling)",
        ("ari_sensitivity_independent.csv", 0.2): "Independent arm seeds ($+20$ pp)",
    }
    s_rows = []
    for _, r in ari_sens.iterrows():
        lbl = sens_labels.get((r.source, round(float(r.increment), 1)), r.source)
        s_rows.append(
            f"{lbl} & ${int(r.scenarios)}$ & {fmt(100 * r.reference_mean)} & {fmt(100 * r.reference_sd)} & "
            f"{fmt(100 * r.median_scenario_mcse)} & {fmt(100 * r.mean_attack, 2)}\\% \\\\"
        )
    (GEN / "tab_ari_sensitivity.tex").write_text(
        "\\begin{table}[tbp]\n"
        "\\centering\n"
        "\\caption{Multiagent\\_ARI sensitivity across coverage increments and common-random-numbers coupling ($30$ paired scenarios $\\times$ $4$ reference replicates).}\n"
        "\\label{tab:ari-sens}\n"
        "\\footnotesize\n"
        "\\setlength{\\tabcolsep}{4pt}\n"
        "\\begin{tabular}{@{}lrrrrr@{}}\n"
        "\\toprule\n"
        "Design Variant & Scen. & Mean Ref.\\ (pp) & SD (pp) & Med.\\ MCSE (pp) & Attack Rate \\\\\n"
        "\\midrule\n"
        + "\n".join(s_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )


def main() -> None:
    macros = build_numbers()
    build_tables()
    print(f"Generated {len(macros)} LaTeX macros and 9 tables in {GEN}")


if __name__ == "__main__":
    main()
