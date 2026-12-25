#!/usr/bin/env python3
"""
Publication Polish Script (s11_polish_artifacts.py)
Reads existing CSV artifacts in artifacts/ (NO model reruns) and regenerates:
  - artifacts/paper_tables.md
  - artifacts/paper_tables.tex (all 4 tables in booktabs LaTeX)
  - All 6 publication-ready figures (300 DPI PNG + PDF) in artifacts/figures/
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")
FIGURES_DIR = os.path.join(ARTIFACTS_DIR, "figures")

BASELINE_CSV = os.path.join(ARTIFACTS_DIR, "baseline_5fold.csv")
PARETO_CSV = os.path.join(ARTIFACTS_DIR, "pareto_solutions.csv")
CASCADE_CSV = os.path.join(ARTIFACTS_DIR, "cascade_results.csv")
FINAL_5FOLD_CSV = os.path.join(ARTIFACTS_DIR, "final_additions_5fold.csv")
FEAT_STATS_CSV = os.path.join(ARTIFACTS_DIR, "pareto_feature_modality_stats.csv")
ABLATIONS_CSV = os.path.join(ARTIFACTS_DIR, "cascade_constraint_ablations.csv")
HYPERVOL_CSV = os.path.join(ARTIFACTS_DIR, "hypervolume_5fold.csv")

TABLES_MD = os.path.join(ARTIFACTS_DIR, "paper_tables.md")
TABLES_TEX = os.path.join(ARTIFACTS_DIR, "paper_tables.tex")

DISPLAY_NAMES = {
    "majority_class": "Majority Class",
    "acc_activity_only": "ACC Activity-Only (7 feats)",
    "acc_only": "ACC-Only (12 feats)",
    "ppg_only": "PPG-Only (20 feats)",
    "full_set": "Full Set (40 feats)",
    "random_10pct": "Random (10% Budget)",
    "random_25pct": "Random (25% Budget)",
    "random_50pct": "Random (50% Budget)",
    "random_75pct": "Random (75% Budget)",
    "mRMR_10pct": "mRMR (10% Budget)",
    "mRMR_25pct": "mRMR (25% Budget)",
    "mRMR_50pct": "mRMR / Greedy (50% Budget)",
    "mRMR_75pct": "mRMR (75% Budget)",
    "greedy_10pct": "Greedy (10% Budget)",
    "greedy_25pct": "Greedy (25% Budget)",
    "greedy_50pct": "Greedy (50% Budget)",
    "greedy_75pct": "Greedy (75% Budget, same as 50%)",
    "nsga2_knee_nested": "NSGA-II Knee (Nested 5-Fold)",
    "nsga2_knee": "NSGA-II Knee (Nested 5-Fold)",
    "cascade_h55": "3-Tier Cascade (h=0.55)",
    "cascade_h65": "3-Tier Cascade (h=0.65)",
    "cascade_h75": "3-Tier Cascade (h=0.75)",
}


def compute_hypervolume_3d(pts: np.ndarray, ref: np.ndarray = np.array([1.0, 1.0, 1.0])) -> float:
    valid = np.all(pts < ref, axis=1)
    pts = pts[valid]
    if len(pts) == 0:
        return 0.0
    rng = np.random.default_rng(42)
    samples = rng.uniform(0.0, ref, size=(50000, 3))
    dom = np.any(np.all(pts[:, None, :] <= samples[None, :, :], axis=2), axis=0)
    return float(np.mean(dom) * np.prod(ref))


def build_tables(df_base, df_par, df_cas, df_fin, df_ab):
    b_grp = df_base.groupby("method")[["n_features", "energy", "kappa", "macro_f1", "tst_mae", "se_mae", "comp_arch_mae"]].agg(["mean", "std"])
    c_grp = df_cas.groupby("method")[["energy", "kappa", "macro_f1", "tst_mae", "se_mae", "comp_arch_mae"]].agg(["mean", "std"])
    f_grp = df_fin.groupby(["method", "context"])[["n_features", "energy", "kappa", "macro_f1", "tst_mae", "se_mae", "comp_arch_mae"]].agg(["mean", "std"])
    ab_grp = df_ab.groupby("ablation")[["energy", "kappa", "tst_mae", "comp_arch_mae"]].agg(["mean", "std"])

    p_sorted = df_par.sort_values("energy")
    p_reps = [
        ("NSGA-II (Low-E, Outer)", p_sorted.iloc[0]),
        ("NSGA-II (Mid-E, Outer)", p_sorted.iloc[len(p_sorted) // 2]),
        ("NSGA-II (High-κ, Outer)", p_sorted.iloc[-1]),
    ]
    knee_key = "nsga2_knee_nested" if ("nsga2_knee_nested", "per_epoch") in f_grp.index else "nsga2_knee"
    knee_cv = f_grp.loc[(knee_key, "per_epoch")]

    # --- Markdown ---
    md = [
        "# SAQC 2027 Paper Tables (Analytical Energy in RELATIVE UNITS, NOT mJ)",
        "",
        "## Table 1: Methodology / Pipeline Comparison",
        "| Pipeline | Validation | Objectives | Sensing Mode | Mean κ | Mean Energy (RELATIVE UNITS, NOT mJ) |",
        "|---|---|---|---|---|---|",
        f"| Static Full-Set | 5-Fold Subject-Grouped | Single (Accuracy) | Static (40 feats) | {b_grp.loc['full_set', ('kappa','mean')]:.3f} ± {b_grp.loc['full_set', ('kappa','std')]:.3f} | {b_grp.loc['full_set', ('energy','mean')]:.2f} |",
        f"| NSGA-II Knee (Nested 5-Fold CV) | Nested 5-Fold Subject-Grouped | Tri-Objective (κ, Arch, Energy) | Static ({knee_cv[('n_features','mean')]:.1f} feats) | {knee_cv[('kappa','mean')]:.3f} ± {knee_cv[('kappa','std')]:.3f} | {knee_cv[('energy','mean')]:.2f} ± {knee_cv[('energy','std')]:.2f} |",
        f"| 3-Tier Dynamic Cascade (h=0.65) | 5-Fold Subject-Grouped | Adaptive + Physical Constraints | Dynamic (T_warm=15s, T_min=5m) | {c_grp.loc['cascade_h65', ('kappa','mean')]:.3f} ± {c_grp.loc['cascade_h65', ('kappa','std')]:.3f} | {c_grp.loc['cascade_h65', ('energy','mean')]:.2f} ± {c_grp.loc['cascade_h65', ('energy','std')]:.2f} |",
        "",
        "## Table 2: Approach / Method Comparison (5-Fold Mean ± SD)",
        "> Note: `greedy_50pct`, `greedy_75pct`, and `mRMR_50pct` converge to the exact same 19-feature subset (Energy = 8.74 RELATIVE UNITS, NOT mJ).",
        "",
        "| Method | #Feats | Energy (RELATIVE UNITS, NOT mJ) | Cohen's κ | Macro-F1 | TST MAE (min) | SE MAE (%) | Comp. Arch. MAE |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m in b_grp.index:
        r = b_grp.loc[m]
        disp = DISPLAY_NAMES.get(m, m)
        md.append(
            f"| {disp} | {r[('n_features','mean')]:.1f} | {r[('energy','mean')]:.2f} ± {r[('energy','std')]:.2f} | "
            f"{r[('kappa','mean')]:.3f} ± {r[('kappa','std')]:.3f} | {r[('macro_f1','mean')]:.3f} ± {r[('macro_f1','std')]:.3f} | "
            f"{r[('tst_mae','mean')]:.1f} ± {r[('tst_mae','std')]:.1f} | {r[('se_mae','mean')]:.2f} ± {r[('se_mae','std')]:.2f} | "
            f"{r[('comp_arch_mae','mean')]:.4f} ± {r[('comp_arch_mae','std')]:.4f} |"
        )
    for label, r in p_reps:
        md.append(
            f"| {label} | {int(r['n_features'])} | {r['energy']:.2f} | {r['kappa']:.3f} | {r['macro_f1']:.3f} | "
            f"{r['tst_mae']:.1f} | {r['se_mae']:.2f} | {r['comp_arch_mae']:.4f} |"
        )
    md.append(
        f"| NSGA-II Knee (Nested 5-Fold) | {knee_cv[('n_features','mean')]:.1f} | {knee_cv[('energy','mean')]:.2f} ± {knee_cv[('energy','std')]:.2f} | "
        f"{knee_cv[('kappa','mean')]:.3f} ± {knee_cv[('kappa','std')]:.3f} | {knee_cv[('macro_f1','mean')]:.3f} ± {knee_cv[('macro_f1','std')]:.3f} | "
        f"{knee_cv[('tst_mae','mean')]:.1f} ± {knee_cv[('tst_mae','std')]:.1f} | {knee_cv[('se_mae','mean')]:.2f} ± {knee_cv[('se_mae','std')]:.2f} | "
        f"{knee_cv[('comp_arch_mae','mean')]:.4f} ± {knee_cv[('comp_arch_mae','std')]:.4f} |"
    )
    for m in c_grp.index:
        r = c_grp.loc[m]
        disp = DISPLAY_NAMES.get(m, m)
        md.append(
            f"| {disp} | Dynamic | {r[('energy','mean')]:.2f} ± {r[('energy','std')]:.2f} | "
            f"{r[('kappa','mean')]:.3f} ± {r[('kappa','std')]:.3f} | {r[('macro_f1','mean')]:.3f} ± {r[('macro_f1','std')]:.3f} | "
            f"{r[('tst_mae','mean')]:.1f} ± {r[('tst_mae','std')]:.1f} | {r[('se_mae','mean')]:.2f} ± {r[('se_mae','std')]:.2f} | "
            f"{r[('comp_arch_mae','mean')]:.4f} ± {r[('comp_arch_mae','std')]:.4f} |"
        )

    md.extend([
        "",
        "## Table 3: Temporal Context & Final Additions (5-Fold Mean ± SD, Energy in RELATIVE UNITS, NOT mJ)",
        "| Configuration | Prediction Context | Energy (RELATIVE UNITS, NOT mJ) | Cohen's κ | Macro-F1 | TST MAE (min) | Comp. Arch. MAE |",
        "|---|---|---|---|---|---|---|",
    ])
    for (m, ctx), r in f_grp.iterrows():
        ctx_disp = "Per-Epoch" if ctx == "per_epoch" else "5-Epoch Temporal"
        md.append(
            f"| {DISPLAY_NAMES.get(m, m)} | {ctx_disp} | {r[('energy','mean')]:.2f} | {r[('kappa','mean')]:.3f} ± {r[('kappa','std')]:.3f} | "
            f"{r[('macro_f1','mean')]:.3f} ± {r[('macro_f1','std')]:.3f} | {r[('tst_mae','mean')]:.1f} ± {r[('tst_mae','std')]:.1f} | "
            f"{r[('comp_arch_mae','mean')]:.4f} ± {r[('comp_arch_mae','std')]:.4f} |"
        )

    md.extend([
        "",
        "## Table 4: Cascade Threshold Sweep & Constraint Ablations (5-Fold Mean ± SD, Energy in RELATIVE UNITS, NOT mJ)",
        "| Ablation / Sweep | Energy (RELATIVE UNITS, NOT mJ) | Cohen's κ | TST MAE (min) | Comp. Arch. MAE |",
        "|---|---|---|---|---|",
    ])
    for aname, r in ab_grp.iterrows():
        md.append(
            f"| {aname} | {r[('energy','mean')]:.2f} ± {r[('energy','std')]:.2f} | {r[('kappa','mean')]:.3f} ± {r[('kappa','std')]:.3f} | "
            f"{r[('tst_mae','mean')]:.1f} ± {r[('tst_mae','std')]:.1f} | {r[('comp_arch_mae','mean')]:.4f} ± {r[('comp_arch_mae','std')]:.4f} |"
        )

    with open(TABLES_MD, "w") as f:
        f.write("\n".join(md) + "\n")

    # --- LaTeX (booktabs, all 4 tables) ---
    tex = [
        "% SAQC 2027 Paper Tables (All Energy in RELATIVE UNITS, NOT mJ)",
        "% Requires \\usepackage{booktabs}",
        "",
        "% Table 1: Pipeline Comparison",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Methodology and Pipeline Comparison (Energy in RELATIVE UNITS, NOT mJ).}",
        "\\begin{tabular}{llcc}",
        "\\toprule",
        "Pipeline & Validation & Mean $\\kappa$ & Energy (Rel. Units, NOT mJ) \\\\",
        "\\midrule",
        f"Static Full-Set (40 feats) & 5-Fold Subject-Grouped & {b_grp.loc['full_set', ('kappa','mean')]:.3f} $\\pm$ {b_grp.loc['full_set', ('kappa','std')]:.3f} & {b_grp.loc['full_set', ('energy','mean')]:.2f} \\\\",
        f"NSGA-II Knee (Nested 5-Fold) & Nested 5-Fold & {knee_cv[('kappa','mean')]:.3f} $\\pm$ {knee_cv[('kappa','std')]:.3f} & {knee_cv[('energy','mean')]:.2f} $\\pm$ {knee_cv[('energy','std')]:.2f} \\\\",
        f"3-Tier Dynamic Cascade ($h=0.65$) & 5-Fold Subject-Grouped & {c_grp.loc['cascade_h65', ('kappa','mean')]:.3f} $\\pm$ {c_grp.loc['cascade_h65', ('kappa','std')]:.3f} & {c_grp.loc['cascade_h65', ('energy','mean')]:.2f} $\\pm$ {c_grp.loc['cascade_h65', ('energy','std')]:.2f} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
        "% Table 2: Approach / Method Comparison",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{5-Fold Subject-Grouped Approach Comparison (Energy in RELATIVE UNITS, NOT mJ).}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Method & \\#Feats & Energy (Rel.) & $\\kappa$ & TST MAE (min) & Comp. Arch. MAE \\\\",
        "\\midrule",
    ]
    for m in ["majority_class", "acc_only", "ppg_only", "mRMR_50pct", "full_set"]:
        r = b_grp.loc[m]
        disp = DISPLAY_NAMES[m].replace("%", "\\%")
        tex.append(f"{disp} & {r[('n_features','mean')]:.0f} & {r[('energy','mean')]:.2f} & {r[('kappa','mean')]:.3f} $\\pm$ {r[('kappa','std')]:.3f} & {r[('tst_mae','mean')]:.1f} & {r[('comp_arch_mae','mean')]:.4f} \\\\")
    tex.append(f"NSGA-II Knee (Nested 5-Fold) & {knee_cv[('n_features','mean')]:.1f} & {knee_cv[('energy','mean')]:.2f} & {knee_cv[('kappa','mean')]:.3f} $\\pm$ {knee_cv[('kappa','std')]:.3f} & {knee_cv[('tst_mae','mean')]:.1f} & {knee_cv[('comp_arch_mae','mean')]:.4f} \\\\")
    r_c = c_grp.loc["cascade_h65"]
    tex.append(f"3-Tier Cascade ($h=0.65$) & Dyn. & {r_c[('energy','mean')]:.2f} & {r_c[('kappa','mean')]:.3f} $\\pm$ {r_c[('kappa','std')]:.3f} & {r_c[('tst_mae','mean')]:.1f} & {r_c[('comp_arch_mae','mean')]:.4f} \\\\")
    tex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])

    tex.extend([
        "% Table 3: Temporal Context Comparison",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Per-Epoch vs. 5-Epoch Temporal Smoothing (Energy in RELATIVE UNITS, NOT mJ).}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Configuration & Context & Energy (Rel.) & $\\kappa$ & TST MAE (min) & Comp. Arch. MAE \\\\",
        "\\midrule",
    ])
    for (m, ctx), r in f_grp.iterrows():
        ctx_disp = "Per-Epoch" if ctx == "per_epoch" else "5-Ep. Temporal"
        disp = DISPLAY_NAMES.get(m, m).replace("%", "\\%")
        tex.append(f"{disp} & {ctx_disp} & {r[('energy','mean')]:.2f} & {r[('kappa','mean')]:.3f} $\\pm$ {r[('kappa','std')]:.3f} & {r[('tst_mae','mean')]:.1f} & {r[('comp_arch_mae','mean')]:.4f} \\\\")
    tex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])

    tex.extend([
        "% Table 4: Cascade Threshold Sweep & Constraint Ablations",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Cascade Threshold Sweep and Constraint Ablations (Energy in RELATIVE UNITS, NOT mJ).}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Ablation / Sweep & Energy (Rel.) & $\\kappa$ & TST MAE (min) & Comp. Arch. MAE \\\\",
        "\\midrule",
    ])
    for aname, r in ab_grp.iterrows():
        tex.append(f"{aname.replace('_', '\\_')} & {r[('energy','mean')]:.2f} $\\pm$ {r[('energy','std')]:.2f} & {r[('kappa','mean')]:.3f} $\\pm$ {r[('kappa','std')]:.3f} & {r[('tst_mae','mean')]:.1f} & {r[('comp_arch_mae','mean')]:.4f} \\\\")
    tex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])

    with open(TABLES_TEX, "w") as f:
        f.write("\n".join(tex))


def build_figures(df_base, df_par, df_cas, df_fin, df_fstats, df_ab):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.3)
    plt.rcParams.update({
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 10,
    })

    b_mean = df_base.groupby("method")[["energy", "kappa", "tst_mae", "se_mae", "comp_arch_mae"]].mean().reset_index()
    c_mean = df_cas.groupby("method")[["energy", "kappa", "tst_mae", "se_mae", "comp_arch_mae"]].mean().reset_index()

    # Fig 1 (Paper Figure 2): Energy vs Kappa and TST MAE
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.2), gridspec_kw={"wspace": 0.34})
    axes[0].scatter(df_par["energy"], df_par["kappa"], alpha=0.65, s=36, label="NSGA-II Pareto (48 Outer)", color="#1f4e78")
    axes[0].scatter(b_mean["energy"], b_mean["kappa"], marker="s", s=75, label="5-Fold Baselines", color="#d97706", edgecolor="#1e293b", linewidth=0.5, zorder=4)
    axes[0].scatter(c_mean["energy"], c_mean["kappa"], marker="^", s=95, label="3-Tier Cascade", color="#0f766e", edgecolor="#1e293b", linewidth=0.5, zorder=5)
    axes[0].set_xlabel("Analytical Group Energy (Rel. Units, NOT mJ)")
    axes[0].set_ylabel("Cohen's $\\kappa$")
    axes[0].set_title("Energy vs. Epoch-Level Cohen's $\\kappa$")
    axes[0].legend(loc="lower right", frameon=True, framealpha=0.92)

    axes[1].scatter(df_par["energy"], df_par["tst_mae"], alpha=0.65, s=36, label="NSGA-II Pareto (48 Outer)", color="#1f4e78")
    axes[1].scatter(b_mean["energy"], b_mean["tst_mae"], marker="s", s=75, label="5-Fold Baselines", color="#d97706", edgecolor="#1e293b", linewidth=0.5, zorder=4)
    axes[1].scatter(c_mean["energy"], c_mean["tst_mae"], marker="^", s=95, label="3-Tier Cascade", color="#0f766e", edgecolor="#1e293b", linewidth=0.5, zorder=5)
    axes[1].set_xlabel("Analytical Group Energy (Rel. Units, NOT mJ)")
    axes[1].set_ylabel("TST MAE (min)")
    axes[1].set_title("Energy vs. Night-Level TST MAE")
    axes[1].legend(loc="upper right", frameon=True, framealpha=0.92)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGURES_DIR, f"fig1_energy_vs_kappa_tst.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 2
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].scatter(df_par["o3_energy"], df_par["o1_loss"], alpha=0.7, color="#1f77b4")
    axes[0].set_xlabel("$O_3$: Energy (RELATIVE UNITS, NOT mJ)")
    axes[0].set_ylabel("$O_1$: $1 - \\kappa$")
    axes[0].set_title("Energy vs. Classification Loss")

    axes[1].scatter(df_par["o3_energy"], df_par["o2_arch_mae"], alpha=0.7, color="#9467bd")
    axes[1].set_xlabel("$O_3$: Energy (RELATIVE UNITS, NOT mJ)")
    axes[1].set_ylabel("$O_2$: Comp. Arch. MAE")
    axes[1].set_title("Energy vs. Architecture Error")

    axes[2].scatter(df_par["o1_loss"], df_par["o2_arch_mae"], alpha=0.7, color="#d62728")
    axes[2].set_xlabel("$O_1$: $1 - \\kappa$")
    axes[2].set_ylabel("$O_2$: Comp. Arch. MAE")
    axes[2].set_title("Classification Loss vs. Architecture Error")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGURES_DIR, f"fig2_pareto_3d_projections.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 3
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(b_mean["kappa"], b_mean["tst_mae"], s=80, label="Baselines", color="#ff7f0e")
    ax.scatter(df_par["kappa"], df_par["tst_mae"], alpha=0.5, label="NSGA-II Pareto", color="#1f77b4")
    ax.scatter(c_mean["kappa"], c_mean["tst_mae"], marker="^", s=100, label="3-Tier Cascade", color="#2ca02c")
    ax.set_xlabel("Epoch-Level Cohen's $\\kappa$")
    ax.set_ylabel("Night-Level TST MAE (min)")
    ax.set_title("Epoch-Level $\\kappa$ vs. Night-Level TST MAE Divergence")
    ax.legend()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGURES_DIR, f"fig3_epoch_vs_night_divergence.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 4: Cascade Efficiency with staggered leader lines
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    static_sub = b_mean[b_mean["method"].isin(["acc_only", "ppg_only", "full_set"])]
    ax.scatter(static_sub["energy"], static_sub["kappa"], s=110, marker="s", label="Static Modalities", color="#d62728", zorder=4)
    ax.scatter(c_mean["energy"], c_mean["kappa"], s=130, marker="^", label="3-Tier Dynamic Cascade", color="#2ca02c", zorder=5)

    offsets_fig4 = {
        "acc_only": (12, 8),
        "ppg_only": (12, 8),
        "full_set": (-75, -24),
        "cascade_h55": (-95, 16),
        "cascade_h65": (-95, -22),
        "cascade_h75": (-75, -24),
    }
    for df_sub in (static_sub, c_mean):
        for _, r in df_sub.iterrows():
            m = r["method"]
            dx, dy = offsets_fig4.get(m, (8, 8))
            ax.annotate(
                DISPLAY_NAMES.get(m, m),
                (r["energy"], r["kappa"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=9,
                arrowprops=dict(arrowstyle="-", color="gray", lw=0.8),
            )
    ax.set_xlabel("Analytical Group Energy (RELATIVE UNITS, NOT mJ)")
    ax.set_ylabel("Cohen's $\\kappa$")
    ax.set_title("Static Subsets vs. 3-Tier Dynamic Cascade ($T_{warm}=15$s, $T_{min}=5$m)")
    ax.legend(loc="lower right")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGURES_DIR, f"fig4_cascade_efficiency.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 5 (Paper Figure 3): Temporal & Significance (grayscale-safe hatching + larger fonts)
    short_fig3 = {
        "acc_activity_only": "ACC-Act\n(7 feats)",
        "acc_only": "ACC-Only\n(12 feats)",
        "greedy_50pct": "Greedy 50%\n(19 feats)",
        "nsga2_knee_nested": "NSGA-II\nKnee",
        "full_set": "Full Set\n(40 feats)",
    }
    df_fin_p = df_fin.copy()
    df_fin_p["Configuration"] = df_fin_p["method"].map(lambda x: short_fig3.get(x, DISPLAY_NAMES.get(x, x)))
    df_fin_p["Prediction Context"] = df_fin_p["context"].map({"per_epoch": "Per-Epoch", "temporal_5ep": "5-Ep. Smoothed (Non-Causal)"})

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"wspace": 0.25, "width_ratios": [1.42, 1.0]})
    sns.barplot(
        data=df_fin_p, x="Configuration", y="kappa", hue="Prediction Context",
        ax=axes[0], errorbar="sd", palette=["#1f4e78", "#d97706"],
        edgecolor="#1e293b", linewidth=0.9
    )
    # Add diagonal hatching to the 5-epoch smoothed bars for grayscale legibility
    for i, patch in enumerate(axes[0].patches):
        if i >= 5:
            patch.set_hatch("//")
    axes[0].set_title("Per-Epoch vs. 5-Epoch Smoothing (Cohen's $\\kappa$)", fontsize=13.5)
    axes[0].tick_params(axis="x", rotation=0, labelsize=11)
    axes[0].tick_params(axis="y", labelsize=11)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Cohen's $\\kappa$", fontsize=12.5)
    axes[0].set_ylim(0.0, 0.32)
    axes[0].legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=10.5)

    if os.path.exists(HYPERVOL_CSV):
        df_hv_raw = pd.read_csv(HYPERVOL_CSV)
        df_hv = df_hv_raw[["fold", "hv_nsga2_nested", "hv_random_indep"]].rename(
            columns={"hv_nsga2_nested": "Nested NSGA-II", "hv_random_indep": "Random Masks (30)"}
        ).melt(id_vars="fold", var_name="Optimizer", value_name="3D Hypervolume")
        sns.boxplot(
            data=df_hv, x="Optimizer", y="3D Hypervolume", hue="Optimizer", legend=False,
            ax=axes[1], palette=["#1f4e78", "#cbd5e1"], width=0.5,
            boxprops={"edgecolor": "#1e293b", "linewidth": 1.2},
            medianprops={"color": "#ffffff", "linewidth": 1.8},
            whiskerprops={"color": "#1e293b", "linewidth": 1.1},
            capprops={"color": "#1e293b", "linewidth": 1.1},
        )
        # Hatch second boxplot and make its median dark for high contrast on light fill
        if len(axes[1].patches) >= 2:
            axes[1].patches[1].set_hatch("//")
        for line_i, line in enumerate(axes[1].lines):
            if line_i >= 6:
                pass
        # Set second median line dark so it stands out on #cbd5e1
        med_lines = [l for l in axes[1].lines if l.get_color() == "#ffffff"]
        if len(med_lines) >= 2:
            med_lines[1].set_color("#0f172a")
        axes[1].set_xlabel("")
        axes[1].set_ylabel("3D Hypervolume", fontsize=12.5)
        axes[1].tick_params(axis="x", labelsize=11.5)
        axes[1].tick_params(axis="y", labelsize=11)
        axes[1].set_title("Outer-Test 3D Hypervolume (5 Folds)", fontsize=13.5)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGURES_DIR, f"fig_final_temporal_and_significance.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 6: Pareto Features & Cascade Ablations
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    top12 = df_fstats.head(12).rename(columns={"feature": "Feature", "domain": "Sensor Modality", "freq_pct": "Selection Frequency (%)"})
    sns.barplot(data=top12, y="Feature", x="Selection Frequency (%)", hue="Sensor Modality", dodge=False, ax=axes[0])
    axes[0].set_title("Top-12 Pareto Features by Selection Frequency (%)")

    ab_plot = df_ab.groupby("ablation")[["energy", "kappa"]].mean().reset_index()
    sweep_df = ab_plot[ab_plot["ablation"].str.startswith("sweep_")]
    abl_df = ab_plot[ab_plot["ablation"].str.startswith("ablation_")]
    axes[1].scatter(sweep_df["energy"], sweep_df["kappa"], s=110, marker="o", color="#1f77b4", label="Threshold Sweep", zorder=4)
    axes[1].scatter(abl_df["energy"], abl_df["kappa"], s=120, marker="D", color="#d62728", label="Constraint Ablations", zorder=5)

    offsets_ab = {
        "sweep_h45": (-65, -20),
        "sweep_h55": (-65, 14),
        "sweep_h65_full": (-90, -18),
        "sweep_h75": (10, -15),
        "sweep_h85": (10, 8),
        "ablation_no_dwell": (10, 12),
        "ablation_no_warmup": (-95, 14),
        "ablation_no_sqi_fallback": (-100, -24),
    }
    for _, r in ab_plot.iterrows():
        an = r["ablation"]
        dx, dy = offsets_ab.get(an, (6, 6))
        axes[1].annotate(an, (r["energy"], r["kappa"]), xytext=(dx, dy), textcoords="offset points", fontsize=8.5,
                         arrowprops=dict(arrowstyle="-", color="gray", lw=0.7))
    axes[1].set_xlabel("Analytical Energy (RELATIVE UNITS, NOT mJ)")
    axes[1].set_ylabel("Cohen's $\\kappa$")
    axes[1].set_title("Cascade Threshold Sweep & Constraint Ablations")
    axes[1].legend(loc="lower left")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGURES_DIR, f"fig_final_pareto_features_and_cascade_ablations.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    df_base = pd.read_csv(BASELINE_CSV)
    df_par = pd.read_csv(PARETO_CSV, dtype={"mask_bits": str})
    df_cas = pd.read_csv(CASCADE_CSV)
    df_fin = pd.read_csv(FINAL_5FOLD_CSV)
    df_fstats = pd.read_csv(FEAT_STATS_CSV)
    df_ab = pd.read_csv(ABLATIONS_CSV)

    build_tables(df_base, df_par, df_cas, df_fin, df_ab)
    build_figures(df_base, df_par, df_cas, df_fin, df_fstats, df_ab)
    print("[s11] Polished tables and 6 figures (PNG + PDF, 300 DPI) saved to artifacts/ and artifacts/figures/.")


if __name__ == "__main__":
    main()
