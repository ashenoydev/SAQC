#!/usr/bin/env python3
"""
Generate crisp vector PDF/PNG for Figure 1 (System Architecture) in SAQC 2027 paper.
Restrained palette: navy (#1f4e78), slate grey (#475569), warm amber (#b45309), teal (#0f766e).
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
    "mathtext.default": "regular",
})

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIRS = [
    os.path.join(PROJECT_ROOT, "artifacts", "figures"),
    os.path.join(PROJECT_ROOT, "paper_outputs", "figures"),
    os.path.join(PROJECT_ROOT, "SAQC_2027_English_Paper", "figures"),
]


def draw_box(ax, x, y, w, h, title, lines, fc="#ffffff", ec="#1f4e78", lw=1.4, title_fs=10.5, body_fs=8.2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.003,rounding_size=0.015",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2.0, y + h - 0.024, title,
        ha="center", va="top", fontsize=title_fs, fontweight="bold", color="#0f172a", zorder=4
    )
    body = "\n".join(lines)
    ax.text(
        x + 0.010, y + h - 0.072, body,
        ha="left", va="top", fontsize=body_fs, color="#1e293b", linespacing=1.38, zorder=4
    )


def draw_arrow(ax, x0, y0, x1, y1, color="#334155", lw=1.6, ls="-", label=None, lx=None, ly=None, label_fs=9.0):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=6,head_width=3.5",
        color=color, linewidth=lw, linestyle=ls, zorder=5
    )
    ax.add_patch(arr)
    if label:
        ax.text(
            lx if lx is not None else (x0 + x1) / 2.0,
            ly if ly is not None else (y0 + y1) / 2.0,
            label, ha="center", va="center", fontsize=label_fs, color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#f8fafc", edgecolor="none", alpha=0.9),
            zorder=6
        )


def main():
    fig, ax = plt.subplots(figsize=(14.4, 6.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Top container: Offline Training & Multi-Objective Optimization
    top_bg = FancyBboxPatch(
        (0.015, 0.52), 0.97, 0.455,
        boxstyle="round,pad=0.005,rounding_size=0.02",
        facecolor="#f1f5f9", edgecolor="#94a3b8", linewidth=1.2, zorder=1
    )
    ax.add_patch(top_bg)
    ax.text(0.50, 0.962, "OFFLINE TRAINING & MULTI-OBJECTIVE OPTIMIZATION",
            ha="center", va="top", fontsize=12.0, fontweight="bold", color="#0f172a", zorder=2)
    ax.text(0.50, 0.922, "(5-Fold Subject-Grouped Cross-Validation)",
            ha="center", va="top", fontsize=9.8, color="#334155", zorder=2)

    b_y, b_h, b_w = 0.542, 0.325, 0.212
    xs = [0.030, 0.273, 0.516, 0.759]

    draw_box(ax, xs[0], b_y, b_w, b_h, "1. DREAMT Ingestion & QC", [
        "• 100 clinical subjects @ 64 Hz",
        "• Pre-sleep 'P' epochs stripped",
        "• 80,096 valid 30s sleep epochs",
        "• Cardiac SQI (0.5–3.5 Hz, SNR ≥ 0 dB,",
        "  ≥ 3 peaks; offline intra-epoch filtfilt)",
        "• 99.2% epochs verified PPG-valid",
    ])
    draw_box(ax, xs[1], b_y, b_w, b_h, "2. 40-Feature Energy DAG", [
        "• 40 features: PPG (20), ACC (12),",
        "  EDA (4), TEMP (3), CROSS (1)",
        "• Group-structured node/sensor costs",
        "• Max Energy: 29.14 Relative Units",
        "• No silent imputation (1.34% NaN)",
    ])
    draw_box(ax, xs[2], b_y, b_w, b_h, "3. Baselines & LightGBM", [
        "• Subject-grouped stratified split",
        "• Native missing-value routing",
        "• Balanced class weights (150 trees)",
        "• Baselines: ACC-only, PPG-only, Maj.",
        "• Budgeted mRMR & Greedy",
        "  (10%, 25%, 50%, 75% budgets)",
    ])
    draw_box(ax, xs[3], b_y, b_w, b_h, "4. Nested NSGA-II Search", [
        "• Inner 4-fold; N=32, G=18 (6m cap)",
        "• Memoized fitness evaluations",
        "• Obj 1: Epoch loss (1 − κ)",
        "• Obj 2: Composite night arch. MAE",
        "• Obj 3: Group-structured energy",
        "• Yields 48 outer-test Pareto solutions",
    ])

    for i in range(3):
        draw_arrow(ax, xs[i] + b_w + 0.005, b_y + b_h / 2.0, xs[i + 1] - 0.005, b_y + b_h / 2.0)

    # Bottom container: Online 3-Tier Dynamic Sensing Cascade
    bot_bg = FancyBboxPatch(
        (0.015, 0.025), 0.97, 0.445,
        boxstyle="round,pad=0.005,rounding_size=0.02",
        facecolor="#f1f5f9", edgecolor="#94a3b8", linewidth=1.2, zorder=1
    )
    ax.add_patch(bot_bg)
    ax.text(0.50, 0.458, "ONLINE 3-TIER DYNAMIC SENSING CASCADE",
            ha="center", va="top", fontsize=12.0, fontweight="bold", color="#0f172a", zorder=2)
    ax.text(0.50, 0.418, "(Epoch-Boundary Causal 30s Simulation)",
            ha="center", va="top", fontsize=9.8, color="#334155", zorder=2)

    t_y, t_h, t_w = 0.048, 0.315, 0.255
    txs = [0.032, 0.3725, 0.713]

    draw_box(ax, txs[0], t_y, t_w, t_h, "Tier 0: ACC-Only", [
        "• 12 ACC features (always-on)",
        "• $E_0 = 2.99$ Relative Units",
        "• Causal SQI fallback target",
        "• Aborted active SQI: $E_{\\mathrm{SQI}} = 16.19$",
        "• Routes 6.76% of epochs @ $h = 0.65$",
    ], fc="#ecfdf5", ec="#0f766e", lw=1.6)

    draw_box(ax, txs[1], t_y, t_w, t_h, "Tier 1: ACC + PPG", [
        "• 32 features (ACC + PPG)",
        "• $E_1 = 22.74$ Relative Units",
        "• Optical warm-up: +6.0 ($T_{\\mathrm{warm}} = 15$s)",
        "• Min dwell constraint: $T_{\\mathrm{min}} = 5$ min",
        "• Routes 3.07% of epochs @ $h = 0.65$",
    ], fc="#fffbeb", ec="#b45309", lw=1.6)

    draw_box(ax, txs[2], t_y, t_w, t_h, "Tier 2: Multi-Modal", [
        "• All 40 features (+ EDA/TEMP/CROSS)",
        "• $E_2 = 29.14$ Relative Units",
        "• Mean Energy = 27.48 @ $h = 0.65$",
        "• Performance: $\\kappa = 0.210 \\pm 0.013$",
        "• Routes 90.17% of epochs @ $h = 0.65$",
    ], fc="#eff6ff", ec="#1f4e78", lw=1.6)

    # Transition arrows with clear vector math labels
    # Tier 0 <-> Tier 1
    draw_arrow(ax, txs[0] + t_w + 0.012, t_y + t_h * 0.65, txs[1] - 0.012, t_y + t_h * 0.65,
               color="#1f4e78", lw=1.8, label="$H_0 > h$", ly=t_y + t_h * 0.77, label_fs=9.5)
    draw_arrow(ax, txs[1] - 0.012, t_y + t_h * 0.30, txs[0] + t_w + 0.012, t_y + t_h * 0.30,
               color="#0f766e", lw=1.8, label="$T_{\\mathrm{min}}=0$ or $\\neg$SQI", ly=t_y + t_h * 0.17, label_fs=9.0)

    # Tier 1 <-> Tier 2
    draw_arrow(ax, txs[1] + t_w + 0.012, t_y + t_h * 0.65, txs[2] - 0.012, t_y + t_h * 0.65,
               color="#1f4e78", lw=1.8, label="$H_1 > h$", ly=t_y + t_h * 0.77, label_fs=9.5)
    draw_arrow(ax, txs[2] - 0.012, t_y + t_h * 0.30, txs[1] + t_w + 0.012, t_y + t_h * 0.30,
               color="#475569", lw=1.8, label="$H_1 \\leq h,\\ T_{\\mathrm{min}}=0$", ly=t_y + t_h * 0.17, label_fs=9.0)

    # Dashed connector from Offline Stage 4 -> Online Tier 0
    ax.plot([xs[3] + b_w / 2.0, xs[3] + b_w / 2.0, txs[0] + t_w / 2.0, txs[0] + t_w / 2.0],
            [b_y - 0.012, 0.495, 0.495, t_y + t_h + 0.025],
            color="#334155", linestyle="--", linewidth=1.4, zorder=4)
    draw_arrow(ax, txs[0] + t_w / 2.0, t_y + t_h + 0.032, txs[0] + t_w / 2.0, t_y + t_h + 0.012,
               color="#334155", lw=1.4)

    for d in OUT_DIRS:
        os.makedirs(d, exist_ok=True)
        fig.savefig(os.path.join(d, "fig0_architecture.pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(d, "fig0_architecture.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Generated vector fig0_architecture.pdf and 300-DPI PNG.")


if __name__ == "__main__":
    main()
