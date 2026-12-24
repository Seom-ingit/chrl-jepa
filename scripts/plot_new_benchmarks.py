#!/usr/bin/env python3
"""Generate publication-grade 300-DPI benchmark figures for cHRL-V4 open-source release.

Figures generated:
  1. assets/ogbench_stitch_comparison.png  - OGBench PointMaze-stitch & AntMaze-stitch vs official baselines
  2. assets/dynabarn_gazebo11_ab.png       - ROS 2 Humble + Gazebo 11 DynaBARN 60-world paired A/B comparison
"""
from __future__ import annotations

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "grid.color": "#CBD5E1",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#E2E8F0",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#F8FAFC",
    })


def plot_ogbench_stitch(out_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=300)
    stages = ["Medium\n(24x24)", "Large\n(32x32)", "Giant\n(40x40)"]
    x = np.arange(len(stages))
    w = 0.16

    ax = axes[0]
    gcbc  = [23, 7, 0]
    hiql  = [74, 13, 0]
    qrl   = [80, 84, 50]
    chrl  = [100.0, 100.0, 100.0]

    ax.bar(x - 1.5 * w, gcbc, w, label="GCBC", color="#CBD5E1", edgecolor="#64748B", linewidth=0.6)
    ax.bar(x - 0.5 * w, hiql, w, label="HIQL", color="#94A3B8", edgecolor="#475569", linewidth=0.6)
    b3 = ax.bar(x + 0.5 * w, qrl,  w, label="QRL (Best Baseline)", color="#F59E0B", edgecolor="#B45309", linewidth=0.7)
    b4 = ax.bar(x + 1.5 * w, chrl, w, label="cHRL-V4 (51.9K, Zero GT Walls)", color="#2563EB", edgecolor="#1E3A8A", linewidth=0.8)

    ax.scatter(
        [x[1] + 1.5 * w, x[2] + 1.5 * w],
        [88.0, 58.0],
        marker="D", s=68, color="#10B981", edgecolor="#064E3B", linewidth=1.1, zorder=5,
        label="cHRL-V4 Zero-Shot (from Medium)",
    )
    ax.annotate("Zero-Shot\n88%", xy=(x[1] + 1.5 * w, 88.0), xytext=(x[1] + 2.15 * w, 81.0),
                fontsize=8.5, fontweight="bold", color="#047857",
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.0))
    ax.annotate("Zero-Shot\n58%", xy=(x[2] + 1.5 * w, 58.0), xytext=(x[2] + 2.10 * w, 51.0),
                fontsize=8.5, fontweight="bold", color="#047857",
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.0))

    for bars, fmt, color in [(b3, "{:.0f}%", "#92400E"), (b4, "{:.0f}%", "#1E3A8A")]:
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2.0, h + 1.8, fmt.format(h),
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=color)

    ax.set_title("OGBench PointMaze-Stitch (Zero GT Walls)")
    ax.set_ylabel("Success Rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_ylim(0, 114)
    ax.set_xlim(-0.5, 2.75)
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", fontsize=8.3, framealpha=0.95)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax2 = axes[1]
    a_gcbc = [45, 3, 0]
    a_qrl  = [59, 18, 0]
    a_hiql = [94, 67, 2]
    a_chrl = [100.0, 82.0, 84.0]  # Unified cw=0.6, lookahead=0 (Giant warm-FT from Med)

    c1 = ax2.bar(x - 1.5 * w, a_gcbc, w, label="GCBC", color="#CBD5E1", edgecolor="#64748B", linewidth=0.6)
    c2 = ax2.bar(x - 0.5 * w, a_qrl,  w, label="QRL", color="#F59E0B", edgecolor="#B45309", linewidth=0.7)
    c3 = ax2.bar(x + 0.5 * w, a_hiql, w, label="HIQL (Best Baseline)", color="#64748B", edgecolor="#334155", linewidth=0.7)
    c4 = ax2.bar(x + 1.5 * w, a_chrl, w, label="cHRL-V4 (cw=0.6, la=0; Giant FT)", color="#2563EB", edgecolor="#1E3A8A", linewidth=0.8)

    # Zero-shot diamonds from single Medium checkpoint (symmetric with Panel A)
    ax2.scatter(
        [x[1] + 1.5 * w, x[2] + 1.5 * w],
        [78.0, 54.0],
        marker="D", s=68, color="#10B981", edgecolor="#064E3B", linewidth=1.1, zorder=5,
        label="cHRL-V4 Zero-Shot (from Medium)",
    )
    ax2.annotate("ZS 78%", xy=(x[1] + 1.5 * w, 78.0), xytext=(x[1] + 2.08 * w, 70.0),
                 fontsize=8.2, fontweight="bold", color="#047857",
                 arrowprops=dict(arrowstyle="->", color="#059669", lw=1.0))
    ax2.annotate("ZS 54%\n(27x HIQL)", xy=(x[2] + 1.5 * w, 54.0), xytext=(x[2] + 2.06 * w, 46.0),
                 fontsize=8.0, fontweight="bold", color="#047857",
                 arrowprops=dict(arrowstyle="->", color="#059669", lw=1.0))

    for bars, color in [(c3, "#334155"), (c4, "#1E3A8A")]:
        for rect in bars:
            h = rect.get_height()
            ax2.text(rect.get_x() + rect.get_width() / 2.0, h + 1.8, f"{h:.0f}%",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=color)

    ax2.annotate(
        "42x HIQL (2%)\n5 other baselines = 0%",
        xy=(x[2] + 1.5 * w, 84.0), xytext=(x[2] - 0.16, 48.0),
        ha="center",
        fontsize=8.1, fontweight="bold", color="#1D4ED8",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.1),
    )

    ax2.set_title("OGBench AntMaze-Stitch (MuJoCo 8-DoF Quadruped)")
    ax2.set_ylabel("Success Rate (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(stages)
    ax2.set_ylim(0, 124)
    ax2.set_xlim(-0.5, 2.86)
    ax2.grid(axis="y", zorder=0)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper right", fontsize=7.9, framealpha=0.95)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "cHRL-V4 (~52K High-Level Params) on OGBench Long-Horizon Stitching Benchmarks",
        fontsize=14, fontweight="bold", y=0.99, color="#0F172A",
    )
    fig.text(
        0.5, 0.01,
        "Note: Official baselines from OGBench Table 8.1 (8 seeds x 50 rollouts). cHRL-V4 builds an empirical 2D spatial graph strictly from offline (x, y) transitions (zero GT walls; 1 seed x 10 rollouts/goal).",
        ha="center", fontsize=8.2, color="#475569", style="italic",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_dynabarn_gazebo11(out_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=300)

    ax = axes[0]
    tiers = ["Easy\n(00-19)", "Medium\n(20-39)", "Hard\n(40-59)", "TOTAL\n(60 Worlds)"]
    x = np.arange(len(tiers))
    w = 0.28

    sr_a = [55.0, 30.0, 70.0, 51.7]
    sr_b = [75.0, 50.0, 90.0, 71.7]

    r1 = ax.bar(x - w / 2, sr_a, w, label="Group A: 3-Ch Static Zero-Shot (51.9K)", color="#94A3B8", edgecolor="#475569", linewidth=0.7)
    r2 = ax.bar(x + w / 2, sr_b, w, label="Group B: 4-Ch Velocity-Aware LiDAR (52.1K)", color="#2563EB", edgecolor="#1E3A8A", linewidth=0.8)

    ax.axhline(30.83, color="#EA580C", linestyle="--", linewidth=1.2, label="LfH-CP (2025/26, 60-World Ref: 30.8%)")
    ax.axhline(22.50, color="#DC2626", linestyle=":", linewidth=1.2, label="Dyna-LfLH (60-World Ref: 22.5%)")

    for i in range(len(tiers)):
        ax.text(r1[i].get_x() + w / 2, sr_a[i] + 1.8, f"{sr_a[i]:.1f}%", ha="center", va="bottom", fontsize=8.3, color="#334155", fontweight="bold")
        ax.text(r2[i].get_x() + w / 2, sr_b[i] + 1.8, f"{sr_b[i]:.1f}%", ha="center", va="bottom", fontsize=8.8, color="#1E3A8A", fontweight="bold")
        ax.text(r2[i].get_x() + w / 2, sr_b[i] - 6.5, "+20pp", ha="center", va="top", fontsize=7.8, color="#FFFFFF", fontweight="bold")

    ax.annotate(
        "0.0% Collision\n(18/20 Success!)",
        xy=(x[2] + w / 2 + 0.05, 95.5), xytext=(x[3] + 0.02, 104.0),
        ha="center", va="center",
        fontsize=8.6, fontweight="bold", color="#047857",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#ECFDF5", edgecolor="#6EE7B7", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2, connectionstyle="arc3,rad=-0.12"),
    )

    ax.set_title("Gazebo 11 DynaBARN Success Rate (V_max = 2.0 m/s)")
    ax.set_ylabel("Success Rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(tiers)
    ax.set_ylim(0, 124)
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=7.8, framealpha=0.95)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax2 = axes[1]
    labels = [
        "ICRA 2026\nDynaBARN #1\n(Team Robo)",
        "Group A\n3-Ch Static\n(All 60 Worlds)",
        "Group B\n4-Ch Vel-Aware\n(All 60 Worlds)",
    ]
    scores = [0.1236, 0.2583, 0.3462]
    colors = ["#F59E0B", "#94A3B8", "#2563EB"]
    edges  = ["#B45309", "#475569", "#1E3A8A"]

    xb = np.arange(len(labels))
    bars = ax2.bar(xb, scores, width=0.46, color=colors, edgecolor=edges, linewidth=0.9)
    ax2.axhline(0.5000, color="#0F172A", linestyle="--", linewidth=1.2, label="Theoretical Ceiling = 0.5000")

    for i, rect in enumerate(bars):
        h = rect.get_height()
        ratio_txt = f"\n({h / 0.1236:.2f}x)" if i >= 1 else ""
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.012, f"{h:.4f}{ratio_txt}",
                 ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#0F172A")

    ax2.set_title("Official BARN Metric: OT / clip(AT, 2*OT, 8*OT)")
    ax2.set_ylabel("Official BARN Score (Max = 0.5000)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels, fontsize=9.2)
    ax2.set_ylim(0, 0.58)
    ax2.grid(axis="y", zorder=0)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", fontsize=8.6, framealpha=0.95)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Real-Physics ROS 2 Humble + Gazebo 11 DynaBARN 60-World Paired A/B (Clearpath Jackal, 20 Hz)",
        fontsize=13.6, fontweight="bold", y=0.99, color="#0F172A",
    )
    fig.text(
        0.5, 0.01,
        "Identical V_max=2.0 m/s controller & 60 Gazebo 11 worlds regenerated from official DynaBARN Easy/Medium/Hard distributions (200 native plugins, 0 plugin errors; 4 Medium worlds have t<=0.28s spawn collisions).",
        ha="center", fontsize=8.0, color="#475569", style="italic",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    setup_style()
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "assets")
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    p1 = os.path.join(out_dir, "ogbench_stitch_comparison.png")
    p2 = os.path.join(out_dir, "dynabarn_gazebo11_ab.png")
    plot_ogbench_stitch(p1)
    plot_dynabarn_gazebo11(p2)
    print(f"Generated:\n  {p1}\n  {p2}")


if __name__ == "__main__":
    main()
