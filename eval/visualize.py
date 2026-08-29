"""
Visualization for the Neural IG+VND vs. GA/SA/NSGA-II comparison.

Reads results/comparison.json (produced by compare.py) and produces
three figures:
  1. Bar chart -- mean +/- std of the scalarized objective per method
  2. Box plots -- full distribution of makespan and FEC per method across seeds 
  3. Pareto scatter -- NSGA-II's front (makespan vs FEC) with Neural IG+VND/GA/SA's single points overlaid, showing where each method's solution sits relative to the trade-off frontier
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")  # no display in this environment;
import matplotlib.pyplot as plt

METHOD_COLORS = {"Neural IG+VND": "#2b6cb0", "GA": "#dd6b20", "SA": "#38a169", "NSGA-II": "#805ad5"}


def plot_bar_chart(summaries: dict, out_path: str):
    methods = [m for m, s in summaries.items() if s is not None]
    means = [summaries[m]["scalarized_mean"] for m in methods]
    stds = [summaries[m]["scalarized_std"] for m in methods]
    colors = [METHOD_COLORS.get(m, "#888888") for m in methods]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(methods, means, yerr=stds, capsize=6, color=colors, alpha=0.85, edgecolor="black")
    ax.set_ylabel("Scalarized objective (lower = better)\n" + r"$w_{MS} \cdot$ makespan $+\ w_{E} \cdot$ FEC")
    ax.set_title("Mean scalarized objective by method (± std across seeds)")
    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, mean + std + max(means) * 0.02,
                 f"{mean:.1f}", ha="center", va="bottom", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_boxplots(summaries: dict, out_path: str):
    methods = [m for m, s in summaries.items() if s is not None]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for ax, key, label in [(axes[0], "makespan_values", "Makespan"),
                            (axes[1], "fec_values", "FEC (energy)")]:
        data = [summaries[m][key] for m in methods]
        bp = ax.boxplot(data, tick_labels=methods, patch_artist=True, showmeans=True)
        for patch, m in zip(bp["boxes"], methods):
            patch.set_facecolor(METHOD_COLORS.get(m, "#888888"))
            patch.set_alpha(0.7)
        ax.set_ylabel(label)
        ax.set_title(f"{label} distribution across seeds")
        ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_pareto(summaries: dict, out_path: str):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))

    nsga2 = summaries.get("NSGA-II")
    # NSGA-II's own front isn't stored in summaries (only its picked point is) --
    # comparison.json stores each seed's picked point; plot those as a proxy
    # front/cloud, plus every method's per-seed points, so the figure is
    # honest about what data is actually available rather than implying a
    # single clean front exists across seeds.
    for method, s in summaries.items():
        if s is None:
            continue
        ax.scatter(s["makespan_values"], s["fec_values"],
                   label=f"{method} (n={s['n']})", color=METHOD_COLORS.get(method, "#888"),
                   s=70, alpha=0.75, edgecolor="black", linewidth=0.5)

    ax.set_xlabel("Makespan")
    ax.set_ylabel("FEC (energy)")
    ax.set_title("Makespan vs. energy -- all methods, all seeds")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def make_all_plots(comparison_path: str = "results/comparison.json", out_dir: str = "results/plots"):
    with open(comparison_path) as f:
        result = json.load(f)
    summaries = result["summaries"]

    os.makedirs(out_dir, exist_ok=True)
    plot_bar_chart(summaries, os.path.join(out_dir, "bar_scalarized.png"))
    plot_boxplots(summaries, os.path.join(out_dir, "boxplots_makespan_fec.png"))
    plot_pareto(summaries, os.path.join(out_dir, "pareto_scatter.png"))
    print(f"Saved 3 figures to {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate comparison plots from compare.py's output.")
    parser.add_argument("--comparison-path", type=str, default="results/comparison.json")
    parser.add_argument("--out-dir", type=str, default="results/plots")
    args = parser.parse_args()
    make_all_plots(args.comparison_path, args.out_dir)
