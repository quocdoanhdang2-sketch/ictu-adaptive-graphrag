"""Publication-Ready Ablation Study Plots (Quality Bars + Pareto Frontier) (Phase 4).

Reads ``results/ablation_results.csv`` and saves 300 DPI figures into ``results/figures/``:
1. ``ablation_quality_bars.png``: Grouped bar chart of Faithfulness, Answer Correctness,
   Context Precision, Context Recall across all 5 ablation modes.
2. ``pareto_correctness_vs_cost.png``: Dual Pareto scatter plot (Answer Correctness vs
   Avg Latency & Avg Tokens).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODE_SHORT_LABELS: dict[str, str] = {
    "naive_rag": "Naive RAG",
    "static_graph": "Static Graph",
    "adaptive_only": "Adaptive Only",
    "adaptive_graph_no_verify": "Adaptive+Graph",
    "full_system": "Full System\n(Ours)",
}


def plot_quality_bars(df: pd.DataFrame, out_path: Path) -> Path:
    metrics = [
        ("faithfulness", "Faithfulness"),
        ("answer_correctness", "Answer Correctness"),
        ("context_precision", "Context Precision"),
        ("context_recall", "Context Recall"),
    ]
    labels = [MODE_SHORT_LABELS.get(str(m), str(m)) for m in df["mode"]]
    x = np.arange(len(labels))
    width = 0.19

    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300)
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B3"]

    for i, ((col, title), color) in enumerate(zip(metrics, colors, strict=True)):
        vals = df[col].astype(float).values
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, vals, width, label=title, color=color, edgecolor="white", linewidth=0.6)
        for bar, val in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_ylabel("RAGAS Score (0.0 – 1.0)", fontsize=11, fontweight="bold")
    ax.set_title("ICTU Adaptive GraphRAG — Ablation Study Quality Metrics", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, 1.12)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(frameon=True, loc="upper left", ncol=4, fontsize=9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_pareto_frontier(df: pd.DataFrame, out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=300)
    colors = ["#7F8C8D", "#E67E22", "#3498DB", "#9B59B6", "#27AE60"]

    panels = [
        ("avg_latency_sec", "Average Latency (seconds)", "Pareto: Correctness vs Latency"),
        ("avg_tokens", "Average Total Tokens", "Pareto: Correctness vs Token Cost"),
    ]

    for ax, (x_col, x_label, title) in zip(axes, panels, strict=True):
        xs = df[x_col].astype(float).values
        ys = df["answer_correctness"].astype(float).values
        for idx, row in df.iterrows():
            c = colors[int(idx) % len(colors)]
            label = MODE_SHORT_LABELS.get(str(row["mode"]), str(row["mode"])).replace("\n", " ")
            size = 180 if str(row["mode"]) == "full_system" else 110
            marker = "*" if str(row["mode"]) == "full_system" else "o"
            ax.scatter(float(row[x_col]), float(row["answer_correctness"]), s=size, c=c, marker=marker, zorder=5)
            ax.annotate(
                label,
                (float(row[x_col]), float(row["answer_correctness"])),
                textcoords="offset points",
                xytext=(6, 6),
                fontsize=8.5,
            )

        # Draw Pareto-optimal frontier (lower cost, higher correctness)
        order = np.argsort(xs)
        frontier_x, frontier_y = [], []
        best_y = -1.0
        for i in order:
            if ys[i] > best_y:
                frontier_x.append(xs[i])
                frontier_y.append(ys[i])
                best_y = ys[i]
        if len(frontier_x) >= 2:
            ax.plot(frontier_x, frontier_y, linestyle="--", color="#2C3E50", alpha=0.65, label="Pareto Frontier")

        ax.set_xlabel(x_label, fontsize=10, fontweight="bold")
        ax.set_ylabel("Answer Correctness", fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_ylim(0, 1.08)
        ax.grid(True, linestyle="--", alpha=0.4)
        if len(frontier_x) >= 2:
            ax.legend(loc="lower right", fontsize=8.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def generate_all_plots(csv_path: Path, figures_dir: Path) -> tuple[Path, Path]:
    df = pd.read_csv(csv_path)
    bar_path = plot_quality_bars(df, figures_dir / "ablation_quality_bars.png")
    pareto_path = plot_pareto_frontier(df, figures_dir / "pareto_correctness_vs_cost.png")
    return bar_path, pareto_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Ablation Study bar & Pareto charts.")
    parser.add_argument("--csv", type=Path, default=Path("results/ablation_results.csv"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    b, p = generate_all_plots(csv_path=args.csv, figures_dir=args.figures_dir)
    print(f"Saved figures:\n - {b}\n - {p}")


if __name__ == "__main__":
    main()
