"""Publication-Ready Ablation Study Plots (Quality, Pareto, Category Breakdown, Router CM).

Generates 300 DPI figures into ``results/figures/``:
1. ``ablation_quality_bars.png``: Grouped bar chart of Faithfulness, Answer Correctness,
   Context Precision, Context Recall across all 5 ablation modes.
2. ``pareto_correctness_vs_cost.png``: Dual Pareto scatter plot (Answer Correctness vs
   Avg Latency & Avg Tokens).
3. ``category_breakdown.png``: Grouped bar chart comparing ``answer_correctness`` of
   ``naive_rag``, ``static_graph``, and ``full_system`` across all 5 question categories.
4. ``router_confusion_matrix.png``: Annotated heatmap of Adaptive Router confusion matrix
   with per-class and Macro F1-score.
"""

from __future__ import annotations

import argparse
import json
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

CATEGORY_DISPLAY_LABELS: dict[str, str] = {
    "simple_lookup": "Simple\nLookup",
    "cross_reference": "Cross-\nReference",
    "multi_condition_calc": "Multi-Cond.\n& Calc",
    "exception_temporal": "Exception &\nTemporal",
    "multi_turn_context": "Multi-Turn\nContext",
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
    subtitle_parts: list[str] = []
    if "router_accuracy" in df.columns and float(df["router_accuracy"].max()) > 0:
        subtitle_parts.append(f"Router Acc: {float(df['router_accuracy'].max()):.1%}")
    if "self_correction_rate" in df.columns and float(df["self_correction_rate"].max()) > 0:
        subtitle_parts.append(f"Self-Correction: {float(df['self_correction_rate'].max()):.1%}")
    title_str = "ICTU Adaptive GraphRAG — Ablation Study Quality Metrics"
    if subtitle_parts:
        title_str += f" ({' | '.join(subtitle_parts)})"
    ax.set_title(title_str, fontsize=12.5, fontweight="bold", pad=12)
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


def plot_category_breakdown(by_cat_df: pd.DataFrame, out_path: Path) -> Path:
    """Grouped bar chart comparing answer_correctness of naive_rag, static_graph, full_system across 5 groups."""
    compare_modes = [
        ("naive_rag", "Naive RAG (Vector Only)", "#95A5A6"),
        ("static_graph", "Static GraphRAG", "#E67E22"),
        ("full_system", "Full Multi-Agent GraphRAG (Ours)", "#27AE60"),
    ]
    categories = [c for c in CATEGORY_DISPLAY_LABELS if c in set(by_cat_df["category"].astype(str))]
    if not categories:
        categories = sorted(by_cat_df["category"].astype(str).unique().tolist())

    x = np.arange(len(categories))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11.5, 5.5), dpi=300)
    for i, (mode, label, color) in enumerate(compare_modes):
        sub = by_cat_df[by_cat_df["mode"] == mode].set_index("category")
        vals = [float(sub.loc[c, "answer_correctness"]) if c in sub.index else 0.0 for c in categories]
        offset = (i - 1) * width
        bars = ax.bar(x + offset, vals, width, label=label, color=color, edgecolor="white", linewidth=0.7)
        for bar, val in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
            )

    ax.set_ylabel("Answer Correctness (RAGAS)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Answer Correctness Breakdown Across 5 ICTU Question Categories",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([CATEGORY_DISPLAY_LABELS.get(c, c) for c in categories], fontsize=9.5)
    ax.set_ylim(0, 1.12)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(frameon=True, loc="upper left", ncol=3, fontsize=9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_router_confusion_matrix(cm_data: dict, out_path: Path) -> Path:
    """Plot annotated Adaptive Router confusion matrix heatmap with per-class and Macro F1."""
    labels: list[str] = list(cm_data.get("labels") or [])
    matrix = np.asarray(cm_data.get("matrix") or [[0]], dtype=int)
    per_class: dict = cm_data.get("per_class") or {}
    macro_f1 = float(cm_data.get("macro_f1", 0.0))
    acc = float(cm_data.get("accuracy", 0.0))

    fig, ax = plt.subplots(figsize=(8.0, 6.5), dpi=300)
    im = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    short_labels = [lbl.replace("_", "\n") for lbl in labels]
    y_labels = [
        f"{s}\n(F1={float(per_class.get(orig, {}).get('f1', 0.0)):.2f})"
        for s, orig in zip(short_labels, labels, strict=True)
    ]

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(short_labels, fontsize=9)
    ax.set_yticklabels(y_labels, fontsize=9)
    ax.set_xlabel("Predicted Strategy", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("Expected Strategy", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title(
        f"Adaptive Router Confusion Matrix (Acc={acc:.1%} | Macro-F1={macro_f1:.3f})",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )

    thresh = matrix.max() / 2.0 if matrix.size > 0 else 0.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = int(matrix[i, j])
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                color="white" if val > thresh else "#1F2937",
                fontsize=11,
                fontweight="bold" if i == j else "normal",
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def generate_all_plots(
    csv_path: Path,
    figures_dir: Path,
    by_category_csv: Path | None = None,
    router_cm_json: Path | None = None,
) -> list[Path]:
    saved: list[Path] = []
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        saved.append(plot_quality_bars(df, figures_dir / "ablation_quality_bars.png"))
        saved.append(plot_pareto_frontier(df, figures_dir / "pareto_correctness_vs_cost.png"))

    by_cat = by_category_csv or (csv_path.parent / "ablation_by_category.csv")
    if by_cat.exists():
        by_cat_df = pd.read_csv(by_cat)
        if not by_cat_df.empty:
            saved.append(plot_category_breakdown(by_cat_df, figures_dir / "category_breakdown.png"))

    cm_file = router_cm_json or (csv_path.parent / "router_confusion_matrix.json")
    if cm_file.exists():
        cm_data = json.loads(cm_file.read_text(encoding="utf-8"))
        if cm_data.get("labels"):
            saved.append(plot_router_confusion_matrix(cm_data, figures_dir / "router_confusion_matrix.png"))

    return saved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate all 300 DPI Ablation Study & Router figures.")
    parser.add_argument("--csv", type=Path, default=Path("results/ablation_results.csv"))
    parser.add_argument("--by-category", type=Path, default=Path("results/ablation_by_category.csv"))
    parser.add_argument("--router-cm", type=Path, default=Path("results/router_confusion_matrix.json"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    saved = generate_all_plots(
        csv_path=args.csv,
        figures_dir=args.figures_dir,
        by_category_csv=args.by_category,
        router_cm_json=args.router_cm,
    )
    print("Saved figures:")
    for p in saved:
        print(f" - {p}")


if __name__ == "__main__":
    main()
