"""Auto-sync Knowledge Graph & Ablation Study results into README.md.

Reads ``results/kg_stats.json``, ``results/ablation_results.csv``, and
``results/wilcoxon_tests.json`` and replaces the section between
``<!-- RESULTS_START -->`` and ``<!-- RESULTS_END -->`` in ``README.md``.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

START_MARKER = "<!-- RESULTS_START -->"
END_MARKER = "<!-- RESULTS_END -->"

MODE_LABELS: dict[str, str] = {
    "naive_rag": "`naive_rag` (Vector Only)",
    "static_graph": "`static_graph` (Static GraphRAG)",
    "adaptive_only": "`adaptive_only` (No Graph)",
    "adaptive_graph_no_verify": "`adaptive_graph_no_verify`",
    "full_system": "**`full_system` (Ours)**",
}


def build_results_markdown(
    kg_stats_path: Path = Path("results/kg_stats.json"),
    ablation_csv_path: Path = Path("results/ablation_results.csv"),
    wilcoxon_json_path: Path = Path("results/wilcoxon_tests.json"),
) -> str:
    """Render up-to-date Markdown tables from available results artifacts."""
    lines: list[str] = []

    if kg_stats_path.exists():
        kg: dict[str, Any] = json.loads(kg_stats_path.read_text(encoding="utf-8"))
        summary = kg.get("summary") or {}
        struct = kg.get("structural_nodes") or {}
        sem = kg.get("semantic_nodes") or {}
        edges = kg.get("edges_by_type") or {}
        lines.extend(
            [
                "### Quy mô Đồ thị Tri thức ICTU (Neo4j 5.26)",
                "",
                (
                    f"- **Tổng nút:** `{summary.get('total_nodes', 0)}` "
                    f"(`VanBan`: {struct.get('VanBan', 0)}, `Chuong`: {struct.get('Chuong', 0)}, "
                    f"`Dieu`: {struct.get('Dieu', 0)}, `Khoan`: {struct.get('Khoan', 0)}, "
                    f"`SemanticEntity`: {summary.get('semantic_entity_total', 0)} — "
                    f"`DoiTuong`: {sem.get('DoiTuong', 0)}, `DieuKien`: {sem.get('DieuKien', 0)}, "
                    f"`QuyenLoi_NghiaVu`: {sem.get('QuyenLoi_NghiaVu', 0)}, `CheTai`: {sem.get('CheTai', 0)}, "
                    f"`NgoaiLe`: {sem.get('NgoaiLe', 0)})"
                ),
                (
                    f"- **Tổng cạnh:** `{summary.get('total_edges', 0)}` "
                    f"(`CHUA`: {edges.get('CHUA', 0)}, `THAM_CHIEU`: {edges.get('THAM_CHIEU', 0)}, "
                    f"`SUA_DOI_BO_SUNG`: {edges.get('SUA_DOI_BO_SUNG', 0)}, `AP_DUNG_CHO`: {edges.get('AP_DUNG_CHO', 0)}, "
                    f"`YEU_CAU_DIEU_KIEN`: {edges.get('YEU_CAU_DIEU_KIEN', 0)}, "
                    f"`DAN_DEN_KET_QUA`: {edges.get('DAN_DEN_KET_QUA', 0)}, `CO_NGOAI_LE`: {edges.get('CO_NGOAI_LE', 0)})"
                ),
                "",
            ]
        )

    lines.extend(
        [
            "### Bảng Kết Quả Ablation Study (Judge: OpenAI `gpt-4o-mini`)",
            "",
            "| Cấu hình (`ablation_mode`) | Faithfulness | Answer Correctness | Context Precision | Context Recall | Avg. Latency (s) | Avg. Tokens |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )

    if ablation_csv_path.exists():
        df = pd.read_csv(ablation_csv_path)
        for _, row in df.iterrows():
            mode = str(row["mode"])
            label = MODE_LABELS.get(mode, f"`{mode}`")
            lines.append(
                f"| {label} | {float(row['faithfulness']):.3f} | "
                f"{float(row['answer_correctness']):.3f} | "
                f"{float(row['context_precision']):.3f} | "
                f"{float(row['context_recall']):.3f} | "
                f"{float(row['avg_latency_sec']):.2f} | "
                f"{round(float(row['avg_tokens'])):,} |"
            )
    else:
        for mode, label in MODE_LABELS.items():
            lines.append(
                f"| {label} | *(pending)* | *(pending)* | *(pending)* | *(pending)* | *(pending)* | *(pending)* |"
            )

    if wilcoxon_json_path.exists():
        w_data: dict[str, Any] = json.loads(wilcoxon_json_path.read_text(encoding="utf-8"))
        if w_data:
            lines.extend(
                [
                    "",
                    "### Kiểm định ý nghĩa thống kê (Wilcoxon Signed-Rank Test)",
                    "",
                    "| So sánh | Chỉ số | Statistic | p-value | Mean Diff | Ý nghĩa (p < 0.05) |",
                    "|---|---|---:|---:|---:|---|",
                ]
            )
            for comp_name, metrics in w_data.items():
                for m_name, res in metrics.items():
                    sig = "Có (p < 0.05)" if res.get("significant_0_05") else "Chưa đủ bằng chứng"
                    lines.append(
                        f"| `{comp_name}` | `{m_name}` | {res.get('statistic')} | "
                        f"{res.get('p_value')} | {res.get('mean_diff', '-')} | {sig} |"
                    )

    return "\n".join(lines)


def sync_readme(
    readme_path: Path = Path("README.md"),
    kg_stats_path: Path = Path("results/kg_stats.json"),
    ablation_csv_path: Path = Path("results/ablation_results.csv"),
    wilcoxon_json_path: Path = Path("results/wilcoxon_tests.json"),
) -> str:
    """Replace content between RESULTS_START and RESULTS_END in README.md."""
    content = readme_path.read_text(encoding="utf-8")
    if START_MARKER not in content or END_MARKER not in content:
        raise ValueError(f"Markers {START_MARKER} / {END_MARKER} not found in {readme_path}")

    new_block = build_results_markdown(
        kg_stats_path=kg_stats_path,
        ablation_csv_path=ablation_csv_path,
        wilcoxon_json_path=wilcoxon_json_path,
    )
    pattern = re.compile(
        rf"{re.escape(START_MARKER)}.*?{re.escape(END_MARKER)}",
        re.DOTALL,
    )
    updated = pattern.sub(f"{START_MARKER}\n{new_block}\n{END_MARKER}", content, count=1)
    readme_path.write_text(updated, encoding="utf-8")
    return updated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sync results/ metrics into README.md.")
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    parser.add_argument("--kg-stats", type=Path, default=Path("results/kg_stats.json"))
    parser.add_argument("--ablation-csv", type=Path, default=Path("results/ablation_results.csv"))
    parser.add_argument("--wilcoxon-json", type=Path, default=Path("results/wilcoxon_tests.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sync_readme(
        readme_path=args.readme,
        kg_stats_path=args.kg_stats,
        ablation_csv_path=args.ablation_csv,
        wilcoxon_json_path=args.wilcoxon_json,
    )
    print(f"Synced results into {args.readme.as_posix()} successfully.")


if __name__ == "__main__":
    main()
