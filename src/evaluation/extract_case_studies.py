"""Automatic Case Study Extractor from Ablation Checkpoints (Experimental Chapter).

Reads ``results/checkpoints/*.jsonl`` and automatically extracts 3 representative
Case Studies into ``results/case_studies.md``:
1. **Case 1 (Self-Correction)**: Question where ``full_system`` triggered retry
   (``retry_count > 0``) and outperformed both ``adaptive_graph_no_verify`` and ``naive_rag``.
2. **Case 2 (Multi-turn Context)**: Multi-turn / user-profile question where
   ``naive_rag`` failed while ``full_system`` answered accurately.
3. **Case 3 (Temporal / Exception)**: Temporal conflict or exception question
   where graph traversal captured the exception / superseding regulation.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

_TOKEN_RE = re.compile(r"[0-9a-zA-ZÀ-ỹ]+", re.UNICODE)
_CITE_RE = re.compile(r"\[[^\]]{3,160}\]")


def _load_ckpt_map(ckpt_path: Path) -> dict[str, dict[str, Any]]:
    data: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                data[rec["id"]] = rec
    return data


def _offline_proxy_score(rec: dict[str, Any]) -> float:
    """Deterministic lexical-overlap + verification proxy used when RAGAS scores are absent."""
    ans = str(rec.get("answer", ""))
    gt = str(rec.get("ground_truth", ""))
    ans_toks = {t.lower() for t in _TOKEN_RE.findall(ans) if len(t) >= 2}
    gt_toks = {t.lower() for t in _TOKEN_RE.findall(gt) if len(t) >= 2}
    recall = (len(ans_toks & gt_toks) / len(gt_toks)) if gt_toks else 0.0
    cite_bonus = 0.1 if _CITE_RE.search(ans) else 0.0
    ver_bonus = 0.1 if rec.get("verification_passed") else 0.0
    conf_bonus = 0.05 * float(rec.get("confidence_score", 0.0))
    return round(recall + cite_bonus + ver_bonus + conf_bonus, 4)


def _quality_score(rec: dict[str, Any] | None) -> float:
    if not rec:
        return 0.0
    ragas = (float(rec.get("answer_correctness", 0.0)) + float(rec.get("faithfulness", 0.0))) / 2.0
    if ragas > 0.0 or rec.get("ragas_scored"):
        return ragas
    return _offline_proxy_score(rec)


def select_case_studies(checkpoints_dir: Path) -> dict[str, dict[str, Any] | None]:
    """Select the top representative item for each of the 3 Case Study archetypes."""
    full_map = _load_ckpt_map(checkpoints_dir / "full_system.jsonl")
    no_ver_map = _load_ckpt_map(checkpoints_dir / "adaptive_graph_no_verify.jsonl")
    naive_map = _load_ckpt_map(checkpoints_dir / "naive_rag.jsonl")

    used_ids: set[str] = set()

    def bundle(qid: str) -> dict[str, Any]:
        return {
            "id": qid,
            "full_system": full_map[qid],
            "adaptive_graph_no_verify": no_ver_map.get(qid),
            "naive_rag": naive_map.get(qid),
        }

    # Case 1: Self-Correction (retry_count > 0 AND full_system beats both no_verify & naive_rag)
    case1_candidates: list[tuple[float, str]] = []
    for qid, rec in full_map.items():
        if int(rec.get("retry_count", 0)) <= 0:
            continue
        f_score = _quality_score(rec)
        nv_score = _quality_score(no_ver_map.get(qid))
        nr_score = _quality_score(naive_map.get(qid))
        if f_score > nv_score and f_score > nr_score:
            margin = (f_score - nv_score) + (f_score - nr_score)
            case1_candidates.append((margin, qid))
    case1_candidates.sort(reverse=True)
    case1 = bundle(case1_candidates[0][1]) if case1_candidates else None
    if case1:
        used_ids.add(case1["id"])

    # Case 2: Multi-turn Context (multi_turn_context where full_system beats naive_rag)
    case2_candidates: list[tuple[float, str]] = []
    for qid, rec in full_map.items():
        if qid in used_ids:
            continue
        is_mt = rec.get("category") == "multi_turn_context" or bool(rec.get("chat_history")) or bool(rec.get("user_profile"))
        if not is_mt:
            continue
        f_score = _quality_score(rec)
        nr_score = _quality_score(naive_map.get(qid))
        if f_score > nr_score:
            case2_candidates.append((f_score - nr_score, qid))
    case2_candidates.sort(reverse=True)
    case2 = bundle(case2_candidates[0][1]) if case2_candidates else None
    if case2:
        used_ids.add(case2["id"])

    # Case 3: Temporal / Exception (exception_temporal or cross_reference where full_system beats naive_rag)
    case3_candidates: list[tuple[float, str]] = []
    for qid, rec in full_map.items():
        if qid in used_ids:
            continue
        if rec.get("category") not in ("exception_temporal", "cross_reference"):
            continue
        f_score = _quality_score(rec)
        nr_score = _quality_score(naive_map.get(qid))
        if f_score > nr_score:
            bonus = 0.2 if rec.get("category") == "exception_temporal" else 0.0
            case3_candidates.append((f_score - nr_score + bonus, qid))
    case3_candidates.sort(reverse=True)
    case3 = bundle(case3_candidates[0][1]) if case3_candidates else None

    return {
        "case_1_self_correction": case1,
        "case_2_multi_turn_context": case2,
        "case_3_temporal_exception": case3,
    }


def render_case_studies_markdown(cases: dict[str, dict[str, Any] | None]) -> str:
    """Format the 3 selected Case Studies into a publication-ready Markdown document."""
    titles = {
        "case_1_self_correction": "Case Study 1: Tự kiểm chứng & Sửa sai (Self-Correction via Retry Loop)",
        "case_2_multi_turn_context": "Case Study 2: Hội thoại Đa lượt & Hồ sơ Người dùng (Multi-turn Context)",
        "case_3_temporal_exception": "Case Study 3: Ngoại lệ & Hiệu lực Văn bản (Temporal / Exception Graph Traversal)",
    }

    lines = [
        "# Phân Tích Tình Huống Tiêu Biểu (Qualitative Case Studies)",
        "",
        "Tài liệu được trích xuất tự động từ `results/checkpoints/` nhằm minh họa định tính ưu thế của **Full Multi-Agent Adaptive GraphRAG** so với `Naive RAG` và `Adaptive GraphRAG (No Verifier)`.",
        "",
    ]

    for key, heading in titles.items():
        lines.extend(["---", "", f"## {heading}", ""])
        item = cases.get(key)
        if not item:
            lines.extend(["*(Chưa tìm thấy mẫu thỏa điều kiện trong checkpoint hiện tại.)*", ""])
            continue

        full = item["full_system"]
        no_ver = item.get("adaptive_graph_no_verify")
        naive = item.get("naive_rag")

        lines.extend(
            [
                f"- **Mã câu hỏi:** `{item['id']}` | **Nhóm:** `{full.get('category', '')}`",
                f"- **Câu hỏi:** {full.get('question', '')}",
                f"- **Ground Truth:** {full.get('ground_truth', '')}",
                f"- **Chiến lược Router:** `{full.get('strategy', '')}` | **Retry:** `{full.get('retry_count', 0)}/2` | **Confidence:** `{full.get('confidence_score', 0.0):.2f}`",
                "",
                "### So sánh định lượng",
                "| Cấu hình | Faithfulness | Answer Correctness | Latency (s) |",
                "|---|---:|---:|---:|",
            ]
        )
        for label, rec in [
            ("Naive RAG", naive),
            ("Adaptive GraphRAG (No Verifier)", no_ver),
            ("**Full System (Ours)**", full),
        ]:
            if rec:
                lines.append(
                    f"| {label} | {float(rec.get('faithfulness', 0.0)):.3f} | "
                    f"{float(rec.get('answer_correctness', 0.0)):.3f} | "
                    f"{float(rec.get('latency_sec', 0.0)):.2f} |"
                )

        lines.extend(["", "### So sánh câu trả lời"])
        if naive:
            lines.append(f"- **Naive RAG:** {str(naive.get('answer', ''))[:500]}")
        if no_ver:
            lines.append(f"- **No Verifier:** {str(no_ver.get('answer', ''))[:500]}")
        lines.append(f"- **Full System (Ours):** {str(full.get('answer', ''))[:700]}")
        lines.append("")

    return "\n".join(lines)


def extract_case_studies(
    checkpoints_dir: Path = Path("results/checkpoints"),
    output_path: Path = Path("results/case_studies.md"),
) -> dict[str, dict[str, Any] | None]:
    cases = select_case_studies(checkpoints_dir)
    md = render_case_studies_markdown(cases)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(md, encoding="utf-8")
    return cases


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract 3 representative Case Studies from ablation checkpoints.")
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("results/checkpoints"))
    parser.add_argument("--output", type=Path, default=Path("results/case_studies.md"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cases = extract_case_studies(checkpoints_dir=args.checkpoints_dir, output_path=args.output)
    found = sum(1 for v in cases.values() if v is not None)
    print(f"Extracted {found}/3 case studies -> {args.output.as_posix()}")


if __name__ == "__main__":
    main()
