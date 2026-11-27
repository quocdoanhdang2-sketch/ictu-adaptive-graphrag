"""Unit tests for Experimental Chapter analytics & plots (by-category, Router CM, Case Studies, PNG rendering)."""

from __future__ import annotations

import json
from pathlib import Path

from src.evaluation.extract_case_studies import extract_case_studies
from src.evaluation.plot_results import (
    plot_category_breakdown,
    plot_router_confusion_matrix,
)
from src.evaluation.run_ablation import (
    compute_ablation_by_category,
    compute_router_confusion_matrix,
)


def _mock_mode_records() -> dict[str, list[dict]]:
    cats = [
        ("Q1", "simple_lookup", "HYBRID_SEARCH", "HYBRID_SEARCH", 0),
        ("Q2", "cross_reference", "GRAPH_TRAVERSAL", "GRAPH_TRAVERSAL", 1),
        ("Q3", "multi_condition_calc", "DEEP_HYPOTHESIS", "DEEP_HYPOTHESIS", 1),
        ("Q4", "exception_temporal", "GRAPH_TRAVERSAL", "GRAPH_TRAVERSAL", 0),
        ("Q5", "multi_turn_context", "GRAPH_TRAVERSAL", "HYBRID_SEARCH", 0),
    ]
    full_recs, no_ver_recs, static_recs, naive_recs = [], [], [], []
    for qid, cat, exp, pred, retries in cats:
        full_recs.append(
            {
                "id": qid,
                "category": cat,
                "expected_strategy": exp,
                "strategy": pred,
                "retry_count": retries,
                "confidence_score": 0.95,
                "faithfulness": 0.94,
                "answer_correctness": 0.92,
                "context_precision": 0.90,
                "context_recall": 0.89,
                "latency_sec": 3.2,
                "total_tokens": 9000,
                "question": f"Câu hỏi mẫu nhóm {cat}",
                "ground_truth": f"Đáp án chuẩn {cat}",
                "answer": f"Câu trả lời đầy đủ có trích dẫn từ Full System ({cat})",
                "user_profile": {"program_type": "cơ chế đặc thù"} if cat == "multi_turn_context" else {},
            }
        )
        no_ver_recs.append(
            {
                "id": qid,
                "category": cat,
                "expected_strategy": exp,
                "strategy": pred,
                "retry_count": 0,
                "faithfulness": 0.72,
                "answer_correctness": 0.70,
                "context_precision": 0.82,
                "context_recall": 0.80,
                "latency_sec": 2.0,
                "total_tokens": 5500,
                "answer": f"Câu trả lời chưa kiểm chứng ({cat})",
            }
        )
        static_recs.append(
            {
                "id": qid,
                "category": cat,
                "faithfulness": 0.78,
                "answer_correctness": 0.75,
                "context_precision": 0.76,
                "context_recall": 0.79,
                "latency_sec": 2.6,
                "total_tokens": 7000,
            }
        )
        naive_recs.append(
            {
                "id": qid,
                "category": cat,
                "faithfulness": 0.58,
                "answer_correctness": 0.55,
                "context_precision": 0.60,
                "context_recall": 0.54,
                "latency_sec": 1.1,
                "total_tokens": 3000,
                "answer": f"Câu trả lời thiếu ngữ cảnh từ Naive RAG ({cat})",
            }
        )

    return {
        "naive_rag": naive_recs,
        "static_graph": static_recs,
        "adaptive_graph_no_verify": no_ver_recs,
        "full_system": full_recs,
    }


def test_ablation_by_category_and_plot(tmp_path: Path) -> None:
    records_by_mode = _mock_mode_records()
    by_cat_df = compute_ablation_by_category(records_by_mode)
    # 4 modes * 5 categories = 20 rows
    assert len(by_cat_df) == 20
    assert set(by_cat_df["category"]) == {
        "simple_lookup",
        "cross_reference",
        "multi_condition_calc",
        "exception_temporal",
        "multi_turn_context",
    }

    out_png = plot_category_breakdown(by_cat_df, tmp_path / "category_breakdown.png")
    assert out_png.exists()
    assert out_png.stat().st_size > 5000


def test_router_confusion_matrix_and_heatmap_plot(tmp_path: Path) -> None:
    records = _mock_mode_records()["full_system"]
    cm = compute_router_confusion_matrix(records)
    # 4 out of 5 predicted strategies match expected_strategy
    assert cm["total_labeled"] == 5
    assert cm["accuracy"] == 0.8
    assert cm["macro_f1"] > 0.7
    assert len(cm["matrix"]) == 4

    out_png = plot_router_confusion_matrix(cm, tmp_path / "router_confusion_matrix.png")
    assert out_png.exists()
    assert out_png.stat().st_size > 5000


def test_extract_case_studies_selects_all_3_archetypes(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    records_by_mode = _mock_mode_records()
    for mode, recs in records_by_mode.items():
        (ckpt_dir / f"{mode}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n",
            encoding="utf-8",
        )

    out_md = tmp_path / "case_studies.md"
    cases = extract_case_studies(checkpoints_dir=ckpt_dir, output_path=out_md)

    assert cases["case_1_self_correction"] is not None
    assert cases["case_1_self_correction"]["id"] in {"Q2", "Q3"}
    assert cases["case_2_multi_turn_context"] is not None
    assert cases["case_2_multi_turn_context"]["id"] == "Q5"
    assert cases["case_3_temporal_exception"] is not None
    assert cases["case_3_temporal_exception"]["id"] == "Q4"

    md_text = out_md.read_text(encoding="utf-8")
    assert "Case Study 1" in md_text
    assert "Case Study 2" in md_text
    assert "Case Study 3" in md_text
