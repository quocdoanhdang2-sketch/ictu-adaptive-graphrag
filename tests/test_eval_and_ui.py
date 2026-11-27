"""Unit tests for Evaluation upgrades (5 categories, Wilcoxon, Error Analysis) and UI helpers."""

from __future__ import annotations

from pathlib import Path

from src.agents.state import default_initial_state
from src.app.ui_chainlit import build_mermaid_subgraph, format_confidence_badge
from src.evaluation.generate_eval_seed import CATEGORIES
from src.evaluation.run_ablation import (
    compute_router_accuracy,
    compute_self_correction_rate,
    export_error_analysis,
    run_wilcoxon_comparison,
)


def test_eval_seed_includes_multi_turn_context() -> None:
    assert "multi_turn_context" in CATEGORIES
    assert len(CATEGORIES) == 5


def test_router_accuracy_and_self_correction_rate() -> None:
    full_records = [
        {
            "id": "Q1",
            "strategy": "HYBRID_SEARCH",
            "expected_strategy": "HYBRID_SEARCH",
            "retry_count": 0,
            "faithfulness": 0.90,
            "answer_correctness": 0.85,
        },
        {
            "id": "Q2",
            "strategy": "GRAPH_TRAVERSAL",
            "expected_strategy": "GRAPH_TRAVERSAL",
            "retry_count": 1,
            "faithfulness": 0.95,
            "answer_correctness": 0.90,
            "conclusion_revised": True,
            "verification_passed": True,
        },
        {
            "id": "Q3",
            "strategy": "HYBRID_SEARCH",
            "expected_strategy": "DEEP_HYPOTHESIS",
            "retry_count": 0,
            "faithfulness": 0.50,
            "answer_correctness": 0.40,
        },
    ]
    no_verify_map = {
        "Q2": {"id": "Q2", "faithfulness": 0.65, "answer_correctness": 0.60},
    }
    assert compute_router_accuracy(full_records) == round(2 / 3, 4)
    assert compute_self_correction_rate(full_records, no_verify_map=no_verify_map) == round(1 / 3, 4)


def test_wilcoxon_and_error_analysis(tmp_path: Path) -> None:
    ours = [0.92, 0.88, 0.95, 0.91, 0.89, 0.94, 0.90]
    baseline = [0.65, 0.60, 0.72, 0.68, 0.61, 0.70, 0.64]
    res = run_wilcoxon_comparison(ours, baseline)
    assert res["p_value"] is not None
    assert res["significant_0_05"] is True

    records = [
        {
            "id": f"Q{i}",
            "category": "multi_turn_context",
            "strategy": "HYBRID_SEARCH",
            "expected_strategy": "GRAPH_TRAVERSAL",
            "retry_count": 2,
            "verification_passed": False,
            "confidence_score": 0.25,
            "faithfulness": 0.3 + i * 0.05,
            "answer_correctness": 0.2 + i * 0.05,
            "question": f"Câu hỏi lỗi số {i}",
            "ground_truth": "Đáp án chuẩn",
            "answer": "Đáp án hệ thống",
            "contexts": [],
        }
        for i in range(1, 13)
    ]
    out_md = export_error_analysis(records, tmp_path / "error_analysis.md", top_n=10)
    text = out_md.read_text(encoding="utf-8")
    assert "Top 10" in text
    assert "`Q1`" in text
    assert "`Q10`" in text
    assert "`Q12`" not in text


def test_ui_mermaid_subgraph_and_confidence_badge() -> None:
    state = default_initial_state("Test")
    state["retrieved_chunks"] = [
        {
            "node_id": "DOC1_D15_K1",
            "decision_number": "1117/QĐ-ĐHCNTT&TT",
            "article_number": "15",
            "clause_number": "1",
        },
        {
            "node_id": "DOC1_D7_K3",
            "decision_number": "1117/QĐ-ĐHCNTT&TT",
            "article_number": "7",
            "clause_number": "3",
            "source_seed_id": "DOC1_D15_K1",
        },
    ]
    state["graph_context"] = [
        {
            "source_node_id": "DOC1_D15_K1",
            "relation_path": "CO_NGOAI_LE",
            "entity_type": "NgoaiLe",
            "entity_name": "Sinh viên diện chính sách",
        }
    ]
    mermaid = build_mermaid_subgraph(state)
    assert "flowchart LR" in mermaid
    assert "-->|THAM_CHIEU|" in mermaid
    assert "-->|CO_NGOAI_LE|" in mermaid

    badge = format_confidence_badge(0.92, retry_count=1, max_retries=2, conclusion_revised=True)
    assert "92%" in badge
    assert "1/2" in badge
    assert "Đã hiệu chỉnh kết luận" in badge
