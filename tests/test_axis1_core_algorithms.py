"""Unit Tests for Axis 1 (Core Algorithm Upgrades) on feat/v3-five-axes-platform."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.agent_skills.symbolic_verifier_skill import verify_hypothesis_symbolically
from src.agent_skills.temporal_conflict_checker import (
    check_temporal_conflicts,
    filter_chunks_as_of_date,
)
from src.agents.local_router_trainer import (
    predict_local_strategy_detailed,
    train_local_router,
)
from src.agents.router_agent import RouterDecision, make_router_node
from src.agents.state import default_initial_state
from src.agents.verification_agent import make_verifier_node
from src.evaluation.dpo_exporter import export_dpo_dataset
from src.graph.community_graph import (
    build_and_save_communities,
    search_global_communities,
)
from src.ingestion.legal_chunker import LegalChunk


def test_confidence_cascaded_router_local_fast_and_llm_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds_path = tmp_path / "train.jsonl"
    samples = [
        ("Thang điểm chữ A B C D F quy định thế nào?", "HYBRID_SEARCH"),
        ("Mức học phí tín chỉ đại trà là bao nhiêu?", "HYBRID_SEARCH"),
        ("Định nghĩa văn bằng đại học thứ hai là gì?", "HYBRID_SEARCH"),
        ("Thời gian đào tạo chuẩn hệ đại học là mấy năm?", "HYBRID_SEARCH"),
        ("Theo Điều 14 tham chiếu sang Điều 15 có ngoại lệ gì?", "GRAPH_TRAVERSAL"),
        ("Quyết định 580 sửa đổi bổ sung thay thế văn bản nào?", "GRAPH_TRAVERSAL"),
        ("Ngoại lệ miễn giảm học phí theo quy định liên văn bản gồm ai?", "GRAPH_TRAVERSAL"),
        ("Khoản 2 Điều 16 dẫn chiếu đến điều khoản xử lý học vụ nào?", "GRAPH_TRAVERSAL"),
        ("Sinh viên năm 2 đạt GPA 0.75 trượt 9 tín chỉ có bị cảnh báo học tập không?", "DEEP_HYPOTHESIS"),
        ("Em đạt CPA 3.35 và điểm rèn luyện 85 có đủ điều kiện học bổng không?", "DEEP_HYPOTHESIS"),
        ("Sinh viên nợ 26 tín chỉ điểm F bị cảnh báo 2 kỳ liên tiếp có bị buộc thôi học không?", "DEEP_HYPOTHESIS"),
        ("Nếu em học kỳ 1 đạt GPA 0.70 trượt 8/14 tín chỉ thì xử lý học vụ thế nào?", "DEEP_HYPOTHESIS"),
    ]
    rows = [{"id": f"S{i}", "question": q, "expected_strategy": s} for i, (q, s) in enumerate(samples, start=1)]
    ds_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    model_path = tmp_path / "local_router.joblib"
    train_local_router(ds_path, model_out=model_path, benchmark_out=tmp_path / "bench.json", n_splits=3)

    detailed = predict_local_strategy_detailed(
        "Sinh viên năm 2 đạt GPA 0.75 trượt 9 tín chỉ có bị cảnh báo học tập không?",
        model_path=model_path,
    )
    assert detailed is not None
    assert 0.0 <= detailed["confidence"] <= 1.0
    assert detailed["latency_ms"] >= 0.0

    llm_calls = {"count": 0}

    class _SpyLLM:
        def generate_structured(self, *args: Any, **kwargs: Any) -> tuple[RouterDecision, dict[str, int], str]:
            llm_calls["count"] += 1
            return (
                RouterDecision(rewritten_query="rewritten", strategy="DEEP_HYPOTHESIS", reasoning="llm"),
                {"prompt_tokens": 20, "completion_tokens": 10},
                "spy_llm",
            )

        def generate_text(self, *args: Any, **kwargs: Any) -> tuple[str, dict[str, int], str]:
            return "hello", {"prompt_tokens": 5, "completion_tokens": 5}, "spy_llm"

    # Case 1: Low threshold -> local_fast without calling LLM
    monkeypatch.setenv("ROUTER_MODE", "hybrid")
    monkeypatch.setenv("ROUTER_CONFIDENCE_THRESHOLD", "0.30")
    monkeypatch.setenv("LOCAL_ROUTER_MODEL_PATH", str(model_path))
    router_node = make_router_node(llm=_SpyLLM())  # type: ignore[arg-type]
    out_fast = router_node(
        default_initial_state("Sinh viên năm 2 đạt GPA 0.75 trượt 9 tín chỉ có bị cảnh báo học tập không?")
    )
    assert out_fast["trace_logs"][-1]["router_source"] == "local_fast"
    assert out_fast["trace_logs"][-1]["router_confidence"] >= 0.30
    assert llm_calls["count"] == 0

    # Case 2: Very high threshold -> cascades to llm_fallback
    monkeypatch.setenv("ROUTER_CONFIDENCE_THRESHOLD", "0.9999")
    out_llm = router_node(
        default_initial_state("Sinh viên năm 2 đạt GPA 0.75 trượt 9 tín chỉ có bị cảnh báo học tập không?")
    )
    assert out_llm["trace_logs"][-1]["router_source"] == "llm_fallback"
    assert llm_calls["count"] == 1


def test_global_community_graphrag_build_and_search(tmp_path: Path) -> None:
    chunks_path = tmp_path / "chunks.jsonl"
    sample_chunks = [
        {
            "node_id": "QD488_D6_K1",
            "doc_id": "QD488",
            "doc_title": "Quy định học bổng khuyến khích học tập ICTU",
            "article_number": "6",
            "article_title": "Tiêu chuẩn xét học bổng khuyến khích học tập",
            "breadcrumb": "[QĐ 488 > Điều 6 > Khoản 1]",
            "content": "Sinh viên đăng ký tối thiểu 15 tín chỉ, không có điểm F, điểm trung bình loại Khá trở lên để xét học bổng.",
            "cross_references": [{"target_article": "8", "target_clause": "1"}],
        },
        {
            "node_id": "QD488_D8_K1",
            "doc_id": "QD488",
            "doc_title": "Quy định học bổng khuyến khích học tập ICTU",
            "article_number": "8",
            "article_title": "Xếp loại học bổng khuyến khích học tập",
            "breadcrumb": "[QĐ 488 > Điều 8 > Khoản 1]",
            "content": "Học bổng loại Xuất sắc yêu cầu GPA >= 3.60 và điểm rèn luyện Xuất sắc.",
            "cross_references": [],
        },
        {
            "node_id": "QD580_D13_K1",
            "doc_id": "QD580",
            "doc_title": "Quy định đào tạo tín chỉ ICTU",
            "article_number": "13",
            "article_title": "Cảnh báo học tập và buộc thôi học",
            "breadcrumb": "[QĐ 580 > Điều 13 > Khoản 1]",
            "content": "Sinh viên nợ quá 24 tín chỉ hoặc trượt quá 50% tín chỉ học kỳ bị cảnh báo học tập.",
            "cross_references": [],
        },
    ]
    chunks_path.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in sample_chunks) + "\n", encoding="utf-8")

    comm_path = tmp_path / "communities.json"
    comms = build_and_save_communities(chunks_path=chunks_path, out_path=comm_path, max_communities=10)
    assert len(comms) >= 1
    assert comm_path.exists()

    hits = search_global_communities(
        "Tổng hợp toàn bộ chính sách học bổng khuyến khích học tập",
        top_k=2,
        communities_path=comm_path,
    )
    assert len(hits) >= 1
    assert "học bổng" in (hits[0]["topic"] + " " + hits[0]["summary"]).lower()


def test_neuro_symbolic_verifier_catches_contradictions_and_integrates_verifier() -> None:
    # Contradiction 1: Draft claims eligible for scholarship, but ĐRL = 58 < 65
    v_sch = verify_hypothesis_symbolically(
        query="Em đạt GPA 3.50, ĐRL 58, đăng ký 16 tín chỉ thì có đủ điều kiện học bổng không?",
        hypothesis_answer="Với GPA 3.50, bạn hoàn toàn đủ điều kiện nhận học bổng loại Giỏi.",
    )
    assert v_sch.consistent is False
    assert any("QĐ 488" in r for r in v_sch.violated_rules)

    # Contradiction 2: Draft claims NOT warned, but GPA=0.70 and failed 10/16 credits (>50%)
    v_warn = verify_hypothesis_symbolically(
        query="Sinh viên năm 2 đăng ký 16 tín chỉ, trượt 10 tín chỉ, GPA 0.70 có bị cảnh báo học tập không?",
        hypothesis_answer="Bạn không bị cảnh báo học tập trong học kỳ này.",
    )
    assert v_warn.consistent is False
    assert any("QĐ 580" in r for r in v_warn.violated_rules)

    # Integration inside Verification Agent: triggers CONTRADICTED & RETRY
    class _StubLLM:
        def generate_structured(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("Force deterministic grounding + symbolic verifier")

        def generate_text(self, *args: Any, **kwargs: Any) -> tuple[str, dict[str, int], str]:
            return "Synthesized", {"prompt_tokens": 10, "completion_tokens": 10}, "stub"

    verifier = make_verifier_node(llm=_StubLLM())  # type: ignore[arg-type]
    st = default_initial_state("Em đạt GPA 3.50, ĐRL 58, đăng ký 16 tín chỉ có đủ điều kiện học bổng không?")
    st["retrieved_chunks"] = [
        {"node_id": "QD488_D6_K1", "breadcrumb": "[QĐ 488 > Điều 6 > Khoản 1]", "content": "ĐRL đạt từ Khá (>=65) trở lên."}
    ]
    st["hypothesis_answer"] = "Bạn đủ điều kiện nhận học bổng loại Giỏi."
    st["initial_hypothesis_answer"] = st["hypothesis_answer"]
    st["claims"] = []
    out = verifier(st)
    assert out["verification_passed"] is False
    assert out["retry_count"] == 1
    assert any(v["claim_id"].startswith("SYM_") and v["verdict"] == "CONTRADICTED" for v in out["verifications"])


def test_bitemporal_clause_validity_and_point_in_time_query() -> None:
    chunk_model = LegalChunk(
        node_id="QD488_D6_K1",
        doc_id="QD488",
        doc_title="QĐ 488",
        article_number="6",
        article_title="Tiêu chuẩn",
        clause_number="1",
        breadcrumb="[QĐ 488 > Điều 6 > Khoản 1]",
        content="Tối thiểu 15 tín chỉ",
        valid_from="2026-03-23",
    )
    assert chunk_model.valid_to is None
    assert chunk_model.tx_time

    chunks = [
        {"node_id": "OLD_D1_K1", "doc_id": "QD51", "breadcrumb": "[QĐ 51 (2021)]", "valid_from": "2021-01-20", "valid_to": "2024-04-10"},
        {"node_id": "NEW_D1_K1", "doc_id": "QD488", "breadcrumb": "[QĐ 488 (2026)]", "valid_from": "2026-03-23", "valid_to": None},
    ]
    valid_2022, warns_2022 = filter_chunks_as_of_date(chunks, as_of_date="2022-09-01")
    assert [c["node_id"] for c in valid_2022] == ["OLD_D1_K1"]
    assert len(warns_2022) == 1 and "chưa có hiệu lực" in warns_2022[0]

    class _FakeNeo4j:
        def execute_read_only(self, query: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
            return []

    bt_warns = check_temporal_conflicts(_FakeNeo4j(), chunks, as_of_date="2026-05-01")  # type: ignore[arg-type]
    assert any("đã hết hiệu lực" in w for w in bt_warns)


def test_dpo_exporter_harvests_verified_revisions(tmp_path: Path) -> None:
    ckpt = tmp_path / "full_system.jsonl"
    records = [
        {
            "id": "Q1",
            "category": "multi_condition_calc",
            "question": "GPA 3.50, ĐRL 58 có nhận học bổng không?",
            "user_profile": {"cohort": "K23"},
            "contexts": ["QĐ 488 Điều 6: ĐRL phải đạt từ loại Khá (>=65)."],
            "initial_hypothesis_answer": "Bạn đủ điều kiện nhận học bổng loại Giỏi.",
            "final_answer": "Bạn KHÔNG đủ điều kiện nhận học bổng vì ĐRL 58 < 65 theo QĐ 488.",
            "conclusion_revised": True,
            "verification_passed": True,
            "retry_count": 1,
            "confidence_score": 1.0,
        },
        {
            "id": "Q2",
            "category": "simple_lookup",
            "question": "Điểm F là gì?",
            "initial_hypothesis_answer": "Điểm F là không đạt.",
            "final_answer": "Điểm F là không đạt.",
            "conclusion_revised": False,
            "verification_passed": True,
        },
        {
            "id": "Q3",
            "category": "exception_temporal",
            "question": "Câu chưa verified",
            "initial_hypothesis_answer": "Nháp cũ",
            "final_answer": "Honest Fallback",
            "conclusion_revised": True,
            "verification_passed": False,
        },
    ]
    ckpt.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")

    out_path = tmp_path / "ictu_dpo_pairs.jsonl"
    summary = export_dpo_dataset(checkpoint_path=ckpt, output_path=out_path)
    assert summary["source_records"] == 3
    assert summary["exported_pairs"] == 1

    exported = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(exported) == 1
    assert exported[0]["metadata"]["id"] == "Q1"
    assert "KHÔNG đủ điều kiện" in exported[0]["chosen"]
    assert "đủ điều kiện nhận học bổng loại Giỏi" in exported[0]["rejected"]
    assert "Câu hỏi:" in exported[0]["prompt"]
