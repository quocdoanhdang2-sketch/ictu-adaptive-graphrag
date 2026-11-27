"""Unit tests for all 6 Runtime Agent Skills and LangGraph bounded-retry routing (Phase 3)."""

from __future__ import annotations

from typing import Any

from src.agent_skills.academic_calculator_skill import (
    calculate_credit_debt_ratio,
    calculate_gpa,
    classify_drl,
    convert_4_to_10_approx,
    convert_10_to_4,
    evaluate_academic_warning_ictu,
    evaluate_scholarship_eligibility,
)
from src.agent_skills.claim_grounding_skill import ground_claims
from src.agent_skills.cross_reference_expander import expand_cross_references
from src.agent_skills.exact_clause_lookup_skill import (
    exact_clause_lookup,
    parse_clause_targets,
)
from src.agent_skills.hybrid_search_skill import (
    escape_lucene_query,
    reciprocal_rank_fusion,
)
from src.agent_skills.temporal_conflict_checker import check_temporal_conflicts
from src.agents.state import default_initial_state
from src.agents.workflow import (
    route_after_hypothesis,
    route_after_router,
    route_after_verifier,
)


class _MockNeo4j:
    """Minimal mock implementing execute_read_only for deterministic skill unit tests."""

    def __init__(self, responses: list[list[dict[str, Any]]]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def execute_read_only(self, cypher: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        self.calls.append((cypher, params or {}))
        return self._responses.pop(0) if self._responses else []


def test_hybrid_search_rrf_and_lucene_escape() -> None:
    escaped = escape_lucene_query("Quyết định 1117/QĐ-ĐHCNTT&TT (học bổng)?")
    assert r"\/" in escaped
    assert r"\&" in escaped
    assert r"\?" in escaped

    vec = [
        {"node_id": "K1", "content": "A", "retrieval_sources": ["vector"]},
        {"node_id": "K2", "content": "B", "retrieval_sources": ["vector"]},
    ]
    bm25 = [
        {"node_id": "K2", "content": "B", "retrieval_sources": ["bm25"]},
        {"node_id": "K3", "content": "C", "retrieval_sources": ["bm25"]},
    ]
    fused = reciprocal_rank_fusion([vec, bm25], k=60, top_n=3)
    # K2 appears in both lists (rank 2 + rank 1) so it must rank #1
    assert fused[0]["node_id"] == "K2"
    assert fused[0]["retrieval_sources"] == ["bm25", "vector"]
    assert len(fused) == 3


def test_exact_clause_lookup_parsing_and_query() -> None:
    targets = parse_clause_targets("Cho em hỏi Khoản 2 Điều 14 của Quyết định 1117/QĐ-ĐHCNTT&TT và Điều 8?")
    assert len(targets) == 2
    assert targets[0]["article_number"] == "14"
    assert targets[0]["clause_number"] == "2"
    assert targets[0]["decision_hint"] == "1117/QĐ-ĐHCNTT&TT"
    assert targets[1]["article_number"] == "8"
    assert targets[1]["clause_number"] is None

    mock_db = _MockNeo4j(
        [
            [{"node_id": "D14_K2", "content": "Nội dung K2 Đ14", "doc_id": "DOC1"}],
            [{"node_id": "D8_K1", "content": "Nội dung K1 Đ8", "doc_id": "DOC1"}],
        ]
    )
    rows = exact_clause_lookup(mock_db, "Khoản 2 Điều 14 và Điều 8")
    assert {r["node_id"] for r in rows} == {"D14_K2", "D8_K1"}


def test_cross_reference_expander() -> None:
    mock_db = _MockNeo4j(
        [
            [
                {
                    "node_id": "DOC1_D14_K2",
                    "content": "Điều kiện học bổng",
                    "breadcrumb": "[QĐ > Điều 14 > Khoản 2]",
                    "doc_id": "DOC1",
                    "relation_chain": ["THAM_CHIEU"],
                }
            ],
            [
                {
                    "source_node_id": "DOC1_D10_K1",
                    "source_breadcrumb": "[QĐ > Điều 10 > Khoản 1]",
                    "relation_path": ["CO_NGOAI_LE"],
                    "entity_labels": ["SemanticEntity", "NgoaiLe"],
                    "entity_id": "SEM_NL_1",
                    "entity_name": "Sinh viên diện chính sách đặc biệt",
                    "entity_description": "Được gia hạn thời gian học tập",
                }
            ],
        ]
    )
    res = expand_cross_references(mock_db, ["DOC1_D10_K1"], limit=10)
    assert len(res["expanded_chunks"]) == 1
    assert res["expanded_chunks"][0]["node_id"] == "DOC1_D14_K2"
    assert len(res["graph_context"]) == 1
    assert res["graph_context"][0]["entity_type"] == "NgoaiLe"


def test_temporal_conflict_checker() -> None:
    mock_db = _MockNeo4j(
        [
            [
                {
                    "node_id": "OLD_D5_K1",
                    "breadcrumb": "[QĐ 25/2006 > Điều 5 > Khoản 1]",
                    "doc_title": "QĐ 25/2006/QĐ-BGDĐT",
                    "doc_status": "amended",
                    "k_amends": [],
                    "d_amends": [],
                    "vb_amends": [{"action": "thay_the", "by": "QĐ 1117/QĐ-ĐHCNTT&TT"}],
                }
            ],
            [
                {"doc_id": "OLD", "title": "QĐ 25/2006/QĐ-BGDĐT", "so_hieu": "25/2006", "effective_date": "2006"},
                {"doc_id": "NEW", "title": "QĐ 1117/QĐ-ĐHCNTT&TT (2021)", "so_hieu": "1117", "effective_date": "2021"},
            ],
        ]
    )
    warnings = check_temporal_conflicts(
        mock_db,
        [
            {"node_id": "OLD_D5_K1", "doc_id": "OLD"},
            {"node_id": "NEW_D5_K1", "doc_id": "NEW"},
        ],
    )
    assert len(warnings) >= 2
    assert any("thay_the" in w for w in warnings)
    assert any("2006" in w and "2021" in w for w in warnings)


def test_academic_calculator_skill() -> None:
    assert convert_10_to_4(8.7)["letter_grade"] == "A"
    assert convert_10_to_4(8.7)["score_4"] == 4.0
    assert convert_10_to_4(3.5)["passed"] is False
    assert convert_4_to_10_approx(3.35)["rank"] == "Giỏi"

    gpa = calculate_gpa([{"credits": 3, "score_10": 8.6}, {"credits": 3, "score_10": 7.2}, {"credits": 2, "score_10": 3.0}])
    assert gpa["total_credits"] == 8
    assert gpa["failed_credits"] == 2
    assert gpa["gpa_4"] == 2.62

    debt = calculate_credit_debt_ratio(9, 16)
    assert debt["exceeds_50_percent"] is True

    assert classify_drl(85)["drl_rank"] == "Tốt"

    warn = evaluate_academic_warning_ictu(
        semester_gpa_4=0.90,
        cumulative_gpa_4=1.35,
        study_year=2,
        semester_failed_credits=9,
        semester_registered_credits=16,
    )
    assert warn["is_warned"] is True
    assert len(warn["triggered_reasons"]) == 3

    hb_ok = evaluate_scholarship_eligibility(semester_gpa_4=3.40, drl_score=82, registered_credits=16)
    assert hb_ok["eligible"] is True
    assert hb_ok["tier"] == "Giỏi"

    hb_fail = evaluate_scholarship_eligibility(semester_gpa_4=3.50, drl_score=85, has_failed_course=True)
    assert hb_fail["eligible"] is False


def test_claim_grounding_deterministic() -> None:
    evidence = [
        {
            "node_id": "ICTU_D15_K1",
            "breadcrumb": "[QĐ 1117 > Điều 15 > Khoản 1]",
            "content": "Sinh viên bị cảnh báo học tập khi điểm trung bình học kỳ dưới 0.80 đối với học kỳ đầu của khóa học.",
        }
    ]
    claims = [
        {
            "claim_id": "C1",
            "statement": "Sinh viên bị cảnh báo học tập khi điểm trung bình học kỳ đầu dưới 0.80.",
            "cited_node_ids": ["ICTU_D15_K1"],
        },
        {
            "claim_id": "C2",
            "statement": "Sinh viên được miễn học phí toàn phần khi tham gia câu lạc bộ bóng đá.",
            "cited_node_ids": [],
        },
    ]
    verifs, refinements, _ = ground_claims(claims, evidence, llm=None)
    assert verifs[0]["verdict"] == "SUPPORTED"
    assert verifs[1]["verdict"] == "MISSING_EVIDENCE"
    assert len(refinements) >= 1


def test_workflow_routing_and_retry_cap() -> None:
    s = default_initial_state("Xin chào", max_retries=99)
    # Hard cap max_retries <= 2 per architecture.md
    assert s["max_retries"] == 2

    s["strategy"] = "DIRECT"
    assert route_after_router(s) == "end"
    s["strategy"] = "HYBRID_SEARCH"
    assert route_after_router(s) == "retriever"

    s["ablation_mode"] = "adaptive_graph_no_verify"
    assert route_after_hypothesis(s) == "end"
    s["ablation_mode"] = "full_system"
    assert route_after_hypothesis(s) == "verifier"

    # Retry loop stops cleanly once final_answer is populated or retry_count > max_retries
    s["verification_passed"] = False
    s["final_answer"] = ""
    s["retry_count"] = 1
    assert route_after_verifier(s) == "retriever"
    s["retry_count"] = 3
    assert route_after_verifier(s) == "end"
