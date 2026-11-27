"""Unit tests for Context-Aware User Profile, Reranking Skill, and Counter-Hypothesis Verification."""

from __future__ import annotations

from typing import Any

from src.agent_skills.claim_grounding_skill import BatchGroundingOutput
from src.agent_skills.rerank_skill import (
    ListwiseRerankOutput,
    ScoredCandidate,
    rerank_chunks,
)
from src.agents.hypothesis_agent import HypothesisOutput, make_hypothesis_node
from src.agents.router_agent import make_router_node
from src.agents.state import ClaimItem, ClaimVerification, default_initial_state
from src.agents.verification_agent import make_verifier_node


class _StubLLM:
    """Deterministic stub LLM avoiding external network calls in unit tests."""

    def __init__(
        self,
        structured_response: Any = None,
        text_response: str = "Câu trả lời tổng hợp cuối cùng.",
        fail_structured: bool = False,
    ) -> None:
        self._structured = structured_response
        self._text = text_response
        self._fail_structured = fail_structured
        self.last_user_prompt = ""

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: Any,
        temperature: float = 0.0,
    ) -> tuple[Any, dict[str, int], str]:
        self.last_user_prompt = user_prompt
        if self._fail_structured:
            raise RuntimeError("Simulated LLM failure")
        return self._structured, {"prompt_tokens": 100, "completion_tokens": 40}, "stub-model"

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> tuple[str, dict[str, int], str]:
        self.last_user_prompt = user_prompt
        return self._text, {"prompt_tokens": 120, "completion_tokens": 50}, "stub-model"


def test_agent_state_new_fields() -> None:
    profile = {"program_type": "cơ chế đặc thù", "cohort": "K21", "student_year": "3"}
    state = default_initial_state("Điều kiện cảnh báo học tập là gì?", user_profile=profile)
    assert state["user_profile"] == profile
    assert state["initial_hypothesis_answer"] == ""
    assert state["confidence_score"] == 0.0
    assert state["counter_checks"] == []


def test_router_uses_user_profile_and_4_turn_history() -> None:
    # 5 turns (10 messages) -> router should only keep up to 4 most recent turns (8 messages)
    history = []
    for i in range(1, 6):
        history.append({"role": "user", "content": f"Câu hỏi lượt {i} về cảnh báo học tập"})
        history.append({"role": "assistant", "content": f"Trả lời lượt {i}"})

    profile = {"program_type": "cơ chế đặc thù", "cohort": "K21", "student_year": "2"}
    stub = _StubLLM(fail_structured=True)  # Exercise deterministic fallback with profile + history
    router = make_router_node(llm=stub)

    state = default_initial_state(
        user_input="Quy định đó có áp dụng cho trường hợp này không?",
        chat_history=history,
        user_profile=profile,
    )
    out = router(state)

    # Prompt sent to LLM must include user_profile and trim turn 1 (keeping turns 2..5)
    assert "cơ chế đặc thù" in stub.last_user_prompt
    assert "Câu hỏi lượt 5" in stub.last_user_prompt
    assert "Câu hỏi lượt 1" not in stub.last_user_prompt

    # Context filters must prioritize "cơ chế đặc thù"
    assert out["context_filters"]["prefer_doc_keyword"] == "cơ chế đặc thù"
    assert out["context_filters"]["cohort"] == "K21"
    assert "ngữ cảnh trước" in out["rewritten_query"]
    assert out["trace_logs"][0]["history_turns_used"] == 4


def test_rerank_skill_lexical_context_boost_and_llm_mode() -> None:
    chunks = [
        {
            "node_id": "OLD_D22",
            "doc_title": "QĐ 25/2006/QĐ-BGDĐT",
            "breadcrumb": "[QĐ 25/2006 > Điều 22]",
            "content": "Thang điểm đánh giá học phần áp dụng cho hệ đại trà cũ.",
            "retrieval_sources": ["vector"],
        },
        {
            "node_id": "ICTU_1117_D22",
            "doc_title": "QĐ 1117/QĐ-ĐHCNTT&TT cơ chế đặc thù",
            "breadcrumb": "[QĐ 1117 cơ chế đặc thù > Điều 22 > Khoản 2]",
            "content": "Thang điểm đánh giá học phần theo cơ chế đặc thù ICTU: A, B, C, D, F.",
            "retrieval_sources": ["bm25", "vector"],
        },
    ]

    # 1. Lexical mode with context_filters boost
    ranked_lex, _ = rerank_chunks(
        query="Thang điểm đánh giá học phần",
        chunks=chunks,
        top_k=2,
        method="lexical",
        context_filters={"prefer_doc_keyword": "cơ chế đặc thù"},
    )
    assert ranked_lex[0]["node_id"] == "ICTU_1117_D22"
    assert ranked_lex[0]["rerank_score"] > ranked_lex[1]["rerank_score"]

    # 2. Listwise LLM mode with stubbed scores
    stub_llm = _StubLLM(
        structured_response=ListwiseRerankOutput(
            rankings=[
                ScoredCandidate(index=1, score=9.5),
                ScoredCandidate(index=0, score=4.0),
            ]
        )
    )
    ranked_llm, tok = rerank_chunks(
        query="Thang điểm đánh giá học phần",
        chunks=chunks,
        top_k=1,
        method="llm",
        context_filters={"prefer_doc_keyword": "cơ chế đặc thù"},
        llm=stub_llm,
    )
    assert len(ranked_llm) == 1
    assert ranked_llm[0]["node_id"] == "ICTU_1117_D22"
    assert tok["prompt_tokens"] == 100


def test_hypothesis_preserves_initial_draft_and_emits_counter_checks() -> None:
    stub = _StubLLM(
        structured_response=HypothesisOutput(
            hypothesis_answer="Bản nháp lần 1: Sinh viên bị cảnh báo khi nợ > 24 TC.",
            claims=[
                ClaimItem(
                    claim_id="C1",
                    statement="Sinh viên bị cảnh báo khi nợ > 24 tín chỉ.",
                    cited_node_ids=["ICTU_D15_K1"],
                    citation_label="[1117/QĐ-ĐHCNTT&TT - Điều 15, Khoản 1]",
                )
            ],
            counter_checks=["Kiểm tra ngoại lệ sinh viên diện chính sách có được miễn cảnh báo không."],
            unchecked_exceptions=[],
        )
    )
    hyp_node = make_hypothesis_node(llm=stub)
    state = default_initial_state("Cảnh báo học tập")
    state["retrieved_chunks"] = [
        {"node_id": "ICTU_D15_K1", "breadcrumb": "[1117 > Điều 15 > Khoản 1]", "content": "Nợ > 24 tín chỉ."}
    ]

    out1 = hyp_node(state)
    assert out1["initial_hypothesis_answer"] == "Bản nháp lần 1: Sinh viên bị cảnh báo khi nợ > 24 TC."
    assert len(out1["counter_checks"]) == 1

    # Simulate retry #1 with revised draft: initial_hypothesis_answer must remain the first draft
    stub2 = _StubLLM(
        structured_response=HypothesisOutput(
            hypothesis_answer="Bản nháp lần 2 (đã bổ sung ngoại lệ).",
            claims=[],
            counter_checks=[],
            unchecked_exceptions=[],
        )
    )
    hyp_node2 = make_hypothesis_node(llm=stub2)
    state["initial_hypothesis_answer"] = out1["initial_hypothesis_answer"]
    state["retry_count"] = 1
    out2 = hyp_node2(state)
    assert out2["initial_hypothesis_answer"] == "Bản nháp lần 1: Sinh viên bị cảnh báo khi nợ > 24 TC."
    assert out2["hypothesis_answer"] == "Bản nháp lần 2 (đã bổ sung ngoại lệ)."


def test_verifier_confidence_score_and_conclusion_revision_telemetry() -> None:
    stub_ground = _StubLLM(
        structured_response=BatchGroundingOutput(
            verifications=[
                ClaimVerification(
                    claim_id="C1",
                    statement="Claim đúng",
                    verdict="SUPPORTED",
                    reason="Khớp nguồn",
                    supporting_node_ids=["K1"],
                ),
                ClaimVerification(
                    claim_id="C2",
                    statement="Claim thiếu bằng chứng",
                    verdict="MISSING_EVIDENCE",
                    reason="Chưa thấy trong nguồn",
                    supporting_node_ids=[],
                ),
            ],
            refinement_queries=["Tìm thêm quy định học bổng"],
        ),
        text_response="Kết luận cuối cùng đã được điều chỉnh chặt chẽ hơn dựa trên kiểm chứng.",
    )
    verifier = make_verifier_node(llm=stub_ground)

    # At max_retries=2, verifier finalizes with confidence_score = 1/2 = 0.5 and logs conclusion_revised=True
    state = default_initial_state("Hỏi học bổng", max_retries=2)
    state["retry_count"] = 2
    state["initial_hypothesis_answer"] = "Bản nháp ban đầu khẳng định chắc chắn được học bổng."
    state["hypothesis_answer"] = "Bản nháp sau retry."
    state["retrieved_chunks"] = [
        {"node_id": "K1", "breadcrumb": "[QĐ > Điều 1]", "content": "Nội dung quy định."}
    ]
    state["claims"] = [
        {"claim_id": "C1", "statement": "Claim đúng", "cited_node_ids": ["K1"], "citation_label": "[QĐ - Điều 1]"},
        {"claim_id": "C2", "statement": "Claim thiếu bằng chứng", "cited_node_ids": [], "citation_label": ""},
    ]

    out = verifier(state)
    assert out["confidence_score"] == 0.5
    trace = out["trace_logs"][0]
    assert trace["confidence_score"] == 0.5
    assert trace["conclusion_revised"] is True
    assert "draft_similarity" in trace
