"""Unit tests for Phase 1 (Prompt Registry, Context Compression, Selective Verification)
and Phase 2 (SIS Credit Audit Skill, Regulation Diff Skill, FastAPI SSE /api/chat/stream).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Self

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.agent_skills.regulation_diff_skill import compare_regulation_amendments
from src.agent_skills.sis_credit_audit_skill import audit_graduation_credits
from src.agents.retrieval_agent import compress_retrieved_chunks
from src.agents.schemas import (
    HypothesisStructuredOutput,
    RouterDecisionOutput,
    VerifierJudgmentOutput,
    parse_structured_output,
)
from src.agents.state import default_initial_state
from src.agents.verification_agent import make_verifier_node
from src.app import api as api_mod
from src.app.semantic_cache import SemanticCache
from src.config.prompt_registry import get_agent_prompt


def test_prompt_registry_v1_loads_all_agents() -> None:
    for name in ("router", "hypothesis", "verifier", "context_compressor"):
        cfg = get_agent_prompt(name, version="v1")
        assert cfg["version"] == "v1"
        assert "system_prompt" in cfg and len(cfg["system_prompt"]) > 20


def test_context_compression_preserves_primary_and_cross_reference_chunks() -> None:
    chunks = [
        {"node_id": f"K{i}", "content": f"Clause {i}", "retrieval_sources": ["hybrid"]}
        for i in range(1, 8)
    ]
    chunks[5]["retrieval_sources"] = ["cross_reference"]
    chunks[6]["retrieval_sources"] = ["exact_clause"]

    pruned = compress_retrieved_chunks(chunks, max_chunks=4)
    ids = [c["node_id"] for c in pruned]
    assert len(pruned) == 4
    assert ids[:2] == ["K1", "K2"]
    assert "K6" in ids and "K7" in ids


def test_selective_verification_fast_pass_skips_synthesis_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.agents.verification_agent as va

    monkeypatch.setenv("SELECTIVE_VERIFICATION", "true")
    monkeypatch.setattr(
        va,
        "ground_claims",
        lambda **_kw: (
            [{"claim_id": "C1", "statement": "OK", "verdict": "SUPPORTED", "reason": "ok", "supporting_node_ids": ["N1"]}],
            [],
            {"prompt_tokens": 0, "completion_tokens": 0},
        ),
    )

    class _FailIfCalledLLM:
        def generate_text(self, **_kw: Any) -> tuple[str, dict[str, int], str]:
            raise AssertionError("Synthesis LLM should be skipped under SELECTIVE_VERIFICATION fast pass")

    vnode = make_verifier_node(llm=_FailIfCalledLLM())  # type: ignore[arg-type]
    state = default_initial_state("Điều 1 quy định gì?", ablation_mode="full_system")
    state["strategy"] = "HYBRID_SEARCH"
    state["retrieved_chunks"] = [{"node_id": "N1", "content": "Điều 1 quy định mẫu.", "breadcrumb": "DOC > Điều 1"}]
    state["hypothesis_answer"] = "Điều 1 quy định mẫu [DOC - Điều 1]."
    state["claims"] = [{"claim_id": "C1", "statement": "OK"}]

    out = vnode(state)
    assert out["verification_passed"] is True
    assert out["final_answer"] == "Điều 1 quy định mẫu [DOC - Điều 1]."
    assert out["trace_logs"][0]["decision"] == "SELECTIVE_FAST_PASS"


def test_sis_credit_audit_skill_and_regulation_diff_skill() -> None:
    res = audit_graduation_credits(
        completed_credits=120,
        cpa_4=3.1,
        program_type="dai_tra",
        english_exit_met=True,
        failed_credits=0,
    )
    assert res.remaining_credits == 10
    assert res.defense_eligible is True
    assert res.graduation_eligible is False

    class _StubNeo4j:
        def execute_read_only(self, _cypher: str, _params: dict[str, Any]) -> list[dict[str, Any]]:
            return [
                {
                    "newer_id": "520/QĐ-ĐHCNTT&TT",
                    "newer_title": "Sửa đổi QĐ 472",
                    "action": "SUA_DOI_BO_SUNG",
                    "older_id": "472/QĐ-ĐHCNTT&TT",
                    "older_title": "Quy định đào tạo cũ",
                }
            ]

    diffs = compare_regulation_amendments(_StubNeo4j(), keyword="472", limit=5)  # type: ignore[arg-type]
    assert len(diffs) == 1
    assert diffs[0]["newer_id"] == "520/QĐ-ĐHCNTT&TT"


def test_fastapi_audit_credits_and_sse_stream_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_chat(req: api_mod.ChatRequest) -> api_mod.ChatResponse:
        return api_mod.ChatResponse(
            session_id=req.session_id,
            final_answer="Câu trả lời mẫu [1117/QĐ-ĐHCNTT&TT - Điều 15].",
            citations=["1117/QĐ-ĐHCNTT&TT - Điều 15"],
            strategy="GRAPH_TRAVERSAL",
            retry_count=0,
            verification_passed=True,
            confidence_score=1.0,
            cache_hit=False,
            latency_by_node={"router": 4.2, "retriever": 120.0},
            total_tokens={"total_tokens": 500},
            trace_logs=[{"step": "router", "latency_ms": 4.2}, {"step": "verifier", "decision": "PASS"}],
            subgraph={"nodes": [], "edges": []},
        )

    monkeypatch.setattr(api_mod, "chat_endpoint", _fake_chat)
    client = TestClient(api_mod.app)

    r_audit = client.post(
        "/api/audit-credits",
        json={"completed_credits": 130, "cpa_4": 3.4, "program_type": "dai_tra", "english_exit_met": True},
    )
    assert r_audit.status_code == 200
    assert r_audit.json()["graduation_eligible"] is True

    r_sse = client.post("/api/chat/stream", json={"query": "Thử SSE", "session_id": "s1"})
    assert r_sse.status_code == 200
    assert "text/event-stream" in r_sse.headers["content-type"]
    body = r_sse.text
    assert "event: step" in body
    assert "event: final" in body
    assert "1117/QĐ-ĐHCNTT&TT" in body


def test_pydantic_structured_output_schemas_validate_and_reject() -> None:
    raw = """```json
    {
      "standalone_query": "Điều kiện xét học bổng ICTU?",
      "strategy": "DEEP_HYPOTHESIS",
      "context_filters": {"program_type": "dai_tra"},
      "routing_reason": "Multi-condition GPA + DRL"
    }
    ```"""
    parsed = parse_structured_output(raw, RouterDecisionOutput)
    assert parsed.strategy == "DEEP_HYPOTHESIS"
    assert parsed.context_filters["program_type"] == "dai_tra"

    hyp = parse_structured_output(
        '{"hypothesis_answer": "Đủ điều kiện [488/QĐ - Điều 6].", "claims": [{"claim_id": "C1", "statement": "GPA >= 3.2"}]}',
        HypothesisStructuredOutput,
    )
    assert len(hyp.claims) == 1

    ver = VerifierJudgmentOutput(claim_id="C1", verdict="SUPPORTED", reason="Khớp Điều 6")
    assert ver.verdict == "SUPPORTED"

    with pytest.raises(ValidationError):
        parse_structured_output('{"standalone_query": "x", "strategy": "INVALID_MODE"}', RouterDecisionOutput)


def test_semantic_cache_redis_backend_and_sqlite_fallback(tmp_path: Path) -> None:
    class _FakeRedis:
        def __init__(self) -> None:
            self.hashes: dict[str, dict[str, str]] = {}
            self.ttls: dict[str, int] = {}

        def hset(self, name: str, key: str, value: str) -> None:
            self.hashes.setdefault(name, {})[key] = value

        def expire(self, name: str, ttl: int) -> None:
            self.ttls[name] = ttl

        def hget(self, name: str, key: str) -> str | None:
            return self.hashes.get(name, {}).get(key)

        def hgetall(self, name: str) -> dict[str, str]:
            return dict(self.hashes.get(name, {}))

    fake_redis = _FakeRedis()
    cache = SemanticCache(
        db_path=tmp_path / "sem.sqlite",
        enabled=True,
        redis_client=fake_redis,
        redis_ttl_sec=3600,
    )
    assert cache.backend == "redis"

    cache.set(
        query="Điều kiện học cải thiện điểm ICTU là gì?",
        ablation_mode="full_system",
        user_profile={"program_type": "dai_tra"},
        state={"final_answer": "Sinh viên được học cải thiện học phần đã đạt.", "strategy": "HYBRID_SEARCH"},
    )
    hit = cache.get(
        query="Điều kiện học cải thiện điểm ICTU là gì?",
        ablation_mode="full_system",
        user_profile={"program_type": "dai_tra"},
    )
    assert hit is not None
    assert hit["cache_similarity"] == 1.0
    assert "cải thiện" in hit["final_answer"]

    # Unreachable Redis URL must gracefully fall back to SQLite without raising
    fallback_cache = SemanticCache(
        db_path=tmp_path / "fallback.sqlite",
        enabled=True,
        redis_url="redis://127.0.0.1:6399/0",
    )
    assert fallback_cache.backend == "sqlite"


def test_regulation_diff_endpoint_and_health_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    class _StubNeo4j:
        def verify_connectivity(self) -> None:
            return None

        def execute_read_only(self, _cypher: str, _params: dict[str, Any]) -> list[dict[str, Any]]:
            return [
                {
                    "newer_id": "488/QĐ-ĐHCNTT&TT",
                    "newer_title": "Quy định xét học bổng mới",
                    "action": "THAY_THE",
                    "older_id": "365/QĐ-ĐHCNTT&TT",
                    "older_title": "Quy định xét học bổng cũ",
                }
            ]

    monkeypatch.setitem(api_mod._APP_STATE, "neo4j", _StubNeo4j())
    client = TestClient(api_mod.app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    health_data = r_health.json()
    assert health_data["prompt_version"] == "v1"
    assert health_data["semantic_cache_backend"] in {"sqlite", "redis"}

    r_diff = client.get("/api/regulation-diff", params={"keyword": "học bổng", "limit": 5})
    assert r_diff.status_code == 200
    diff_data = r_diff.json()
    assert diff_data["count"] == 1
    assert "488/QĐ-ĐHCNTT&TT" in diff_data["markdown"]


def test_prompt_registry_v1_has_real_templates_and_agents_load_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.agents.hypothesis_agent as ha
    import src.agents.router_agent as ra
    import src.agents.verification_agent as va

    for agent_name in ("router", "hypothesis", "verifier"):
        cfg = get_agent_prompt(agent_name, version="v1")
        assert cfg["version"] == "v1"
        assert len(cfg.get("system_prompt", "")) > 40
        assert len(cfg.get("user_prompt_template", "")) > 20
        assert "{" in cfg["user_prompt_template"]

    # Verify each agent factory loads its prompt from Prompt Registry v1
    loaded_agents: list[str] = []

    def _spy_get_agent_prompt(name: str, version: str | None = None) -> dict[str, Any]:
        loaded_agents.append(name)
        return get_agent_prompt(name, version=version)

    monkeypatch.setattr(ra, "get_agent_prompt", _spy_get_agent_prompt)
    monkeypatch.setattr(ha, "get_agent_prompt", _spy_get_agent_prompt)
    monkeypatch.setattr(va, "get_agent_prompt", _spy_get_agent_prompt)

    class _DummyLLM:
        pass

    ra.make_router_node(llm=_DummyLLM())  # type: ignore[arg-type]
    ha.make_hypothesis_node(llm=_DummyLLM())  # type: ignore[arg-type]
    va.make_verifier_node(llm=_DummyLLM())  # type: ignore[arg-type]

    assert "router" in loaded_agents
    assert "hypothesis" in loaded_agents
    assert "verifier" in loaded_agents


def test_single_source_pydantic_schemas_shared_by_agents() -> None:
    from src.agents import hypothesis_agent, router_agent, schemas

    assert router_agent.RouterDecision is schemas.RouterDecision
    assert hypothesis_agent.HypothesisOutput is schemas.HypothesisOutput


def test_selective_verification_calls_ground_claims_with_use_llm_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.agents.verification_agent as va

    monkeypatch.setenv("SELECTIVE_VERIFICATION", "true")
    observed: dict[str, Any] = {}

    def _spy_ground_claims(
        *,
        use_llm: bool = True,
        **kw: Any,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
        observed["use_llm"] = use_llm
        observed["llm"] = kw.get("llm")
        return (
            [{"claim_id": "C1", "statement": "OK", "verdict": "SUPPORTED", "reason": "det", "supporting_node_ids": ["N1"]}],
            [],
            {"prompt_tokens": 0, "completion_tokens": 0},
        )

    monkeypatch.setattr(va, "ground_claims", _spy_ground_claims)

    class _ZeroLLM:
        def generate_text(self, **_kw: Any) -> tuple[str, dict[str, int], str]:
            raise AssertionError("Selective verification fast pass must make 0 LLM calls")

    vnode = make_verifier_node(llm=_ZeroLLM())  # type: ignore[arg-type]
    state = default_initial_state("Điều 5 quy định gì?", ablation_mode="full_system")
    state["strategy"] = "HYBRID_SEARCH"
    state["retrieved_chunks"] = [{"node_id": "N1", "content": "Điều 5 quy định mẫu.", "breadcrumb": "DOC > Điều 5"}]
    state["hypothesis_answer"] = "Điều 5 quy định mẫu [DOC - Điều 5]."
    state["claims"] = [{"claim_id": "C1", "statement": "OK"}]
    state["counter_checks"] = ["Kiểm tra thêm ngoại lệ nếu có (không được chặn fast-pass ở HYBRID_SEARCH)."]

    out = vnode(state)
    assert observed["use_llm"] is False
    assert out["verification_passed"] is True
    assert out["trace_logs"][0]["decision"] == "SELECTIVE_FAST_PASS"


def test_sis_credit_audit_regulation_refs_and_retrieval_agent_wiring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.agents.retrieval_agent as ra

    res = audit_graduation_credits(completed_credits=125, cpa_4=3.0, program_type="dai_tra", english_exit_met=True)
    assert "QĐ 580/QĐ-ĐHCNTT&TT" in res.regulation_refs
    assert "QĐ 1117/QĐ-ĐHCNTT&TT" in res.regulation_refs
    assert "130" in res.benchmark_note and "150" in res.benchmark_note

    monkeypatch.setattr(ra, "exact_clause_lookup", lambda *_a, **_kw: [])
    monkeypatch.setattr(
        ra,
        "hybrid_search",
        lambda *_a, **_kw: [
            {
                "node_id": "DOC_580_D20_K1",
                "doc_id": "580/QĐ-ĐHCNTT&TT",
                "dieu": "Điều 20",
                "khoan": "Khoản 1",
                "breadcrumb": "580/QĐ-ĐHCNTT&TT > Điều 20 > Khoản 1",
                "content": "Điều kiện xét tốt nghiệp ICTU.",
                "score": 0.92,
            }
        ],
    )

    class _DummyNeo4j:
        pass

    node = ra.make_retrieval_node(neo4j=_DummyNeo4j(), rerank_llm=None)  # type: ignore[arg-type]
    state = default_initial_state(
        "Em đã tích lũy 120 tín chỉ, CPA 3.1, đã đạt chuẩn đầu ra ngoại ngữ thì đủ điều kiện xét tốt nghiệp chưa?",
        ablation_mode="adaptive_only",
    )
    state["strategy"] = "HYBRID_SEARCH"

    out = node(state)
    skills = out["trace_logs"][0]["skills_invoked"]
    assert "sis_credit_audit_skill" in skills
    assert any("QĐ 580/QĐ-ĐHCNTT&TT" in note for note in out["calculation_notes"])
    assert any("120/130" in note for note in out["calculation_notes"])


def test_run_ablation_ragas_status_direct_vs_judge_error_and_multi_judge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    import pandas as pd

    import src.evaluation.run_ablation as ra_mod

    # 1. Explicit status classification: DIRECT w/ empty contexts vs judge_error vs scored (even 0.0)
    direct_rec: dict[str, Any] = {
        "id": "ICTU_QA_121",
        "strategy": "DIRECT",
        "contexts": [],
        "faithfulness": 0.0,
        "answer_correctness": 0.0,
        "context_precision": 0.0,
        "context_recall": 0.0,
        "ragas_scored": False,
    }
    assert ra_mod.classify_ragas_status(direct_rec) == "not_applicable_direct"
    assert ra_mod._is_ragas_scored(direct_rec) is True
    assert ra_mod._is_ragas_metric_record(direct_rec) is False

    judge_err_rec: dict[str, Any] = {
        "id": "ICTU_QA_134",
        "strategy": "HYBRID_SEARCH",
        "contexts": ["Điều 6 QĐ 488."],
        "faithfulness": 0.0,
        "answer_correctness": 0.0,
        "context_precision": 0.0,
        "context_recall": 0.0,
        "ragas_scored": False,
    }
    assert ra_mod.classify_ragas_status(judge_err_rec) == "judge_error"
    assert ra_mod._is_ragas_scored(judge_err_rec) is False

    # NaN in RAGAS dataframe must produce judge_error (ragas_scored=False), while finite 0.0 produces scored (True)
    df_mixed = pd.DataFrame(
        [
            {"faithfulness": 0.0, "answer_correctness": 0.0, "context_precision": 0.0, "context_recall": 0.0},
            {"faithfulness": float("nan"), "answer_correctness": 0.5, "context_precision": 0.5, "context_recall": 0.5},
            {"faithfulness": 0.0, "answer_correctness": 0.0, "context_precision": 0.0, "context_recall": 0.0},
        ]
    )
    recs_mixed = [
        {"id": "R1", "strategy": "DIRECT", "contexts": []},
        {"id": "R2", "strategy": "HYBRID_SEARCH", "contexts": ["chunk"]},
        {"id": "R3", "strategy": "HYBRID_SEARCH", "contexts": ["chunk"]},
    ]
    _, parsed = ra_mod._parse_ragas_dataframe(df_mixed, recs_mixed)
    assert parsed[0]["ragas_status"] == "not_applicable_direct" and parsed[0]["ragas_scored"] is True
    assert parsed[1]["ragas_status"] == "judge_error" and parsed[1]["ragas_scored"] is False
    assert parsed[2]["ragas_status"] == "scored" and parsed[2]["ragas_scored"] is True

    # 2. CLI --judge-provider parsing
    args_default = ra_mod.parse_args([])
    assert args_default.judge_provider == "gemini"
    assert ra_mod.parse_args(["--judge-provider", "openai"]).judge_provider == "openai"
    assert ra_mod.parse_args(["--judge-provider", "both"]).judge_provider == "both"

    # 3. Multi-judge ("both") averages Gemini + OpenAI and records both sub-dicts
    sample_recs = [
        {"id": "Q1", "strategy": "HYBRID_SEARCH", "contexts": ["Điều 1"], "question": "Q1", "answer": "A1", "ground_truth": "G1"},
        {"id": "Q2", "strategy": "DIRECT", "contexts": [], "question": "Q2", "answer": "A2", "ground_truth": "G2"},
    ]
    monkeypatch.setattr(
        ra_mod,
        "_evaluate_with_gemini_judge",
        lambda _recs: (
            {"faithfulness": 0.8, "answer_correctness": 0.7, "context_precision": 0.6, "context_recall": 0.9},
            [
                {"faithfulness": 0.8, "answer_correctness": 0.7, "context_precision": 0.6, "context_recall": 0.9, "ragas_status": "scored", "ragas_scored": True},
                {"faithfulness": 0.0, "answer_correctness": 0.0, "context_precision": 0.0, "context_recall": 0.0, "ragas_status": "not_applicable_direct", "ragas_scored": True},
            ],
        ),
    )
    monkeypatch.setattr(
        ra_mod,
        "_evaluate_with_openai_judge",
        lambda _recs: (
            {"faithfulness": 0.6, "answer_correctness": 0.9, "context_precision": 0.8, "context_recall": 0.7},
            [
                {"faithfulness": 0.6, "answer_correctness": 0.9, "context_precision": 0.8, "context_recall": 0.7, "ragas_status": "scored", "ragas_scored": True},
                {"faithfulness": 0.0, "answer_correctness": 0.0, "context_precision": 0.0, "context_recall": 0.0, "ragas_status": "not_applicable_direct", "ragas_scored": True},
            ],
        ),
    )

    means_both, per_both = ra_mod.evaluate_mode_with_ragas(sample_recs, judge_provider="both")
    assert means_both["faithfulness"] == 0.7
    assert means_both["answer_correctness"] == 0.8
    assert per_both[0]["ragas_status"] == "scored"
    assert per_both[0]["gemini_ragas"]["faithfulness"] == 0.8
    assert per_both[0]["openai_ragas"]["faithfulness"] == 0.6
    assert per_both[1]["ragas_status"] == "not_applicable_direct"
    assert per_both[1]["ragas_scored"] is True

    with pytest.raises(ValueError, match="Unsupported judge_provider"):
        ra_mod.evaluate_mode_with_ragas(sample_recs, judge_provider="invalid_provider")

    # 4. Judge exception in run_ablation_study marks judge_error (ragas_scored=False) while DIRECT stays not_applicable_direct
    ds_path = tmp_path / "eval.jsonl"
    ds_rows = [
        {"id": "D1", "category": "simple_lookup", "expected_strategy": "DIRECT", "question": "Nấu phở?", "ground_truth": "Ngoài phạm vi"},
        {"id": "R1", "category": "simple_lookup", "expected_strategy": "HYBRID_SEARCH", "question": "Điều 1?", "ground_truth": "Nội dung Điều 1"},
    ]
    ds_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ds_rows) + "\n", encoding="utf-8")

    class _DummyNeo4j:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

    def _fake_run_query(**kw: Any) -> dict[str, Any]:
        if "phở" in kw["question"]:
            return {
                "final_answer": "Câu hỏi ngoài phạm vi quy chế ICTU.",
                "retrieved_chunks": [],
                "strategy": "DIRECT",
                "retry_count": 0,
                "verification_passed": False,
                "confidence_score": 0.0,
                "latency_by_node": {"router": 5.0},
                "total_tokens": {"total_tokens": 50},
                "trace_logs": [],
            }
        return {
            "final_answer": "Nội dung Điều 1 [DOC - Điều 1].",
            "retrieved_chunks": [{"content": "Điều 1 quy định mẫu."}],
            "strategy": "HYBRID_SEARCH",
            "retry_count": 0,
            "verification_passed": True,
            "confidence_score": 1.0,
            "latency_by_node": {"router": 5.0, "retriever": 10.0},
            "total_tokens": {"total_tokens": 120},
            "trace_logs": [],
        }

    def _boom_judge(_batch: list[dict[str, Any]], judge_provider: str = "gemini") -> Any:
        raise RuntimeError(f"Simulated {judge_provider} judge timeout")

    monkeypatch.setattr(ra_mod, "Neo4jClient", _DummyNeo4j)
    monkeypatch.setattr(ra_mod, "run_query", _fake_run_query)
    monkeypatch.setattr(ra_mod, "evaluate_mode_with_ragas", _boom_judge)

    res_dir = tmp_path / "out"
    ra_mod.run_ablation_study(
        dataset_path=ds_path,
        results_dir=res_dir,
        modes=["full_system"],
        skip_ragas=False,
        judge_provider="openai",
    )
    ckpt_map = ra_mod.load_checkpoint(res_dir / "checkpoints" / "full_system.jsonl")
    assert ckpt_map["D1"]["ragas_status"] == "not_applicable_direct"
    assert ckpt_map["D1"]["ragas_scored"] is True
    assert ckpt_map["R1"]["ragas_status"] == "judge_error"
    assert ckpt_map["R1"]["ragas_scored"] is False
    assert "Simulated openai judge timeout" in ckpt_map["R1"]["ragas_error"]


def test_compress_retrieved_chunks_preserves_graph_cross_reference_and_exact_clause_lookup() -> None:
    chunks = [
        {"node_id": f"K{i}", "content": f"Clause {i}", "retrieval_sources": ["vector"]}
        for i in range(1, 9)
    ]
    chunks[5]["retrieval_sources"] = ["graph_cross_reference"]
    chunks[7]["retrieval_sources"] = ["exact_clause_lookup"]

    pruned = compress_retrieved_chunks(chunks, max_chunks=4)
    ids = [c["node_id"] for c in pruned]
    assert len(pruned) == 4
    assert ids[:2] == ["K1", "K2"]
    assert "K6" in ids and "K8" in ids


def test_extract_amendments_html_unescape_and_multi_doc() -> None:
    from src.ingestion.legal_chunker import extract_amendments

    text = (
        "Quyết định này thay thế Quyết định số 01/2001/QĐ-BGD&amp;ĐT, "
        "Quyết định số 51/QĐ-ĐHCNTT&amp;TT và Quyết định số 365/QĐ-ĐHCNTT&amp;TT."
    )
    sigs = extract_amendments(text)
    docs = {s.target_doc for s in sigs if s.target_doc}
    assert "01/2001/QĐ-BGD&ĐT" in docs
    assert "51/QĐ-ĐHCNTT&TT" in docs
    assert "365/QĐ-ĐHCNTT&TT" in docs


def test_kg_audit_markdown_reports_stub_vanban_count() -> None:
    from src.graph.kg_audit import render_markdown_report

    md = render_markdown_report(
        {
            "audited_at_utc": "2026-12-14T00:00:00+00:00",
            "summary": {"total_nodes": 100, "total_edges": 120, "semantic_entity_total": 10},
            "structural_nodes": {"VanBan": 77, "Khoan": 2431},
            "semantic_nodes": {"NgoaiLe": 38},
            "edges_by_type": {"SUA_DOI_BO_SUNG": 33},
            "data_quality": {
                "khoan_missing_embedding_count": 0,
                "vanban_without_khoan_count": 0,
                "vanban_stub_count": 25,
                "cross_references_audit": {
                    "total_cross_references": 245,
                    "resolved_count": 221,
                    "dangling_count": 24,
                    "dangling_references": [],
                },
            },
            "top_15_hub_nodes": [],
            "indexes": [],
        }
    )
    assert "bỏ qua stub" in md
    assert "| Số `VanBan` dạng stub (`is_stub=true`, QĐ cũ bị thay thế/bãi bỏ) | 25 | INFO |" in md
