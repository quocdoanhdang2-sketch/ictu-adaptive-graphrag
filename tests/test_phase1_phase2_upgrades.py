"""Unit tests for Phase 1 (Prompt Registry, Context Compression, Selective Verification)
and Phase 2 (SIS Credit Audit Skill, Regulation Diff Skill, FastAPI SSE /api/chat/stream).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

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
