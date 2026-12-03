"""Unit Tests for Axis 4 (On-Premise Open-Source LLM, Semantic Cache, Speculative Retrieval & LLMOps)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from src.agents.llm_providers import OpenAICompatibleLLM, create_llm
from src.agents.retrieval_agent import make_retrieval_node
from src.agents.state import default_initial_state
from src.app import api as api_module
from src.app.semantic_cache import SemanticCache
from src.ops.telemetry_analytics import CampusAnalyticsAggregator, record_telemetry_span


class _MiniSchema(BaseModel):
    strategy: str
    score: float


def test_openai_compatible_llm_and_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    sleeps: list[float] = []

    class _FakeHTTP:
        def post(self, url: str, *, json: dict[str, Any], headers: dict[str, str]) -> Any:
            calls.append({"url": url, "payload": json})
            if len(calls) == 1:
                return SimpleNamespace(status_code=503, json=dict)
            if "response_format" in json:
                return SimpleNamespace(
                    status_code=200,
                    json=lambda: {
                        "choices": [{"message": {"content": '```json\n{"strategy": "DEEP_HYPOTHESIS", "score": 0.95}\n```'}}],
                        "usage": {"prompt_tokens": 30, "completion_tokens": 12},
                    },
                )
            return SimpleNamespace(
                status_code=200,
                json=lambda: {
                    "choices": [{"message": {"content": "Trả lời từ Qwen2.5 cục bộ"}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 15},
                },
            )

    llm = OpenAICompatibleLLM(
        base_url="http://localhost:11434/v1",
        model="qwen2.5:7b-instruct",
        api_key="ollama",
        http_client=_FakeHTTP(),
        sleep_fn=sleeps.append,
    )
    text, tok, model_used = llm.generate_text("sys", "hi")
    assert text == "Trả lời từ Qwen2.5 cục bộ"
    assert model_used == "qwen2.5:7b-instruct"
    assert tok["prompt_tokens"] == 20
    assert sleeps == [1]

    parsed, tok_s, _ = llm.generate_structured("sys", "classify", _MiniSchema)
    assert isinstance(parsed, _MiniSchema)
    assert parsed.strategy == "DEEP_HYPOTHESIS"
    assert tok_s["completion_tokens"] == 12

    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LOCAL_LLM_MODEL", "qwen2.5:7b-instruct")
    created = create_llm(tier="fast")
    assert isinstance(created, OpenAICompatibleLLM)


def test_semantic_cache_paraphrase_hit_and_context_isolation(tmp_path: Path) -> None:
    def _mock_embed(text: str) -> list[float]:
        low = text.lower()
        if "học bổng" in low:
            return [0.99, 0.14, 0.0] if "kkht" in low else [0.98, 0.19, 0.0]
        return [0.0, 0.0, 1.0]

    cache = SemanticCache(
        db_path=tmp_path / "sem_cache.sqlite",
        embed_fn=_mock_embed,
        similarity_threshold=0.92,
        enabled=True,
    )
    cache.set(
        "Điều kiện nhận học bổng KKHT ICTU là gì?",
        "full_system",
        {"cohort": "K23"},
        {"final_answer": "Cần GPA >= 2.50, ĐRL >= 65 và >= 15 tín chỉ.", "confidence_score": 0.95},
        chat_history=[],
    )

    # Paraphrased query in same bucket -> semantic hit >= 0.92
    hit = cache.get(
        "Muốn xét học bổng tại ICTU cần điều kiện gì?",
        "full_system",
        {"cohort": "K23"},
        chat_history=[],
    )
    assert hit is not None
    assert hit["cache_similarity"] >= 0.92
    assert "GPA >= 2.50" in hit["final_answer"]

    # Different user_profile -> isolated miss
    miss_profile = cache.get(
        "Muốn xét học bổng tại ICTU cần điều kiện gì?",
        "full_system",
        {"cohort": "K20"},
        chat_history=[],
    )
    assert miss_profile is None

    # Unrelated topic -> low similarity miss
    miss_topic = cache.get(
        "Thủ tục nghỉ học tạm thời?",
        "full_system",
        {"cohort": "K23"},
        chat_history=[],
    )
    assert miss_topic is None


def test_speculative_parallel_retrieval(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeNeo4j:
        def execute_read_only(self, query: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
            if "khoan_fulltext_index" in query:
                return [
                    {
                        "node_id": "QD488_D6_K1",
                        "clause_number": "1",
                        "content": "Điều 6. Tiêu chuẩn xét học bổng KKHT >= 15 tín chỉ.",
                        "breadcrumb": "[QĐ 488 > Điều 6 > Khoản 1]",
                        "has_table": False,
                        "doc_id": "QD488",
                        "doc_title": "QĐ 488",
                        "decision_number": "488/QĐ-ĐHCNTT&TT",
                        "article_number": "6",
                        "article_title": "Tiêu chuẩn",
                        "raw_score": 0.9,
                    }
                ]
            return []

    monkeypatch.setenv("SPECULATIVE_RETRIEVAL", "true")
    retriever = make_retrieval_node(neo4j=_FakeNeo4j())  # type: ignore[arg-type]
    st = default_initial_state("Điều kiện học bổng KKHT theo Điều 6 là gì?")
    st["strategy"] = "HYBRID_SEARCH"
    out = retriever(st)
    skills = out["trace_logs"][-1]["skills_invoked"]
    assert "speculative_parallel_retrieval" in skills
    assert len(out["retrieved_chunks"]) >= 1


def test_llmops_telemetry_spans_and_analytics_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spans_path = tmp_path / "telemetry_spans.jsonl"
    sample_states = [
        (
            "Điều kiện học bổng KKHT?",
            {
                "strategy": "HYBRID_SEARCH",
                "ablation_mode": "full_system",
                "latency_by_node": {"router": 5.0, "retriever": 120.0, "hypothesis": 300.0, "verifier": 200.0},
                "total_tokens": {"total_tokens": 1200},
                "confidence_score": 0.95,
                "final_answer": "Theo [QĐ 488 - Điều 6], sinh viên cần >= 15 tín chỉ.",
                "retrieved_chunks": [{"content": "Điều 6. Sinh viên cần >= 15 tín chỉ."}],
                "trace_logs": [{"step": "router", "router_source": "local_fast"}, {"step": "verifier", "decision": "PASS"}],
            },
        ),
        (
            "GPA 0.70 có bị cảnh báo học tập không?",
            {
                "strategy": "DEEP_HYPOTHESIS",
                "ablation_mode": "full_system",
                "latency_by_node": {"router": 10.0, "retriever": 200.0, "hypothesis": 500.0, "verifier": 400.0},
                "total_tokens": {"total_tokens": 2400},
                "confidence_score": 0.20,
                "final_answer": "Hiện tại hệ thống chưa tìm thấy đủ căn cứ trực tiếp.",
                "retrieved_chunks": [],
                "trace_logs": [{"step": "verifier", "decision": "HONEST_FALLBACK"}],
            },
        ),
        (
            "Mức học bổng loại Giỏi là bao nhiêu?",
            {
                "strategy": "HYBRID_SEARCH",
                "ablation_mode": "full_system",
                "latency_by_node": {"router": 4.0, "retriever": 100.0, "hypothesis": 250.0, "verifier": 180.0},
                "total_tokens": {"total_tokens": 1100},
                "confidence_score": 0.90,
                "final_answer": "Theo [QĐ 488 - Điều 9], mức Giỏi = Khá + 100.000đ.",
                "retrieved_chunks": [{"content": "Điều 9. Mức HB KKHT loại Giỏi = Khá + 100.000đ."}],
                "trace_logs": [{"step": "verifier", "decision": "PASS"}],
            },
        ),
    ]
    for q, st in sample_states:
        record_telemetry_span(st, query=q, spans_path=spans_path)

    agg = CampusAnalyticsAggregator(spans_path=spans_path)
    summary = agg.summarize()
    assert summary["total_requests"] == 3
    assert summary["topic_distribution"]["hoc_bong"] == 2
    assert summary["honest_fallback_rate"] == pytest.approx(0.3333, abs=1e-3)
    assert summary["citation_drift_alert"] is True
    assert summary["latency_ms_p95"] >= summary["latency_ms_p50"] > 0

    monkeypatch.setitem(api_module._APP_STATE, "analytics_aggregator", agg)
    client = TestClient(api_module.app)
    resp = client.get("/api/analytics")
    assert resp.status_code == 200
    assert resp.json()["total_requests"] == 3
    assert len(spans_path.read_text(encoding="utf-8").splitlines()) == 3
    assert json.loads(spans_path.read_text(encoding="utf-8").splitlines()[0])["router_source"] == "local_fast"
