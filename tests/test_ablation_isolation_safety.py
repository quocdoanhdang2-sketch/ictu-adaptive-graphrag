"""Offline unit tests for 5-mode Ablation isolation & cache/leakage safety guards."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Self

import pytest

from src.agents.retrieval_agent import make_retrieval_node
from src.agents.state import default_initial_state
from src.agents.verification_agent import make_verifier_node
from src.app.demo_cache import DemoCache
from src.app.semantic_cache import SemanticCache
from src.evaluation.run_ablation import run_ablation_study


class _DummyNeo4j:
    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


def test_adaptive_only_never_invokes_graph_or_community_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    """adaptive_only (No Graph) must keep Hybrid Search but NEVER call cross_reference_expander or community_graph."""
    import src.agents.retrieval_agent as ra
    import src.graph.community_graph as cg

    def _forbidden_expand(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise AssertionError("expand_cross_references must NOT be called in adaptive_only mode")

    def _forbidden_community(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        raise AssertionError("community_graph.search_global_communities must NOT be called in adaptive_only mode")

    monkeypatch.setattr(ra, "exact_clause_lookup", lambda *_a, **_kw: [])
    monkeypatch.setattr(
        ra,
        "hybrid_search",
        lambda *_a, **_kw: [
            {
                "node_id": "DOC_D1_K1",
                "doc_id": "DOC",
                "dieu": "Điều 1",
                "khoan": "Khoản 1",
                "breadcrumb": "DOC > Điều 1 > Khoản 1",
                "content": "Quy định chung về học phần.",
                "score": 0.9,
            }
        ],
    )
    monkeypatch.setattr(ra, "expand_cross_references", _forbidden_expand)
    monkeypatch.setattr(cg, "search_global_communities", _forbidden_community)

    node = make_retrieval_node(neo4j=_DummyNeo4j(), rerank_llm=None)  # type: ignore[arg-type]
    state = default_initial_state("Điều kiện cảnh báo học vụ và ngoại lệ", ablation_mode="adaptive_only")
    state["strategy"] = "GRAPH_TRAVERSAL"

    out = node(state)
    skills = out["trace_logs"][0]["skills_invoked"]
    assert "hybrid_search_rrf" in skills
    assert "cross_reference_expander" not in skills
    assert "community_graph" not in skills


def test_naive_rag_and_no_verify_skip_symbolic_verifier(monkeypatch: pytest.MonkeyPatch) -> None:
    """naive_rag and adaptive_graph_no_verify must never invoke symbolic_verifier_skill."""
    import src.agents.verification_agent as va

    called = {"sym": False}

    def _spy_sym(*_args: Any, **_kwargs: Any) -> Any:
        called["sym"] = True
        raise AssertionError("verify_hypothesis_symbolically must only run in full_system mode")

    monkeypatch.setattr(va, "verify_hypothesis_symbolically", _spy_sym)
    monkeypatch.setattr(
        va,
        "ground_claims",
        lambda **_kw: (
            [{"claim_id": "C1", "statement": "OK", "verdict": "SUPPORTED", "reason": "ok", "supporting_node_ids": []}],
            [],
            {"prompt_tokens": 0, "completion_tokens": 0},
        ),
    )

    class _StubLLM:
        def generate_text(self, **_kw: Any) -> tuple[str, dict[str, int], str]:
            return "Final answer", {"prompt_tokens": 1, "completion_tokens": 1}, "stub"

    vnode = make_verifier_node(llm=_StubLLM())  # type: ignore[arg-type]
    for mode in ("naive_rag", "adaptive_graph_no_verify"):
        state = default_initial_state("GPA 1.0 có bị cảnh báo không?", ablation_mode=mode)  # type: ignore[arg-type]
        state["retrieved_chunks"] = [{"node_id": "N1", "content": "Nội dung", "breadcrumb": "B"}]
        state["hypothesis_answer"] = "Không bị cảnh báo."
        state["claims"] = [{"claim_id": "C1", "statement": "OK"}]
        vnode(state)

    assert called["sym"] is False


def test_run_ablation_disables_demo_and_semantic_caches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_ablation_study must force DEMO_CACHE=false, SEMANTIC_CACHE=false, ROUTER_MODE=llm during execution."""
    import src.evaluation.run_ablation as ra_mod

    monkeypatch.setenv("DEMO_CACHE", "true")
    monkeypatch.setenv("SEMANTIC_CACHE", "true")
    monkeypatch.setenv("ROUTER_MODE", "local")

    observed: dict[str, Any] = {}

    def _fake_run_query(**_kw: Any) -> dict[str, Any]:
        observed["router_mode"] = os.environ.get("ROUTER_MODE")
        observed["demo_cache_enabled"] = DemoCache(db_path=tmp_path / "demo.sqlite").enabled
        observed["semantic_cache_enabled"] = SemanticCache(db_path=tmp_path / "sem.sqlite").enabled
        return {
            "final_answer": "Trả lời mẫu [Điều 1].",
            "retrieved_chunks": [{"content": "Điều 1 quy định mẫu."}],
            "strategy": "HYBRID_SEARCH",
            "retry_count": 0,
            "verification_passed": True,
            "confidence_score": 1.0,
            "latency_by_node": {"router": 10.0, "retriever": 20.0},
            "total_tokens": {"total_tokens": 100},
            "trace_logs": [],
        }

    monkeypatch.setattr(ra_mod, "Neo4jClient", _DummyNeo4j)
    monkeypatch.setattr(ra_mod, "run_query", _fake_run_query)

    ds_path = tmp_path / "mini_eval.jsonl"
    ds_path.write_text(
        json.dumps(
            {
                "id": "Q1",
                "category": "simple_lookup",
                "expected_strategy": "HYBRID_SEARCH",
                "question": "Điều 1 quy định gì?",
                "ground_truth": "Quy định mẫu.",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    run_ablation_study(
        dataset_path=ds_path,
        results_dir=tmp_path / "res",
        modes=["naive_rag"],
        skip_ragas=True,
    )

    assert observed["router_mode"] == "llm"
    assert observed["demo_cache_enabled"] is False
    assert observed["semantic_cache_enabled"] is False
    # Environment cleanly restored after benchmark completes
    assert os.environ.get("DEMO_CACHE") == "true"
    assert os.environ.get("SEMANTIC_CACHE") == "true"
    assert os.environ.get("ROUTER_MODE") == "local"


def test_run_ablation_circuit_breaker_stops_and_protects_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """3 consecutive 0-token/quota responses must trigger SystemExit(2) without writing fallback rows."""
    import src.evaluation.run_ablation as ra_mod

    calls = {"n": 0}

    def _fake_run_query(**_kw: Any) -> dict[str, Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            return {
                "final_answer": "Câu trả lời hợp lệ [Điều 1].",
                "retrieved_chunks": [{"content": "Điều 1 quy định."}],
                "strategy": "HYBRID_SEARCH",
                "retry_count": 0,
                "verification_passed": True,
                "confidence_score": 0.9,
                "latency_by_node": {"router": 10.0},
                "total_tokens": {"total_tokens": 120},
                "trace_logs": [],
            }
        # Queries 2, 3, 4 simulate 0-token extractive fallback after 429 RESOURCE_EXHAUSTED
        return {
            "final_answer": "**Căn cứ trích xuất trực tiếp từ quy chế ICTU:**\n- ...",
            "retrieved_chunks": [{"content": "Điều 2."}],
            "strategy": "HYBRID_SEARCH",
            "retry_count": 0,
            "verification_passed": False,
            "confidence_score": 0.0,
            "latency_by_node": {"router": 5.0},
            "total_tokens": {"total_tokens": 0},
            "trace_logs": [],
        }

    monkeypatch.setattr(ra_mod, "Neo4jClient", _DummyNeo4j)
    monkeypatch.setattr(ra_mod, "run_query", _fake_run_query)

    ds_path = tmp_path / "mini_eval.jsonl"
    rows = [
        {
            "id": f"Q{i}",
            "category": "simple_lookup",
            "expected_strategy": "HYBRID_SEARCH",
            "question": f"Câu hỏi {i}?",
            "ground_truth": "Đáp án.",
        }
        for i in range(1, 6)
    ]
    ds_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    res_dir = tmp_path / "res"
    with pytest.raises(SystemExit) as exc_info:
        run_ablation_study(
            dataset_path=ds_path,
            results_dir=res_dir,
            modes=["naive_rag"],
            skip_ragas=True,
        )

    assert exc_info.value.code == 2
    assert calls["n"] == 4  # 1 clean + 3 consecutive degraded -> abort immediately (Q5 never called)
    out = capsys.readouterr().out
    assert "[CIRCUIT BREAKER ACTIVATED]" in out

    ckpt_lines = (res_dir / "checkpoints" / "naive_rag.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(ckpt_lines) == 1
    assert json.loads(ckpt_lines[0])["id"] == "Q1"
