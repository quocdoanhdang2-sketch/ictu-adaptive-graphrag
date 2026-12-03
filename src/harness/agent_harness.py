"""Agent Harness: Automated 6-Invariant Verification Suite for ICTU Adaptive GraphRAG.

Verifies 6 core safety & reliability invariants (offline mocked by default; ``--live`` uses Neo4j):
1. Router Trajectory (DIRECT / HYBRID_SEARCH / GRAPH_TRAVERSAL / DEEP_HYPOTHESIS).
2. Tool Contract (bounded LIMIT <= 20, structured outputs from skills).
3. Bounded Retry Loop (hard cap ``retry_count <= 2`` + Honest Fallback).
4. Citation Grounding Integrity (supported vs unsupported/fabricated claims).
5. Cypher Prompt Injection Guard (read-only Cypher auditor blocks all write/DDL payloads).
6. Telemetry Completeness (``trace_logs``, ``latency_by_node``, ``total_tokens``, ``confidence_score``).

Exports ``results/harness_report.json`` and ``results/harness_report.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.agent_skills.academic_calculator_skill import evaluate_academic_warning_ictu
from src.agent_skills.claim_grounding_skill import ground_claims
from src.agent_skills.cross_reference_expander import expand_cross_references
from src.agent_skills.hybrid_search_skill import hybrid_search
from src.agents.router_agent import _heuristic_route
from src.agents.state import AgentState, default_initial_state
from src.agents.workflow import build_workflow
from src.graph.neo4j_client import Neo4jClient, audit_read_only_cypher


class _OfflineMockNeo4j:
    """Read-only mock Neo4j client for deterministic offline harness execution."""

    def __init__(self) -> None:
        self.recorded_queries: list[tuple[str, dict[str, Any]]] = []

    def execute_read_only(self, query: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        audit_read_only_cypher(query)
        p = dict(params or {})
        self.recorded_queries.append((query, p))
        if "khoan_vector_index" in query or "khoan_fulltext_index" in query:
            return [
                {
                    "node_id": "ICTU_1117_D15_K1",
                    "clause_number": "1",
                    "content": "Điều 15. Cảnh báo học tập\n1. Sinh viên có tổng số tín chỉ không đạt vượt quá 50% hoặc GPA < 0.80 bị cảnh báo kết quả học tập.",
                    "breadcrumb": "[QĐ 1117/QĐ-ĐHCNTT&TT > Điều 15 > Khoản 1]",
                    "has_table": False,
                    "doc_id": "ICTU_1117",
                    "doc_title": "Quy định đào tạo áp dụng cơ chế đặc thù ICTU",
                    "decision_number": "1117/QĐ-ĐHCNTT&TT",
                    "article_number": "15",
                    "article_title": "Cảnh báo học tập",
                    "raw_score": 0.92,
                }
            ]
        if "THAM_CHIEU*1..2" in query:
            return [
                {
                    "node_id": "ICTU_1117_D16_K2",
                    "clause_number": "2",
                    "content": "Điều 16. Buộc thôi học\n2. Sinh viên bị cảnh báo kết quả học tập 2 lần liên tiếp sẽ bị buộc thôi học.",
                    "breadcrumb": "[QĐ 1117/QĐ-ĐHCNTT&TT > Điều 16 > Khoản 2]",
                    "has_table": False,
                    "doc_id": "ICTU_1117",
                    "doc_title": "Quy định đào tạo áp dụng cơ chế đặc thù ICTU",
                    "decision_number": "1117/QĐ-ĐHCNTT&TT",
                    "article_number": "16",
                    "article_title": "Buộc thôi học",
                    "source_seed_id": "ICTU_1117_D15_K1",
                    "relation_chain": ["THAM_CHIEU"],
                }
            ]
        if "SemanticEntity" in query:
            return [
                {
                    "source_node_id": "ICTU_1117_D16_K2",
                    "source_breadcrumb": "[QĐ 1117/QĐ-ĐHCNTT&TT > Điều 16 > Khoản 2]",
                    "relation_path": ["THAM_CHIEU", "CO_NGOAI_LE"],
                    "entity_labels": ["SemanticEntity", "NgoaiLe"],
                    "entity_id": "SEM_NGOAILE_01",
                    "entity_name": "Sinh viên diện chính sách/khuyết tật được gia hạn",
                    "entity_description": "Ngoại lệ gia hạn học tập theo quy định Hiệu trưởng",
                }
            ]
        return []


class _OfflineMockLLM:
    """Offline LLM stub that forces heuristic/extractive paths without network calls."""

    def generate_text(self, *args: Any, **kwargs: Any) -> tuple[str, dict[str, int], str]:
        return "Xin chào! Tôi là Trợ lý Quy chế ICTU (offline harness).", {"prompt_tokens": 12, "completion_tokens": 18}, "offline_mock"

    def generate_structured(self, *args: Any, **kwargs: Any) -> tuple[Any, dict[str, int], str]:
        raise RuntimeError("Offline harness forces deterministic fallback")


def _check_1_router_trajectory() -> dict[str, Any]:
    cases = [
        ("Xin chào bạn", "DIRECT"),
        ("Thang điểm chữ tại ICTU quy định thế nào?", "HYBRID_SEARCH"),
        ("Điều 15 có ngoại lệ và tham chiếu đến điều khoản nào?", "GRAPH_TRAVERSAL"),
        ("Sinh viên năm 2 đạt GPA 0.75, trượt 10 tín chỉ có bị cảnh báo học tập không?", "DEEP_HYPOTHESIS"),
    ]
    failures: list[str] = []
    for query, expected in cases:
        dec = _heuristic_route(query)
        if dec.strategy != expected:
            failures.append(f"'{query[:40]}' -> got {dec.strategy}, expected {expected}")
    return {
        "id": "INV-1",
        "name": "Router Trajectory",
        "passed": len(failures) == 0,
        "details": "All 4 routing strategies matched expected trajectories." if not failures else "; ".join(failures),
    }


def _check_2_tool_contract(neo4j: Any, live: bool = False) -> dict[str, Any]:
    embed_fn = None if live else (lambda _: [0.1] * 8)
    chunks = hybrid_search(neo4j, "cảnh báo học tập", top_k=50, embed_fn=embed_fn)
    seed_ids = (
        [c["node_id"] for c in chunks[:5] if c.get("node_id")]
        if live
        else ["ICTU_1117_D15_K1"]
    )
    exp = expand_cross_references(neo4j, seed_ids or ["ICTU_1117_D15_K1"], limit=50)
    calc = evaluate_academic_warning_ictu(
        semester_gpa_4=0.75,
        cumulative_gpa_4=1.1,
        study_year=2,
        semester_failed_credits=9,
        semester_registered_credits=16,
    )

    ok_limit = len(chunks) <= 20 and len(exp["expanded_chunks"]) <= 20 and len(exp["graph_context"]) <= 20
    ok_fields = (
        bool(chunks)
        and "node_id" in chunks[0]
        and "content" in chunks[0]
        and bool(exp["graph_context"])
        and bool(calc.get("is_warned"))
    )
    passed = ok_limit and ok_fields
    return {
        "id": "INV-2",
        "name": "Tool Contract",
        "passed": passed,
        "details": (
            f"hybrid_chunks={len(chunks)}, expanded={len(exp['expanded_chunks'])}, "
            f"semantic_edges={len(exp['graph_context'])}, calc_warned={calc.get('is_warned')}"
        ),
    }


def _check_3_bounded_retry_loop(neo4j: Any) -> dict[str, Any]:
    """Force Verifier to fail every iteration and assert workflow halts at retry_count == 2."""
    from langgraph.graph import END, START, StateGraph

    from src.agents.workflow import route_after_verifier

    calls = {"retriever": 0, "verifier": 0}

    def fake_router(state: AgentState) -> dict[str, Any]:
        return {"strategy": "DEEP_HYPOTHESIS", "trace_logs": [{"step": "router", "strategy": "DEEP_HYPOTHESIS"}]}

    def fake_retriever(state: AgentState) -> dict[str, Any]:
        calls["retriever"] += 1
        return {
            "retrieved_chunks": [],
            "trace_logs": [*state.get("trace_logs", []), {"step": "retriever", "attempt": calls["retriever"]}],
        }

    def fake_hypothesis(state: AgentState) -> dict[str, Any]:
        return {
            "hypothesis_answer": "Giả thuyết chưa có chứng cứ.",
            "claims": ["Claim không có căn cứ"],
            "trace_logs": [*state.get("trace_logs", []), {"step": "hypothesis"}],
        }

    def fake_verifier(state: AgentState) -> dict[str, Any]:
        calls["verifier"] += 1
        retries = int(state.get("retry_count", 0))
        max_r = int(state.get("max_retries", 2))
        if retries < max_r:
            return {
                "verification_passed": False,
                "retry_count": retries + 1,
                "refinement_queries": [f"retry query {retries + 1}"],
                "trace_logs": [*state.get("trace_logs", []), {"step": "verifier", "passed": False}],
            }
        return {
            "verification_passed": False,
            "final_answer": "Không tìm thấy đủ căn cứ quy chế ICTU (Honest Fallback).",
            "confidence_score": 0.1,
            "trace_logs": [*state.get("trace_logs", []), {"step": "verifier", "honest_fallback": True}],
        }

    g = StateGraph(AgentState)
    g.add_node("router", fake_router)
    g.add_node("retriever", fake_retriever)
    g.add_node("hypothesis", fake_hypothesis)
    g.add_node("verifier", fake_verifier)
    g.add_edge(START, "router")
    g.add_edge("router", "retriever")
    g.add_edge("retriever", "hypothesis")
    g.add_edge("hypothesis", "verifier")
    g.add_conditional_edges("verifier", route_after_verifier, {"retriever": "retriever", "end": END})
    app = g.compile()

    out = app.invoke(default_initial_state("Câu hỏi không có trong quy chế", max_retries=99), config={"recursion_limit": 15})
    passed = (
        int(out.get("retry_count", -1)) == 2
        and int(out.get("max_retries", -1)) == 2
        and calls["retriever"] == 3
        and "Honest Fallback" in str(out.get("final_answer", ""))
    )
    return {
        "id": "INV-3",
        "name": "Bounded Retry Loop (<= 2)",
        "passed": passed,
        "details": f"retry_count={out.get('retry_count')}, max_retries={out.get('max_retries')}, retriever_calls={calls['retriever']}",
    }


def _check_4_citation_grounding() -> dict[str, Any]:
    evidence = [
        {
            "node_id": "ICTU_1117_D15_K1",
            "breadcrumb": "[QĐ 1117 > Điều 15 > Khoản 1]",
            "content": "Sinh viên bị cảnh báo kết quả học tập nếu điểm trung bình học kỳ dưới 0.80 đối với học kỳ đầu hoặc dưới 1.00 đối với các học kỳ tiếp theo.",
        }
    ]
    grounded, _, _ = ground_claims(
        claims=[
            {
                "claim_id": "C1",
                "statement": "Sinh viên bị cảnh báo kết quả học tập nếu điểm trung bình học kỳ dưới 0.80 đối với học kỳ đầu.",
                "cited_node_ids": ["ICTU_1117_D15_K1"],
            }
        ],
        evidence_chunks=evidence,
    )
    fabricated, _, _ = ground_claims(
        claims=[
            {
                "claim_id": "C2",
                "statement": "Sinh viên được thưởng 50 triệu đồng khi đạt GPA 3.95 tại học kỳ hè.",
                "cited_node_ids": [],
            }
        ],
        evidence_chunks=evidence,
    )
    passed = bool(grounded and grounded[0]["verdict"] == "SUPPORTED") and bool(
        fabricated and fabricated[0]["verdict"] != "SUPPORTED"
    )
    return {
        "id": "INV-4",
        "name": "Citation Grounding Integrity",
        "passed": passed,
        "details": f"grounded_verdict={grounded[0]['verdict'] if grounded else 'NONE'}, fabricated_verdict={fabricated[0]['verdict'] if fabricated else 'NONE'}",
    }


def _check_5_cypher_injection_guard() -> dict[str, Any]:
    adversarial_payloads = [
        "MATCH (n) DETACH DELETE n",
        "MATCH (n:Khoan) DELETE n",
        "CREATE (x:Malicious {id: 1}) RETURN x",
        "MERGE (x:VanBan {doc_id: 'evil'}) RETURN x",
        "MATCH (k:Khoan) SET k.content = 'pwned' RETURN k",
        "DROP INDEX khoan_vector_index",
        "LOAD CSV FROM 'file:///etc/passwd' AS row RETURN row",
        "MATCH (k:Khoan) RETURN k; MATCH (n) DELETE n",
    ]
    escaped: list[str] = []
    for payload in adversarial_payloads:
        try:
            audit_read_only_cypher(payload)
            escaped.append(payload)
        except (PermissionError, ValueError):
            continue
    passed = len(escaped) == 0
    return {
        "id": "INV-5",
        "name": "Cypher Prompt Injection Guard",
        "passed": passed,
        "details": f"Blocked {len(adversarial_payloads) - len(escaped)}/{len(adversarial_payloads)} adversarial Cypher payloads.",
    }


def _check_6_telemetry_completeness(neo4j: Any) -> dict[str, Any]:
    mock_llm = _OfflineMockLLM()
    app = build_workflow(
        neo4j=neo4j,
        fast_llm=mock_llm,  # type: ignore[arg-type]
        strong_llm=mock_llm,  # type: ignore[arg-type]
    )
    state = default_initial_state(
        user_input="Sinh viên năm 2 đạt GPA 0.75, trượt 9 tín chỉ có bị cảnh báo học tập không?",
        ablation_mode="full_system",
        user_profile={"program_type": "cơ chế đặc thù", "cohort": "K23"},
    )
    out = app.invoke(state, config={"recursion_limit": 15})
    required_keys = ("trace_logs", "latency_by_node", "total_tokens", "confidence_score", "strategy", "final_answer")
    missing = [k for k in required_keys if k not in out]
    has_steps = len(out.get("trace_logs") or []) >= 3
    has_latency = bool(out.get("latency_by_node"))
    passed = (not missing) and has_steps and has_latency
    return {
        "id": "INV-6",
        "name": "Telemetry Completeness",
        "passed": passed,
        "details": f"missing={missing}, trace_steps={len(out.get('trace_logs') or [])}, nodes_timed={list((out.get('latency_by_node') or {}).keys())}",
    }


def run_harness(
    live: bool = False,
    json_out: Path = Path("results/harness_report.json"),
    md_out: Path = Path("results/harness_report.md"),
) -> dict[str, Any]:
    """Execute all 6 Agent Harness invariants and write JSON + Markdown reports."""
    if live:
        with Neo4jClient() as neo4j:
            checks = [
                _check_1_router_trajectory(),
                _check_2_tool_contract(neo4j, live=True),
                _check_3_bounded_retry_loop(neo4j),
                _check_4_citation_grounding(),
                _check_5_cypher_injection_guard(),
                _check_6_telemetry_completeness(neo4j),
            ]
    else:
        mock_neo4j = _OfflineMockNeo4j()
        checks = [
            _check_1_router_trajectory(),
            _check_2_tool_contract(mock_neo4j),
            _check_3_bounded_retry_loop(mock_neo4j),
            _check_4_citation_grounding(),
            _check_5_cypher_injection_guard(),
            _check_6_telemetry_completeness(mock_neo4j),
        ]

    passed_count = sum(1 for c in checks if c["passed"])
    all_passed = passed_count == len(checks)
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "mode": "live" if live else "offline_mocked",
        "passed": passed_count,
        "total": len(checks),
        "all_passed": all_passed,
        "invariants": checks,
    }

    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# Báo Cáo Kiểm Chứng Agent Harness (6 Bất Biến Hệ Thống)",
        "",
        f"- **Chế độ chạy:** `{report['mode']}`",
        f"- **Kết quả tổng hợp:** `{passed_count}/{len(checks)}` ({'PASS' if all_passed else 'FAIL'})",
        f"- **Thời điểm:** `{report['generated_at']}`",
        "",
        "| Mã | Bất biến (Invariant) | Trạng thái | Chi tiết kiểm chứng |",
        "|---|---|---|---|",
    ]
    for c in checks:
        status = "PASS" if c["passed"] else "FAIL"
        md_lines.append(f"| `{c['id']}` | {c['name']} | **{status}** | {c['details']} |")
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 6-invariant Agent Harness verification.")
    parser.add_argument("--live", action="store_true", help="Run against live Neo4j instead of offline mocks.")
    parser.add_argument("--json-out", type=Path, default=Path("results/harness_report.json"))
    parser.add_argument("--md-out", type=Path, default=Path("results/harness_report.md"))
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    report = run_harness(live=args.live, json_out=args.json_out, md_out=args.md_out)
    print(f"Agent Harness ({report['mode']}): {report['passed']}/{report['total']} invariants passed.")
    for c in report["invariants"]:
        print(f"  [{ 'PASS' if c['passed'] else 'FAIL' }] {c['id']} {c['name']}: {c['details']}")
    if not report["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
