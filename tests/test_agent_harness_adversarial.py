"""Adversarial, Security & Regression Tests for Agent Harness and Package 2 Fixes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.agent_skills.cross_reference_expander import expand_cross_references
from src.app import api as api_module
from src.app.demo_cache import DemoCache, make_cache_key
from src.harness.agent_harness import run_harness
from src.ingestion.legal_chunker import chunk_legal_markdown, resolve_document_title


def test_agent_harness_offline_passes_all_6_invariants(tmp_path: Path) -> None:
    json_out = tmp_path / "harness_report.json"
    md_out = tmp_path / "harness_report.md"
    report = run_harness(live=False, json_out=json_out, md_out=md_out)

    assert report["all_passed"] is True
    assert report["passed"] == 6
    assert report["total"] == 6
    assert json_out.exists()
    assert md_out.exists()
    assert "6/6" in md_out.read_text(encoding="utf-8")


def test_cross_reference_expander_uses_2hop_semantic_cypher() -> None:
    captured_queries: list[str] = []

    class _FakeNeo4j:
        def execute_read_only(self, query: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
            captured_queries.append(query)
            if "SemanticEntity" in query:
                return [
                    {
                        "source_node_id": "DOC_D16_K1",
                        "source_breadcrumb": "[QĐ 1117 > Điều 16 > Khoản 1]",
                        "relation_path": ["THAM_CHIEU", "CO_NGOAI_LE"],
                        "entity_labels": ["SemanticEntity", "NgoaiLe"],
                        "entity_id": "SEM_NL_1",
                        "entity_name": "Ngoại lệ diện chính sách",
                        "entity_description": "Được gia hạn học tập",
                    }
                ]
            return []

    out = expand_cross_references(_FakeNeo4j(), ["DOC_D15_K1"], limit=10)  # type: ignore[arg-type]
    assert len(captured_queries) == 2
    assert "[:THAM_CHIEU*0..1]->(target)" in captured_queries[1]
    assert "OPTIONAL MATCH (target)-[:CHUA]->(sub_k:Khoan)" in captured_queries[1]
    assert out["graph_context"][0]["relation_path"] == "THAM_CHIEU -> CO_NGOAI_LE"


def test_legal_chunker_generic_title_and_multiline_dieu() -> None:
    md = (
        "CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM\n"
        "Độc lập - Tự do - Hạnh phúc\n\n"
        "# QUY ĐỊNH VỀ ĐÁNH GIÁ ĐIỂM RÈN LUYỆN SINH VIÊN ICTU\n\n"
        "điều 1.\n"
        "Phạm vi điều chỉnh\n"
        "1. Quy định này áp dụng cho toàn thể sinh viên chính quy ICTU.\n"
    )
    resolved = resolve_document_title("Xem tại đây", md)
    assert "ĐÁNH GIÁ ĐIỂM RÈN LUYỆN" in resolved.upper()

    chunks = chunk_legal_markdown(md, doc_id="ICTU_DRL", doc_title="Xem tại đây")
    assert len(chunks) == 1
    assert chunks[0].article_number == "1"
    assert chunks[0].article_title == "Phạm vi điều chỉnh"
    assert chunks[0].clause_number == "1"
    assert "ĐÁNH GIÁ ĐIỂM RÈN LUYỆN" in chunks[0].doc_title.upper()


def test_demo_cache_isolates_multiturn_history(tmp_path: Path) -> None:
    k1 = make_cache_key("Mức này áp dụng sao?", "full_system", {"cohort": "K23"}, [{"role": "user", "content": "Học bổng loại Giỏi"}])
    k2 = make_cache_key("Mức này áp dụng sao?", "full_system", {"cohort": "K23"}, [{"role": "user", "content": "Cảnh báo học tập"}])
    assert k1 != k2

    cache = DemoCache(db_path=tmp_path / "cache.sqlite", enabled=True)
    cache.set(
        "Mức này áp dụng sao?",
        "full_system",
        {"cohort": "K23"},
        {"final_answer": "Trả lời về học bổng"},
        chat_history=[{"role": "user", "content": "Học bổng loại Giỏi"}],
    )
    hit = cache.get(
        "Mức này áp dụng sao?",
        "full_system",
        {"cohort": "K23"},
        chat_history=[{"role": "user", "content": "Học bổng loại Giỏi"}],
    )
    miss = cache.get(
        "Mức này áp dụng sao?",
        "full_system",
        {"cohort": "K23"},
        chat_history=[{"role": "user", "content": "Cảnh báo học tập"}],
    )
    assert hit is not None and hit["final_answer"] == "Trả lời về học bổng"
    assert miss is None


def test_api_session_histories_lru_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    api_module._SESSION_HISTORIES.clear()
    for i in range(215):
        h = api_module._get_session_history(f"sess_{i}")
        h.append({"role": "user", "content": f"q{i}"})
    assert len(api_module._SESSION_HISTORIES) == 200
    assert "sess_0" not in api_module._SESSION_HISTORIES
    assert "sess_214" in api_module._SESSION_HISTORIES
    api_module._SESSION_HISTORIES.clear()
