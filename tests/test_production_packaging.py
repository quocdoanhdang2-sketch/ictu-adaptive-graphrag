"""Unit tests for Production & Defense Packaging (DemoCache, Chainlit Starters, sync_readme)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from src.app.demo_cache import DemoCache, make_cache_key
from src.app.ui_chainlit import set_starters
from src.evaluation.sync_readme import END_MARKER, START_MARKER, sync_readme


def test_demo_cache_roundtrip_and_profile_isolation(tmp_path: Path) -> None:
    db = tmp_path / "demo_cache.sqlite"
    cache = DemoCache(db_path=db, enabled=True)

    profile_a = {"program_type": "cơ chế đặc thù", "cohort": "K21", "student_year": "3"}
    profile_b = {"program_type": "đại trà", "cohort": "K21", "student_year": "3"}
    assert make_cache_key("Thang điểm?", "full_system", profile_a) != make_cache_key(
        "Thang điểm?", "full_system", profile_b
    )

    sample_state = {
        "final_answer": "Thang điểm A/B/C/D/F [1117/QĐ-ĐHCNTT&TT - Điều 22, Khoản 2]",
        "citations": ["[1117/QĐ-ĐHCNTT&TT - Điều 22, Khoản 2]"],
        "strategy": "HYBRID_SEARCH",
        "confidence_score": 0.96,
        "retry_count": 0,
        "max_retries": 2,
        "verification_passed": True,
        "trace_logs": [{"step": "verifier", "decision": "PASS"}],
        "retrieved_chunks": [{"node_id": "K1", "content": "Nội dung"}],
        "graph_context": [],
        "latency_by_node": {"router": 100.0},
        "total_tokens": {"total_tokens": 500},
    }
    cache.set("Thang điểm?", "full_system", profile_a, sample_state)

    hit = cache.get("  thang   điểm? ", "full_system", profile_a)
    assert hit is not None
    assert hit["final_answer"] == sample_state["final_answer"]
    assert hit["confidence_score"] == 0.96
    assert hit["trace_logs"][0]["decision"] == "PASS"

    # Different user_profile must miss
    assert cache.get("Thang điểm?", "full_system", profile_b) is None

    # Disabled cache always returns None
    disabled = DemoCache(db_path=db, enabled=False)
    assert disabled.get("Thang điểm?", "full_system", profile_a) is None


def test_chainlit_starters_defined() -> None:
    starters = asyncio.run(set_starters())
    assert len(starters) == 4
    labels = [s.label for s in starters]
    assert any("Thang điểm" in lbl for lbl in labels)
    assert any("Cảnh báo" in lbl for lbl in labels)
    assert any("Cơ chế đặc thù" in lbl for lbl in labels)


def test_sync_readme_updates_markers(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(f"# Title\n\n{START_MARKER}\nold\n{END_MARKER}\n\nFooter\n", encoding="utf-8")

    kg_json = tmp_path / "kg_stats.json"
    kg_json.write_text(
        json.dumps(
            {
                "summary": {"total_nodes": 515, "total_edges": 559, "semantic_entity_total": 75},
                "structural_nodes": {"VanBan": 4, "Chuong": 14, "Dieu": 102, "Khoan": 320},
                "semantic_nodes": {"DoiTuong": 28, "DieuKien": 19, "QuyenLoi_NghiaVu": 28, "CheTai": 0, "NgoaiLe": 0},
                "edges_by_type": {"CHUA": 445, "THAM_CHIEU": 33, "SUA_DOI_BO_SUNG": 0},
            }
        ),
        encoding="utf-8",
    )

    ab_csv = tmp_path / "ablation_results.csv"
    ab_csv.write_text(
        "mode,faithfulness,answer_correctness,context_precision,context_recall,avg_latency_sec,avg_tokens\n"
        "naive_rag,0.610,0.580,0.620,0.550,1.20,3100\n"
        "full_system,0.930,0.910,0.890,0.880,3.45,9200\n",
        encoding="utf-8",
    )

    wil_json = tmp_path / "wilcoxon_tests.json"
    wil_json.write_text(
        json.dumps(
            {
                "full_system_vs_naive_rag": {
                    "answer_correctness": {
                        "statistic": 0.0,
                        "p_value": 0.0012,
                        "mean_diff": 0.33,
                        "significant_0_05": True,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    updated = sync_readme(
        readme_path=readme,
        kg_stats_path=kg_json,
        ablation_csv_path=ab_csv,
        wilcoxon_json_path=wil_json,
    )
    assert "515" in updated
    assert "0.930" in updated
    assert "0.0012" in updated
    assert "Footer" in updated
