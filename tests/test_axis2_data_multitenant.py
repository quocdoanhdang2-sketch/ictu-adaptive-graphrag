"""Unit Tests for Axis 2 (Table-to-SQL, Multi-Tenant Hierarchical KG & Incremental Sync)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.agent_skills.structured_table_skill import (
    format_table_hit_note,
    query_structured_tables,
)
from src.graph.multi_tenant import infer_hierarchy_and_tenant, resolve_tenant_precedence
from src.ingestion.incremental_sync import load_manifest, run_incremental_sync
from src.ingestion.table_to_sql import (
    DEFAULT_CHUNKS_PATH,
    build_structured_table_store,
)


def test_table_to_sql_and_structured_table_skill(tmp_path: Path) -> None:
    chunks_path = tmp_path / "chunks.jsonl"
    sample_chunks = [
        {
            "node_id": "QD488_D8_K1",
            "doc_id": "QD488",
            "breadcrumb": "[QĐ 488/QĐ-ĐHCNTT&TT > Điều 8 > Khoản 1]",
            "content": (
                "Điều 8. Điều kiện đạt HB KKHT\n"
                "| STT | Điểm học tập thang 4 | Điểm rèn luyện | Xếp loại HB KKHT |\n"
                "| :---: | :--- | :---: | :---: |\n"
                "| 1 | Xuất sắc: 3.60 - 4.00 | Xuất sắc | Xuất sắc |\n"
                "| 2 | Giỏi: 3.20 - 3.59 | Tốt | Giỏi |\n"
                "| 3 | Khá: 2.50 - 3.19 | Khá | Khá |\n"
            ),
        },
        {
            "node_id": "QD580_D22_K2",
            "doc_id": "QD580",
            "breadcrumb": "[QĐ 580/QĐ-ĐHCNTT&TT > Điều 22 > Khoản 2]",
            "content": (
                "Bảng quy đổi thang điểm 10 sang điểm chữ và điểm hệ 4:\n"
                "| Thang điểm 10 | Điểm chữ | Điểm hệ 4 |\n"
                "|---|---|---|\n"
                "| 8.5 - 10.0 | A | 4.0 |\n"
                "| 7.0 - 7.9 | B | 3.0 |\n"
            ),
        },
    ]
    chunks_path.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in sample_chunks) + "\n", encoding="utf-8")

    db_path = tmp_path / "tables.sqlite"
    stats = build_structured_table_store(chunks_path=chunks_path, db_path=db_path)
    assert stats["tables_indexed"] == 2
    assert stats["by_type"]["scholarship"] == 1
    assert stats["by_type"]["grading_scale"] == 1

    hits = query_structured_tables("Xếp loại học bổng HB KKHT 3.60", db_path=db_path, top_k=3)
    assert len(hits) >= 1
    assert hits[0]["table_type"] == "scholarship"
    assert "Bảng cấu trúc (scholarship)" in format_table_hit_note(hits[0])

    # Also verify real chunks.jsonl extraction if present in workspace
    if DEFAULT_CHUNKS_PATH.exists():
        real_db = tmp_path / "real_tables.sqlite"
        real_stats = build_structured_table_store(chunks_path=DEFAULT_CHUNKS_PATH, db_path=real_db)
        assert real_stats["tables_indexed"] >= 10
        real_hits = query_structured_tables("học bổng HB KKHT Xuất sắc", db_path=real_db, top_k=3)
        assert len(real_hits) >= 1


def test_multi_tenant_3tier_precedence_and_isolation() -> None:
    lvl_moet, tid_moet = infer_hierarchy_and_tenant("ICTU_08_2021_TT_BGDĐT", "08/2021/TT-BGDĐT", "Quy chế Bộ GD&ĐT")
    assert (lvl_moet, tid_moet) == ("NATIONAL_MOET", "shared")

    lvl_tnu, tid_tnu = infer_hierarchy_and_tenant("ICTU_135_Q_HTN", "135/QĐ-ĐHTN", "Quy định Đại học Thái Nguyên")
    assert (lvl_tnu, tid_tnu) == ("REGIONAL_TNU", "shared")

    lvl_ictu, tid_ictu = infer_hierarchy_and_tenant("ICTU_488_Q_HCNTT_TT", "488/QĐ-ĐHCNTT&TT", "Quy định học bổng ICTU")
    assert (lvl_ictu, tid_ictu) == ("UNIVERSITY_ICTU", "ictu")

    chunks = [
        {
            "node_id": "MOET_HB_1",
            "doc_id": "TT_35_BGDĐT",
            "doc_title": "Thông tư học bổng Bộ GD&ĐT",
            "level": "NATIONAL_MOET",
            "tenant_id": "shared",
            "status": "active",
            "content": "Khung học bổng khuyến khích học tập chung.",
        },
        {
            "node_id": "ICTU_HB_1",
            "doc_id": "QD_488_ICTU",
            "doc_title": "Quy định học bổng khuyến khích học tập ICTU",
            "level": "UNIVERSITY_ICTU",
            "tenant_id": "ictu",
            "status": "active",
            "content": "Mức học bổng khuyến khích học tập riêng của ICTU.",
        },
        {
            "node_id": "TNUT_HB_1",
            "doc_id": "QD_TNUT_01",
            "doc_title": "Quy định học bổng TNUT",
            "level": "UNIVERSITY_ICTU",
            "tenant_id": "tnut",
            "status": "active",
            "content": "Quy định riêng của Đại học Kỹ thuật Công nghiệp.",
        },
        {
            "node_id": "TNU_GRAD_1",
            "doc_id": "QD_135_DHTN",
            "doc_title": "Quy định tốt nghiệp Đại học Thái Nguyên",
            "level": "REGIONAL_TNU",
            "tenant_id": "shared",
            "status": "active",
            "content": "Khung xét tốt nghiệp chung của Đại học Thái Nguyên.",
        },
    ]

    res = resolve_tenant_precedence(chunks, tenant_id="ictu")
    resolved_ids = [c["node_id"] for c in res["resolved_chunks"]]
    overridden_ids = [c["node_id"] for c in res["overridden_chunks"]]

    # ICTU scholarship overrides MOET scholarship; TNUT is isolated out; TNU graduation is inherited
    assert "ICTU_HB_1" in resolved_ids
    assert "TNU_GRAD_1" in resolved_ids
    assert "TNUT_HB_1" not in resolved_ids
    assert "MOET_HB_1" in overridden_ids
    assert res["resolved_chunks"][0]["node_id"] == "ICTU_HB_1"


def test_incremental_sync_delta_commit_and_regression_gate_rollback(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "doc1.pdf").write_bytes(b"pdf-content-v1")
    (raw_dir / "doc2.pdf").write_bytes(b"pdf-content-2")

    manifest_path = raw_dir / "sync_manifest.json"
    report_path = tmp_path / "sync_gate_report.json"

    def _passing_gate(**kwargs: Any) -> dict[str, Any]:
        return {"all_passed": True, "passed": 6, "total": 6}

    def _failing_gate(**kwargs: Any) -> dict[str, Any]:
        return {"all_passed": False, "passed": 5, "total": 6}

    # 1. First sync: 2 added -> committed
    r1 = run_incremental_sync(
        raw_dir=raw_dir,
        manifest_path=manifest_path,
        gate_report_path=report_path,
        dry_run=False,
        harness_fn=_passing_gate,
    )
    assert r1["status"] == "committed"
    assert sorted(r1["delta"]["added"]) == ["doc1.pdf", "doc2.pdf"]
    saved_v1 = load_manifest(manifest_path)["files"]["doc1.pdf"]["sha256"]

    # 2. Second sync with no changes -> up_to_date
    r2 = run_incremental_sync(
        raw_dir=raw_dir,
        manifest_path=manifest_path,
        gate_report_path=report_path,
        dry_run=False,
        harness_fn=_passing_gate,
    )
    assert r2["status"] == "up_to_date"
    assert r2["delta"]["has_changes"] is False

    # 3. Modify doc1.pdf but Regression Gate fails -> rollback manifest to v1!
    (raw_dir / "doc1.pdf").write_bytes(b"pdf-content-v2-corrupted")
    r3 = run_incremental_sync(
        raw_dir=raw_dir,
        manifest_path=manifest_path,
        gate_report_path=report_path,
        dry_run=False,
        harness_fn=_failing_gate,
    )
    assert r3["status"] == "rolled_back"
    assert r3["rolled_back"] is True
    assert r3["delta"]["modified"] == ["doc1.pdf"]
    assert load_manifest(manifest_path)["files"]["doc1.pdf"]["sha256"] == saved_v1
    assert report_path.exists()
