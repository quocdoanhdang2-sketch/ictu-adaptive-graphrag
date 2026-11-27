"""Unit tests for Phase 1 & 2 Ingestion Upgrades (regulation filter, dedup, temporal regex, Phase C batching)."""

from __future__ import annotations

from pathlib import Path

from src.crawler.crawl_ictu import compute_file_sha256, is_regulation_document
from src.ingestion.kg_builder import (
    BACKOFF_SCHEDULE_SECONDS,
    BATCH_SEMANTIC_EXTRACTION_PROMPT,
    BatchArticleSemantics,
    ClauseSemantics,
    ExtractedEntityItem,
    group_chunks_by_article,
    parse_args,
)
from src.ingestion.legal_chunker import chunk_legal_markdown, extract_temporal_relations


def test_regulation_filter_accepts_normative_and_rejects_noise() -> None:
    # Should KEEP
    assert is_regulation_document("Quyết định 1117/QĐ-ĐHCNTT&TT ban hành Quy định đào tạo đại học")[0] is True
    assert is_regulation_document("Quy chế đánh giá điểm rèn luyện sinh viên ICTU")[0] is True
    assert is_regulation_document("Hướng dẫn xét học bổng khuyến khích học tập")[0] is True

    # Should REJECT non-regulation noise
    assert is_regulation_document("Thông báo lịch thi kết thúc học phần học kỳ 1")[0] is False
    assert is_regulation_document("Thông báo nghỉ lễ 30/4 và 1/5 năm 2026")[0] is False
    assert is_regulation_document("Danh sách sinh viên đủ điều kiện xét tốt nghiệp đợt 1")[0] is False
    assert is_regulation_document("Thời khóa biểu học kỳ 2 năm học 2025-2026")[0] is False


def test_content_sha256_duplicate_detection(tmp_path: Path) -> None:
    f1 = tmp_path / "doc_a.pdf"
    f2 = tmp_path / "doc_b.pdf"
    f3 = tmp_path / "doc_c.pdf"
    f1.write_bytes(b"%PDF-1.4 identical content bytes" * 50)
    f2.write_bytes(b"%PDF-1.4 identical content bytes" * 50)
    f3.write_bytes(b"%PDF-1.4 different content bytes" * 50)

    assert compute_file_sha256(f1) == compute_file_sha256(f2)
    assert compute_file_sha256(f1) != compute_file_sha256(f3)


def test_temporal_relations_regex_extraction() -> None:
    text = (
        "Quyết định này có hiệu lực kể từ ngày 01/09/2025, thay thế Quyết định số 112/QĐ-ĐHCNTT&TT, "
        "sửa đổi, bổ sung một số điều của Quy chế số 488/QĐ-ĐHCNTT&TT và bãi bỏ Quyết định 25/2006/QĐ-BGDĐT. "
        "Các quy định trước đây hết hiệu lực kể từ ngày 01 tháng 09 năm 2025."
    )
    rels = extract_temporal_relations(text)
    pairs = {(r.action, r.target_doc, r.effective_date) for r in rels}

    assert ("thay_the", "112/QĐ-ĐHCNTT&TT", None) in pairs
    assert ("sua_doi_bo_sung", "488/QĐ-ĐHCNTT&TT", None) in pairs
    assert ("bai_bo", "25/2006/QĐ-BGDĐT", None) in pairs
    assert ("co_hieu_luc", None, "01/09/2025") in pairs
    assert ("het_hieu_luc", None, "01 tháng 09 năm 2025") in pairs

    # Also verify temporal_relations is populated during full chunk_legal_markdown
    chunks = chunk_legal_markdown(f"### Điều 30. Hiệu lực thi hành\n1. {text}", doc_id="D_NEW", doc_title="QĐ mới")
    assert len(chunks) == 1
    assert len(chunks[0].temporal_relations) >= 4


def test_phase_c_article_batching_and_cli_phase_c_only() -> None:
    chunks = [
        {"node_id": f"DOC1_D1_K{i}", "doc_id": "DOC1", "article_number": "1", "content": f"K{i}"}
        for i in range(1, 7)  # 6 clauses in Điều 1 -> splits into [4, 2]
    ] + [
        {"node_id": "DOC1_D2_K1", "doc_id": "DOC1", "article_number": "2", "content": "D2K1"},
        {"node_id": "DOC1_D2_K2", "doc_id": "DOC1", "article_number": "2", "content": "D2K2"},
    ]
    batches = group_chunks_by_article(chunks, max_clauses_per_batch=4)
    assert [len(b) for b in batches] == [4, 2, 2]
    assert batches[0][0]["node_id"] == "DOC1_D1_K1"
    assert batches[1][0]["node_id"] == "DOC1_D1_K5"
    assert batches[2][0]["node_id"] == "DOC1_D2_K1"

    # Verify CLI --phase c-only and backoff schedule
    args = parse_args(["--phase", "c-only", "--batch-clauses", "4"])
    assert args.phase == "c-only"
    assert args.batch_clauses == 4
    assert BACKOFF_SCHEDULE_SECONDS == (5, 15, 30, 60)

    # Verify 3-shot prompt explicitly covers CheTai and NgoaiLe & schema parses cleanly
    assert "cảnh báo" in BATCH_SEMANTIC_EXTRACTION_PROMPT.lower()
    assert "buộc thôi học" in BATCH_SEMANTIC_EXTRACTION_PROMPT.lower()
    assert "trừ trường hợp" in BATCH_SEMANTIC_EXTRACTION_PROMPT.lower()
    parsed = BatchArticleSemantics(
        clauses=[
            ClauseSemantics(
                node_id="DOC1_D15_K1",
                che_tai=[ExtractedEntityItem(name="Buộc thôi học")],
                ngoai_le=[ExtractedEntityItem(name="Trừ trường hợp diện chính sách")],
            )
        ]
    )
    assert parsed.clauses[0].che_tai[0].name == "Buộc thôi học"
    assert parsed.clauses[0].ngoai_le[0].name == "Trừ trường hợp diện chính sách"
