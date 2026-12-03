"""Unit tests for Vietnamese legal document chunker (src/ingestion/legal_chunker.py)."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

from src.ingestion.legal_chunker import (
    chunk_legal_markdown,
    extract_amendments,
    extract_cross_references,
    run_chunker,
)

SAMPLE_REGULATION_MD = """\
# QUY CHẾ ĐÀO TẠO TRÌNH ĐỘ ĐẠI HỌC

## CHƯƠNG I: QUY ĐỊNH CHUNG

### Điều 1. Phạm vi điều chỉnh và đối tượng áp dụng
Quy chế này quy định tổ chức và quản lý đào tạo trình độ đại học tại Trường Đại học Công nghệ Thông tin và Truyền thông.

### Điều 2. Cách tính điểm và xếp loại học lực
1. Điểm học phần được quy đổi theo bảng thang điểm sau:

| Thang điểm 10 | Điểm chữ | Thang điểm 4 |
|---|---|---|
| 8.5 - 10.0 | A | 4.0 |
| 7.0 - 8.4 | B | 3.0 |
| 5.5 - 6.9 | C | 2.0 |
| 4.0 - 5.4 | D | 1.0 |
| < 4.0 | F | 0.0 |

2. Sinh viên được xét học bổng khuyến khích học tập theo Khoản 2 Điều 14 của Quy chế này và quy định tại Điều 8 nếu đạt đủ các tiêu chuẩn sau:
a) Điểm trung bình chung học kỳ đạt từ 2.50 trở lên;
b) Điểm rèn luyện đạt từ loại Khá trở lên;
đ) Không bị kỷ luật từ mức khiển trách trở lên.

## CHƯƠNG II: TỔ CHỨC ĐÀO TẠO

### Điều 8. Điều kiện xét học bổng
1. Sinh viên thuộc diện ưu tiên được áp dụng quy định tại điểm a khoản 1 Điều 2.
2. Quy định này sửa đổi, bổ sung Điều 5 và thay thế Quyết định số 112/QĐ-ĐHCNTT&TT ngày 15/03/2021.
"""


def test_unicode_nfd_normalized_to_nfc() -> None:
    nfd_text = unicodedata.normalize("NFD", SAMPLE_REGULATION_MD)
    chunks = chunk_legal_markdown(
        markdown_text=nfd_text,
        doc_id="ICTU_TEST_01",
        doc_title=unicodedata.normalize("NFD", "Quy chế đào tạo"),
    )
    assert len(chunks) > 0
    for ch in chunks:
        assert unicodedata.is_normalized("NFC", ch.content)
        assert unicodedata.is_normalized("NFC", ch.breadcrumb)
        assert unicodedata.is_normalized("NFC", ch.doc_title)


def test_hierarchy_and_breadcrumbs() -> None:
    chunks = chunk_legal_markdown(
        markdown_text=SAMPLE_REGULATION_MD,
        doc_id="ICTU_QDDT",
        doc_title="Quy chế đào tạo ICTU",
        decision_number="488/QĐ-ĐHCNTT&TT",
        category="dao_tao_noi_bo",
    )
    by_id = {c.node_id: c for c in chunks}

    # Điều 1 has no numbered clauses -> defaults to Khoản 0
    assert "ICTU_QDDT_D1_K0" in by_id
    d1 = by_id["ICTU_QDDT_D1_K0"]
    assert d1.chapter_number == "I"
    assert d1.article_number == "1"
    assert d1.clause_number == "0"
    assert d1.breadcrumb == "[Quy chế đào tạo ICTU > Chương I > Điều 1 > Khoản 0]"

    # Điều 2 Khoản 1 has Markdown table preserved intact
    assert "ICTU_QDDT_D2_K1" in by_id
    d2k1 = by_id["ICTU_QDDT_D2_K1"]
    assert d2k1.has_table is True
    assert "| Thang điểm 10 | Điểm chữ | Thang điểm 4 |" in d2k1.content
    assert "| < 4.0 | F | 0.0 |" in d2k1.content
    assert d2k1.breadcrumb == "[Quy chế đào tạo ICTU > Chương I > Điều 2 > Khoản 1]"

    # Điều 2 Khoản 2 keeps Điểm a), b), đ) attached
    assert "ICTU_QDDT_D2_K2" in by_id
    d2k2 = by_id["ICTU_QDDT_D2_K2"]
    assert d2k2.points == ["a", "b", "đ"]
    assert "đ) Không bị kỷ luật" in d2k2.content

    # Điều 8 belongs to Chương II
    assert "ICTU_QDDT_D8_K1" in by_id
    assert by_id["ICTU_QDDT_D8_K1"].chapter_number == "II"
    assert by_id["ICTU_QDDT_D8_K1"].breadcrumb == "[Quy chế đào tạo ICTU > Chương II > Điều 8 > Khoản 1]"


def test_cross_reference_extraction() -> None:
    text = (
        "Áp dụng theo Khoản 2 Điều 14 của Quy chế này, quy định tại Điều 8, "
        "và điểm a khoản 1 Điều 2 của Quyết định số 112/QĐ-ĐHCNTT&TT."
    )
    refs = extract_cross_references(text, self_article="99")
    tuples = {(r.target_point, r.target_clause, r.target_article, r.target_doc) for r in refs}
    assert (None, "2", "14", None) in tuples
    assert (None, None, "8", None) in tuples
    assert ("a", "1", "2", "112/QĐ-ĐHCNTT&TT") in tuples


def test_amendment_signal_extraction() -> None:
    text = (
        "Quy định này sửa đổi, bổ sung Điều 5, bãi bỏ khoản 3 Điều 9 "
        "và thay thế Quyết định số 112/QĐ-ĐHCNTT&TT."
    )
    signals = extract_amendments(text)
    actions = {(s.action, s.target_clause, s.target_article, s.target_doc) for s in signals}
    assert ("sua_doi_bo_sung", None, "5", None) in actions
    assert ("bai_bo", "3", "9", None) in actions
    assert ("thay_the", None, None, "112/QĐ-ĐHCNTT&TT") in actions


def test_oversized_table_splits_with_repeated_header() -> None:
    rows = "\n".join(
        f"| {i} | Học phần mẫu số {i} thuộc chuyên ngành Kỹ thuật phần mềm và Hệ thống thông tin | {i % 4 + 1} |"
        for i in range(1, 55)
    )
    md = f"""\
### Điều 10. Danh mục học phần
1. Danh mục học phần bắt buộc:

| STT | Tên học phần | Số tín chỉ |
|---|---|---|
{rows}
"""
    chunks = chunk_legal_markdown(md, doc_id="ICTU_TBL", doc_title="Khung chương trình")
    assert len(chunks) >= 2
    for idx, ch in enumerate(chunks, start=1):
        assert ch.has_table is True
        assert ch.table_part_index == idx
        assert "| STT | Tên học phần | Số tín chỉ |" in ch.content
        assert "|---|---|---|" in ch.content


def test_run_chunker_exports_jsonl(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    parsed_dir = tmp_path / "parsed_md"
    raw_dir.mkdir()
    parsed_dir.mkdir()

    (raw_dir / "metadata.json").write_text(
        json.dumps(
            [
                {
                    "doc_id": "ICTU_DEMO",
                    "title": "Quy chế đào tạo ICTU",
                    "decision_number": "488/QĐ-ĐHCNTT&TT",
                    "category": "dao_tao_noi_bo",
                    "source_url": "https://ictu.edu.vn/demo.pdf",
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (parsed_dir / "ICTU_DEMO.md").write_text(SAMPLE_REGULATION_MD, encoding="utf-8")

    out_jsonl = parsed_dir / "chunks.jsonl"
    stats = run_chunker(raw_dir=raw_dir, parsed_dir=parsed_dir, output_jsonl=out_jsonl)

    assert stats["documents_chunked"] == 1
    assert stats["total_articles"] == 3
    assert stats["total_clauses"] == 5
    assert stats["total_cross_references"] >= 3
    assert stats["total_amendments"] >= 2
    assert out_jsonl.exists()

    lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 5
    assert lines[0]["doc_id"] == "ICTU_DEMO"


def test_sanitize_ocr_repeated_fill_characters() -> None:
    noisy_md = (
        "### Điều 1. Mẫu phiếu thực tập\n"
        f"1. Sinh viên điền họ tên {'.' * 5000} lớp {'_' * 200} và ngày {'…' * 50} nộp khoa.\n"
    )
    chunks = chunk_legal_markdown(noisy_md, doc_id="ICTU_OCR_GUARD", doc_title="Quy định thực tập")
    assert len(chunks) == 1
    content = chunks[0].content
    assert ".........." not in content
    assert "__________" not in content
    assert "…" * 10 not in content
    assert "..." in content
    assert len(content) < 300
