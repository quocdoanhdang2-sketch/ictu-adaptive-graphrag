"""Offline unit tests for Axis 5 (Open Science Dataset Packager & Domain-Agnostic Transfer)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from src.config.domain_loader import DomainConfigLoader, load_active_domain
from src.evaluation.hf_dataset_packager import (
    anonymize_record,
    anonymize_text,
    package_dataset,
    stratified_split,
)


def test_pii_anonymization_and_hf_dataset_packager(tmp_path: Path) -> None:
    sample_text = (
        "Sinh vien ma DTC235160999 lien he so 0987.654.321 hoac "
        "student.demo@example.org de nop don."
    )
    redacted, count = anonymize_text(sample_text)
    assert count == 3
    assert "[REDACTED_STUDENT_ID]" in redacted
    assert "[REDACTED_PHONE]" in redacted
    assert "[REDACTED_EMAIL]" in redacted
    assert "DTC235160999" not in redacted
    assert "0987.654.321" not in redacted
    assert "student.demo@example.org" not in redacted

    gold_path = tmp_path / "gold.jsonl"
    iaa_path = tmp_path / "iaa.json"
    out_dir = tmp_path / "export_hf"

    categories = ["simple_lookup", "cross_reference", "multi_condition_calc"]
    rows = []
    idx = 0
    for cat in categories:
        for i in range(10):
            idx += 1
            rows.append(
                {
                    "id": f"Q_{idx:03d}",
                    "category": cat,
                    "expected_strategy": "GRAPH_TRAVERSAL",
                    "user_profile": {"cohort": "K23"},
                    "chat_history": [],
                    "question": (
                        f"Cau hoi {idx} cua MSSV: SV230001 sdt +84912345678 "
                        f"email test{i}@example.com"
                        if i == 0
                        else f"Cau hoi {idx} ve quy che {cat}?"
                    ),
                    "ground_truth": f"Dap an {idx}.",
                    "source_node_ids": [f"DOC_D{idx}_K1"],
                    "expected_citations": [f"DOC - Dieu {idx}, Khoan 1"],
                }
            )

    with gold_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    iaa_path.write_text(json.dumps({"cohen_kappa": 0.87, "sample_size": 30}), encoding="utf-8")

    stats = package_dataset(gold_path=gold_path, output_dir=out_dir, iaa_path=iaa_path, seed=42)
    assert stats["total_records"] == 30
    assert stats["pii_redactions"] == 9  # 3 categories * 3 PII tokens each
    assert sum(stats["splits"].values()) == 30
    assert stats["splits"]["train"] > stats["splits"]["validation"] > 0
    assert stats["splits"]["test"] > 0
    assert stats["has_inter_annotator_agreement"] is True

    for fname in ("train.jsonl", "validation.jsonl", "test.jsonl", "dataset_stats.json", "README.md"):
        assert (out_dir / fname).exists()

    card_text = (out_dir / "README.md").read_text(encoding="utf-8")
    assert card_text.startswith("---\n")
    frontmatter_raw = card_text.split("---", 2)[1]
    fm = yaml.safe_load(frontmatter_raw)
    assert fm["license"] == "mit"
    assert "vi" in fm["language"]
    assert "question-answering" in fm["task_categories"]
    assert "Dang, Quoc Doanh and Ngo, Quang Minh" in card_text
    assert "@gmail.com" not in card_text.lower()

    # Ensure no PII survived in exported splits
    for split_name in ("train", "validation", "test"):
        text = (out_dir / f"{split_name}.jsonl").read_text(encoding="utf-8")
        assert "@example.com" not in text
        assert "+84912345678" not in text
        assert "SV230001" not in text

    # Direct stratified_split sanity check
    clean_rec, _ = anonymize_record({"nested": [{"note": "DTC235160001"}]})
    assert clean_rec["nested"][0]["note"] == "[REDACTED_STUDENT_ID]"
    splits = stratified_split(rows, train_ratio=0.7, val_ratio=0.15, seed=7)
    assert len(splits["train"]) + len(splits["validation"]) + len(splits["test"]) == 30


def test_domain_agnostic_loader_switches_via_active_domain(monkeypatch: pytest.MonkeyPatch) -> None:
    loader = DomainConfigLoader()
    available = loader.list_available_domains()
    assert "ictu" in available
    assert "labor_law_template" in available

    # Default domain: ICTU
    monkeypatch.delenv("ACTIVE_DOMAIN", raising=False)
    ictu = load_active_domain()
    assert ictu.domain_id == "ictu"
    assert ictu.default_tenant_id == "ictu"
    assert "Trường Đại học Công nghệ Thông tin và Truyền thông" in DomainConfigLoader.expand_abbreviations(
        "Quy định của ICTU về HBKKHT và ĐRL", ictu
    )
    assert DomainConfigLoader.is_normative_document("Quyết định ban hành Quy chế học bổng", ictu) is True
    assert DomainConfigLoader.is_normative_document("Lịch thi cuối kỳ học kỳ 1", ictu) is False
    ictu_profile = DomainConfigLoader.normalize_user_profile({"cohort": "K24"}, ictu)
    assert ictu_profile["cohort"] == "K24"
    assert ictu_profile["program_type"] == "đại trà"

    # Switch domain purely via ACTIVE_DOMAIN=labor_law_template
    monkeypatch.setenv("ACTIVE_DOMAIN", "labor_law_template")
    labor = load_active_domain()
    assert labor.domain_id == "labor_law_template"
    assert labor.hierarchy_levels == ["NATIONAL_STATUTE", "GOVERNMENT_DECREE", "ENTERPRISE_POLICY"]
    expanded = DomainConfigLoader.expand_abbreviations("NLĐ ký HĐLĐ theo BLLĐ và đóng BHXH", labor)
    assert "Người lao động" in expanded
    assert "Hợp đồng lao động" in expanded
    assert "Bộ luật Lao động" in expanded
    assert "Bảo hiểm xã hội" in expanded
    assert DomainConfigLoader.is_normative_document("Nội quy lao động và chế độ làm thêm giờ", labor) is True
    assert DomainConfigLoader.is_normative_document("Thực đơn căng tin tuần này", labor) is False
    labor_profile = DomainConfigLoader.normalize_user_profile({"contract_type": "thử việc"}, labor)
    assert labor_profile["contract_type"] == "thử việc"
    assert "employee_role" in labor_profile
    assert "Phòng Nhân sự" in labor.fallback_message

    with pytest.raises(FileNotFoundError):
        loader.load("nonexistent_domain_xyz")
