"""Unit Tests for Two-Annotator Cohen's Kappa Review, Local Adaptive Router & Ablation Helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from src.agents.local_router_trainer import predict_local_strategy, train_local_router
from src.agents.router_agent import make_router_node
from src.agents.state import default_initial_state
from src.evaluation.human_review import (
    compute_kappa_and_export_gold,
    export_review_csvs,
)
from src.evaluation.run_ablation import (
    bootstrap_ci_95,
    compute_citation_grounding_rate,
    format_ragas_question,
)


def test_human_review_export_and_cohen_kappa(tmp_path: Path) -> None:
    draft_path = tmp_path / "ictu_qa_draft.jsonl"
    items = [
        {"id": "Q1", "category": "simple_lookup", "question": "Điểm F là gì?", "ground_truth": "Không đạt.", "expected_strategy": "HYBRID_SEARCH"},
        {"id": "Q2", "category": "cross_reference", "question": "Điều 14 dẫn chiếu Điều 15 thế nào?", "ground_truth": "Theo Điều 15.", "expected_strategy": "GRAPH_TRAVERSAL"},
        {"id": "Q3", "category": "multi_condition_calc", "question": "GPA 0.75 có bị cảnh báo không?", "ground_truth": "Có.", "expected_strategy": "DEEP_HYPOTHESIS"},
        {"id": "Q4", "category": "exception_temporal", "question": "Ngoại lệ của Điều 7 là gì?", "ground_truth": "Học kỳ cuối.", "expected_strategy": "GRAPH_TRAVERSAL"},
    ]
    draft_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n", encoding="utf-8")

    doanh_csv, minh_csv = export_review_csvs(draft_path=draft_path, out_dir=tmp_path)
    assert doanh_csv.exists()
    assert minh_csv.exists()

    # Simulate independent review: Q1-Q3 agree & approve; Q4 disagrees on strategy
    def _fill_csv(path: Path, overrides: dict[str, tuple[str, str, str]]) -> None:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        for r in rows:
            strat, appr, note = overrides[r["id"]]
            r["reviewer_strategy"] = strat
            r["reviewer_approved"] = appr
            r["reviewer_note"] = note
        with path.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    _fill_csv(
        doanh_csv,
        {
            "Q1": ("HYBRID_SEARCH", "1", "ok"),
            "Q2": ("GRAPH_TRAVERSAL", "1", "ok"),
            "Q3": ("DEEP_HYPOTHESIS", "1", "ok"),
            "Q4": ("GRAPH_TRAVERSAL", "1", "ngoại lệ cần đồ thị"),
        },
    )
    _fill_csv(
        minh_csv,
        {
            "Q1": ("HYBRID_SEARCH", "yes", "ok"),
            "Q2": ("GRAPH_TRAVERSAL", "yes", "ok"),
            "Q3": ("DEEP_HYPOTHESIS", "yes", "ok"),
            "Q4": ("HYBRID_SEARCH", "0", "cần kiểm tra lại"),
        },
    )

    agree_json = tmp_path / "agreement.json"
    disagree_md = tmp_path / "disagreements.md"
    gold_jsonl = tmp_path / "gold.jsonl"
    report = compute_kappa_and_export_gold(
        doanh_csv=doanh_csv,
        minh_csv=minh_csv,
        draft_path=draft_path,
        agreement_json_out=agree_json,
        disagreements_md_out=disagree_md,
        gold_out=gold_jsonl,
    )

    assert report["total_reviewed"] == 4
    assert report["consensus_gold_count"] == 3
    assert report["disagreement_count"] == 1
    assert report["strategy_agreement"]["cohen_kappa"] > 0.5
    assert agree_json.exists()
    assert "Q4" in disagree_md.read_text(encoding="utf-8")
    gold_rows = [json.loads(ln) for ln in gold_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [r["id"] for r in gold_rows] == ["Q1", "Q2", "Q3"]


def test_human_review_single_class_perfect_agreement_no_nan(tmp_path: Path) -> None:
    draft_path = tmp_path / "draft.jsonl"
    items = [
        {
            "id": "S1",
            "category": "simple_lookup",
            "question": "Câu 1?",
            "ground_truth": "Đáp án 1.",
            "expected_strategy": "HYBRID_SEARCH",
        },
        {
            "id": "S2",
            "category": "cross_reference",
            "question": "Câu 2?",
            "ground_truth": "Đáp án 2.",
            "expected_strategy": "GRAPH_TRAVERSAL",
        },
    ]
    draft_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n", encoding="utf-8")
    doanh_csv, minh_csv = export_review_csvs(draft_path=draft_path, out_dir=tmp_path)

    for p in (doanh_csv, minh_csv):
        with p.open("r", encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        for r in rows:
            r["reviewer_approved"] = "yes"
        with p.open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    agree_json = tmp_path / "agree.json"
    report = compute_kappa_and_export_gold(
        doanh_csv=doanh_csv,
        minh_csv=minh_csv,
        draft_path=draft_path,
        agreement_json_out=agree_json,
        disagreements_md_out=tmp_path / "disagree.md",
        gold_out=tmp_path / "gold.jsonl",
    )
    raw_json = agree_json.read_text(encoding="utf-8")
    assert "NaN" not in raw_json
    assert report["ground_truth_approval"]["cohen_kappa"] == 1.0
    assert report["approval_agreement_rate"] == 1.0
    assert report["ground_truth_approval"]["note"] == "single_class_perfect_agreement"


def test_local_router_trainer_and_router_mode_local(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds_path = tmp_path / "router_train.jsonl"
    samples = [
        ("Thang điểm chữ A B C D F quy định thế nào?", "HYBRID_SEARCH"),
        ("Mức học phí tín chỉ đại trà là bao nhiêu?", "HYBRID_SEARCH"),
        ("Thời gian đào tạo chuẩn hệ đại học ICTU là mấy năm?", "HYBRID_SEARCH"),
        ("Định nghĩa văn bằng đại học thứ hai là gì?", "HYBRID_SEARCH"),
        ("Điều kiện cấp bằng tốt nghiệp loại Giỏi là gì?", "HYBRID_SEARCH"),
        ("Điểm rèn luyện tối đa mỗi học kỳ là bao nhiêu?", "HYBRID_SEARCH"),
        ("Theo Điều 14 tham chiếu sang Điều 15 có ngoại lệ gì?", "GRAPH_TRAVERSAL"),
        ("Quyết định 580 sửa đổi bổ sung thay thế quy định cũ nào?", "GRAPH_TRAVERSAL"),
        ("Trừ trường hợp sinh viên diện chính sách có ngoại lệ nào theo Điều 7?", "GRAPH_TRAVERSAL"),
        ("Khoản 2 Điều 16 dẫn chiếu đến điều khoản xử lý học vụ nào?", "GRAPH_TRAVERSAL"),
        ("Văn bản sửa đổi bổ sung quy chế đào tạo tín chỉ áp dụng từ khi nào?", "GRAPH_TRAVERSAL"),
        ("Ngoại lệ miễn giảm học phí theo quy định liên văn bản gồm những ai?", "GRAPH_TRAVERSAL"),
        ("Sinh viên năm 2 đạt GPA 0.75 trượt 9 tín chỉ có bị cảnh báo học tập không?", "DEEP_HYPOTHESIS"),
        ("Em đạt CPA 3.35 và điểm rèn luyện 85, đăng ký 16 tín chỉ có đủ điều kiện học bổng không?", "DEEP_HYPOTHESIS"),
        ("Sinh viên nợ 26 tín chỉ điểm F và bị cảnh báo 2 kỳ liên tiếp có bị buộc thôi học không?", "DEEP_HYPOTHESIS"),
        ("Nếu em học kỳ 1 đạt GPA 0.70, trượt 8/14 tín chỉ thì bị xử lý học vụ thế nào?", "DEEP_HYPOTHESIS"),
        ("Sinh viên đạt điểm trung bình 3.65, ĐRL 92, không có điểm F có nhận học bổng Xuất sắc không?", "DEEP_HYPOTHESIS"),
        ("Em bị cảnh báo 1 lần, kỳ này GPA 0.95 và CPA 1.15 có đủ điều kiện học tiếp không?", "DEEP_HYPOTHESIS"),
    ]
    rows = [{"id": f"R{i}", "question": q, "expected_strategy": s} for i, (q, s) in enumerate(samples, start=1)]
    ds_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    model_out = tmp_path / "local_router.joblib"
    bench_out = tmp_path / "local_router_benchmark.json"
    bench = train_local_router(dataset_path=ds_path, model_out=model_out, benchmark_out=bench_out, n_splits=3)

    assert model_out.exists()
    assert bench_out.exists()
    assert bench["accuracy"] >= 0.7
    assert bench["avg_inference_latency_ms"] < 50.0

    pred = predict_local_strategy("Sinh viên năm 2 GPA 0.72 trượt 10 tín chỉ có bị cảnh báo không?", model_path=model_out)
    assert pred is not None
    assert pred[0] == "DEEP_HYPOTHESIS"

    # Verify ROUTER_MODE=local works in router_agent without calling any LLM
    class _FailIfCalledLLM:
        def generate_structured(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("LLM must not be called in ROUTER_MODE=local")

        def generate_text(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("LLM must not be called for non-DIRECT query")

    monkeypatch.setenv("ROUTER_MODE", "local")
    monkeypatch.setenv("LOCAL_ROUTER_MODEL_PATH", str(model_out))
    router_node = make_router_node(llm=_FailIfCalledLLM())  # type: ignore[arg-type]
    out = router_node(default_initial_state("Sinh viên năm 2 GPA 0.72 trượt 10 tín chỉ có bị cảnh báo không?"))
    assert out["strategy"] == "DEEP_HYPOTHESIS"
    assert out["trace_logs"][-1]["model"] == "local_tfidf_router"


def test_ablation_ragas_question_grounding_and_bootstrap() -> None:
    q = format_ragas_question(
        {
            "question": "Mức này áp dụng cho em không?",
            "user_profile": {"program_type": "cơ chế đặc thù", "cohort": "K23"},
            "chat_history": [{"role": "user", "content": "Học bổng loại Giỏi"}],
        }
    )
    assert "Hồ sơ người dùng" in q
    assert "Lịch sử hội thoại" in q

    rate = compute_citation_grounding_rate(
        [
            {
                "answer": "Theo quy định [QĐ 1117 - Điều 15, Khoản 1] và [QĐ 999 - Điều 99].",
                "contexts": ["Điều 15. Cảnh báo học tập\n1. Sinh viên có GPA < 0.80..."],
            }
        ]
    )
    assert rate == pytest.approx(0.5)

    ci = bootstrap_ci_95([0.8, 0.85, 0.9, 0.95, 0.88], n_resamples=200, seed=42)
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]
