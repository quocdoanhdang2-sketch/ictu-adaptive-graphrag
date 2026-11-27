"""End-to-End demonstration runner for 3 ICTU regulation questions (Phase 3)."""

from __future__ import annotations

import json
import sys

from src.agents.workflow import run_query
from src.graph.neo4j_client import Neo4jClient

# Ensure UTF-8 stdout on Windows PowerShell
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

TEST_QUESTIONS = [
    (
        "Q1 — Tra cứu đơn giản (Thang điểm)",
        "Quy chế đào tạo trình độ đại học ICTU quy định thang điểm đánh giá học phần (hệ 10, điểm chữ, hệ 4) như thế nào?",
    ),
    (
        "Q2 — Tham chiếu chéo (Cảnh báo & buộc thôi học)",
        "Theo quy định đào tạo tại Điều 11 và các điều khoản tham chiếu liên quan, sinh viên bị cảnh báo kết quả học tập hoặc buộc thôi học trong những trường hợp nào?",
    ),
    (
        "Q3 — Tình huống phức tạp (Cảnh báo học tập + Học bổng + Tính toán)",
        "Em là sinh viên năm 2, học kỳ này đăng ký 16 tín chỉ nhưng bị trượt 9 tín chỉ, GPA học kỳ đạt 0.90 và CPA tích lũy 1.35. Em có bị cảnh báo học tập không và có đủ điều kiện xét học bổng khuyến khích học tập nếu ĐRL đạt 82 không?",
    ),
]


def main() -> None:
    with Neo4jClient() as neo4j:
        for label, question in TEST_QUESTIONS:
            print("=" * 88)
            print(f"TEST CASE: {label}")
            print(f"QUESTION : {question}")
            print("-" * 88)
            state = run_query(question=question, neo4j=neo4j, ablation_mode="full_system", max_retries=2)
            print(f"STRATEGY        : {state.get('strategy')}")
            print(f"REWRITTEN QUERY : {state.get('rewritten_query')}")
            print(f"RETRY COUNT     : {state.get('retry_count')} / {state.get('max_retries')}")
            print(f"VERIFIED PASSED : {state.get('verification_passed')}")
            print(f"LATENCY BY NODE : {json.dumps(state.get('latency_by_node', {}), ensure_ascii=False)}")
            print(f"TOTAL TOKENS    : {json.dumps(state.get('total_tokens', {}), ensure_ascii=False)}")
            print(f"CITATIONS       : {json.dumps(state.get('citations', []), ensure_ascii=False)}")
            print("\nTRACE LOGS:")
            print(json.dumps(state.get("trace_logs", []), ensure_ascii=False, indent=2))
            print("\nFINAL ANSWER:")
            print(state.get("final_answer", ""))
            print()


if __name__ == "__main__":
    main()
