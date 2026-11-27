"""Draft ICTU Evaluation Dataset Generator from Neo4j Graph Clusters (Phase 4).

Samples subgraphs from Neo4j (prioritizing clusters with ``THAM_CHIEU`` and
``CO_NGOAI_LE`` edges) and drafts Vietnamese QA pairs balanced across 5 groups:
- ``simple_lookup``
- ``cross_reference``
- ``multi_condition_calc``
- ``exception_temporal``
- ``multi_turn_context`` (2-3 turn dialogues dependent on ``chat_history`` & ``user_profile``)

Each item includes ``expected_strategy`` to support ``router_accuracy`` evaluation.
Exports to ``data/eval_dataset/ictu_qa_draft.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.agents.state import ResilientGeminiLLM, StrategyType
from src.graph.neo4j_client import Neo4jClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("generate_eval_seed")

QuestionCategory = Literal[
    "simple_lookup",
    "cross_reference",
    "multi_condition_calc",
    "exception_temporal",
    "multi_turn_context",
]

CATEGORIES: list[QuestionCategory] = [
    "simple_lookup",
    "cross_reference",
    "multi_condition_calc",
    "exception_temporal",
    "multi_turn_context",
]

CATEGORY_DEFAULT_STRATEGY: dict[QuestionCategory, StrategyType] = {
    "simple_lookup": "HYBRID_SEARCH",
    "cross_reference": "GRAPH_TRAVERSAL",
    "multi_condition_calc": "DEEP_HYPOTHESIS",
    "exception_temporal": "GRAPH_TRAVERSAL",
    "multi_turn_context": "GRAPH_TRAVERSAL",
}


class DraftQAPair(BaseModel):
    question: str = Field(description="Câu hỏi tự nhiên của sinh viên ICTU bằng tiếng Việt.")
    ground_truth: str = Field(description="Đáp án chuẩn ngắn gọn, chính xác 100% bám sát văn bản nguồn.")
    expected_citations: list[str] = Field(
        default_factory=list,
        description="Danh sách trích dẫn dạng [Tên Văn Bản - Điều X, Khoản Y].",
    )
    prior_user_turn: str = Field(
        default="",
        description="Chỉ dùng cho nhóm multi_turn_context: câu hỏi ở lượt 1 trước khi sinh viên hỏi tiếp câu chứa đại từ.",
    )
    prior_assistant_turn: str = Field(
        default="",
        description="Chỉ dùng cho nhóm multi_turn_context: câu trả lời ngắn gọn của trợ lý ở lượt 1.",
    )


SYSTEM_PROMPT = """Bạn là Chuyên gia Thiết kế Bộ Đánh Giá Quy chế Đại học ICTU.
Từ cụm điều khoản quy chế cung cấp, hãy sinh ĐÚNG 1 cặp (question, ground_truth, expected_citations)
theo đúng nhóm yêu cầu:
- simple_lookup: Câu hỏi tra cứu trực tiếp 1 quy định, ngưỡng điểm hoặc định nghĩa.
- cross_reference: Câu hỏi bắt buộc phải liên kết nội dung từ cả điều khoản gốc lẫn điều khoản được THAM_CHIEU.
- multi_condition_calc: Câu hỏi tình huống sinh viên có số liệu cụ thể (tín chỉ, GPA/CPA, điểm rèn luyện) cần đối chiếu quy định.
- exception_temporal: Câu hỏi tập trung vào trường hợp ngoại lệ, miễn trừ hoặc so sánh hiệu lực văn bản.
- multi_turn_context: Sinh kịch bản hội thoại 2 lượt: điền `prior_user_turn` (lượt 1 hỏi chủ đề), `prior_assistant_turn` (trả lời tóm tắt), và `question` (lượt 2 dùng đại từ như "quy định đó", "trường hợp này", "với hệ của em") phụ thuộc ngữ cảnh lượt 1 và `user_profile`.
Đáp án ground_truth phải hoàn toàn trung thực với đoạn trích, không bịa thêm số liệu."""


def sample_clusters_from_neo4j(neo4j: Neo4jClient, count: int) -> dict[QuestionCategory, list[dict[str, Any]]]:
    """Sample balanced node clusters from Neo4j using read-only queries."""
    per_cat = max(1, (count + len(CATEGORIES) - 1) // len(CATEGORIES))
    limit_q = min(per_cat * 2, 20)

    cross_ref_rows = neo4j.execute_read_only(
        """
        MATCH (k:Khoan)-[:THAM_CHIEU]->(target)
        OPTIONAL MATCH (target)-[:CHUA]->(sub:Khoan)
        WITH k, coalesce(sub, target) AS dst
        WHERE dst:Khoan
        RETURN k.node_id AS src_id, k.breadcrumb AS src_bc, k.content AS src_content,
               dst.node_id AS dst_id, dst.breadcrumb AS dst_bc, dst.content AS dst_content
        LIMIT $limit
        """,
        {"limit": limit_q},
    )

    exc_rows = neo4j.execute_read_only(
        """
        MATCH (k:Khoan)-[r:CO_NGOAI_LE|YEU_CAU_DIEU_KIEN|DAN_DEN_KET_QUA]->(e:SemanticEntity)
        RETURN k.node_id AS src_id, k.breadcrumb AS src_bc, k.content AS src_content,
               type(r) AS rel_type, e.name AS entity_name, e.description AS entity_desc
        LIMIT $limit
        """,
        {"limit": limit_q},
    )

    calc_rows = neo4j.execute_read_only(
        """
        MATCH (k:Khoan)
        WHERE k.content CONTAINS 'tín chỉ' OR k.content CONTAINS 'điểm' OR k.content CONTAINS 'cảnh báo'
        RETURN k.node_id AS src_id, k.breadcrumb AS src_bc, k.content AS src_content
        LIMIT $limit
        """,
        {"limit": limit_q},
    )

    simple_rows = neo4j.execute_read_only(
        """
        MATCH (k:Khoan)
        WHERE size(k.content) >= 120
        RETURN k.node_id AS src_id, k.breadcrumb AS src_bc, k.content AS src_content
        ORDER BY k.order_index ASC
        LIMIT $limit
        """,
        {"limit": limit_q},
    )

    fallback_pool = simple_rows or calc_rows or cross_ref_rows
    return {
        "simple_lookup": simple_rows or fallback_pool,
        "cross_reference": cross_ref_rows or fallback_pool,
        "multi_condition_calc": calc_rows or fallback_pool,
        "exception_temporal": exc_rows or fallback_pool,
        "multi_turn_context": (cross_ref_rows + calc_rows) or fallback_pool,
    }


def _format_cluster(cluster: dict[str, Any]) -> tuple[str, list[str]]:
    node_ids = [cluster["src_id"]]
    parts = [f"Điều khoản chính ({cluster['src_id']}) {cluster.get('src_bc', '')}:\n{cluster.get('src_content', '')[:1200]}"]
    if cluster.get("dst_id"):
        node_ids.append(cluster["dst_id"])
        parts.append(
            f"Điều khoản tham chiếu ({cluster['dst_id']}) {cluster.get('dst_bc', '')}:\n"
            f"{cluster.get('dst_content', '')[:1000]}"
        )
    if cluster.get("entity_name"):
        parts.append(
            f"Quan hệ ngữ nghĩa: -[:{cluster.get('rel_type')}]-> {cluster.get('entity_name')} "
            f"({cluster.get('entity_desc', '')})"
        )
    return "\n\n".join(parts), node_ids


def _sample_user_profile(idx: int) -> dict[str, str]:
    profiles = [
        {"program_type": "cơ chế đặc thù", "cohort": "K21", "student_year": "3"},
        {"program_type": "đại trà", "cohort": "K22", "student_year": "2"},
        {"program_type": "cơ chế đặc thù", "cohort": "K20", "student_year": "4"},
    ]
    return profiles[idx % len(profiles)]


def generate_eval_dataset(count: int, output_path: Path) -> list[dict[str, Any]]:
    llm = ResilientGeminiLLM(tier="fast")
    with Neo4jClient() as neo4j:
        pools = sample_clusters_from_neo4j(neo4j, count=count)

    records: list[dict[str, Any]] = []
    idx = 0
    while len(records) < count:
        cat = CATEGORIES[idx % len(CATEGORIES)]
        pool = pools[cat]
        if not pool:
            break
        cluster = pool[(idx // len(CATEGORIES)) % len(pool)]
        context_text, node_ids = _format_cluster(cluster)
        user_profile = _sample_user_profile(idx) if cat == "multi_turn_context" else {}
        profile_block = f"\nHỒ SƠ NGƯỜI DÙNG: {json.dumps(user_profile, ensure_ascii=False)}" if user_profile else ""
        user_prompt = f"NHÓM CÂU HỎI YÊU CẦU: {cat}{profile_block}\n\nNGỮ CẢNH QUY CHẾ:\n{context_text}"

        try:
            qa, _, _ = llm.generate_structured(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                schema=DraftQAPair,
                temperature=0.3,
            )
            assert isinstance(qa, DraftQAPair)
            chat_history: list[dict[str, str]] = []
            if cat == "multi_turn_context":
                chat_history = [
                    {
                        "role": "user",
                        "content": qa.prior_user_turn
                        or f"Cho em hỏi quy định chung về {cluster.get('src_bc', 'đào tạo')}?",
                    },
                    {
                        "role": "assistant",
                        "content": qa.prior_assistant_turn or cluster.get("src_content", "")[:220],
                    },
                ]
            item = {
                "id": f"ICTU_QA_{len(records) + 1:03d}",
                "category": cat,
                "expected_strategy": CATEGORY_DEFAULT_STRATEGY[cat],
                "user_profile": user_profile,
                "chat_history": chat_history,
                "question": qa.question,
                "ground_truth": qa.ground_truth,
                "source_node_ids": node_ids,
                "expected_citations": qa.expected_citations or [cluster.get("src_bc", "")],
            }
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM draft failed (%s); emitting template draft.", exc)
            chat_history = (
                [
                    {"role": "user", "content": f"Cho em hỏi nội dung {cluster.get('src_bc', cluster['src_id'])}?"},
                    {"role": "assistant", "content": cluster.get("src_content", "")[:200]},
                ]
                if cat == "multi_turn_context"
                else []
            )
            item = {
                "id": f"ICTU_QA_{len(records) + 1:03d}",
                "category": cat,
                "expected_strategy": CATEGORY_DEFAULT_STRATEGY[cat],
                "user_profile": user_profile,
                "chat_history": chat_history,
                "question": (
                    "Quy định đó có ngoại lệ nào áp dụng cho hệ của em không?"
                    if cat == "multi_turn_context"
                    else f"Quy định tại {cluster.get('src_bc', cluster['src_id'])} nêu nội dung gì?"
                ),
                "ground_truth": cluster.get("src_content", "")[:500],
                "source_node_ids": node_ids,
                "expected_citations": [cluster.get("src_bc", "")],
            }
        records.append(item)
        idx += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    logger.info("Generated %d draft QA items across %d categories -> %s", len(records), len(CATEGORIES), output_path)
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate draft ICTU QA evaluation dataset from Neo4j.")
    parser.add_argument("--count", type=int, default=40, help="Total number of QA pairs (e.g. 40 or 160).")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/eval_dataset/ictu_qa_draft.jsonl"),
        help="Output JSONL path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generate_eval_dataset(count=args.count, output_path=args.output)


if __name__ == "__main__":
    main()
