"""Draft ICTU Evaluation Dataset Generator from Neo4j Graph Clusters (Phase 4).

Samples subgraphs from Neo4j (prioritizing clusters with ``THAM_CHIEU`` and
``CO_NGOAI_LE`` edges) and drafts Vietnamese QA pairs balanced across 4 groups:
- ``simple_lookup``
- ``cross_reference``
- ``multi_condition_calc``
- ``exception_temporal``

Exports to ``data/eval_dataset/ictu_qa_draft.jsonl`` (supports ``--count 40`` or ``--count 160``).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.agents.state import ResilientGeminiLLM
from src.graph.neo4j_client import Neo4jClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("generate_eval_seed")

QuestionCategory = Literal[
    "simple_lookup",
    "cross_reference",
    "multi_condition_calc",
    "exception_temporal",
]

CATEGORIES: list[QuestionCategory] = [
    "simple_lookup",
    "cross_reference",
    "multi_condition_calc",
    "exception_temporal",
]


class DraftQAPair(BaseModel):
    question: str = Field(description="Câu hỏi tự nhiên của sinh viên ICTU bằng tiếng Việt.")
    ground_truth: str = Field(description="Đáp án chuẩn ngắn gọn, chính xác 100% bám sát văn bản nguồn.")
    expected_citations: list[str] = Field(
        default_factory=list,
        description="Danh sách trích dẫn dạng [Tên Văn Bản - Điều X, Khoản Y].",
    )


SYSTEM_PROMPT = """Bạn là Chuyên gia Thiết kế Bộ Đánh Giá Quy chế Đại học ICTU.
Từ cụm điều khoản quy chế cung cấp, hãy sinh ĐÚNG 1 cặp (question, ground_truth, expected_citations)
theo đúng nhóm yêu cầu:
- simple_lookup: Câu hỏi tra cứu trực tiếp 1 quy định, ngưỡng điểm hoặc định nghĩa.
- cross_reference: Câu hỏi bắt buộc phải liên kết nội dung từ cả điều khoản gốc lẫn điều khoản được THAM_CHIEU.
- multi_condition_calc: Câu hỏi tình huống sinh viên có số liệu cụ thể (tín chỉ, GPA/CPA, điểm rèn luyện) cần đối chiếu quy định.
- exception_temporal: Câu hỏi tập trung vào trường hợp ngoại lệ, miễn trừ hoặc so sánh hiệu lực văn bản.
Đáp án ground_truth phải hoàn toàn trung thực với đoạn trích, không bịa thêm số liệu."""


def sample_clusters_from_neo4j(neo4j: Neo4jClient, count: int) -> dict[QuestionCategory, list[dict[str, Any]]]:
    """Sample balanced node clusters from Neo4j using read-only queries."""
    per_cat = max(1, (count + len(CATEGORIES) - 1) // len(CATEGORIES))
    limit_q = min(per_cat * 2, 20)

    # 1. Cross-reference clusters (priority: THAM_CHIEU)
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

    # 2. Exception / condition / semantic clusters (priority: CO_NGOAI_LE, YEU_CAU_DIEU_KIEN)
    exc_rows = neo4j.execute_read_only(
        """
        MATCH (k:Khoan)-[r:CO_NGOAI_LE|YEU_CAU_DIEU_KIEN|DAN_DEN_KET_QUA]->(e:SemanticEntity)
        RETURN k.node_id AS src_id, k.breadcrumb AS src_bc, k.content AS src_content,
               type(r) AS rel_type, e.name AS entity_name, e.description AS entity_desc
        LIMIT $limit
        """,
        {"limit": limit_q},
    )

    # 3. Quantitative / numeric clauses for multi_condition_calc
    calc_rows = neo4j.execute_read_only(
        """
        MATCH (k:Khoan)
        WHERE k.content CONTAINS 'tín chỉ' OR k.content CONTAINS 'điểm' OR k.content CONTAINS 'cảnh báo'
        RETURN k.node_id AS src_id, k.breadcrumb AS src_bc, k.content AS src_content
        LIMIT $limit
        """,
        {"limit": limit_q},
    )

    # 4. General clauses for simple_lookup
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
        user_prompt = f"NHÓM CÂU HỎI YÊU CẦU: {cat}\n\nNGỮ CẢNH QUY CHẾ:\n{context_text}"

        try:
            qa, _, _ = llm.generate_structured(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                schema=DraftQAPair,
                temperature=0.3,
            )
            assert isinstance(qa, DraftQAPair)
            item = {
                "id": f"ICTU_QA_{len(records) + 1:03d}",
                "category": cat,
                "question": qa.question,
                "ground_truth": qa.ground_truth,
                "source_node_ids": node_ids,
                "expected_citations": qa.expected_citations or [cluster.get("src_bc", "")],
            }
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM draft failed (%s); emitting template draft.", exc)
            item = {
                "id": f"ICTU_QA_{len(records) + 1:03d}",
                "category": cat,
                "question": f"Quy định tại {cluster.get('src_bc', cluster['src_id'])} nêu nội dung gì?",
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

    logger.info("Generated %d draft QA items -> %s", len(records), output_path)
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
