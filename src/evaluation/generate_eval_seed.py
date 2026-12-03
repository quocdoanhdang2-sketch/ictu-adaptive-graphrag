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
import re
from difflib import SequenceMatcher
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


VAGUE_DOC_REF_RE = re.compile(
    r"(quyết định này|nghị định này|thông tư này|quy chế này)",
    re.IGNORECASE | re.UNICODE,
)
EXPLICIT_DOC_ID_RE = re.compile(
    r"(\d+/\d+|\d+/QĐ|\d+/NĐ|\d+/TT|QĐ\s*\d+|NĐ\s*\d+|TT\s*\d+|"
    r"Thông tư\s+\d+|Nghị định\s+\d+|Quyết định\s+(?:số\s+)?\d+|Luật\s+|ĐHCNTT|ICTU)",
    re.IGNORECASE | re.UNICODE,
)
HASH_IN_DOC_RE = re.compile(
    r"(?<!\.)\b\d{5,6}\b(?!\s*(?:đ|đồng|vnd|vnđ))",
    re.IGNORECASE | re.UNICODE,
)

DIRECT_SEED_POOL: list[tuple[str, str]] = [
    (
        "Chào trợ lý ICTU, bạn có thể hỗ trợ sinh viên tra cứu những nhóm quy chế nào?",
        "Chào bạn! Tôi là trợ lý tra cứu quy chế đào tạo và công tác sinh viên của Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU). Tôi có thể hỗ trợ tra cứu học bổng KKHT, cảnh báo học vụ, điểm rèn luyện, học phí, thực tập và xét tốt nghiệp.",
    ),
    (
        "Xin chào! Mình là tân sinh viên K24 ICTU, mình cần hỏi về quy chế trường thì bắt đầu như thế nào?",
        "Chào mừng tân sinh viên K24 đến với ICTU! Bạn chỉ cần đặt câu hỏi trực tiếp bằng tiếng Việt kèm thông tin hệ đào tạo hoặc chỉ số GPA/ĐRL/tín chỉ nếu cần tính toán điều kiện cụ thể.",
    ),
    (
        "Hôm nay thời tiết ở thành phố Thái Nguyên có mưa không bạn?",
        "Xin lỗi, tôi là trợ lý chuyên biệt về quy chế đào tạo và công tác sinh viên ICTU nên không có dữ liệu dự báo thời tiết. Bạn vui lòng kiểm tra trên ứng dụng thời tiết nhé.",
    ),
    (
        "Bạn gợi ý giúp mình vài quán ăn ngon gần cổng trường ICTU Thái Nguyên được không?",
        "Tôi chỉ hỗ trợ tra cứu và giải đáp các văn bản quy chế, học vụ và công tác sinh viên của ICTU, không có thông tin đánh giá quán ăn bên ngoài khuôn viên trường.",
    ),
    (
        "Giá vàng SJC hôm nay tăng hay giảm vậy trợ lý?",
        "Xin lỗi, câu hỏi về giá vàng nằm ngoài phạm vi hỗ trợ của hệ thống hỏi đáp quy chế đào tạo ICTU.",
    ),
    (
        "Bạn có thể viết giúp mình một bài thơ về mùa thu Thái Nguyên không?",
        "Tôi là trợ lý hỏi đáp quy chế đào tạo và công tác sinh viên ICTU nên tập trung trả lời các thắc mắc về học vụ, học bổng, điểm rèn luyện và quy định nhà trường.",
    ),
    (
        "Tỷ số trận bóng đá đêm qua giữa hai đội tuyển là bao nhiêu?",
        "Xin lỗi, tôi không có dữ liệu thể thao hay tin tức thời sự. Tôi chỉ hỗ trợ giải đáp các quy định và quy chế đào tạo tại ICTU.",
    ),
    (
        "Cảm ơn trợ lý đã giải đáp rất chi tiết quy định vừa rồi nhé!",
        "Không có gì! Nếu bạn còn thắc mắc nào về quy chế đào tạo, học bổng hay điểm rèn luyện tại ICTU, cứ nhắn cho tôi bất cứ lúc nào.",
    ),
    (
        "Bạn sử dụng nguồn văn bản nào để trả lời các câu hỏi về học vụ ICTU?",
        "Hệ thống tra cứu trực tiếp trên bộ văn bản quy chế chính thức của Bộ GD&ĐT, Đại học Thái Nguyên và Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU), đồng thời đính kèm trích dẫn Điều/Khoản cụ thể.",
    ),
    (
        "Làm cách nào để cài đặt Windows 11 song song với Ubuntu trên laptop cá nhân?",
        "Xin lỗi, hướng dẫn kỹ thuật cài đặt hệ điều hành nằm ngoài phạm vi quy chế đào tạo của hệ thống. Tôi chỉ hỗ trợ các câu hỏi về quy định học vụ và công tác sinh viên ICTU.",
    ),
    (
        "Cho mình hỏi lịch chiếu phim cuối tuần này ở rạp Thái Nguyên với?",
        "Xin lỗi, tôi không có dữ liệu lịch chiếu phim giải trí. Tôi là trợ lý chuyên tra cứu quy chế đào tạo và công tác sinh viên ICTU.",
    ),
    (
        "Chào bạn, hệ thống này có hỗ trợ kiểm tra điều kiện học bổng và cảnh báo học tập tự động không?",
        "Chào bạn! Có, hệ thống hỗ trợ tra cứu quy chế ICTU kết hợp tính toán kiểm chứng điều kiện học bổng KKHT (QĐ 488), cảnh báo học tập (QĐ 580/QĐ 1117) và phân loại điểm rèn luyện (QĐ 112).",
    ),
    (
        "Tỷ giá USD sang VND hôm nay tại ngân hàng là bao nhiêu?",
        "Xin lỗi, thông tin tỷ giá ngoại tệ nằm ngoài phạm vi quy chế đào tạo ICTU. Bạn vui lòng tra cứu trực tiếp tại website ngân hàng.",
    ),
    (
        "Bí quyết nấu phở bò ngon chuẩn vị Bắc là gì hả bạn?",
        "Xin lỗi, công thức nấu ăn nằm ngoài phạm vi hỗ trợ của tôi. Tôi chỉ giải đáp các văn bản quy chế, học vụ và công tác sinh viên ICTU.",
    ),
    (
        "Tạm biệt trợ lý, hẹn gặp lại bạn vào kỳ đăng ký tín chỉ tới nhé!",
        "Tạm biệt bạn! Chúc bạn học tập thật tốt tại ICTU và hẹn gặp lại khi bạn cần tra cứu quy chế.",
    ),
]


def is_near_duplicate(question: str, existing_questions: list[str], threshold: float = 0.78) -> bool:
    """Return True if ``question`` has SequenceMatcher similarity >= ``threshold`` with any existing item."""
    q_norm = " ".join((question or "").strip().lower().split())
    if not q_norm:
        return True
    for prev in existing_questions:
        prev_norm = " ".join((prev or "").strip().lower().split())
        if SequenceMatcher(None, q_norm, prev_norm).ratio() >= threshold:
            return True
    return False


def is_near_duplicate_ground_truth(
    ground_truth: str,
    existing_ground_truths: list[str],
    threshold: float = 0.82,
) -> bool:
    """Return True if ``ground_truth`` has SequenceMatcher similarity >= ``threshold`` with an existing answer."""
    gt_norm = " ".join((ground_truth or "").strip().lower().split())
    if not gt_norm:
        return True
    for prev in existing_ground_truths:
        prev_norm = " ".join((prev or "").strip().lower().split())
        if SequenceMatcher(None, gt_norm, prev_norm).ratio() >= threshold:
            return True
    return False


def is_valid_draft_question(question: str, ground_truth: str, category: str) -> tuple[bool, str]:
    """Validate draft QA quality: reject fallback templates, generic titles, hash leaks, and vague refs."""
    q_low = (question or "").strip().lower()
    gt_low = (ground_truth or "").strip().lower()
    if len(gt_low) < 30:
        return False, "ground_truth_too_short"
    if "xem tại đây" in q_low or "xem tại đây" in gt_low:
        return False, "generic_button_title"
    if "nêu nội dung gì" in q_low:
        return False, "fallback_template_question"
    if HASH_IN_DOC_RE.search(question) or HASH_IN_DOC_RE.search(ground_truth):
        return False, "filename_hash_leaked_as_doc_number"
    if category != "multi_turn_context" and VAGUE_DOC_REF_RE.search(q_low) and not EXPLICIT_DOC_ID_RE.search(question):
        return False, "vague_document_reference"
    return True, "ok"


def build_direct_strategy_seeds(count: int = 12, start_index: int = 1) -> list[dict[str, Any]]:
    """Build clean DIRECT-strategy QA seeds (greetings, scope queries, out-of-scope refusals)."""
    items: list[dict[str, Any]] = []
    for offset, (q, gt) in enumerate(DIRECT_SEED_POOL[:count]):
        items.append(
            {
                "id": f"ICTU_QA_{start_index + offset:03d}",
                "category": "simple_lookup",
                "expected_strategy": "DIRECT",
                "user_profile": {},
                "chat_history": [],
                "question": q,
                "ground_truth": gt,
                "source_node_ids": [],
                "expected_citations": ["DIRECT — Không yêu cầu tra cứu quy chế"],
            }
        )
    return items


def sample_clusters_from_neo4j(neo4j: Neo4jClient, count: int) -> dict[QuestionCategory, list[dict[str, Any]]]:
    """Sample balanced node clusters from Neo4j using read-only queries."""
    per_cat = max(1, (count + len(CATEGORIES) - 1) // len(CATEGORIES))
    limit_q = max(per_cat * 3, 120)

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


def generate_eval_dataset(count: int, output_path: Path, direct_count: int = 0) -> list[dict[str, Any]]:
    llm = ResilientGeminiLLM(tier="fast")
    with Neo4jClient() as neo4j:
        pools = sample_clusters_from_neo4j(neo4j, count=count)

    records: list[dict[str, Any]] = []
    existing_questions: list[str] = []
    if direct_count > 0:
        direct_items = build_direct_strategy_seeds(count=min(direct_count, count), start_index=1)
        records.extend(direct_items)
        existing_questions.extend(item["question"] for item in direct_items)

    idx = 0
    max_attempts = max(count * 4, 200)
    attempts = 0
    while len(records) < count and attempts < max_attempts:
        attempts += 1
        cat = CATEGORIES[idx % len(CATEGORIES)]
        pool = pools[cat]
        if not pool:
            idx += 1
            continue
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
            valid, _reason = is_valid_draft_question(qa.question, qa.ground_truth, cat)
            if not valid or is_near_duplicate(qa.question, existing_questions, threshold=0.78):
                idx += 1
                continue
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
            records.append(item)
            existing_questions.append(qa.question)
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM draft failed (%s); skipping cluster %s to avoid low-quality fallback template.", exc, cluster.get("src_id"))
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
