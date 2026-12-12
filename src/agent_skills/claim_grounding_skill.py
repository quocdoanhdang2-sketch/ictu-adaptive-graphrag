"""Claim Grounding Skill: Verify hypothesis claims against retrieved source chunks.

Classifies each claim into:
- ``SUPPORTED``: Directly backed by retrieved regulation text.
- ``CONTRADICTED``: Directly conflicts with retrieved regulation text or numbers.
- ``MISSING_EVIDENCE``: Not enough evidence in retrieved chunks to confirm or refute.

Uses Gemini Structured Output when available, with a deterministic lexical/citation
fallback so unit tests and quota-constrained environments remain reliable.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import Any

from pydantic import BaseModel, Field

from src.agents.state import ClaimVerification, ResilientGeminiLLM

logger = logging.getLogger("skills.claim_grounding")


class BatchGroundingOutput(BaseModel):
    verifications: list[ClaimVerification] = Field(default_factory=list)
    refinement_queries: list[str] = Field(
        default_factory=list,
        description="Các truy vấn tìm kiếm bổ sung nếu có mệnh đề MISSING_EVIDENCE hoặc CONTRADICTED.",
    )


GROUNDING_SYSTEM_PROMPT = """Bạn là Chuyên gia Kiểm chứng Pháp lý (Claim Grounding Verifier) cho hệ thống hỏi đáp quy chế ICTU.
Nhiệm vụ: Đối chiếu NGHIÊM NGẶT từng mệnh đề (claim) với tập bằng chứng gốc (evidence chunks) được cung cấp.
Quy tắc phân loại:
- SUPPORTED: Mệnh đề được chứng minh trực tiếp, chính xác về con số, điều kiện và ngoại lệ bởi ít nhất một bằng chứng.
- CONTRADICTED: Mệnh đề sai lệch, mâu thuẫn số liệu, hoặc bỏ qua ngoại lệ/văn bản sửa đổi có trong bằng chứng.
- MISSING_EVIDENCE: Bằng chứng chưa đề cập hoặc chưa đủ căn cứ để kết luận chắc chắn.
Tuyệt đối không dùng kiến thức ngoài để đánh giá SUPPORTED nếu văn bản nguồn không nêu."""


def _deterministic_ground_claim(
    claim: dict[str, Any],
    evidence_chunks: list[dict[str, Any]],
) -> ClaimVerification:
    """Deterministic fallback grounding based on cited node_ids & Vietnamese keyword overlap."""
    claim_id = str(claim.get("claim_id", "C?"))
    statement = unicodedata.normalize("NFC", str(claim.get("statement", "")))
    cited_ids = set(claim.get("cited_node_ids") or [])

    if not evidence_chunks:
        return ClaimVerification(
            claim_id=claim_id,
            statement=statement,
            verdict="MISSING_EVIDENCE",
            reason="Không có bằng chứng nguồn nào được truy xuất.",
            supporting_node_ids=[],
        )

    tokens = [w for w in re.findall(r"[a-zA-ZÀ-ỹ0-9\.]+", statement.lower()) if len(w) >= 2]
    nums_in_claim = set(re.findall(r"\b\d+(?:[\.,]\d+)?\b", statement))

    best_overlap = 0.0
    matched_ids: list[str] = []
    num_supported = False

    for chunk in evidence_chunks:
        cid = chunk.get("node_id", "")
        text_low = unicodedata.normalize("NFC", chunk.get("content", "")).lower()
        if not tokens:
            continue
        hit = sum(1 for tok in tokens if tok in text_low)
        ratio = hit / len(tokens)
        if cid in cited_ids or ratio >= 0.45:
            best_overlap = max(best_overlap, ratio)
            if ratio >= 0.35:
                matched_ids.append(cid)
                if not nums_in_claim or any(n in text_low for n in nums_in_claim):
                    num_supported = True

    if matched_ids and best_overlap >= 0.45 and num_supported:
        return ClaimVerification(
            claim_id=claim_id,
            statement=statement,
            verdict="SUPPORTED",
            reason=f"Khớp nội dung trực tiếp với {len(matched_ids)} điều khoản nguồn (overlap={best_overlap:.2f}).",
            supporting_node_ids=matched_ids[:3],
        )

    return ClaimVerification(
        claim_id=claim_id,
        statement=statement,
        verdict="MISSING_EVIDENCE",
        reason="Chưa tìm thấy khớp đủ chặt giữa mệnh đề và văn bản nguồn.",
        supporting_node_ids=matched_ids[:2],
    )


def ground_claims(
    claims: list[dict[str, Any]],
    evidence_chunks: list[dict[str, Any]],
    temporal_warnings: list[str] | None = None,
    llm: ResilientGeminiLLM | None = None,
    use_llm: bool = True,
) -> tuple[list[dict[str, Any]], list[str], dict[str, int]]:
    """Verify each claim against evidence chunks.

    When ``use_llm=False``, bypasses the LLM completely and uses deterministic
    citation/lexical grounding with zero LLM calls and zero token cost.

    Returns:
        ``(verifications_dicts, refinement_queries, token_usage)``
    """
    if not claims:
        return [], [], {"prompt_tokens": 0, "completion_tokens": 0}

    if not evidence_chunks:
        verifs = [_deterministic_ground_claim(c, []).model_dump() for c in claims]
        return verifs, [str(claims[0].get("statement", ""))[:120]], {"prompt_tokens": 0, "completion_tokens": 0}

    if use_llm and llm is not None:
        evidence_block = "\n\n".join(
            f"[{c.get('node_id')}] {c.get('breadcrumb', '')}\n{c.get('content', '')[:1200]}"
            for c in evidence_chunks[:12]
        )
        claims_block = "\n".join(
            f"- {c.get('claim_id')}: {c.get('statement')} (trích dẫn: {c.get('citation_label', '')})"
            for c in claims
        )
        warn_block = "\n".join(temporal_warnings or []) or "Không có."
        user_prompt = (
            f"### CẢNH BÁO HIỆU LỰC VĂN BẢN:\n{warn_block}\n\n"
            f"### DANH SÁCH MỆNH ĐỀ CẦN KIỂM CHỨNG:\n{claims_block}\n\n"
            f"### BẰNG CHỨNG NGUỒN:\n{evidence_block}"
        )
        try:
            parsed, tokens, _ = llm.generate_structured(
                system_prompt=GROUNDING_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                schema=BatchGroundingOutput,
                temperature=0.0,
            )
            assert isinstance(parsed, BatchGroundingOutput)
            return (
                [v.model_dump() for v in parsed.verifications],
                list(parsed.refinement_queries),
                tokens,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM claim grounding failed (%s); using deterministic fallback.", exc)

    verifs = [_deterministic_ground_claim(c, evidence_chunks).model_dump() for c in claims]
    missing_queries = [
        v["statement"][:100]
        for v in verifs
        if v["verdict"] in ("MISSING_EVIDENCE", "CONTRADICTED")
    ][:2]
    return verifs, missing_queries, {"prompt_tokens": 0, "completion_tokens": 0}
