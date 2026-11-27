"""Reranking Skill: Listwise LLM or optional Cross-Encoder reranker for Context Precision.

Re-ranks candidate chunks after Hybrid Search + Graph Expansion to retain the
highest-quality Top-K passages. Also applies context-filter boosting (e.g.,
prioritizing documents matching ``context_filters['prefer_doc_keyword']`` such as
``"cơ chế đặc thù"`` from ``user_profile``).

Modes (selectable via ``method`` param or ``RERANK_METHOD`` env var):
- ``"llm"`` (default): Lightweight listwise scoring via ``ResilientGeminiLLM(tier="fast")``.
- ``"cross_encoder"``: Optional local ``sentence_transformers.CrossEncoder`` (falls back cleanly
  to lexical scoring if ``sentence-transformers`` is not installed).
- ``"lexical"``: Zero-cost deterministic Vietnamese token-overlap + context-filter scoring.
"""

from __future__ import annotations

import logging
import os
import re
import unicodedata
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.agents.state import ResilientGeminiLLM

logger = logging.getLogger("skills.rerank")

RerankMethod = Literal["llm", "cross_encoder", "lexical"]


class ScoredCandidate(BaseModel):
    index: int = Field(description="Chỉ số 0-based của đoạn văn bản ứng viên.")
    score: float = Field(ge=0.0, le=10.0, description="Điểm liên quan từ 0.0 đến 10.0.")


class ListwiseRerankOutput(BaseModel):
    rankings: list[ScoredCandidate] = Field(
        default_factory=list,
        description="Danh sách ứng viên đã chấm điểm theo thứ tự liên quan giảm dần.",
    )


RERANK_SYSTEM_PROMPT = """Bạn là Bộ Xếp Hạng Lại (Listwise Reranker) cho hệ thống tra cứu quy chế ICTU.
Nhiệm vụ: Chấm điểm mức độ liên quan trực tiếp (0.0 -> 10.0) của từng đoạn điều khoản ứng viên đối với câu hỏi.
Ưu tiên cao nhất cho:
1. Đoạn chứa quy định, con số, điều kiện hoặc ngoại lệ trả lời TRỰC TIẾP câu hỏi.
2. Đoạn khớp với bộ lọc ngữ cảnh hồ sơ người dùng (nếu có, VD: cơ chế đặc thù).
Chỉ trả về JSON hợp lệ theo schema."""


def _lexical_score(
    query: str,
    chunk: dict[str, Any],
    context_filters: dict[str, str] | None = None,
) -> float:
    q_nfc = unicodedata.normalize("NFC", query or "").lower()
    q_tokens = {w for w in re.findall(r"[a-zA-ZÀ-ỹ0-9\.]+", q_nfc) if len(w) >= 2}
    if not q_tokens:
        return 0.0

    haystack = unicodedata.normalize(
        "NFC",
        f"{chunk.get('breadcrumb', '')} {chunk.get('doc_title', '')} {chunk.get('content', '')}",
    ).lower()

    overlap = sum(1 for tok in q_tokens if tok in haystack) / len(q_tokens)
    score = overlap * 8.0

    # Boost exact clause matches & prior RRF score
    sources = chunk.get("retrieval_sources") or []
    if "exact_clause_lookup" in sources:
        score += 1.5
    if chunk.get("rrf_score"):
        score += min(float(chunk["rrf_score"]) * 30.0, 1.0)

    # Context-filter boost (e.g. program_type -> "cơ chế đặc thù")
    prefer_kw = (context_filters or {}).get("prefer_doc_keyword", "").strip().lower()
    if prefer_kw and prefer_kw in haystack:
        score += 2.0

    return round(min(score, 10.0), 4)


def _rerank_with_cross_encoder(
    query: str,
    chunks: list[dict[str, Any]],
    model_name: str = "BAAI/bge-reranker-v2-m3",
) -> list[float] | None:
    """Attempt cross-encoder scoring if sentence_transformers is available."""
    try:
        from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]

        encoder = CrossEncoder(model_name)
        pairs = [(query, f"{c.get('breadcrumb', '')}\n{c.get('content', '')[:800]}") for c in chunks]
        scores = encoder.predict(pairs)
        return [float(s) for s in scores]
    except Exception as exc:  # noqa: BLE001
        logger.info("CrossEncoder unavailable (%s); falling back to lexical scoring.", exc)
        return None


def rerank_chunks(
    query: str,
    chunks: list[dict[str, Any]],
    top_k: int = 8,
    method: RerankMethod | None = None,
    context_filters: dict[str, str] | None = None,
    llm: ResilientGeminiLLM | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Re-rank candidate chunks and return ``(top_k_chunks, token_usage)``."""
    if not chunks:
        return [], {"prompt_tokens": 0, "completion_tokens": 0}

    capped_k = min(max(int(top_k), 1), 20)
    active_method: str = method or os.getenv("RERANK_METHOD", "llm").strip().lower()
    tokens = {"prompt_tokens": 0, "completion_tokens": 0}

    # Pre-compute lexical + context-filter baseline scores for all candidates
    lex_scores = [_lexical_score(query, ch, context_filters=context_filters) for ch in chunks]

    final_scores: list[float] = list(lex_scores)

    if active_method == "cross_encoder":
        ce_scores = _rerank_with_cross_encoder(query, chunks)
        if ce_scores is not None and len(ce_scores) == len(chunks):
            prefer_kw = (context_filters or {}).get("prefer_doc_keyword", "").strip().lower()
            final_scores = []
            for ch, s in zip(chunks, ce_scores, strict=True):
                hay = f"{ch.get('breadcrumb', '')} {ch.get('doc_title', '')}".lower()
                boost = 0.5 if (prefer_kw and prefer_kw in hay) else 0.0
                final_scores.append(round(float(s) + boost, 4))

    elif active_method == "llm" and llm is not None and len(chunks) > 1:
        cand_lines = []
        for idx, ch in enumerate(chunks[:16]):
            snippet = unicodedata.normalize("NFC", ch.get("content", "")).replace("\n", " ")[:320]
            cand_lines.append(f"[{idx}] {ch.get('breadcrumb', ch.get('node_id', ''))} :: {snippet}")
        filter_hint = (context_filters or {}).get("prefer_doc_keyword", "") or "Không có"
        user_prompt = (
            f"Câu hỏi: {query}\n"
            f"Bộ lọc ưu tiên ngữ cảnh: {filter_hint}\n\n"
            f"Danh sách ứng viên:\n" + "\n".join(cand_lines)
        )
        try:
            parsed, tokens, _ = llm.generate_structured(
                system_prompt=RERANK_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                schema=ListwiseRerankOutput,
                temperature=0.0,
            )
            assert isinstance(parsed, ListwiseRerankOutput)
            score_map = {item.index: float(item.score) for item in parsed.rankings if 0 <= item.index < len(chunks)}
            if score_map:
                prefer_kw = (context_filters or {}).get("prefer_doc_keyword", "").strip().lower()
                final_scores = []
                for idx, ch in enumerate(chunks):
                    base = score_map.get(idx, lex_scores[idx] * 0.5)
                    hay = f"{ch.get('breadcrumb', '')} {ch.get('doc_title', '')} {ch.get('content', '')}".lower()
                    boost = 1.0 if (prefer_kw and prefer_kw in hay) else 0.0
                    final_scores.append(round(base + boost, 4))
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM listwise rerank failed (%s); falling back to lexical scores.", exc)

    ranked_indices = sorted(range(len(chunks)), key=lambda i: final_scores[i], reverse=True)[:capped_k]
    reranked: list[dict[str, Any]] = []
    for idx in ranked_indices:
        item = dict(chunks[idx])
        item["rerank_score"] = final_scores[idx]
        reranked.append(item)
    return reranked, tokens
