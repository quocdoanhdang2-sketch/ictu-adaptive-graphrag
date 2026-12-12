"""Pydantic v2 Structured Output Schemas for the 4-Agent Pipeline (Phase 1 Upgrade).

Single-source validation models for Router, Hypothesis, and Verification agents
alongside a resilient JSON-fence extractor ``parse_structured_output``.
"""

from __future__ import annotations

import json
import re
from typing import Literal, TypeVar

from pydantic import BaseModel, Field

from src.agents.state import ClaimItem

StrategyLiteral = Literal["DIRECT", "HYBRID_SEARCH", "GRAPH_TRAVERSAL", "DEEP_HYPOTHESIS"]
VerdictLiteral = Literal["SUPPORTED", "CONTRADICTED", "MISSING_EVIDENCE"]

TModel = TypeVar("TModel", bound=BaseModel)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


class RouterDecision(BaseModel):
    rewritten_query: str = Field(description="Câu hỏi đã khử đại từ, viết lại rõ nghĩa bằng tiếng Việt.")
    strategy: StrategyLiteral = Field(
        description="Chiến lược truy xuất: DIRECT | HYBRID_SEARCH | GRAPH_TRAVERSAL | DEEP_HYPOTHESIS"
    )
    prefer_doc_keyword: str = Field(
        default="",
        description="Từ khóa ưu tiên văn bản theo hồ sơ người dùng (VD: 'cơ chế đặc thù' hoặc để trống).",
    )
    reasoning: str = Field(default="", description="Lý do ngắn gọn chọn chiến lược.")


class RouterDecisionOutput(BaseModel):
    standalone_query: str = Field(..., min_length=1)
    strategy: StrategyLiteral
    context_filters: dict[str, str] = Field(default_factory=dict)
    routing_reason: str = Field(default="")


class AtomicClaimOutput(BaseModel):
    claim_id: str = Field(..., min_length=1)
    statement: str = Field(..., min_length=1)
    citation_label: str = Field(default="")
    supporting_node_ids: list[str] = Field(default_factory=list)


class HypothesisOutput(BaseModel):
    hypothesis_answer: str = Field(description="Câu trả lời giả thuyết chi tiết, bám sát văn bản quy chế ICTU.")
    claims: list[ClaimItem] = Field(
        default_factory=list,
        description="Danh sách các mệnh đề chính cần kiểm chứng, mỗi mệnh đề có trích dẫn Điều/Khoản.",
    )
    counter_checks: list[str] = Field(
        default_factory=list,
        description="Các giả thuyết phản biện, điều kiện loại trừ hoặc ngoại lệ cần kiểm tra ngược trên đồ thị.",
    )
    unchecked_exceptions: list[str] = Field(
        default_factory=list,
        description="Các ngoại lệ, điều kiện ràng buộc hoặc tham chiếu chéo cần Verifier kiểm tra thêm.",
    )


class HypothesisStructuredOutput(BaseModel):
    hypothesis_answer: str = Field(..., min_length=1)
    claims: list[AtomicClaimOutput] = Field(default_factory=list)
    counter_checks: list[str] = Field(default_factory=list)
    unchecked_exceptions: list[str] = Field(default_factory=list)


class VerifierJudgmentOutput(BaseModel):
    claim_id: str = Field(..., min_length=1)
    verdict: VerdictLiteral
    reason: str = Field(default="")
    supporting_node_ids: list[str] = Field(default_factory=list)


def parse_structured_output(raw_text: str, model_cls: type[TModel]) -> TModel:
    """Extract JSON (plain or fenced) from LLM output and validate with Pydantic v2."""
    text = (raw_text or "").strip()
    m = _JSON_FENCE_RE.search(text)
    if m:
        candidate = m.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError(f"No JSON object found in LLM output for {model_cls.__name__}.")
        candidate = text[start : end + 1]
    data = json.loads(candidate)
    return model_cls.model_validate(data)


__all__ = [
    "AtomicClaimOutput",
    "HypothesisOutput",
    "HypothesisStructuredOutput",
    "RouterDecision",
    "RouterDecisionOutput",
    "StrategyLiteral",
    "VerdictLiteral",
    "VerifierJudgmentOutput",
    "parse_structured_output",
]
