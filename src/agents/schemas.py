"""Pydantic v2 Structured Output Schemas for the 4-Agent Pipeline (Phase 1 Upgrade).

Provides strict validation models for Router, Hypothesis, and Verification agents
alongside a resilient JSON-fence extractor ``parse_structured_output``.
"""

from __future__ import annotations

import json
import re
from typing import Literal, TypeVar

from pydantic import BaseModel, Field

StrategyLiteral = Literal["DIRECT", "HYBRID_SEARCH", "GRAPH_TRAVERSAL", "DEEP_HYPOTHESIS"]
VerdictLiteral = Literal["SUPPORTED", "CONTRADICTED", "MISSING_EVIDENCE"]

TModel = TypeVar("TModel", bound=BaseModel)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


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
