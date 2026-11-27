"""LangGraph AgentState & shared LLM/Telemetry helpers for ICTU Adaptive GraphRAG (Phase 3).

Follows ``.agent/rules/architecture.md`` and ``.agent/skills/langgraph-debugger/SKILL.md``:
- Full typed state for 4-node StateGraph (router, retriever, hypothesis, verifier).
- Bounded retry loop with hard cap ``max_retries = 2``.
- Per-node latency (``latency_by_node``), token accounting (``total_tokens``),
  and chronological ``trace_logs`` for Ablation Study reproducibility.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Annotated, Any, Literal, TypedDict

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

logger = logging.getLogger("agents.state")

StrategyType = Literal["DIRECT", "HYBRID_SEARCH", "GRAPH_TRAVERSAL", "DEEP_HYPOTHESIS"]
AblationMode = Literal[
    "naive_rag",
    "static_graph",
    "adaptive_only",
    "adaptive_graph_no_verify",
    "full_system",
]


def _merge_lists(left: list[Any], right: list[Any]) -> list[Any]:
    return (left or []) + (right or [])


class ClaimItem(BaseModel):
    claim_id: str = Field(description="Mã mệnh đề ngắn, VD: C1, C2")
    statement: str = Field(description="Nội dung mệnh đề cần kiểm chứng")
    cited_node_ids: list[str] = Field(default_factory=list, description="Danh sách node_id trích dẫn")
    citation_label: str = Field(default="", description="Trích dẫn dạng [Tên Văn Bản - Điều X, Khoản Y]")


class ClaimVerification(BaseModel):
    claim_id: str
    statement: str
    verdict: Literal["SUPPORTED", "CONTRADICTED", "MISSING_EVIDENCE"]
    reason: str
    supporting_node_ids: list[str] = Field(default_factory=list)


class AgentState(TypedDict, total=False):
    # User input, profile & multi-turn conversation context
    input: str
    chat_history: list[dict[str, str]]
    user_profile: dict[str, str]  # program_type, cohort, student_year
    context_filters: dict[str, str]
    rewritten_query: str

    # Adaptive routing & ablation configuration
    strategy: StrategyType
    ablation_mode: AblationMode

    # Retrieval & graph expansion outputs
    retrieved_chunks: list[dict[str, Any]]
    graph_context: list[dict[str, Any]]
    temporal_warnings: list[str]
    calculation_notes: list[str]

    # Hypothesis & counter-hypothesis outputs
    initial_hypothesis_answer: str
    hypothesis_answer: str
    claims: list[dict[str, Any]]
    unchecked_exceptions: list[str]
    counter_checks: list[str]

    # Verification & bounded retry loop (hard cap max_retries=2)
    verifications: list[dict[str, Any]]
    verification_passed: bool
    confidence_score: float
    refinement_queries: list[str]
    retry_count: int
    max_retries: int

    # Final output
    final_answer: str
    citations: list[str]

    # Telemetry for Ablation Study (mandatory per architecture.md)
    trace_logs: Annotated[list[dict[str, Any]], _merge_lists]
    total_tokens: dict[str, int]
    latency_by_node: dict[str, float]


def default_initial_state(
    user_input: str,
    chat_history: list[dict[str, str]] | None = None,
    ablation_mode: AblationMode = "full_system",
    max_retries: int = 2,
    user_profile: dict[str, str] | None = None,
) -> AgentState:
    """Create a clean initial AgentState with hard cap max_retries <= 2."""
    capped_retries = min(max(int(max_retries), 0), 2)
    return AgentState(
        input=user_input,
        chat_history=chat_history or [],
        user_profile=dict(user_profile or {}),
        context_filters={},
        rewritten_query=user_input,
        strategy="HYBRID_SEARCH",
        ablation_mode=ablation_mode,
        retrieved_chunks=[],
        graph_context=[],
        temporal_warnings=[],
        calculation_notes=[],
        initial_hypothesis_answer="",
        hypothesis_answer="",
        claims=[],
        unchecked_exceptions=[],
        counter_checks=[],
        verifications=[],
        verification_passed=False,
        confidence_score=0.0,
        refinement_queries=[],
        retry_count=0,
        max_retries=capped_retries,
        final_answer="",
        citations=[],
        trace_logs=[],
        total_tokens={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        latency_by_node={},
    )


def accumulate_tokens(
    existing: dict[str, int] | None,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
) -> dict[str, int]:
    base = dict(existing or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
    base["prompt_tokens"] = base.get("prompt_tokens", 0) + int(prompt_tokens)
    base["completion_tokens"] = base.get("completion_tokens", 0) + int(completion_tokens)
    base["total_tokens"] = base["prompt_tokens"] + base["completion_tokens"]
    return base


def accumulate_latency(
    existing: dict[str, float] | None,
    node_name: str,
    elapsed_ms: float,
) -> dict[str, float]:
    out = dict(existing or {})
    out[node_name] = round(out.get(node_name, 0.0) + elapsed_ms, 2)
    return out


class ResilientGeminiLLM:
    """Thin wrapper over google-genai with automatic 404/429 model fallback & token tracking."""

    def __init__(self, tier: Literal["fast", "strong"] = "fast") -> None:
        load_dotenv()
        api_key = os.getenv("GOOGLE_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY is missing in .env")
        self.client = genai.Client(api_key=api_key, http_options={"timeout": 45000})
        self.tier = tier
        if tier == "strong":
            primary = os.getenv("GEMINI_STRONG_MODEL", "gemini-2.5-pro").strip()
            self.candidates = [
                primary,
                "gemini-3.5-flash-lite",
                "gemini-3.1-flash-lite",
                "gemini-3.5-flash",
                "gemini-3.6-flash",
                "gemini-3.7-flash",
                "gemini-3.8-flash",
            ]
        else:
            primary = os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash").strip()
            self.candidates = [
                primary,
                "gemini-3.5-flash-lite",
                "gemini-3.1-flash-lite",
                "gemini-3.5-flash",
                "gemini-3.6-flash",
                "gemini-3.7-flash",
                "gemini-3.8-flash",
            ]
        # Deduplicate while preserving order
        seen: set[str] = set()
        self.candidates = [m for m in self.candidates if m and not (m in seen or seen.add(m))]
        self.active_model = self.candidates[0]
        self._exhausted: set[str] = set()

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> tuple[str, dict[str, int], str]:
        """Generate plain text; returns (text, token_dict, model_used)."""
        last_err: Exception | None = None
        for _ in range(len(self.candidates) + 2):
            model = next((m for m in self.candidates if m not in self._exhausted), None)
            if model is None:
                raise RuntimeError(f"All Gemini models exhausted: {last_err}")
            try:
                resp = self.client.models.generate_content(
                    model=model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=temperature,
                    ),
                )
                self.active_model = model
                usage = getattr(resp, "usage_metadata", None)
                tokens = {
                    "prompt_tokens": int(getattr(usage, "prompt_token_count", 0) or 0),
                    "completion_tokens": int(getattr(usage, "candidates_token_count", 0) or 0),
                }
                return (resp.text or "").strip(), tokens, model
            except Exception as exc:
                last_err = exc
                err_s = str(exc)
                if "404" in err_s or "NOT_FOUND" in err_s or "429" in err_s or "RESOURCE_EXHAUSTED" in err_s:
                    logger.warning("Gemini model %s unavailable/429; rotating...", model)
                    self._exhausted.add(model)
                    continue
                if "503" in err_s or "UNAVAILABLE" in err_s:
                    time.sleep(2)
                    continue
                raise
        raise RuntimeError(f"Gemini generate_text failed: {last_err}")

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[BaseModel],
        temperature: float = 0.0,
    ) -> tuple[BaseModel, dict[str, int], str]:
        """Generate Pydantic Structured Output; returns (parsed_obj, token_dict, model_used)."""
        last_err: Exception | None = None
        for _ in range(len(self.candidates) + 2):
            model = next((m for m in self.candidates if m not in self._exhausted), None)
            if model is None:
                raise RuntimeError(f"All Gemini models exhausted: {last_err}")
            try:
                resp = self.client.models.generate_content(
                    model=model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=temperature,
                        response_mime_type="application/json",
                        response_schema=schema,
                    ),
                )
                self.active_model = model
                usage = getattr(resp, "usage_metadata", None)
                tokens = {
                    "prompt_tokens": int(getattr(usage, "prompt_token_count", 0) or 0),
                    "completion_tokens": int(getattr(usage, "candidates_token_count", 0) or 0),
                }
                if resp.parsed is not None and isinstance(resp.parsed, schema):
                    return resp.parsed, tokens, model
                return schema.model_validate_json((resp.text or "{}").strip()), tokens, model
            except Exception as exc:
                last_err = exc
                err_s = str(exc)
                if "404" in err_s or "NOT_FOUND" in err_s or "429" in err_s or "RESOURCE_EXHAUSTED" in err_s:
                    logger.warning("Gemini model %s unavailable/429; rotating...", model)
                    self._exhausted.add(model)
                    continue
                if "503" in err_s or "UNAVAILABLE" in err_s:
                    time.sleep(2)
                    continue
                raise
        raise RuntimeError(f"Gemini generate_structured failed: {last_err}")
