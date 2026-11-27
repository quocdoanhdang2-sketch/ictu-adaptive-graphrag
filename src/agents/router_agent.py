"""Router Agent (Node 1): Coreference resolution + 4-way Adaptive Strategy Routing.

Uses Gemini Fast tier (``configs/prompts/router.yaml``) with Pydantic Structured
Output to rewrite the user query (resolving pronouns via ``chat_history``) and
classify into ``DIRECT``, ``HYBRID_SEARCH``, ``GRAPH_TRAVERSAL``, or
``DEEP_HYPOTHESIS``.

Also enforces ablation overrides for non-adaptive baselines (``naive_rag``,
``static_graph``) and logs ``latency_by_node``, ``total_tokens``, and ``trace_logs``.
"""

from __future__ import annotations

import logging
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from src.agents.state import (
    AgentState,
    ResilientGeminiLLM,
    StrategyType,
    accumulate_latency,
    accumulate_tokens,
)
from src.ingestion.entity_resolver import normalize_ictu_text

logger = logging.getLogger("agents.router")

ROUTER_PROMPT_PATH = Path("configs/prompts/router.yaml")
DIRECT_PROMPT_PATH = Path("configs/prompts/direct.yaml")


class RouterDecision(BaseModel):
    rewritten_query: str = Field(description="Câu hỏi đã khử đại từ, viết lại rõ nghĩa bằng tiếng Việt.")
    strategy: StrategyType = Field(
        description="Chiến lược truy xuất: DIRECT | HYBRID_SEARCH | GRAPH_TRAVERSAL | DEEP_HYPOTHESIS"
    )
    reasoning: str = Field(default="", description="Lý do ngắn gọn chọn chiến lược.")


def _heuristic_route(query: str) -> RouterDecision:
    """Deterministic Vietnamese routing fallback if LLM API is unavailable."""
    q_low = unicodedata.normalize("NFC", query).lower().strip()
    rewritten = normalize_ictu_text(query)

    greetings = ("xin chào", "chào bạn", "hello", "hi ", "bạn là ai", "giới thiệu")
    if any(q_low.startswith(g) or q_low == g.strip() for g in greetings) and len(q_low) < 60:
        return RouterDecision(rewritten_query=rewritten, strategy="DIRECT", reasoning="Heuristic greeting")

    has_numbers = bool(re.search(r"\b\d+(?:[\.,]\d+)?\b", q_low))
    complex_kws = (
        "học bổng",
        "cảnh báo học tập",
        "buộc thôi học",
        "tín chỉ nợ",
        "điểm rèn luyện",
        "gpa",
        "cpa",
        "nếu em",
        "sinh viên năm",
        "có bị",
        "có đủ điều kiện",
    )
    if sum(1 for kw in complex_kws if kw in q_low) >= 2 or (has_numbers and any(kw in q_low for kw in complex_kws)):
        return RouterDecision(
            rewritten_query=rewritten,
            strategy="DEEP_HYPOTHESIS",
            reasoning="Heuristic multi-condition student scenario with metrics/thresholds",
        )

    graph_kws = ("tham chiếu", "ngoại lệ", "trừ trường hợp", "sửa đổi", "bổ sung", "thay thế", "theo điều", "khoản")
    if any(kw in q_low for kw in graph_kws):
        return RouterDecision(
            rewritten_query=rewritten,
            strategy="GRAPH_TRAVERSAL",
            reasoning="Heuristic cross-reference / exception / amendment query",
        )

    return RouterDecision(rewritten_query=rewritten, strategy="HYBRID_SEARCH", reasoning="Heuristic default lookup")


def make_router_node(llm: ResilientGeminiLLM | None = None):
    """Create the LangGraph ``router`` node callable."""
    prompt_cfg = yaml.safe_load(ROUTER_PROMPT_PATH.read_text(encoding="utf-8"))
    direct_cfg = yaml.safe_load(DIRECT_PROMPT_PATH.read_text(encoding="utf-8"))
    active_llm = llm or ResilientGeminiLLM(tier="fast")

    def router_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw_input = unicodedata.normalize("NFC", state.get("input", "").strip())
        ablation_mode = state.get("ablation_mode", "full_system")
        history = state.get("chat_history") or []
        history_str = (
            "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in history[-6:])
            if history
            else "(Không có lịch sử trước đó)"
        )

        tokens = {"prompt_tokens": 0, "completion_tokens": 0}
        model_used = "heuristic"

        # Non-adaptive ablation modes force fixed routing without adaptive LLM routing
        if ablation_mode == "naive_rag":
            decision = RouterDecision(
                rewritten_query=normalize_ictu_text(raw_input),
                strategy="HYBRID_SEARCH",
                reasoning="Ablation mode naive_rag forces vector-only retrieval.",
            )
        elif ablation_mode == "static_graph":
            decision = RouterDecision(
                rewritten_query=normalize_ictu_text(raw_input),
                strategy="GRAPH_TRAVERSAL",
                reasoning="Ablation mode static_graph forces fixed graph traversal.",
            )
        else:
            user_prompt = prompt_cfg["user_prompt_template"].format(
                chat_history=history_str,
                user_input=raw_input,
            )
            try:
                parsed, tokens, model_used = active_llm.generate_structured(
                    system_prompt=prompt_cfg["system_prompt"],
                    user_prompt=user_prompt,
                    schema=RouterDecision,
                    temperature=0.0,
                )
                assert isinstance(parsed, RouterDecision)
                decision = parsed
            except Exception as exc:  # noqa: BLE001
                logger.warning("Router LLM failed (%s); falling back to heuristic router.", exc)
                decision = _heuristic_route(raw_input)

        # In adaptive_only mode, cap strategy so graph traversal is disabled
        if ablation_mode == "adaptive_only" and decision.strategy in ("GRAPH_TRAVERSAL", "DEEP_HYPOTHESIS"):
            decision.strategy = "HYBRID_SEARCH"
            decision.reasoning += " [Capped to HYBRID_SEARCH by ablation_mode=adaptive_only]"

        final_answer = state.get("final_answer", "")
        if decision.strategy == "DIRECT":
            try:
                direct_text, d_tok, _ = active_llm.generate_text(
                    system_prompt=direct_cfg["system_prompt"],
                    user_prompt=direct_cfg["user_prompt_template"].format(user_input=raw_input),
                    temperature=0.3,
                )
                tokens["prompt_tokens"] += d_tok.get("prompt_tokens", 0)
                tokens["completion_tokens"] += d_tok.get("completion_tokens", 0)
                final_answer = direct_text
            except Exception:  # noqa: BLE001
                final_answer = (
                    "Xin chào! Tôi là Trợ lý Hỏi đáp Quy chế Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU). "
                    "Bạn có thể hỏi tôi về quy chế đào tạo tín chỉ, cách tính điểm GPA/CPA, điều kiện học bổng, "
                    "cảnh báo học tập hoặc các quy định công tác sinh viên."
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        trace_entry = {
            "step": "router",
            "retry_count": state.get("retry_count", 0),
            "decision": decision.strategy,
            "rewritten_query": decision.rewritten_query,
            "reason": decision.reasoning,
            "model": model_used,
            "latency_ms": round(elapsed_ms, 2),
            "tokens": tokens,
        }

        return {
            "rewritten_query": decision.rewritten_query,
            "strategy": decision.strategy,
            "final_answer": final_answer,
            "total_tokens": accumulate_tokens(
                state.get("total_tokens"),
                tokens.get("prompt_tokens", 0),
                tokens.get("completion_tokens", 0),
            ),
            "latency_by_node": accumulate_latency(state.get("latency_by_node"), "router", elapsed_ms),
            "trace_logs": [trace_entry],
        }

    return router_node
