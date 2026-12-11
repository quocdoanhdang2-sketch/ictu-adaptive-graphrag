"""Router Agent (Node 1): Context-Aware Coreference Resolution & 4-Way Strategy Routing.

Uses Gemini Fast tier (``configs/prompts/router.yaml``) with Pydantic Structured
Output, incorporating up to 4 recent ``chat_history`` turns and ``user_profile``
(``program_type``, ``cohort``, ``student_year``) to rewrite the user query,
attach ``context_filters`` (e.g., prioritizing ``"cơ chế đặc thù"``), and
classify into ``DIRECT``, ``HYBRID_SEARCH``, ``GRAPH_TRAVERSAL``, or
``DEEP_HYPOTHESIS``.
"""

from __future__ import annotations

import logging
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from src.agents.local_router_trainer import DEFAULT_MODEL_PATH, predict_local_strategy
from src.agents.state import (
    AgentState,
    ResilientGeminiLLM,
    StrategyType,
    accumulate_latency,
    accumulate_tokens,
)
from src.config.prompt_registry import get_agent_prompt
from src.ingestion.entity_resolver import normalize_ictu_text

logger = logging.getLogger("agents.router")

ROUTER_PROMPT_PATH = Path("configs/prompts/router.yaml")
DIRECT_PROMPT_PATH = Path("configs/prompts/direct.yaml")


class RouterDecision(BaseModel):
    rewritten_query: str = Field(description="Câu hỏi đã khử đại từ, viết lại rõ nghĩa bằng tiếng Việt.")
    strategy: StrategyType = Field(
        description="Chiến lược truy xuất: DIRECT | HYBRID_SEARCH | GRAPH_TRAVERSAL | DEEP_HYPOTHESIS"
    )
    prefer_doc_keyword: str = Field(
        default="",
        description="Từ khóa ưu tiên văn bản theo hồ sơ người dùng (VD: 'cơ chế đặc thù' hoặc để trống).",
    )
    reasoning: str = Field(default="", description="Lý do ngắn gọn chọn chiến lược.")


def _derive_context_filters(user_profile: dict[str, str], query: str) -> dict[str, str]:
    """Derive deterministic metadata/keyword filters from user_profile and query."""
    filters: dict[str, str] = {}
    prog = unicodedata.normalize("NFC", user_profile.get("program_type", "")).lower()
    q_low = unicodedata.normalize("NFC", query).lower()
    if "đặc thù" in prog or "đặc thù" in q_low or "1117" in q_low:
        filters["prefer_doc_keyword"] = "cơ chế đặc thù"
    elif "liên thông" in prog:
        filters["prefer_doc_keyword"] = "liên thông"
    if user_profile.get("cohort"):
        filters["cohort"] = user_profile["cohort"]
    if user_profile.get("student_year"):
        filters["student_year"] = user_profile["student_year"]
    return filters


def _format_user_profile(user_profile: dict[str, str]) -> str:
    if not user_profile:
        return "(Chưa có thông tin hồ sơ người dùng)"
    labels = {
        "program_type": "Hệ / Chương trình đào tạo",
        "cohort": "Khóa",
        "student_year": "Sinh viên năm",
    }
    lines = [f"- {labels.get(k, k)}: {v}" for k, v in user_profile.items() if v]
    return "\n".join(lines) or "(Chưa có thông tin hồ sơ người dùng)"


def _heuristic_route(
    query: str,
    user_profile: dict[str, str] | None = None,
    chat_history: list[dict[str, str]] | None = None,
) -> RouterDecision:
    """Deterministic Vietnamese routing fallback using user_profile + recent chat_history."""
    profile = user_profile or {}
    q_low = unicodedata.normalize("NFC", query).lower().strip()
    rewritten = normalize_ictu_text(query)

    # Resolve pronouns from recent user turns (up to 4 turns = 8 messages)
    if chat_history and any(p in q_low for p in ("quy định đó", "điều đó", "trường hợp này", "mức này", "nó")):
        prev_user_msgs = [m.get("content", "") for m in chat_history[-8:] if m.get("role") == "user"]
        if prev_user_msgs:
            rewritten = f"{rewritten} (ngữ cảnh trước: {prev_user_msgs[-1][:120]})"

    # Enrich rewritten query with user_profile context if not already mentioned
    profile_hints: list[str] = []
    if profile.get("program_type") and profile["program_type"].lower() not in rewritten.lower():
        profile_hints.append(f"hệ {profile['program_type']}")
    if profile.get("student_year") and f"năm {profile['student_year']}" not in rewritten.lower():
        profile_hints.append(f"sinh viên năm {profile['student_year']}")
    if profile.get("cohort") and profile["cohort"].lower() not in rewritten.lower():
        profile_hints.append(f"khóa {profile['cohort']}")
    if profile_hints:
        rewritten = f"{rewritten} [{', '.join(profile_hints)}]"

    filters = _derive_context_filters(profile, rewritten)
    prefer_kw = filters.get("prefer_doc_keyword", "")

    greetings = ("xin chào", "chào bạn", "hello", "hi ", "bạn là ai", "giới thiệu")
    if any(q_low.startswith(g) or q_low == g.strip() for g in greetings) and len(q_low) < 60:
        return RouterDecision(
            rewritten_query=rewritten,
            strategy="DIRECT",
            prefer_doc_keyword=prefer_kw,
            reasoning="Heuristic greeting",
        )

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
            prefer_doc_keyword=prefer_kw,
            reasoning="Heuristic multi-condition student scenario with metrics/thresholds",
        )

    graph_kws = ("tham chiếu", "ngoại lệ", "trừ trường hợp", "sửa đổi", "bổ sung", "thay thế", "theo điều", "khoản")
    if any(kw in q_low for kw in graph_kws):
        return RouterDecision(
            rewritten_query=rewritten,
            strategy="GRAPH_TRAVERSAL",
            prefer_doc_keyword=prefer_kw,
            reasoning="Heuristic cross-reference / exception / amendment query",
        )

    return RouterDecision(
        rewritten_query=rewritten,
        strategy="HYBRID_SEARCH",
        prefer_doc_keyword=prefer_kw,
        reasoning="Heuristic default lookup",
    )


def make_router_node(llm: ResilientGeminiLLM | None = None):
    """Create the LangGraph ``router`` node callable."""
    prompt_cfg = yaml.safe_load(ROUTER_PROMPT_PATH.read_text(encoding="utf-8"))
    direct_cfg = yaml.safe_load(DIRECT_PROMPT_PATH.read_text(encoding="utf-8"))
    try:
        reg_entry = get_agent_prompt("router")
        prompt_version = str(reg_entry.get("version", "v1"))
    except Exception:  # noqa: BLE001
        prompt_version = "legacy"
    active_llm = llm or ResilientGeminiLLM(tier="fast")

    def router_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw_input = unicodedata.normalize("NFC", state.get("input", "").strip())
        ablation_mode = state.get("ablation_mode", "full_system")
        user_profile = dict(state.get("user_profile") or {})
        history = state.get("chat_history") or []
        # Up to 4 recent turns (8 messages: user + assistant per turn)
        recent_history = history[-8:]
        history_str = (
            "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in recent_history)
            if recent_history
            else "(Không có lịch sử trước đó)"
        )
        profile_str = _format_user_profile(user_profile)

        tokens = {"prompt_tokens": 0, "completion_tokens": 0}
        model_used = "heuristic"

        # Non-adaptive ablation modes force fixed routing without adaptive LLM routing
        router_mode = os.getenv("ROUTER_MODE", "hybrid").strip().lower()
        conf_threshold = float(os.getenv("ROUTER_CONFIDENCE_THRESHOLD", "0.60"))
        local_model_path = Path(os.getenv("LOCAL_ROUTER_MODEL_PATH", str(DEFAULT_MODEL_PATH)))
        router_source = "llm_fallback"
        router_confidence = 1.0

        if ablation_mode == "naive_rag":
            decision = RouterDecision(
                rewritten_query=normalize_ictu_text(raw_input),
                strategy="HYBRID_SEARCH",
                reasoning="Ablation mode naive_rag forces vector-only retrieval.",
            )
            router_source = "ablation_fixed"
        elif ablation_mode == "static_graph":
            decision = RouterDecision(
                rewritten_query=normalize_ictu_text(raw_input),
                strategy="GRAPH_TRAVERSAL",
                reasoning="Ablation mode static_graph forces fixed graph traversal.",
            )
            router_source = "ablation_fixed"
        elif router_mode == "local":
            base_dec = _heuristic_route(raw_input, user_profile=user_profile, chat_history=recent_history)
            local_pred = predict_local_strategy(base_dec.rewritten_query, model_path=local_model_path)
            if local_pred is not None:
                pred_strat, pred_conf = local_pred
                valid_strat: StrategyType = (
                    pred_strat  # type: ignore[assignment]
                    if pred_strat in {"DIRECT", "HYBRID_SEARCH", "GRAPH_TRAVERSAL", "DEEP_HYPOTHESIS"}
                    else base_dec.strategy
                )
                decision = RouterDecision(
                    rewritten_query=base_dec.rewritten_query,
                    strategy=valid_strat,
                    prefer_doc_keyword=base_dec.prefer_doc_keyword,
                    reasoning=f"Local TF-IDF router (conf={pred_conf:.2f})",
                )
                model_used = "local_tfidf_router"
                router_source = "local_fast"
                router_confidence = round(float(pred_conf), 4)
            else:
                decision = base_dec
                model_used = "heuristic"
                router_source = "heuristic_fallback"
                router_confidence = 0.5
        else:
            used_local_hybrid = False
            if router_mode == "hybrid" and not recent_history:
                base_dec = _heuristic_route(raw_input, user_profile=user_profile, chat_history=recent_history)
                local_pred = predict_local_strategy(base_dec.rewritten_query, model_path=local_model_path)
                if local_pred is not None:
                    pred_strat, pred_conf = local_pred
                    router_confidence = round(float(pred_conf), 4)
                    if pred_conf >= conf_threshold:
                        valid_strat_h: StrategyType = (
                            pred_strat  # type: ignore[assignment]
                            if pred_strat in {"DIRECT", "HYBRID_SEARCH", "GRAPH_TRAVERSAL", "DEEP_HYPOTHESIS"}
                            else base_dec.strategy
                        )
                        decision = RouterDecision(
                            rewritten_query=base_dec.rewritten_query,
                            strategy=valid_strat_h,
                            prefer_doc_keyword=base_dec.prefer_doc_keyword,
                            reasoning=f"Hybrid cascade local_fast (conf={pred_conf:.2f} >= {conf_threshold:.2f})",
                        )
                        model_used = "local_tfidf_router"
                        router_source = "local_fast"
                        used_local_hybrid = True

            if not used_local_hybrid:
                router_source = "llm_fallback"
                user_prompt = prompt_cfg["user_prompt_template"].format(
                    user_profile=profile_str,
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
                    if isinstance(parsed, RouterDecision):
                        decision = parsed
                    else:
                        decision = _heuristic_route(raw_input, user_profile=user_profile, chat_history=recent_history)
                        router_source = "heuristic_fallback"
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Router LLM failed (%s); falling back to heuristic router.", exc)
                    decision = _heuristic_route(raw_input, user_profile=user_profile, chat_history=recent_history)
                    router_source = "heuristic_fallback"

        context_filters = _derive_context_filters(user_profile, decision.rewritten_query)
        if decision.prefer_doc_keyword:
            context_filters["prefer_doc_keyword"] = decision.prefer_doc_keyword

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
            "user_profile": user_profile,
            "context_filters": context_filters,
            "history_turns_used": len(recent_history) // 2 + (len(recent_history) % 2),
            "reason": decision.reasoning,
            "model": model_used,
            "router_source": router_source,
            "router_confidence": router_confidence,
            "prompt_version": prompt_version,
            "latency_ms": round(elapsed_ms, 2),
            "tokens": tokens,
        }

        return {
            "rewritten_query": decision.rewritten_query,
            "strategy": decision.strategy,
            "context_filters": context_filters,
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
