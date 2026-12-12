"""Verification Agent (Node 4): Claim grounding, confidence scoring, retry routing, and synthesis.

Follows ``.agent/rules/architecture.md`` and ``.agent/skills/langgraph-debugger/SKILL.md``:
- Uses Gemini Strong tier (``configs/prompts/verifier.yaml``) + ``claim_grounding_skill``.
- Computes ``confidence_score = supported_claims / total_claims``.
- Tracks whether the verification loop revised the conclusion compared to
  ``initial_hypothesis_answer`` and records ``conclusion_revised`` + ``draft_similarity``
  in ``trace_logs``.
- If any claim is ``CONTRADICTED`` or ``MISSING_EVIDENCE`` and ``retry_count < max_retries``:
  increments ``retry_count`` and emits targeted ``refinement_queries`` (including
  ``counter_checks``) to loop back to ``retriever``.
- If still unsupported after ``retry_count >= max_retries``: emits Honest Abstention fallback.
"""

from __future__ import annotations

import inspect
import logging
import os
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import yaml

from src.agent_skills.claim_grounding_skill import ground_claims
from src.agent_skills.symbolic_verifier_skill import verify_hypothesis_symbolically
from src.agents.hypothesis_agent import format_citation
from src.agents.state import (
    AgentState,
    ResilientGeminiLLM,
    accumulate_latency,
    accumulate_tokens,
)
from src.config.prompt_registry import get_agent_prompt

logger = logging.getLogger("agents.verifier")

VERIFIER_PROMPT_PATH = Path("configs/prompts/verifier.yaml")

HONEST_FALLBACK_MESSAGE = (
    "Hiện tại hệ thống chưa tìm thấy đủ căn cứ trực tiếp trong bộ văn bản quy chế ICTU được nạp "
    "để kết luận chính xác câu hỏi này. Bạn vui lòng tham khảo thêm tại Phòng Đào tạo / "
    "Phòng Công tác HSSV ICTU hoặc cung cấp thêm số hiệu văn bản liên quan."
)


def _build_honest_fallback(chunks: list[dict[str, Any]], calc_notes: list[str]) -> str:
    parts = [HONEST_FALLBACK_MESSAGE]
    if calc_notes:
        parts.append("\n**Kết quả tính toán tham khảo theo dữ liệu bạn cung cấp:**\n" + "\n".join(f"- {n}" for n in calc_notes))
    if chunks:
        related = "\n".join(f"- {format_citation(c)}: {c.get('breadcrumb', '')}" for c in chunks[:4])
        parts.append(f"\n**Tài liệu liên quan gần nhất đã tra cứu:**\n{related}")
    return "\n".join(parts)


def _detect_conclusion_revision(
    initial_hypothesis: str,
    final_answer: str,
    retry_count: int,
    decision_label: str,
) -> tuple[bool, float]:
    """Compare final_answer against initial_hypothesis_answer to detect conclusion revisions."""
    init_norm = " ".join((initial_hypothesis or "").split()).lower()
    final_norm = " ".join((final_answer or "").split()).lower()
    if not init_norm or not final_norm:
        return (decision_label == "HONEST_FALLBACK" or retry_count > 0), 0.0
    similarity = round(SequenceMatcher(None, init_norm, final_norm).ratio(), 4)
    revised = retry_count > 0 or decision_label == "HONEST_FALLBACK" or similarity < 0.85
    return revised, similarity


def _supports_kwarg(fn: Any, kwarg: str) -> bool:
    """Return True if ``fn`` accepts ``kwarg`` explicitly or via ``**kwargs``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return kwarg in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def make_verifier_node(llm: ResilientGeminiLLM | None = None):
    """Create the LangGraph ``verifier`` node callable."""
    try:
        prompt_cfg = get_agent_prompt("verifier")
        if "system_prompt" not in prompt_cfg or "user_prompt_template" not in prompt_cfg:
            raise KeyError("Missing prompt fields in registry entry 'verifier'")
        prompt_version = str(prompt_cfg.get("version", "v1"))
    except Exception:  # noqa: BLE001
        prompt_cfg = yaml.safe_load(VERIFIER_PROMPT_PATH.read_text(encoding="utf-8"))
        prompt_version = "legacy"
    active_llm = llm or ResilientGeminiLLM(tier="strong")

    def verifier_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        chunks = state.get("retrieved_chunks") or []
        claims = state.get("claims") or []
        unchecked_exceptions = state.get("unchecked_exceptions") or []
        counter_checks = state.get("counter_checks") or []
        temporal_warnings = state.get("temporal_warnings") or []
        calc_notes = state.get("calculation_notes") or []
        hypothesis_answer = state.get("hypothesis_answer", "")
        initial_hypothesis = state.get("initial_hypothesis_answer") or hypothesis_answer
        rewritten_query = state.get("rewritten_query") or state.get("input", "")
        retry_count = int(state.get("retry_count", 0))
        max_retries = min(int(state.get("max_retries", 2)), 2)
        ablation_mode = state.get("ablation_mode", "full_system")

        tokens = {"prompt_tokens": 0, "completion_tokens": 0}

        # Selective Verification eligibility: true 0ms-LLM path on simple HYBRID_SEARCH queries
        selective_enabled = os.getenv("SELECTIVE_VERIFICATION", "false").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        selective_eligible = (
            selective_enabled
            and ablation_mode == "full_system"
            and str(state.get("strategy", "")).upper() == "HYBRID_SEARCH"
            and retry_count == 0
            and bool(chunks)
            and not temporal_warnings
        )

        # Step 1: Ground every claim against retrieved chunks
        ground_kwargs: dict[str, Any] = {
            "claims": claims,
            "evidence_chunks": chunks,
            "temporal_warnings": temporal_warnings,
            "llm": active_llm,
        }
        if _supports_kwarg(ground_claims, "use_llm"):
            ground_kwargs["use_llm"] = not selective_eligible
        verifications, suggested_refinements, g_tok = ground_claims(**ground_kwargs)
        tokens["prompt_tokens"] += g_tok.get("prompt_tokens", 0)
        tokens["completion_tokens"] += g_tok.get("completion_tokens", 0)

        # Step 1b: Neuro-Symbolic formal constraint verification (QĐ 488, QĐ 580, QĐ 1117)
        # Strictly enabled ONLY for full_system (isolated from naive_rag, adaptive_only, adaptive_graph_no_verify).
        if ablation_mode == "full_system":
            sym_verdict = verify_hypothesis_symbolically(
                query=rewritten_query,
                hypothesis_answer=hypothesis_answer,
                user_profile=dict(state.get("user_profile") or {}),
            )
            if not sym_verdict.consistent:
                for idx_v, rule_msg in enumerate(sym_verdict.violated_rules, start=1):
                    verifications.append(
                        {
                            "claim_id": f"SYM_{idx_v}",
                            "statement": hypothesis_answer[:220],
                            "verdict": "CONTRADICTED",
                            "reason": rule_msg,
                            "supporting_node_ids": [],
                        }
                    )
                    suggested_refinements.append(rule_msg[:140])
            sym_consistent = sym_verdict.consistent
            sym_violated_rules = sym_verdict.violated_rules
        else:
            sym_consistent = True
            sym_violated_rules = []

        supported_count = sum(1 for v in verifications if v.get("verdict") == "SUPPORTED")
        contradicted_count = sum(1 for v in verifications if v.get("verdict") == "CONTRADICTED")
        missing_count = sum(1 for v in verifications if v.get("verdict") == "MISSING_EVIDENCE")

        # Decide PASS vs RETRY vs HONEST_FALLBACK
        has_evidence = len(chunks) > 0
        passed = has_evidence and contradicted_count == 0 and (
            (len(verifications) > 0 and missing_count == 0)
            or (len(verifications) == 0 and bool(hypothesis_answer.strip()))
        )

        # Confidence score = supported_claims / total_claims
        if verifications:
            confidence_score = round(supported_count / len(verifications), 4)
        else:
            confidence_score = 1.0 if (passed and has_evidence) else 0.0

        will_retry = (not passed) and (retry_count < max_retries)
        refinement_queries: list[str] = []

        if will_retry:
            refinement_queries = list(suggested_refinements)
            for item in [*counter_checks[:2], *unchecked_exceptions[:2]]:
                if item and item not in refinement_queries:
                    refinement_queries.append(item)
            if not refinement_queries:
                refinement_queries = [f"{rewritten_query} điều kiện ngoại lệ quy định"]

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            trace_entry = {
                "step": "verifier",
                "retry_count": retry_count,
                "decision": "RETRY",
                "confidence_score": confidence_score,
                "conclusion_revised": False,
                "reason": (
                    f"supported={supported_count}, contradicted={contradicted_count}, "
                    f"missing={missing_count}; triggering retry {retry_count + 1}/{max_retries}"
                ),
                "refinement_queries": refinement_queries,
                "prompt_version": prompt_version,
                "latency_ms": round(elapsed_ms, 2),
                "tokens": tokens,
            }
            return {
                "verifications": verifications,
                "verification_passed": False,
                "confidence_score": confidence_score,
                "refinement_queries": refinement_queries,
                "retry_count": retry_count + 1,
                "final_answer": "",
                "total_tokens": accumulate_tokens(
                    state.get("total_tokens"),
                    tokens.get("prompt_tokens", 0),
                    tokens.get("completion_tokens", 0),
                ),
                "latency_by_node": accumulate_latency(state.get("latency_by_node"), "verifier", elapsed_ms),
                "trace_logs": [trace_entry],
            }

        # Either PASSED or reached max_retries -> produce final_answer
        citations = list(
            dict.fromkeys(
                [c.get("citation_label", "") for c in claims if c.get("citation_label")]
                + [format_citation(ch) for ch in chunks[:4]]
            )
        )

        selective_fast_pass = (
            selective_eligible
            and passed
            and not calc_notes
            and bool(hypothesis_answer.strip())
        )

        if not has_evidence or (len(verifications) > 0 and supported_count == 0):
            final_answer = _build_honest_fallback(chunks, calc_notes)
            decision_label = "HONEST_FALLBACK"
            model_used = "policy_fallback"
        elif selective_fast_pass:
            final_answer = hypothesis_answer
            decision_label = "SELECTIVE_FAST_PASS"
            model_used = "selective_skip_synthesis"
        else:
            verif_block = "\n".join(
                f"- {v['claim_id']} [{v['verdict']}]: {v['statement']} (Lý do: {v['reason']})"
                for v in verifications
            ) or "Không có mệnh đề tách rời."
            evidence_block = "\n\n".join(
                f"{format_citation(c)} (ID={c.get('node_id')}):\n{c.get('content', '')[:1000]}"
                for c in chunks[:10]
            )
            user_prompt = prompt_cfg["user_prompt_template"].format(
                rewritten_query=rewritten_query,
                hypothesis_answer=hypothesis_answer,
                verifications=verif_block,
                temporal_warnings="\n".join(f"- {w}" for w in temporal_warnings) or "Không có.",
                calculation_notes="\n".join(f"- {n}" for n in calc_notes) or "Không có.",
                retrieved_chunks=evidence_block,
            )
            try:
                final_answer, s_tok, model_used = active_llm.generate_text(
                    system_prompt=prompt_cfg["system_prompt"],
                    user_prompt=user_prompt,
                    temperature=0.1,
                )
                tokens["prompt_tokens"] += s_tok.get("prompt_tokens", 0)
                tokens["completion_tokens"] += s_tok.get("completion_tokens", 0)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Verifier synthesis LLM failed (%s); using grounded hypothesis fallback.", exc)
                model_used = "grounded_fallback"
                parts = [hypothesis_answer]
                if temporal_warnings:
                    parts.append("\n**Lưu ý hiệu lực văn bản:**\n" + "\n".join(f"- {w}" for w in temporal_warnings))
                if citations:
                    parts.append("\n**Nguồn trích dẫn:** " + "; ".join(citations))
                final_answer = "\n".join(parts)

            decision_label = "PASS" if passed else "BEST_EFFORT_AT_MAX_RETRIES"

        conclusion_revised, draft_similarity = _detect_conclusion_revision(
            initial_hypothesis=initial_hypothesis,
            final_answer=final_answer,
            retry_count=retry_count,
            decision_label=decision_label,
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        trace_entry = {
            "step": "verifier",
            "retry_count": retry_count,
            "decision": decision_label,
            "confidence_score": confidence_score,
            "conclusion_revised": conclusion_revised,
            "draft_similarity": draft_similarity,
            "reason": f"supported={supported_count}, contradicted={contradicted_count}, missing={missing_count}",
            "symbolic_consistent": sym_consistent,
            "symbolic_violated_rules": sym_violated_rules,
            "prompt_version": prompt_version,
            "model": model_used,
            "latency_ms": round(elapsed_ms, 2),
            "tokens": tokens,
        }

        return {
            "verifications": verifications,
            "verification_passed": passed,
            "confidence_score": confidence_score,
            "final_answer": final_answer,
            "citations": citations,
            "total_tokens": accumulate_tokens(
                state.get("total_tokens"),
                tokens.get("prompt_tokens", 0),
                tokens.get("completion_tokens", 0),
            ),
            "latency_by_node": accumulate_latency(state.get("latency_by_node"), "verifier", elapsed_ms),
            "trace_logs": [trace_entry],
        }

    return verifier_node
