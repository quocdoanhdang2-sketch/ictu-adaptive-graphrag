"""Hypothesis Agent (Node 3): Reasons over retrieved evidence & emits structured claims + counter_checks.

Uses Gemini Fast tier (``configs/prompts/hypothesis.yaml``) to generate:
- ``hypothesis_answer``: Grounded Vietnamese draft answer.
- ``initial_hypothesis_answer``: Preserved first-pass draft across retries for Verification Telemetry.
- ``claims``: Structured list of verifiable claims with ``[Tên Văn Bản - Điều X, Khoản Y]`` citations.
- ``counter_checks``: Counter-hypothesis exceptions / exclusion conditions to verify on the graph.
- ``unchecked_exceptions``: Potential exceptions or cross-references requiring Verifier inspection.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from src.agents.state import (
    AgentState,
    ClaimItem,
    ResilientGeminiLLM,
    accumulate_latency,
    accumulate_tokens,
)
from src.config.prompt_registry import get_agent_prompt

logger = logging.getLogger("agents.hypothesis")

HYPOTHESIS_PROMPT_PATH = Path("configs/prompts/hypothesis.yaml")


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


def format_citation(chunk: dict[str, Any]) -> str:
    doc_title = chunk.get("decision_number") or chunk.get("doc_title") or chunk.get("doc_id", "Văn bản ICTU")
    art = chunk.get("article_number", "?")
    clause = chunk.get("clause_number", "0")
    if str(clause) == "0":
        return f"[{doc_title} - Điều {art}]"
    return f"[{doc_title} - Điều {art}, Khoản {clause}]"


def _format_chunks_for_prompt(chunks: list[dict[str, Any]]) -> str:
    if not chunks:
        return "(Không tìm thấy điều khoản nào trong Neo4j)"
    blocks: list[str] = []
    for c in chunks[:12]:
        cit = format_citation(c)
        blocks.append(f"- ID={c.get('node_id')} | {cit} | Breadcrumb={c.get('breadcrumb', '')}\n{c.get('content', '')[:1200]}")
    return "\n\n".join(blocks)


def _format_graph_context(graph_context: list[dict[str, Any]]) -> str:
    if not graph_context:
        return "(Không có ngữ cảnh thực thể đồ thị bổ sung)"
    lines = [
        f"- ({g.get('source_node_id')}) -[{g.get('relation_path')}]-> ({g.get('entity_type')}: {g.get('entity_name')})"
        for g in graph_context[:15]
    ]
    return "\n".join(lines)


def _extractive_fallback_hypothesis(chunks: list[dict[str, Any]], calc_notes: list[str]) -> HypothesisOutput:
    """Deterministic extractive fallback when LLM quota is temporarily exhausted."""
    if not chunks:
        return HypothesisOutput(
            hypothesis_answer="Chưa tìm thấy điều khoản quy chế ICTU trực tiếp liên quan trong cơ sở dữ liệu.",
            claims=[],
            counter_checks=["Kiểm tra lại phạm vi văn bản quy chế ICTU hoặc đối tượng áp dụng đặc thù."],
            unchecked_exceptions=["Cần bổ sung truy vấn tìm kiếm điều khoản liên quan."],
        )
    top = chunks[:4]
    claims: list[ClaimItem] = []
    answer_parts: list[str] = []
    if calc_notes:
        answer_parts.append("**Kết quả tính toán học vụ:**\n" + "\n".join(f"- {n}" for n in calc_notes))

    answer_parts.append("**Căn cứ trích xuất trực tiếp từ quy chế ICTU:**")
    for idx, ch in enumerate(top, start=1):
        cit = format_citation(ch)
        snippet = ch.get("content", "").strip().replace("\n", " ")[:320]
        claims.append(
            ClaimItem(
                claim_id=f"C{idx}",
                statement=snippet,
                cited_node_ids=[ch["node_id"]],
                citation_label=cit,
            )
        )
        answer_parts.append(f"- {cit}: {snippet}...")

    return HypothesisOutput(
        hypothesis_answer="\n".join(answer_parts),
        claims=claims,
        counter_checks=["Kiểm tra các điều khoản ngoại lệ (CO_NGOAI_LE) hoặc quyết định sửa đổi mới hơn."],
        unchecked_exceptions=[],
    )


def make_hypothesis_node(llm: ResilientGeminiLLM | None = None):
    """Create the LangGraph ``hypothesis`` node callable."""
    prompt_cfg = yaml.safe_load(HYPOTHESIS_PROMPT_PATH.read_text(encoding="utf-8"))
    try:
        reg_entry = get_agent_prompt("hypothesis")
        prompt_version = str(reg_entry.get("version", "v1"))
    except Exception:  # noqa: BLE001
        prompt_version = "legacy"
    active_llm = llm or ResilientGeminiLLM(tier="fast")

    def hypothesis_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        chunks = state.get("retrieved_chunks") or []
        graph_context = state.get("graph_context") or []
        temporal_warnings = state.get("temporal_warnings") or []
        calc_notes = state.get("calculation_notes") or []
        rewritten_query = state.get("rewritten_query") or state.get("input", "")
        ablation_mode = state.get("ablation_mode", "full_system")

        tokens = {"prompt_tokens": 0, "completion_tokens": 0}
        model_used = "extractive_fallback"

        user_prompt = prompt_cfg["user_prompt_template"].format(
            rewritten_query=rewritten_query,
            temporal_warnings="\n".join(f"- {w}" for w in temporal_warnings) or "Không có.",
            calculation_notes="\n".join(f"- {n}" for n in calc_notes) or "Không có.",
            graph_context=_format_graph_context(graph_context),
            retrieved_chunks=_format_chunks_for_prompt(chunks),
        )

        try:
            parsed, tokens, model_used = active_llm.generate_structured(
                system_prompt=prompt_cfg["system_prompt"],
                user_prompt=user_prompt,
                schema=HypothesisOutput,
                temperature=0.1,
            )
            assert isinstance(parsed, HypothesisOutput)
            output = parsed
        except Exception as exc:  # noqa: BLE001
            logger.warning("Hypothesis LLM failed (%s); using extractive fallback.", exc)
            output = _extractive_fallback_hypothesis(chunks, calc_notes)

        citations = list(dict.fromkeys(c.citation_label for c in output.claims if c.citation_label))
        if not citations:
            citations = list(dict.fromkeys(format_citation(ch) for ch in chunks[:4]))

        # Preserve the very first draft answer across retries for Verification Telemetry
        initial_draft = state.get("initial_hypothesis_answer") or output.hypothesis_answer

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        trace_entry = {
            "step": "hypothesis",
            "retry_count": state.get("retry_count", 0),
            "claims_count": len(output.claims),
            "counter_checks": output.counter_checks,
            "unchecked_exceptions": output.unchecked_exceptions,
            "prompt_version": prompt_version,
            "model": model_used,
            "latency_ms": round(elapsed_ms, 2),
            "tokens": tokens,
        }

        result: dict[str, Any] = {
            "initial_hypothesis_answer": initial_draft,
            "hypothesis_answer": output.hypothesis_answer,
            "claims": [c.model_dump() for c in output.claims],
            "counter_checks": output.counter_checks,
            "unchecked_exceptions": output.unchecked_exceptions,
            "citations": citations,
            "total_tokens": accumulate_tokens(
                state.get("total_tokens"),
                tokens.get("prompt_tokens", 0),
                tokens.get("completion_tokens", 0),
            ),
            "latency_by_node": accumulate_latency(state.get("latency_by_node"), "hypothesis", elapsed_ms),
            "trace_logs": [trace_entry],
        }

        # For ablation modes without verifier, hypothesis_answer becomes final_answer directly
        if ablation_mode != "full_system":
            result["final_answer"] = output.hypothesis_answer

        return result

    return hypothesis_node
