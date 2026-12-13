"""Retrieval Agent (Node 2): Orchestrates the right combination of Neo4j Runtime Skills.

Selects skills adaptively based on ``strategy``, ``ablation_mode``, and retry
``refinement_queries``:
- ``naive_rag``: Vector-only search on ``khoan_vector_index``.
- ``HYBRID_SEARCH`` / ``adaptive_only``: ``exact_clause_lookup`` + ``hybrid_search`` (RRF k=60).
- ``GRAPH_TRAVERSAL`` / ``static_graph`` / ``DEEP_HYPOTHESIS``:
  ``exact_clause_lookup`` + ``hybrid_search`` + ``expand_cross_references`` (2-hop)
  + ``check_temporal_conflicts`` + academic calculation extraction if numeric metrics present.
- Merges & deduplicates chunks across retries by ``node_id``.
"""

from __future__ import annotations

import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from src.agent_skills.academic_calculator_skill import (
    classify_drl,
    convert_10_to_4,
    evaluate_academic_warning_ictu,
    evaluate_scholarship_eligibility,
)
from src.agent_skills.cross_reference_expander import expand_cross_references
from src.agent_skills.exact_clause_lookup_skill import exact_clause_lookup
from src.agent_skills.hybrid_search_skill import hybrid_search
from src.agent_skills.regulation_diff_skill import (
    compare_regulation_amendments,
    format_amendment_diff_markdown,
)
from src.agent_skills.rerank_skill import rerank_chunks
from src.agent_skills.sis_credit_audit_skill import (
    audit_graduation_credits,
    format_credit_audit_summary,
)
from src.agent_skills.structured_table_skill import (
    format_table_hit_note,
    query_structured_tables,
)
from src.agent_skills.temporal_conflict_checker import check_temporal_conflicts
from src.agents.state import (
    AgentState,
    ResilientGeminiLLM,
    accumulate_latency,
    accumulate_tokens,
)
from src.graph.neo4j_client import Neo4jClient

logger = logging.getLogger("agents.retriever")


def _run_academic_calculations_from_query(query: str) -> list[str]:
    """Detect GPA/CPA/ĐRL/failed-credit figures in a Vietnamese query and compute deterministic notes."""
    q_low = query.lower()
    notes: list[str] = []

    gpa_m = re.search(r"(?:gpa|đtbhk|điểm\s+trung\s+bình\s+học\s+kỳ)\s*(?:là|đạt|=|:)?\s*(\d+(?:[\.,]\d+)?)", q_low)
    cpa_m = re.search(r"(?:cpa|đtbtl|điểm\s+trung\s+bình\s+tích\s+lũy)\s*(?:là|đạt|=|:)?\s*(\d+(?:[\.,]\d+)?)", q_low)
    drl_m = re.search(r"(?:đrl|điểm\s+rèn\s+luyện)\s*(?:là|đạt|=|:)?\s*(\d+(?:[\.,]\d+)?)", q_low)
    debt_m = re.search(r"(?:nợ|trượt|không\s+đạt)\s*(\d+)\s*(?:tín\s+chỉ|tc)", q_low)
    reg_m = re.search(r"đăng\s+ký\s*(\d+)\s*(?:tín\s+chỉ|tc)", q_low)
    year_m = re.search(r"(?:năm\s+thứ\s+|năm\s+)(\d)", q_low)
    score10_m = re.search(r"(\d+(?:[\.,]\d+)?)\s*(?:điểm\s*)?(?:hệ\s*10|thang\s*10)", q_low)

    sem_gpa = float(gpa_m.group(1).replace(",", ".")) if gpa_m else None
    cum_cpa = float(cpa_m.group(1).replace(",", ".")) if cpa_m else None
    drl = float(drl_m.group(1).replace(",", ".")) if drl_m else None
    failed_tc = float(debt_m.group(1)) if debt_m else 0.0
    reg_tc = float(reg_m.group(1)) if reg_m else None
    study_year = int(year_m.group(1)) if year_m else 1

    if score10_m:
        s10 = float(score10_m.group(1).replace(",", "."))
        if 0.0 <= s10 <= 10.0:
            conv = convert_10_to_4(s10)
            notes.append(
                f"Quy đổi điểm hệ 10 -> hệ 4: {conv['score_10']} điểm = điểm chữ {conv['letter_grade']} "
                f"({conv['score_4']} hệ 4, {'Đạt' if conv['passed'] else 'Không đạt'})."
            )

    if drl is not None and 0.0 <= drl <= 100.0:
        drl_res = classify_drl(drl)
        notes.append(f"Phân loại Điểm rèn luyện ({drl}): loại {drl_res['drl_rank']}.")

    if any(x is not None for x in (sem_gpa, cum_cpa)) or failed_tc > 0:
        if "cảnh báo" in q_low or "buộc thôi học" in q_low or failed_tc > 0 or (sem_gpa is not None and sem_gpa < 1.5):
            warn = evaluate_academic_warning_ictu(
                semester_gpa_4=sem_gpa if (sem_gpa is not None and sem_gpa <= 4.0) else None,
                cumulative_gpa_4=cum_cpa if (cum_cpa is not None and cum_cpa <= 4.0) else None,
                study_year=study_year,
                semester_failed_credits=failed_tc if reg_tc else 0.0,
                semester_registered_credits=reg_tc,
                cumulative_failed_credits=failed_tc if not reg_tc else 0.0,
            )
            if warn["is_warned"]:
                notes.append("Đánh giá cảnh báo học tập ICTU: CÓ NGUY CƠ BỊ CẢNH BÁO — " + "; ".join(warn["triggered_reasons"]))
            else:
                notes.append("Đánh giá cảnh báo học tập ICTU: KHÔNG chạm ngưỡng cảnh báo theo các chỉ số cung cấp.")

        if "học bổng" in q_low and sem_gpa is not None and sem_gpa <= 4.0 and drl is not None:
            hb = evaluate_scholarship_eligibility(
                semester_gpa_4=sem_gpa,
                drl_score=drl,
                registered_credits=reg_tc or 15.0,
                has_failed_course=(failed_tc > 0 or "điểm f" in q_low or "trượt" in q_low),
                has_disciplinary_action=("kỷ luật" in q_low or "khiển trách" in q_low),
            )
            if hb["eligible"]:
                notes.append(
                    f"Đánh giá điều kiện Học bổng KKHT (theo công thức chuẩn): ĐỦ ĐIỀU KIỆN — Mức đề xuất: {hb['tier']} "
                    f"(ĐRL loại {hb['drl_rank']})."
                )
            else:
                notes.append(
                    "Đánh giá điều kiện Học bổng KKHT (theo công thức chuẩn): KHÔNG ĐỦ ĐIỀU KIỆN — "
                    + "; ".join(hb["blockers"])
                )

    return notes


_GRADUATION_AUDIT_KWS = (
    "tốt nghiệp",
    "tín chỉ tích lũy",
    "đồ án tốt nghiệp",
    "khóa luận",
    "bảo vệ đồ án",
    "xét tốt nghiệp",
)


def _run_credit_audit_from_query(
    query: str,
    context_filters: dict[str, str] | None = None,
) -> str | None:
    """Detect graduation/thesis credit + CPA figures in a Vietnamese query and run deterministic credit audit."""
    q_low = query.lower()
    if not any(kw in q_low for kw in _GRADUATION_AUDIT_KWS):
        return None

    debt_m = re.search(r"(?:nợ|trượt|không\s+đạt)\s*(\d+)\s*(?:tín\s+chỉ|tc)", q_low)
    failed_credits = int(debt_m.group(1)) if debt_m else 0

    req_m = re.search(r"(?:yêu\s+cầu|tổng\s+số|khung|chương\s+trình)\s*(?:là\s*)?(\d{3})\s*(?:tín\s+chỉ|tc)", q_low)
    required_credits = int(req_m.group(1)) if req_m and 60 <= int(req_m.group(1)) <= 220 else None

    comp_m = re.search(
        r"(?:tích\s+lũy|đã\s+đạt|hoàn\s+thành|có)\s*(?:được\s*)?(\d{1,3})\s*(?:tín\s+chỉ|tc)",
        q_low,
    ) or re.search(r"(\d{1,3})\s*(?:tín\s+chỉ|tc)\s*tích\s+lũy", q_low)
    completed_credits: int | None = int(comp_m.group(1)) if comp_m else None

    if completed_credits is None:
        for m in re.finditer(r"(\d{2,3})\s*(?:tín\s+chỉ|tc)", q_low):
            val = int(m.group(1))
            prefix = q_low[max(0, m.start() - 18) : m.start()]
            if any(tok in prefix for tok in ("nợ", "trượt", "không đạt", "yêu cầu", "tổng số")):
                continue
            if required_credits is not None and val == required_credits:
                continue
            completed_credits = val
            break

    cpa_m = re.search(
        r"(?:cpa|đtbtl|điểm\s+trung\s+bình\s+tích\s+lũy|gpa)\s*(?:là|đạt|=|:)?\s*(\d+(?:[\.,]\d+)?)",
        q_low,
    )
    cpa_val: float | None = float(cpa_m.group(1).replace(",", ".")) if cpa_m else None
    if cpa_val is not None and cpa_val > 4.0:
        cpa_val = None

    if completed_credits is None and cpa_val is None:
        return None

    filters = context_filters or {}
    program_type = "ky_su" if "kỹ sư" in q_low else str(filters.get("program_type") or "dai_tra")
    english_positive = any(
        tok in q_low
        for tok in (
            "đạt chuẩn đầu ra ngoại ngữ",
            "đã đạt ngoại ngữ",
            "đã có chứng chỉ ngoại ngữ",
            "có chứng chỉ tiếng anh",
            "có ielts",
            "có toeic",
            "có b1",
        )
    )
    english_negative = any(
        tok in q_low
        for tok in ("chưa đạt ngoại ngữ", "chưa có chứng chỉ ngoại ngữ", "chưa hoàn thành chuẩn đầu ra ngoại ngữ")
    )
    english_exit_met = english_positive and not english_negative

    audit_res = audit_graduation_credits(
        completed_credits=completed_credits if completed_credits is not None else 0,
        cpa_4=cpa_val if cpa_val is not None else 2.0,
        program_type=program_type,
        required_credits=required_credits,
        english_exit_met=english_exit_met,
        failed_credits=failed_credits,
    )
    return format_credit_audit_summary(audit_res)


def compress_retrieved_chunks(
    chunks: list[dict[str, Any]],
    max_chunks: int = 4,
) -> list[dict[str, Any]]:
    """Prune expanded chunks to Top-K core clauses to improve Context Precision & latency.

    Preserves the top-2 primary ranked chunks plus up to 2 distinct cross-referenced /
    exact-clause chunks, then backfills up to ``max_chunks`` by rank order.
    """
    if max_chunks <= 0 or len(chunks) <= max_chunks:
        return list(chunks)

    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _add(ch: dict[str, Any]) -> None:
        nid = str(ch.get("node_id") or id(ch))
        if nid not in seen_ids and len(selected) < max_chunks:
            seen_ids.add(nid)
            selected.append(ch)

    for ch in chunks[: min(2, max_chunks)]:
        _add(ch)

    for ch in chunks[2:]:
        sources = set(ch.get("retrieval_sources") or [])
        if sources & {
            "graph_cross_reference",
            "cross_reference",
            "exact_clause_lookup",
            "exact_clause",
            "semantic_exception",
        }:
            _add(ch)
        if len(selected) >= max_chunks:
            break

    for ch in chunks:
        if len(selected) >= max_chunks:
            break
        _add(ch)

    return selected


def make_retrieval_node(neo4j: Neo4jClient, rerank_llm: ResilientGeminiLLM | None = None):
    """Create the LangGraph ``retriever`` node callable."""

    def retrieval_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        strategy = state.get("strategy", "HYBRID_SEARCH")
        ablation_mode = state.get("ablation_mode", "full_system")
        retry_count = state.get("retry_count", 0)
        rewritten_query = state.get("rewritten_query") or state.get("input", "")
        refinement_queries = state.get("refinement_queries") or []
        context_filters = state.get("context_filters") or {}

        queries_to_run = refinement_queries[:2] if (retry_count > 0 and refinement_queries) else [rewritten_query]
        skills_invoked: list[str] = []
        rerank_tokens = {"prompt_tokens": 0, "completion_tokens": 0}

        # Deduplicate & merge with previously retrieved chunks across retries
        merged_chunks: dict[str, dict[str, Any]] = {
            c["node_id"]: c for c in (state.get("retrieved_chunks") or []) if c.get("node_id")
        }

        vector_only = ablation_mode == "naive_rag"
        use_graph = ablation_mode in ("static_graph", "adaptive_graph_no_verify", "full_system") and (
            strategy in ("GRAPH_TRAVERSAL", "DEEP_HYPOTHESIS") or ablation_mode == "static_graph" or retry_count > 0
        )

        speculative_enabled = os.getenv("SPECULATIVE_RETRIEVAL", "false").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        table_hits_speculative: list[dict[str, Any]] = []

        for q in queries_to_run:
            if speculative_enabled and not vector_only:
                with ThreadPoolExecutor(max_workers=3) as pool:
                    fut_exact = pool.submit(exact_clause_lookup, neo4j, q, 6)
                    fut_hybrid = pool.submit(hybrid_search, neo4j, q, 8, 60, None, False)
                    fut_tables = pool.submit(query_structured_tables, q, top_k=2)

                    exact_hits = fut_exact.result()
                    hits = fut_hybrid.result()
                    table_hits_speculative.extend(fut_tables.result())

                skills_invoked.append("speculative_parallel_retrieval")
                if exact_hits:
                    skills_invoked.append("exact_clause_lookup")
                    for item in exact_hits:
                        merged_chunks.setdefault(item["node_id"], item)
                skills_invoked.append("hybrid_search_rrf")
                for item in hits:
                    merged_chunks.setdefault(item["node_id"], item)
            else:
                if not vector_only:
                    exact_hits = exact_clause_lookup(neo4j, q, limit=6)
                    if exact_hits:
                        skills_invoked.append("exact_clause_lookup")
                        for item in exact_hits:
                            merged_chunks.setdefault(item["node_id"], item)

                hits = hybrid_search(neo4j, q, top_k=8, rrf_k=60, vector_only=vector_only)
                skills_invoked.append("vector_only_search" if vector_only else "hybrid_search_rrf")
                for item in hits:
                    merged_chunks.setdefault(item["node_id"], item)

        graph_context = list(state.get("graph_context") or [])
        temporal_warnings = list(state.get("temporal_warnings") or [])

        if use_graph and merged_chunks:
            seed_ids = list(merged_chunks.keys())[:10]
            expanded = expand_cross_references(neo4j, seed_ids, limit=12)
            skills_invoked.append("cross_reference_expander")
            for item in expanded["expanded_chunks"]:
                merged_chunks.setdefault(item["node_id"], item)
            # Deduplicate graph_context entries
            existing_gc = {(g.get("source_node_id"), g.get("entity_name")) for g in graph_context}
            for gc in expanded["graph_context"]:
                key = (gc.get("source_node_id"), gc.get("entity_name"))
                if key not in existing_gc:
                    existing_gc.add(key)
                    graph_context.append(gc)

            t_warns = check_temporal_conflicts(neo4j, list(merged_chunks.values()))
            skills_invoked.append("temporal_conflict_checker")
            for w in t_warns:
                if w not in temporal_warnings:
                    temporal_warnings.append(w)

            diff_kws = ("sửa đổi", "bổ sung", "thay thế", "so sánh", "khác nhau", "cũ và mới", "quy định mới")
            if any(kw in rewritten_query.lower() for kw in diff_kws):
                try:
                    diffs = compare_regulation_amendments(neo4j, keyword="", limit=8)
                    if diffs:
                        skills_invoked.append("regulation_diff_skill")
                        diff_md = format_amendment_diff_markdown(diffs)
                        if diff_md not in temporal_warnings:
                            temporal_warnings.append(diff_md)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("regulation_diff_skill skipped: %s", exc)

        calc_notes = list(state.get("calculation_notes") or [])
        if not vector_only and (strategy == "DEEP_HYPOTHESIS" or any(ch.isdigit() for ch in rewritten_query)):
            new_notes = _run_academic_calculations_from_query(rewritten_query)
            if new_notes:
                skills_invoked.append("academic_calculator")
                for n in new_notes:
                    if n not in calc_notes:
                        calc_notes.append(n)

        if not vector_only and any(ch.isdigit() for ch in rewritten_query):
            credit_audit_note = _run_credit_audit_from_query(rewritten_query, context_filters=context_filters)
            if credit_audit_note:
                skills_invoked.append("sis_credit_audit_skill")
                if credit_audit_note not in calc_notes:
                    calc_notes.append(credit_audit_note)

        # Structured Table-to-SQL lookup for tabular queries (grading scale, tuition, scholarship tiers)
        table_trigger_kws = ("thang điểm", "quy đổi", "học phí", "mức học bổng", "bảng", "xếp loại", "mức thu")
        if not vector_only and (
            table_hits_speculative or any(kw in rewritten_query.lower() for kw in table_trigger_kws)
        ):
            table_hits = table_hits_speculative or query_structured_tables(rewritten_query, top_k=2)
            if table_hits:
                skills_invoked.append("structured_table_skill")
                for th in table_hits:
                    note = format_table_hit_note(th)
                    if note not in calc_notes:
                        calc_notes.append(note)

        candidate_chunks = list(merged_chunks.values())
        if not vector_only and len(candidate_chunks) > 1:
            # Simple HYBRID_SEARCH uses zero-LLM lexical rerank unless RERANK_METHOD env is explicitly forced
            explicit_rerank = os.getenv("RERANK_METHOD", "").strip().lower()
            rerank_method: Any = (
                explicit_rerank
                if explicit_rerank in {"llm", "cross_encoder", "lexical"}
                else ("lexical" if (strategy == "HYBRID_SEARCH" and retry_count == 0) else "llm")
            )
            final_chunks, rerank_tokens = rerank_chunks(
                query=rewritten_query,
                chunks=candidate_chunks,
                top_k=10,
                method=rerank_method,
                context_filters=context_filters,
                llm=rerank_llm,
            )
            skills_invoked.append("rerank_skill")
        else:
            final_chunks = candidate_chunks[:10]

        if os.getenv("CONTEXT_COMPRESSION", "true").strip().lower() in {"1", "true", "yes", "on"}:
            max_k = max(1, int(os.getenv("CONTEXT_MAX_CHUNKS", "4")))
            final_chunks = compress_retrieved_chunks(final_chunks, max_chunks=max_k)
            skills_invoked.append("context_compressor")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        trace_entry = {
            "step": "retriever",
            "retry_count": retry_count,
            "queries": queries_to_run,
            "context_filters": context_filters,
            "skills_invoked": list(dict.fromkeys(skills_invoked)),
            "candidates_before_rerank": len(candidate_chunks),
            "chunks_retrieved": len(final_chunks),
            "graph_context_items": len(graph_context),
            "temporal_warnings": len(temporal_warnings),
            "latency_ms": round(elapsed_ms, 2),
            "tokens": rerank_tokens,
        }

        return {
            "retrieved_chunks": final_chunks,
            "graph_context": graph_context,
            "temporal_warnings": temporal_warnings,
            "calculation_notes": calc_notes,
            "total_tokens": accumulate_tokens(
                state.get("total_tokens"),
                rerank_tokens.get("prompt_tokens", 0),
                rerank_tokens.get("completion_tokens", 0),
            ),
            "latency_by_node": accumulate_latency(state.get("latency_by_node"), "retriever", elapsed_ms),
            "trace_logs": [trace_entry],
        }

    return retrieval_node
