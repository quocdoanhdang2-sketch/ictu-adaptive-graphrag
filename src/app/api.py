"""FastAPI Backend Service for ICTU Adaptive GraphRAG (Phase 5).

Exposes:
- ``GET /health``: Neo4j connectivity check.
- ``POST /api/chat``: Accepts ``query``, ``session_id``, ``ablation_mode`` and returns
  ``final_answer``, ``citations``, ``strategy``, ``trace_logs``, ``subgraph``,
  plus telemetry (``latency_by_node``, ``total_tokens``, ``retry_count``).
"""

from __future__ import annotations

import json
import logging
import os
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.agent_skills.regulation_diff_skill import (
    compare_regulation_amendments,
    format_amendment_diff_markdown,
)
from src.agent_skills.sis_credit_audit_skill import audit_graduation_credits
from src.agents.state import AblationMode, AgentState, default_initial_state
from src.agents.workflow import build_workflow
from src.app.demo_cache import DemoCache
from src.app.escalation_store import EscalationStore
from src.app.semantic_cache import SemanticCache
from src.app.webhooks import build_webhooks_router
from src.graph.neo4j_client import Neo4jClient
from src.integrations.sis_adapter import (
    build_personalized_advisory_context,
    get_sis_client,
)
from src.ops.telemetry_analytics import (
    CampusAnalyticsAggregator,
    record_telemetry_span,
)

logger = logging.getLogger("app.api")

_MAX_SESSIONS = 200
_SESSION_HISTORIES: OrderedDict[str, list[dict[str, str]]] = OrderedDict()
_APP_STATE: dict[str, Any] = {}


def _get_session_history(session_id: str) -> list[dict[str, str]]:
    """Retrieve or create a session history list with LRU eviction capped at 200 sessions."""
    if session_id in _SESSION_HISTORIES:
        _SESSION_HISTORIES.move_to_end(session_id)
        return _SESSION_HISTORIES[session_id]
    while len(_SESSION_HISTORIES) >= _MAX_SESSIONS:
        _SESSION_HISTORIES.popitem(last=False)
    history: list[dict[str, str]] = []
    _SESSION_HISTORIES[session_id] = history
    return history


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Câu hỏi quy chế ICTU của người dùng.")
    session_id: str = Field(default="default", description="Mã phiên hội thoại.")
    ablation_mode: AblationMode = Field(
        default="full_system",
        description="Chế độ chạy: naive_rag | static_graph | adaptive_only | adaptive_graph_no_verify | full_system",
    )
    user_profile: dict[str, str] = Field(
        default_factory=dict,
        description="Hồ sơ người dùng (program_type, cohort, student_year).",
    )


class ChatResponse(BaseModel):
    session_id: str
    final_answer: str
    citations: list[str]
    strategy: str
    retry_count: int
    verification_passed: bool
    confidence_score: float = 0.0
    cache_hit: bool = False
    latency_by_node: dict[str, float]
    total_tokens: dict[str, int]
    trace_logs: list[dict[str, Any]]
    subgraph: dict[str, list[dict[str, Any]]]


def build_subgraph_payload(state: AgentState) -> dict[str, list[dict[str, Any]]]:
    """Extract a clean {nodes, edges} subgraph from retrieved chunks and graph context."""
    nodes_map: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []

    for ch in state.get("retrieved_chunks") or []:
        nid = ch.get("node_id")
        if not nid:
            continue
        nodes_map[nid] = {
            "id": nid,
            "label": "Khoan",
            "title": ch.get("breadcrumb") or nid,
            "doc_id": ch.get("doc_id"),
            "sources": ch.get("retrieval_sources", []),
        }
        src_seed = ch.get("source_seed_id")
        if src_seed:
            edges.append(
                {
                    "source": src_seed,
                    "target": nid,
                    "type": "THAM_CHIEU",
                }
            )

    for gc in state.get("graph_context") or []:
        ent_name = gc.get("entity_name")
        src_id = gc.get("source_node_id")
        if not ent_name or not src_id:
            continue
        ent_id = f"ENT::{gc.get('entity_type', 'SemanticEntity')}::{ent_name}"
        nodes_map.setdefault(
            ent_id,
            {
                "id": ent_id,
                "label": gc.get("entity_type", "SemanticEntity"),
                "title": ent_name,
                "description": gc.get("entity_description", ""),
            },
        )
        edges.append(
            {
                "source": src_id,
                "target": ent_id,
                "type": gc.get("relation_path", "RELATED"),
            }
        )

    return {"nodes": list(nodes_map.values()), "edges": edges}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    neo4j = Neo4jClient()
    try:
        neo4j.verify_connectivity()
        _APP_STATE["neo4j"] = neo4j
        _APP_STATE["workflow"] = build_workflow(neo4j=neo4j)
        logger.info("FastAPI startup: Neo4j connected and LangGraph workflow compiled.")
    except Exception as exc:  # noqa: BLE001
        logger.warning("FastAPI startup warning (Neo4j offline?): %s", exc)
        _APP_STATE["neo4j"] = neo4j
        _APP_STATE["workflow"] = None
    yield
    neo4j.close()


app = FastAPI(
    title="ICTU Adaptive GraphRAG API",
    description="Multi-Agent Adaptive Graph RAG + Hypothesis Verification for ICTU Regulations",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_escalation_store() -> EscalationStore:
    store: EscalationStore | None = _APP_STATE.get("escalation_store")
    if store is None:
        store = EscalationStore()
        _APP_STATE["escalation_store"] = store
    return store


class AdviseRequest(BaseModel):
    student_id: str = Field(..., min_length=1, description="Mã sinh viên ICTU (VD: DTC235100001).")
    query: str = Field(..., min_length=1, description="Câu hỏi tư vấn học vụ cá nhân hóa.")
    session_id: str = Field(default="sis_default")
    ablation_mode: AblationMode = Field(default="full_system")


class EscalationCreateRequest(BaseModel):
    query: str = Field(..., min_length=1)
    bot_answer: str = Field(default="")
    confidence_score: float = Field(default=0.0)
    retrieved_chunks: list[dict[str, Any]] = Field(default_factory=list)
    student_id: str | None = Field(default=None)


class EscalationResolveRequest(BaseModel):
    official_answer: str = Field(..., min_length=1)
    officer_name: str = Field(default="Cán bộ Phòng Đào tạo ICTU")
    citations: list[str] = Field(default_factory=list)


@app.post("/api/advise")
def advise_endpoint(req: AdviseRequest) -> dict[str, Any]:
    sis = _APP_STATE.get("sis_client") or get_sis_client()
    record = sis.get_student_record(req.student_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Student ID '{req.student_id}' not found in SIS.")

    advisory_ctx = build_personalized_advisory_context(record)
    workflow = _APP_STATE.get("workflow")
    if workflow is not None:
        init_state = default_initial_state(
            user_input=req.query,
            ablation_mode=req.ablation_mode,
            max_retries=2,
            user_profile=advisory_ctx["user_profile"],
        )
        init_state["calculation_notes"] = list(advisory_ctx["calculation_notes"])
        result = workflow.invoke(init_state, config={"recursion_limit": 15})
        final_answer = str(result.get("final_answer") or "")
        citations = list(result.get("citations") or [])
        strategy = str(result.get("strategy", "DEEP_HYPOTHESIS"))
        confidence_score = float(result.get("confidence_score", 0.0))
    else:
        final_answer = "\n".join(advisory_ctx["calculation_notes"])
        citations = ["SIS ICTU", "QĐ 488/QĐ-ĐHCNTT&TT", "QĐ 580/QĐ-ĐHCNTT&TT"]
        strategy = "SIS_ADVISORY"
        confidence_score = 0.95

    return {
        "student_id": record.student_id,
        "session_id": req.session_id,
        "final_answer": final_answer,
        "citations": citations,
        "strategy": strategy,
        "confidence_score": confidence_score,
        "user_profile": advisory_ctx["user_profile"],
        "calculation_notes": advisory_ctx["calculation_notes"],
        "advisory_summary": advisory_ctx["advisory_summary"],
    }


@app.post("/api/escalations")
def create_escalation_endpoint(req: EscalationCreateRequest) -> dict[str, Any]:
    store = _get_escalation_store()
    return store.create_ticket(
        query=req.query,
        bot_answer=req.bot_answer,
        confidence_score=req.confidence_score,
        retrieved_chunks=req.retrieved_chunks,
        student_id=req.student_id,
    )


@app.get("/api/escalations")
def list_escalations_endpoint(status: str | None = None, limit: int = 50) -> dict[str, Any]:
    store = _get_escalation_store()
    tickets = store.list_tickets(status=status, limit=limit)
    return {"count": len(tickets), "tickets": tickets}


@app.post("/api/escalations/{ticket_id}/resolve")
def resolve_escalation_endpoint(ticket_id: str, req: EscalationResolveRequest) -> dict[str, Any]:
    store = _get_escalation_store()
    resolved = store.resolve_ticket(
        ticket_id=ticket_id,
        official_answer=req.official_answer,
        officer_name=req.officer_name,
        citations=req.citations,
    )
    if resolved is None:
        raise HTTPException(status_code=404, detail=f"Escalation ticket '{ticket_id}' not found.")
    return resolved


def _webhook_chat_runner(query: str, session_id: str, user_profile: dict[str, str]) -> dict[str, Any]:
    resp = chat_endpoint(
        ChatRequest(query=query, session_id=session_id, ablation_mode="full_system", user_profile=user_profile)
    )
    return resp.model_dump()


app.include_router(
    build_webhooks_router(
        chat_runner=_webhook_chat_runner,
        escalation_store=_get_escalation_store(),
    )
)


@app.get("/api/analytics")
def analytics_endpoint() -> dict[str, Any]:
    aggregator: CampusAnalyticsAggregator = _APP_STATE.get("analytics_aggregator") or CampusAnalyticsAggregator()
    return aggregator.summarize()


def _get_semantic_cache() -> SemanticCache:
    sem_cache: SemanticCache | None = _APP_STATE.get("semantic_cache")
    if sem_cache is None:
        sem_cache = SemanticCache()
        _APP_STATE["semantic_cache"] = sem_cache
    return sem_cache


@app.get("/health")
def health_check() -> dict[str, Any]:
    neo4j: Neo4jClient | None = _APP_STATE.get("neo4j")
    sem_cache = _get_semantic_cache()
    meta = {
        "semantic_cache_backend": sem_cache.backend,
        "prompt_version": os.getenv("PROMPT_VERSION", "v1"),
    }
    if neo4j is None:
        return {"status": "degraded", "neo4j": "uninitialized", **meta}
    try:
        neo4j.verify_connectivity()
        return {"status": "ok", "neo4j": "connected", **meta}
    except Exception as exc:  # noqa: BLE001
        return {"status": "degraded", "neo4j": f"error: {exc}", **meta}


def _append_session_history(history: list[dict[str, str]], query: str, final_answer: str) -> None:
    history.append({"role": "user", "content": query})
    history.append({"role": "assistant", "content": final_answer})
    # Keep last 20 turns per session
    if len(history) > 40:
        del history[:-40]


def _build_chat_response(session_id: str, result: AgentState, *, cache_hit: bool) -> ChatResponse:
    return ChatResponse(
        session_id=session_id,
        final_answer=str(result.get("final_answer", "")),
        citations=list(result.get("citations") or []),
        strategy=str(result.get("strategy", "HYBRID_SEARCH")),
        retry_count=int(result.get("retry_count", 0)),
        verification_passed=bool(result.get("verification_passed", False)),
        confidence_score=float(result.get("confidence_score", 0.0)),
        cache_hit=cache_hit,
        latency_by_node=dict(result.get("latency_by_node") or {}),
        total_tokens=dict(result.get("total_tokens") or {}),
        trace_logs=list(result.get("trace_logs") or []),
        subgraph=build_subgraph_payload(result),
    )


def _resolve_workflow() -> Any:
    neo4j: Neo4jClient | None = _APP_STATE.get("neo4j")
    workflow = _APP_STATE.get("workflow")
    if workflow is None:
        if neo4j is None:
            raise HTTPException(status_code=503, detail="Neo4j client is not initialized.")
        try:
            workflow = build_workflow(neo4j=neo4j)
            _APP_STATE["workflow"] = workflow
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Workflow init failed: {exc}") from exc
    return workflow


@app.post("/api/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest) -> ChatResponse:
    cache = DemoCache()
    sem_cache = _get_semantic_cache()
    history = _get_session_history(req.session_id)
    recent_for_cache = history[-4:]

    cached = cache.get(req.query, req.ablation_mode, req.user_profile, chat_history=recent_for_cache)
    if cached is None and sem_cache.enabled:
        cached = sem_cache.get(req.query, req.ablation_mode, req.user_profile, chat_history=recent_for_cache)
    cache_hit = cached is not None
    if cached is not None:
        result: AgentState = cached  # type: ignore[assignment]
    else:
        workflow = _resolve_workflow()
        init_state = default_initial_state(
            user_input=req.query,
            chat_history=history[-8:],
            ablation_mode=req.ablation_mode,
            max_retries=2,
            user_profile=req.user_profile,
        )
        result = workflow.invoke(init_state, config={"recursion_limit": 15})
        cache.set(req.query, req.ablation_mode, req.user_profile, dict(result), chat_history=recent_for_cache)
        if sem_cache.enabled:
            sem_cache.set(req.query, req.ablation_mode, req.user_profile, dict(result), chat_history=recent_for_cache)
        try:
            record_telemetry_span(dict(result), query=req.query, session_id=req.session_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Telemetry span write skipped: %s", exc)

    final_answer = str(result.get("final_answer", ""))
    _append_session_history(history, req.query, final_answer)
    return _build_chat_response(req.session_id, result, cache_hit=cache_hit)


_ORIGINAL_CHAT_ENDPOINT = chat_endpoint


class CreditAuditRequest(BaseModel):
    completed_credits: int = Field(..., ge=0, le=300)
    cpa_4: float = Field(..., ge=0.0, le=4.0)
    program_type: str = Field(default="dai_tra")
    required_credits: int | None = Field(default=None, ge=60, le=220)
    english_exit_met: bool = Field(default=False)
    failed_credits: int = Field(default=0, ge=0, le=100)


@app.post("/api/audit-credits")
def audit_credits_endpoint(req: CreditAuditRequest) -> dict[str, Any]:
    """Deterministic graduation credit & CPA audit endpoint for the Frontend SIS Advisor."""
    return audit_graduation_credits(
        completed_credits=req.completed_credits,
        cpa_4=req.cpa_4,
        program_type=req.program_type,
        required_credits=req.required_credits,
        english_exit_met=req.english_exit_met,
        failed_credits=req.failed_credits,
    ).to_dict()


@app.get("/api/regulation-diff")
def regulation_diff_endpoint(keyword: str = "", limit: int = 10) -> dict[str, Any]:
    """Compare old vs amended ICTU regulations along SUA_DOI_BO_SUNG edges."""
    neo4j: Neo4jClient | None = _APP_STATE.get("neo4j")
    if neo4j is None:
        raise HTTPException(status_code=503, detail="Neo4j client is not initialized.")
    rows = compare_regulation_amendments(neo4j, keyword=keyword, limit=max(1, min(limit, 20)))
    return {
        "count": len(rows),
        "amendments": rows,
        "markdown": format_amendment_diff_markdown(rows),
    }


def _format_sse(event_name: str, payload: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _stream_response_events(resp: ChatResponse) -> Iterator[str]:
    for step in resp.trace_logs:
        yield _format_sse("step", step)
    yield _format_sse("final", resp.model_dump())


@app.post("/api/chat/stream")
def chat_stream_endpoint(req: ChatRequest) -> StreamingResponse:
    """Server-Sent Events (SSE) endpoint streaming live LangGraph node updates and final answer."""
    # Backward compatibility when tests monkeypatch api.chat_endpoint
    if chat_endpoint is not _ORIGINAL_CHAT_ENDPOINT:
        resp = chat_endpoint(req)
        return StreamingResponse(_stream_response_events(resp), media_type="text/event-stream")

    cache = DemoCache()
    sem_cache = _get_semantic_cache()
    history = _get_session_history(req.session_id)
    recent_for_cache = history[-4:]

    cached = cache.get(req.query, req.ablation_mode, req.user_profile, chat_history=recent_for_cache)
    if cached is None and sem_cache.enabled:
        cached = sem_cache.get(req.query, req.ablation_mode, req.user_profile, chat_history=recent_for_cache)
    if cached is not None:
        cached_state: AgentState = cached  # type: ignore[assignment]
        _append_session_history(history, req.query, str(cached_state.get("final_answer", "")))
        resp = _build_chat_response(req.session_id, cached_state, cache_hit=True)
        return StreamingResponse(_stream_response_events(resp), media_type="text/event-stream")

    workflow = _resolve_workflow()
    if not hasattr(workflow, "stream"):
        resp = chat_endpoint(req)
        return StreamingResponse(_stream_response_events(resp), media_type="text/event-stream")

    init_state = default_initial_state(
        user_input=req.query,
        chat_history=history[-8:],
        ablation_mode=req.ablation_mode,
        max_retries=2,
        user_profile=req.user_profile,
    )

    def _live_event_generator() -> Iterator[str]:
        merged_state: dict[str, Any] = dict(init_state)
        merged_state["trace_logs"] = list(init_state.get("trace_logs") or [])

        for update_chunk in workflow.stream(
            init_state,
            config={"recursion_limit": 15},
            stream_mode="updates",
        ):
            if not isinstance(update_chunk, dict):
                continue
            for node_update in update_chunk.values():
                if not isinstance(node_update, dict):
                    continue
                new_traces = node_update.get("trace_logs") or []
                for key, value in node_update.items():
                    if key == "trace_logs":
                        if isinstance(value, list):
                            merged_state["trace_logs"].extend(value)
                    else:
                        merged_state[key] = value
                for step in new_traces:
                    yield _format_sse("step", step)

        final_state: AgentState = merged_state  # type: ignore[assignment]
        cache.set(req.query, req.ablation_mode, req.user_profile, dict(final_state), chat_history=recent_for_cache)
        if sem_cache.enabled:
            sem_cache.set(
                req.query,
                req.ablation_mode,
                req.user_profile,
                dict(final_state),
                chat_history=recent_for_cache,
            )
        try:
            record_telemetry_span(dict(final_state), query=req.query, session_id=req.session_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Telemetry span write skipped: %s", exc)

        _append_session_history(history, req.query, str(final_state.get("final_answer", "")))
        final_resp = _build_chat_response(req.session_id, final_state, cache_hit=False)
        yield _format_sse("final", final_resp.model_dump())

    return StreamingResponse(_live_event_generator(), media_type="text/event-stream")
