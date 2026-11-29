"""FastAPI Backend Service for ICTU Adaptive GraphRAG (Phase 5).

Exposes:
- ``GET /health``: Neo4j connectivity check.
- ``POST /api/chat``: Accepts ``query``, ``session_id``, ``ablation_mode`` and returns
  ``final_answer``, ``citations``, ``strategy``, ``trace_logs``, ``subgraph``,
  plus telemetry (``latency_by_node``, ``total_tokens``, ``retry_count``).
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.agents.state import AblationMode, AgentState, default_initial_state
from src.agents.workflow import build_workflow
from src.app.demo_cache import DemoCache
from src.graph.neo4j_client import Neo4jClient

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


@app.get("/health")
def health_check() -> dict[str, Any]:
    neo4j: Neo4jClient | None = _APP_STATE.get("neo4j")
    if neo4j is None:
        return {"status": "degraded", "neo4j": "uninitialized"}
    try:
        neo4j.verify_connectivity()
        return {"status": "ok", "neo4j": "connected"}
    except Exception as exc:  # noqa: BLE001
        return {"status": "degraded", "neo4j": f"error: {exc}"}


@app.post("/api/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest) -> ChatResponse:
    cache = DemoCache()
    history = _get_session_history(req.session_id)
    recent_for_cache = history[-4:]

    cached = cache.get(req.query, req.ablation_mode, req.user_profile, chat_history=recent_for_cache)
    cache_hit = cached is not None
    if cached is not None:
        result: AgentState = cached  # type: ignore[assignment]
    else:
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

        init_state = default_initial_state(
            user_input=req.query,
            chat_history=history[-8:],
            ablation_mode=req.ablation_mode,
            max_retries=2,
            user_profile=req.user_profile,
        )
        result = workflow.invoke(init_state, config={"recursion_limit": 15})
        cache.set(req.query, req.ablation_mode, req.user_profile, dict(result), chat_history=recent_for_cache)

    final_answer = result.get("final_answer", "")
    history.append({"role": "user", "content": req.query})
    history.append({"role": "assistant", "content": final_answer})
    # Keep last 20 turns per session
    if len(history) > 40:
        del history[:-40]

    return ChatResponse(
        session_id=req.session_id,
        final_answer=final_answer,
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
