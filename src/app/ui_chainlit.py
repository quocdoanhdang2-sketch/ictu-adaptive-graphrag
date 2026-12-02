"""Chainlit Vietnamese Interactive Demo UI for ICTU Adaptive GraphRAG (Phase 5).

Features:
- Settings panel (⚙) with:
  - System Mode switcher (``Full Multi-Agent`` vs ``Naive RAG`` + ablation modes).
  - ``Hệ đào tạo`` (``Cơ chế đặc thù`` / ``Đại trà``) & ``Khóa sinh viên`` mapped into ``user_profile``.
- Transparent visualization of all 4 Agents (``router``, ``retriever``, ``hypothesis``,
  ``verifier``) and retry loops via ``cl.Step``.
- Expandable **Subgraph Visualization** (Mermaid diagram showing ``Khoan -> THAM_CHIEU -> Dieu/Khoan``
  and ``Khoan -> CO_NGOAI_LE / YEU_CAU_DIEU_KIEN / DAN_DEN_KET_QUA -> SemanticEntity``) alongside
  expandable verbatim ICTU source citation cards.
- **Confidence Score Badge** and self-verification loop counter on every answer.

Run with:
    uv run chainlit run src/app/ui_chainlit.py --port 8501 -w
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path when launched via `chainlit run src/app/ui_chainlit.py`
_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import chainlit as cl
from chainlit.input_widget import Select

from src.agents.hypothesis_agent import format_citation
from src.agents.state import AblationMode, AgentState, default_initial_state
from src.agents.workflow import build_workflow
from src.app.demo_cache import DemoCache
from src.app.escalation_store import EscalationStore
from src.graph.neo4j_client import Neo4jClient

MODE_LABELS: dict[str, AblationMode] = {
    "Full Multi-Agent (Adaptive GraphRAG + Verifier)": "full_system",
    "Naive RAG (Vector Only — So sánh Baseline)": "naive_rag",
    "Static GraphRAG": "static_graph",
    "Adaptive RAG (No Graph)": "adaptive_only",
    "Adaptive GraphRAG (No Verifier)": "adaptive_graph_no_verify",
}

PROGRAM_OPTIONS: list[str] = ["Cơ chế đặc thù", "Đại trà"]

COHORT_MAP: dict[str, tuple[str, str]] = {
    "K23 (Sinh viên năm 1)": ("K23", "1"),
    "K22 (Sinh viên năm 2)": ("K22", "2"),
    "K21 (Sinh viên năm 3)": ("K21", "3"),
    "K20 (Sinh viên năm 4)": ("K20", "4"),
}

STEP_TITLES: dict[str, str] = {
    "router": "1. Router Agent (Định tuyến thích ứng)",
    "retriever": "2. Retrieval Agent (Neo4j Hybrid + Graph + Rerank)",
    "hypothesis": "3. Hypothesis Agent (Lập luận & Counter-Checks)",
    "verifier": "4. Verification Agent (Kiểm chứng & Tổng hợp)",
}


def _safe_mermaid_id(raw: str) -> str:
    return "N_" + re.sub(r"[^A-Za-z0-9_]", "_", raw)[:36]


def _safe_mermaid_label(raw: str, max_len: int = 44) -> str:
    clean = re.sub(r'["\n\r\[\]()]', " ", raw or "").strip()
    clean = re.sub(r"\s+", " ", clean)
    return (clean[: max_len - 3] + "...") if len(clean) > max_len else clean


def build_mermaid_subgraph(state: AgentState) -> str:
    """Build a Mermaid flowchart visualizing retrieved Khoan -> THAM_CHIEU / SemanticEntity paths."""
    chunks = state.get("retrieved_chunks") or []
    graph_ctx = state.get("graph_context") or []
    if not chunks and not graph_ctx:
        return ""

    lines = ["flowchart LR"]
    defined_nodes: set[str] = set()
    added_edges: set[tuple[str, str, str]] = set()

    for ch in chunks[:10]:
        nid = ch.get("node_id")
        if not nid:
            continue
        m_id = _safe_mermaid_id(nid)
        if m_id not in defined_nodes:
            label = _safe_mermaid_label(format_citation(ch))
            lines.append(f'    {m_id}["{label}"]')
            defined_nodes.add(m_id)

        src_seed = ch.get("source_seed_id")
        if src_seed:
            s_id = _safe_mermaid_id(src_seed)
            if s_id not in defined_nodes:
                lines.append(f'    {s_id}["{_safe_mermaid_label(src_seed)}"]')
                defined_nodes.add(s_id)
            edge_key = (s_id, "THAM_CHIEU", m_id)
            if edge_key not in added_edges:
                lines.append(f"    {s_id} -->|THAM_CHIEU| {m_id}")
                added_edges.add(edge_key)

    for idx, gc in enumerate(graph_ctx[:12], start=1):
        src_id = gc.get("source_node_id")
        ent_name = gc.get("entity_name")
        ent_type = gc.get("entity_type", "SemanticEntity")
        rel_path = gc.get("relation_path", "LIEN_KET")
        if not src_id or not ent_name:
            continue
        s_id = _safe_mermaid_id(src_id)
        e_id = _safe_mermaid_id(f"ENT_{ent_type}_{idx}_{ent_name[:12]}")
        if s_id not in defined_nodes:
            lines.append(f'    {s_id}["{_safe_mermaid_label(src_id)}"]')
            defined_nodes.add(s_id)
        if e_id not in defined_nodes:
            lines.append(f'    {e_id}(["{ent_type}: {_safe_mermaid_label(ent_name, 34)}"])')
            defined_nodes.add(e_id)
        edge_key = (s_id, rel_path, e_id)
        if edge_key not in added_edges:
            lines.append(f"    {s_id} -->|{rel_path}| {e_id}")
            added_edges.add(edge_key)

    return "\n".join(lines)


def format_confidence_badge(
    confidence_score: float,
    retry_count: int,
    max_retries: int,
    conclusion_revised: bool = False,
) -> str:
    """Format a visual Vietnamese Confidence Score + self-verification badge."""
    pct = round(max(0.0, min(float(confidence_score), 1.0)) * 100)
    if pct >= 85:
        icon, tier = "🟢", "Cao"
    elif pct >= 50:
        icon, tier = "🟡", "Trung bình"
    else:
        icon, tier = "🔴", "Thấp / Cần đối chiếu"

    rev_tag = " · Đã hiệu chỉnh kết luận sau kiểm chứng" if conclusion_revised else ""
    return f"{icon} **Độ tin cậy:** `{pct}% ({tier})` | **Vòng tự kiểm chứng:** `{retry_count}/{max_retries}`{rev_tag}"


def _get_or_init_workflow():
    wf = cl.user_session.get("workflow")
    if wf is None:
        neo4j = Neo4jClient()
        wf = build_workflow(neo4j=neo4j)
        cl.user_session.set("neo4j", neo4j)
        cl.user_session.set("workflow", wf)
    return wf


@cl.set_starters
async def set_starters(_user: Any = None) -> list[cl.Starter]:
    """4 quick-click defense demo starters covering all major ICTU query archetypes."""
    return [
        cl.Starter(
            label="Tra cứu nhanh: Thang điểm 10 ↔ 4",
            message=(
                "Quy chế đào tạo trình độ đại học ICTU quy định thang điểm đánh giá học phần "
                "(hệ 10, điểm chữ, hệ 4) như thế nào?"
            ),
        ),
        cl.Starter(
            label="Tham chiếu chéo: Học bổng & Điều kiện",
            message=(
                "Theo các điều khoản tham chiếu liên quan, sinh viên cần đáp ứng điều kiện nào "
                "để giữ thành tích học tập tốt và không bị xử lý buộc thôi học?"
            ),
        ),
        cl.Starter(
            label="Tình huống: Cảnh báo học vụ (Tính toán)",
            message=(
                "Em là sinh viên năm 2, học kỳ này đăng ký 16 tín chỉ nhưng bị trượt 9 tín chỉ, "
                "GPA học kỳ đạt 0.90, CPA tích lũy 1.35 và ĐRL đạt 82. Em có bị cảnh báo học tập không?"
            ),
        ),
        cl.Starter(
            label="Cơ chế đặc thù (QĐ 1117/QĐ-ĐHCNTT&TT)",
            message=(
                "Theo Quy định đào tạo áp dụng cơ chế đặc thù (QĐ 1117/QĐ-ĐHCNTT&TT), "
                "sinh viên bị buộc thôi học trong những trường hợp nào và có ngoại lệ gì không?"
            ),
        ),
    ]


@cl.on_chat_start
async def on_chat_start() -> None:
    cl.user_session.set("ablation_mode", "full_system")
    cl.user_session.set(
        "user_profile",
        {"program_type": "cơ chế đặc thù", "cohort": "K22", "student_year": "2"},
    )
    cl.user_session.set("chat_history", [])

    settings_widgets: list[Any] = [
        Select(
            id="mode_selector",
            label="Chế độ hệ thống (So sánh trực tiếp)",
            values=list(MODE_LABELS.keys()),
            initial_index=0,
        ),
        Select(
            id="program_type",
            label="Hệ đào tạo (User Profile)",
            values=PROGRAM_OPTIONS,
            initial_index=0,
        ),
        Select(
            id="cohort",
            label="Khóa sinh viên (User Profile)",
            values=list(COHORT_MAP.keys()),
            initial_index=1,
        ),
    ]
    await cl.ChatSettings(settings_widgets).send()

    await cl.Message(
        content=(
            "### Xin chào! Tôi là Trợ lý Hỏi đáp Quy chế ICTU (Multi-Agent Adaptive GraphRAG)\n"
            "- Bạn có thể hỏi về **quy chế đào tạo tín chỉ, thang điểm 10 ↔ 4, cảnh báo học tập, "
            "buộc thôi học, học bổng KKHT, điểm rèn luyện**.\n"
            "- Nhấn biểu tượng **Cài đặt (⚙)** cạnh ô nhập để chọn **Hệ đào tạo** (Cơ chế đặc thù / Đại trà), "
            "**Khóa sinh viên**, hoặc chuyển nhanh giữa **Full Multi-Agent** và **Naive RAG** để so sánh trực tiếp."
        )
    ).send()


@cl.on_settings_update
async def on_settings_update(settings: dict[str, Any]) -> None:
    selected_label = settings.get("mode_selector", next(iter(MODE_LABELS)))
    mode = MODE_LABELS.get(selected_label, "full_system")
    program = str(settings.get("program_type", "Cơ chế đặc thù"))
    cohort_label = str(settings.get("cohort", "K22 (Sinh viên năm 2)"))
    cohort_code, student_year = COHORT_MAP.get(cohort_label, ("K22", "2"))

    profile = {
        "program_type": program.lower(),
        "cohort": cohort_code,
        "student_year": student_year,
    }
    cl.user_session.set("ablation_mode", mode)
    cl.user_session.set("user_profile", profile)
    await cl.Message(
        content=(
            f"Đã cập nhật cấu hình: **{selected_label}** (`{mode}`) | "
            f"**Hệ:** `{program}` | **Khóa:** `{cohort_code}` (Năm {student_year})."
        )
    ).send()


@cl.on_chat_end
async def on_chat_end() -> None:
    neo4j: Neo4jClient | None = cl.user_session.get("neo4j")
    if neo4j is not None:
        neo4j.close()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    user_query = message.content.strip()
    if not user_query:
        return

    mode: AblationMode = cl.user_session.get("ablation_mode", "full_system")
    user_profile: dict[str, str] = cl.user_session.get("user_profile") or {}
    history: list[dict[str, str]] = cl.user_session.get("chat_history") or []

    cache = DemoCache()
    recent_for_cache = history[-4:]
    cached = cache.get(user_query, mode, user_profile, chat_history=recent_for_cache)
    cache_hit = cached is not None
    if cached is not None:
        result: AgentState = cached  # type: ignore[assignment]
    else:
        workflow = _get_or_init_workflow()
        init_state = default_initial_state(
            user_input=user_query,
            chat_history=history[-8:],
            ablation_mode=mode,
            max_retries=2,
            user_profile=user_profile,
        )
        result = await asyncio.to_thread(
            workflow.invoke,
            init_state,
            {"recursion_limit": 15},
        )
        cache.set(user_query, mode, user_profile, dict(result), chat_history=recent_for_cache)

    # Render each executed Agent step using cl.Step
    for log_item in result.get("trace_logs") or []:
        step_key = str(log_item.get("step", "agent"))
        retry_idx = int(log_item.get("retry_count", 0))
        title = STEP_TITLES.get(step_key, step_key)
        if retry_idx > 0:
            title = f"{title} [Retry #{retry_idx}]"
        async with cl.Step(name=title, type="tool") as step:
            step.output = json.dumps(log_item, ensure_ascii=False, indent=2)

    elements: list[cl.Element] = []
    element_links: list[str] = []

    # 1. Subgraph Visualization card (Mermaid diagram)
    mermaid_code = build_mermaid_subgraph(result)
    if mermaid_code:
        sg_name = "Đồ thị con (Subgraph)"
        elements.append(
            cl.Text(
                name=sg_name,
                content=f"### Đường đi Đồ thị Tri thức đã truy xuất\n\n```mermaid\n{mermaid_code}\n```",
                display="side",
            )
        )
        element_links.append(sg_name)

    # 2. Expandable verbatim ICTU source citation cards
    seen_ids: set[str] = set()
    for idx, ch in enumerate((result.get("retrieved_chunks") or [])[:8], start=1):
        nid = ch.get("node_id", f"chunk_{idx}")
        if nid in seen_ids:
            continue
        seen_ids.add(nid)
        cit_name = f"Nguồn {idx}: {format_citation(ch)}"
        element_links.append(cit_name)
        body = (
            f"**Breadcrumb:** `{ch.get('breadcrumb', '')}`\n"
            f"**Node ID:** `{nid}` | **Kênh truy xuất:** `{', '.join(ch.get('retrieval_sources') or [])}`\n\n"
            f"---\n\n{ch.get('content', '')}"
        )
        elements.append(cl.Text(name=cit_name, content=body, display="side"))

    # 3. Confidence Score badge + Telemetry footer
    total_ms = sum((result.get("latency_by_node") or {}).values())
    total_tok = (result.get("total_tokens") or {}).get("total_tokens", 0)
    ver_logs = [t for t in (result.get("trace_logs") or []) if t.get("step") == "verifier"]
    revised = bool(ver_logs[-1].get("conclusion_revised", False)) if ver_logs else False
    badge = format_confidence_badge(
        confidence_score=float(result.get("confidence_score", 0.0)),
        retry_count=int(result.get("retry_count", 0)),
        max_retries=int(result.get("max_retries", 2)),
        conclusion_revised=revised,
    )

    cache_tag = " | ⚡ `DEMO_CACHE`" if cache_hit else ""
    footer = (
        f"\n\n---\n"
        f"{badge}\n\n"
        f"**Chế độ:** `{mode}` | **Chiến lược:** `{result.get('strategy')}` | "
        f"**Thời gian:** `{total_ms / 1000.0:.2f}s` | **Tokens:** `{total_tok:,}`{cache_tag}"
    )
    if element_links:
        footer += "\n\n**Xem Đồ thị con & Nguyên văn điều khoản:** " + " · ".join(element_links)

    final_answer = result.get("final_answer", "")
    conf_val = float(result.get("confidence_score", 0.0))
    actions: list[cl.Action] = []
    if conf_val < 0.5:
        cl.user_session.set(
            "last_low_conf_context",
            {
                "query": user_query,
                "bot_answer": final_answer,
                "confidence_score": conf_val,
                "retrieved_chunks": list(result.get("retrieved_chunks") or [])[:5],
            },
        )
        actions.append(
            cl.Action(
                name="escalate_to_ictu",
                payload={"query": user_query},
                label="Gửi phiếu hỏi tới Phòng Đào tạo ICTU",
            )
        )

    await cl.Message(content=final_answer + footer, elements=elements, actions=actions).send()

    history.append({"role": "user", "content": user_query})
    history.append({"role": "assistant", "content": final_answer})
    cl.user_session.set("chat_history", history[-20:])


@cl.action_callback("escalate_to_ictu")
async def on_escalate_action(action: cl.Action) -> None:
    ctx: dict[str, Any] = cl.user_session.get("last_low_conf_context") or {}
    query = str(ctx.get("query") or (action.payload or {}).get("query") or "")
    store = EscalationStore()
    ticket = store.create_ticket(
        query=query,
        bot_answer=str(ctx.get("bot_answer") or ""),
        confidence_score=float(ctx.get("confidence_score", 0.0)),
        retrieved_chunks=list(ctx.get("retrieved_chunks") or []),
    )
    await cl.Message(
        content=(
            f"Đã tạo phiếu hỏi **`{ticket['ticket_id']}`** gửi tới Phòng Đào tạo / CTHSSV ICTU. "
            f"Sau khi cán bộ phản hồi chính thức, câu trả lời sẽ tự động lưu vào kho Verified FAQ."
        )
    ).send()
