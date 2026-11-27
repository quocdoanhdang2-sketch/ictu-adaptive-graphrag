"""Chainlit Vietnamese Interactive Demo UI for ICTU Adaptive GraphRAG (Phase 5).

Features:
- Quick mode switcher panel (``Full Multi-Agent`` vs ``Naive RAG`` + ablation modes)
  for live side-by-side comparison.
- Transparent visualization of all 4 Agents (``router``, ``retriever``, ``hypothesis``,
  ``verifier``) and retry loops via ``cl.Step``.
- Expandable ICTU regulation citation boxes (``cl.Text`` side elements) showing the
  exact verbatim text of retrieved clauses.

Run with:
    uv run chainlit run src/app/ui_chainlit.py -w
"""

from __future__ import annotations

import asyncio
import json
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
from src.graph.neo4j_client import Neo4jClient

MODE_LABELS: dict[str, AblationMode] = {
    "Full Multi-Agent (Adaptive GraphRAG + Verifier)": "full_system",
    "Naive RAG (Vector Only — So sánh Baseline)": "naive_rag",
    "Static GraphRAG": "static_graph",
    "Adaptive RAG (No Graph)": "adaptive_only",
    "Adaptive GraphRAG (No Verifier)": "adaptive_graph_no_verify",
}

STEP_TITLES: dict[str, str] = {
    "router": "1. Router Agent (Định tuyến thích ứng)",
    "retriever": "2. Retrieval Agent (Neo4j Hybrid + Graph Skills)",
    "hypothesis": "3. Hypothesis Agent (Lập luận & tách mệnh đề)",
    "verifier": "4. Verification Agent (Kiểm chứng & tổng hợp)",
}


def _get_or_init_workflow():
    wf = cl.user_session.get("workflow")
    if wf is None:
        neo4j = Neo4jClient()
        wf = build_workflow(neo4j=neo4j)
        cl.user_session.set("neo4j", neo4j)
        cl.user_session.set("workflow", wf)
    return wf


@cl.on_chat_start
async def on_chat_start() -> None:
    cl.user_session.set("ablation_mode", "full_system")
    cl.user_session.set("chat_history", [])

    await cl.ChatSettings(
        [
            Select(
                id="mode_selector",
                label="Chế độ hệ thống (So sánh trực tiếp)",
                values=list(MODE_LABELS.keys()),
                initial_index=0,
            )
        ]
    ).send()

    await cl.Message(
        content=(
            "### Xin chào! Tôi là Trợ lý Hỏi đáp Quy chế ICTU (Multi-Agent Adaptive GraphRAG)\n"
            "- Bạn có thể hỏi về **quy chế đào tạo tín chỉ, thang điểm 10 ↔ 4, cảnh báo học tập, "
            "buộc thôi học, học bổng KKHT, điểm rèn luyện**.\n"
            "- Nhấn biểu tượng **Cài đặt (⚙)** cạnh ô nhập để chuyển nhanh giữa **Full Multi-Agent** "
            "và **Naive RAG** nhằm so sánh trực tiếp chất lượng trả lời và độ trung thực."
        )
    ).send()


@cl.on_settings_update
async def on_settings_update(settings: dict[str, Any]) -> None:
    selected_label = settings.get("mode_selector", next(iter(MODE_LABELS)))
    mode = MODE_LABELS.get(selected_label, "full_system")
    cl.user_session.set("ablation_mode", mode)
    await cl.Message(content=f"Đã chuyển chế độ chạy sang: **{selected_label}** (`{mode}`).").send()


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
    history: list[dict[str, str]] = cl.user_session.get("chat_history") or []
    workflow = _get_or_init_workflow()

    init_state = default_initial_state(
        user_input=user_query,
        chat_history=history[-6:],
        ablation_mode=mode,
        max_retries=2,
    )

    result: AgentState = await asyncio.to_thread(
        workflow.invoke,
        init_state,
        {"recursion_limit": 15},
    )

    # Render each executed Agent step using cl.Step
    for log_item in result.get("trace_logs") or []:
        step_key = str(log_item.get("step", "agent"))
        retry_idx = int(log_item.get("retry_count", 0))
        title = STEP_TITLES.get(step_key, step_key)
        if retry_idx > 0:
            title = f"{title} [Retry #{retry_idx}]"
        async with cl.Step(name=title, type="tool") as step:
            step.output = json.dumps(log_item, ensure_ascii=False, indent=2)

    # Build expandable verbatim ICTU source citation boxes
    elements: list[cl.Element] = []
    source_names: list[str] = []
    seen_ids: set[str] = set()
    for idx, ch in enumerate((result.get("retrieved_chunks") or [])[:8], start=1):
        nid = ch.get("node_id", f"chunk_{idx}")
        if nid in seen_ids:
            continue
        seen_ids.add(nid)
        cit_name = f"Nguồn {idx}: {format_citation(ch)}"
        source_names.append(cit_name)
        body = (
            f"**Breadcrumb:** `{ch.get('breadcrumb', '')}`\n"
            f"**Node ID:** `{nid}` | **Kênh truy xuất:** `{', '.join(ch.get('retrieval_sources') or [])}`\n\n"
            f"---\n\n{ch.get('content', '')}"
        )
        elements.append(cl.Text(name=cit_name, content=body, display="side"))

    # Compose final response with telemetry footer & clickable citation links
    total_ms = sum((result.get("latency_by_node") or {}).values())
    total_tok = (result.get("total_tokens") or {}).get("total_tokens", 0)
    footer = (
        f"\n\n---\n"
        f"**Chế độ:** `{mode}` | **Chiến lược:** `{result.get('strategy')}` | "
        f"**Retry:** `{result.get('retry_count', 0)}/{result.get('max_retries', 2)}` | "
        f"**Thời gian:** `{total_ms / 1000.0:.2f}s` | **Tokens:** `{total_tok:,}`"
    )
    if source_names:
        footer += "\n\n**Mở xem nguyên văn điều khoản quy chế:** " + " · ".join(source_names)

    final_answer = result.get("final_answer", "")
    await cl.Message(content=final_answer + footer, elements=elements).send()

    history.append({"role": "user", "content": user_query})
    history.append({"role": "assistant", "content": final_answer})
    cl.user_session.set("chat_history", history[-20:])
