"""LangGraph 4-Node Multi-Agent Adaptive GraphRAG Workflow (Phase 3).

Constructs the compiled ``StateGraph(AgentState)`` with nodes:
``router`` -> ``retriever`` -> ``hypothesis`` -> ``verifier`` (with bounded retry loop
``max_retries=2`` back to ``retriever``).

Supports all 5 Ablation Study modes:
1. ``naive_rag``: Fixed vector-only search, no graph traversal, no verifier.
2. ``static_graph``: Fixed hybrid + 2-hop graph traversal, no adaptive routing, no verifier.
3. ``adaptive_only``: Adaptive router + hybrid search, no graph traversal, no verifier.
4. ``adaptive_graph_no_verify``: Adaptive router + hybrid + 2-hop graph traversal, no verifier.
5. ``full_system``: Complete 4-node Multi-Agent Adaptive GraphRAG + Hypothesis Verification.
"""

from __future__ import annotations

from typing import Literal

from langgraph.graph import END, StateGraph

from src.agents.hypothesis_agent import make_hypothesis_node
from src.agents.llm_providers import create_llm
from src.agents.retrieval_agent import make_retrieval_node
from src.agents.router_agent import make_router_node
from src.agents.state import (
    AblationMode,
    AgentState,
    ResilientGeminiLLM,
    default_initial_state,
)
from src.agents.verification_agent import make_verifier_node
from src.graph.neo4j_client import Neo4jClient


def route_after_router(state: AgentState) -> Literal["retriever", "end"]:
    if state.get("strategy") == "DIRECT":
        return "end"
    return "retriever"


def route_after_hypothesis(state: AgentState) -> Literal["verifier", "end"]:
    if state.get("ablation_mode", "full_system") == "full_system":
        return "verifier"
    return "end"


def route_after_verifier(state: AgentState) -> Literal["retriever", "end"]:
    # Verifier leaves final_answer empty ONLY when deciding to retry (and retry_count <= max_retries)
    if (
        not state.get("verification_passed")
        and not state.get("final_answer")
        and int(state.get("retry_count", 0)) <= int(state.get("max_retries", 2))
    ):
        return "retriever"
    return "end"


def build_workflow(
    neo4j: Neo4jClient,
    fast_llm: ResilientGeminiLLM | None = None,
    strong_llm: ResilientGeminiLLM | None = None,
):
    """Build and compile the 4-node ICTU Adaptive GraphRAG StateGraph."""
    f_llm = fast_llm or create_llm(tier="fast")
    s_llm = strong_llm or create_llm(tier="strong")

    graph = StateGraph(AgentState)
    graph.add_node("router", make_router_node(llm=f_llm))
    graph.add_node("retriever", make_retrieval_node(neo4j=neo4j, rerank_llm=f_llm))
    graph.add_node("hypothesis", make_hypothesis_node(llm=f_llm))
    graph.add_node("verifier", make_verifier_node(llm=s_llm))

    graph.set_entry_point("router")
    graph.add_conditional_edges(
        "router",
        route_after_router,
        {"retriever": "retriever", "end": END},
    )
    graph.add_edge("retriever", "hypothesis")
    graph.add_conditional_edges(
        "hypothesis",
        route_after_hypothesis,
        {"verifier": "verifier", "end": END},
    )
    graph.add_conditional_edges(
        "verifier",
        route_after_verifier,
        {"retriever": "retriever", "end": END},
    )

    return graph.compile()


def run_query(
    question: str,
    neo4j: Neo4jClient | None = None,
    chat_history: list[dict[str, str]] | None = None,
    ablation_mode: AblationMode = "full_system",
    max_retries: int = 2,
    user_profile: dict[str, str] | None = None,
) -> AgentState:
    """Convenience runner executing one question through the compiled StateGraph."""
    owns_client = neo4j is None
    client = neo4j or Neo4jClient()
    try:
        app = build_workflow(neo4j=client)
        init_state = default_initial_state(
            user_input=question,
            chat_history=chat_history,
            ablation_mode=ablation_mode,
            max_retries=max_retries,
            user_profile=user_profile,
        )
        result: AgentState = app.invoke(init_state, config={"recursion_limit": 15})
        return result
    finally:
        if owns_client:
            client.close()
