"""Cross-Reference & Semantic Graph Expander Skill (2-hop Neo4j Traversal).

Expands retrieved ``Khoan`` seed nodes up to 2 hops across ontology relationships:
``THAM_CHIEU``, ``CO_NGOAI_LE``, ``YEU_CAU_DIEU_KIEN``, ``DAN_DEN_KET_QUA``.

Strictly obeys ``neo4j-cypher-auditor``: parameterized read-only Cypher,
bounded path depth ``*1..2``, ``LIMIT <= 20``.
"""

from __future__ import annotations

from typing import Any

from src.graph.neo4j_client import Neo4jClient


def expand_cross_references(
    neo4j: Neo4jClient,
    seed_node_ids: list[str],
    limit: int = 15,
) -> dict[str, list[dict[str, Any]]]:
    """Expand seed Khoan node_ids 2-hop via THAM_CHIEU, CO_NGOAI_LE, YEU_CAU_DIEU_KIEN, DAN_DEN_KET_QUA.

    Returns:
        ``{"expanded_chunks": [...], "graph_context": [...]}``
    """
    if not seed_node_ids:
        return {"expanded_chunks": [], "graph_context": []}

    capped_limit = min(max(int(limit), 1), 20)
    unique_ids = list(dict.fromkeys(seed_node_ids))[:15]

    # 1. Expand structural cross-references (THAM_CHIEU -> Khoan, Dieu->Khoan, or VanBan->Khoan, up to 2 hops)
    cypher_refs = """
    MATCH (seed:Khoan)
    WHERE seed.node_id IN $seed_ids
    MATCH path = (seed)-[:THAM_CHIEU*1..2]->(target)
    OPTIONAL MATCH (target)-[:CHUA*1..3]->(sub_k:Khoan)
    WITH seed, target, coalesce(sub_k, target) AS resolved,
         [r IN relationships(path) | type(r)] AS rel_chain
    WHERE resolved:Khoan AND NOT resolved.node_id IN $seed_ids
    MATCH (vb:VanBan)-[:CHUA*1..3]->(resolved)
    OPTIONAL MATCH (d:Dieu)-[:CHUA]->(resolved)
    RETURN DISTINCT resolved.node_id AS node_id,
           resolved.number AS clause_number,
           resolved.content AS content,
           resolved.breadcrumb AS breadcrumb,
           resolved.has_table AS has_table,
           vb.doc_id AS doc_id,
           vb.title AS doc_title,
           vb.so_hieu AS decision_number,
           d.number AS article_number,
           d.title AS article_title,
           seed.node_id AS source_seed_id,
           rel_chain AS relation_chain
    LIMIT $limit
    """
    ref_rows = neo4j.execute_read_only(
        cypher_refs,
        {"seed_ids": unique_ids, "limit": capped_limit},
    )
    expanded_chunks: list[dict[str, Any]] = []
    for row in ref_rows:
        row["retrieval_sources"] = ["graph_cross_reference"]
        expanded_chunks.append(row)

    # 2. Expand 2-hop semantic context across THAM_CHIEU -> (Dieu|Khoan) -> SemanticEntity
    cypher_sem = """
    MATCH (seed:Khoan)
    WHERE seed.node_id IN $seed_ids
    MATCH (seed)-[:THAM_CHIEU*0..1]->(target)
    OPTIONAL MATCH (target)-[:CHUA]->(sub_k:Khoan)
    WITH seed, coalesce(sub_k, target) AS k
    WHERE k:Khoan
    MATCH (k)-[r:CO_NGOAI_LE|YEU_CAU_DIEU_KIEN|DAN_DEN_KET_QUA|AP_DUNG_CHO]->(ent:SemanticEntity)
    RETURN DISTINCT k.node_id AS source_node_id,
           k.breadcrumb AS source_breadcrumb,
           CASE
               WHEN k.node_id = seed.node_id THEN [type(r)]
               ELSE ['THAM_CHIEU', type(r)]
           END AS relation_path,
           labels(ent) AS entity_labels,
           ent.entity_id AS entity_id,
           ent.name AS entity_name,
           ent.description AS entity_description
    LIMIT $limit
    """
    sem_rows = neo4j.execute_read_only(
        cypher_sem,
        {"seed_ids": unique_ids, "limit": capped_limit},
    )

    graph_context: list[dict[str, Any]] = []
    for row in sem_rows:
        clean_labels = [lbl for lbl in (row.get("entity_labels") or []) if lbl != "SemanticEntity"]
        graph_context.append(
            {
                "source_node_id": row["source_node_id"],
                "source_breadcrumb": row.get("source_breadcrumb", ""),
                "relation_path": " -> ".join(row.get("relation_path") or []),
                "entity_type": clean_labels[0] if clean_labels else "SemanticEntity",
                "entity_name": row.get("entity_name", ""),
                "entity_description": row.get("entity_description", ""),
            }
        )

    return {
        "expanded_chunks": expanded_chunks,
        "graph_context": graph_context,
    }
