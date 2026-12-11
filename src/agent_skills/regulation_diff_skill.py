"""Regulation Diff Skill (Phase 2 Runtime Skill).

Traverses ``SUA_DOI_BO_SUNG`` edges on Neo4j 5.26 (read-only, parameterized,
``LIMIT <= 20``) to compare older vs newer ICTU regulations.
"""

from __future__ import annotations

from typing import Any

from src.graph.neo4j_client import Neo4jClient, audit_read_only_cypher

_DIFF_CYPHER = """
MATCH (newer)-[r:SUA_DOI_BO_SUNG]->(older)
WHERE $keyword = ''
   OR toLower(coalesce(newer.title, newer.node_id, '')) CONTAINS toLower($keyword)
   OR toLower(coalesce(older.title, older.node_id, '')) CONTAINS toLower($keyword)
   OR toLower(coalesce(newer.so_hieu, '')) CONTAINS toLower($keyword)
   OR toLower(coalesce(older.so_hieu, '')) CONTAINS toLower($keyword)
RETURN coalesce(newer.so_hieu, newer.doc_id, newer.node_id) AS newer_id,
       coalesce(newer.title, newer.breadcrumb, newer.node_id) AS newer_title,
       coalesce(r.action, 'SUA_DOI_BO_SUNG') AS action,
       coalesce(older.so_hieu, older.doc_id, older.node_id) AS older_id,
       coalesce(older.title, older.breadcrumb, older.node_id) AS older_title
LIMIT $limit
"""


def compare_regulation_amendments(
    neo4j: Neo4jClient,
    keyword: str = "",
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Return structured amendment diffs along ``SUA_DOI_BO_SUNG`` edges."""
    safe_limit = max(1, min(int(limit), 20))
    audit_read_only_cypher(_DIFF_CYPHER)
    rows = neo4j.execute_read_only(_DIFF_CYPHER, {"keyword": keyword.strip(), "limit": safe_limit})
    return [
        {
            "newer_id": str(r.get("newer_id") or ""),
            "newer_title": str(r.get("newer_title") or ""),
            "action": str(r.get("action") or "SUA_DOI_BO_SUNG"),
            "older_id": str(r.get("older_id") or ""),
            "older_title": str(r.get("older_title") or ""),
        }
        for r in rows
    ]


def format_amendment_diff_markdown(rows: list[dict[str, Any]]) -> str:
    """Format amendment diff rows into a compact Markdown table for LLM & API responses."""
    if not rows:
        return "Không tìm thấy quan hệ sửa đổi/bổ sung (`SUA_DOI_BO_SUNG`) phù hợp."
    lines = [
        "| Văn bản mới | Hành động | Văn bản cũ bị ảnh hưởng |",
        "| :--- | :---: | :--- |",
    ]
    for r in rows:
        newer = f"{r.get('newer_id', '')} ({r.get('newer_title', '')})".strip()
        older = f"{r.get('older_id', '')} ({r.get('older_title', '')})".strip()
        lines.append(f"| {newer} | `{r.get('action', 'SUA_DOI_BO_SUNG')}` | {older} |")
    return "\n".join(lines)
