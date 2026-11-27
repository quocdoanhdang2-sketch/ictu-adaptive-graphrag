"""Exact Clause Lookup Skill: Direct Neo4j lookup by Điều / Khoản / decision number.

Strictly obeys ``neo4j-cypher-auditor``: parameterized read-only Cypher, LIMIT <= 20.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from src.graph.neo4j_client import Neo4jClient

ARTICLE_CLAUSE_RE = re.compile(
    r"(?:khoản\s+(\d+)\s*(?:,?\s*))?điều\s+(\d+[a-zA-Z]?)",
    re.IGNORECASE | re.UNICODE,
)
DECISION_HINT_RE = re.compile(r"(\d{1,5}(?:/\d{4})?/[A-ZĐa-zđ0-9&\-\.]+)", re.IGNORECASE | re.UNICODE)


def parse_clause_targets(query: str) -> list[dict[str, str | None]]:
    """Extract explicit (article_number, clause_number, decision_hint) targets from a query."""
    nfc = unicodedata.normalize("NFC", query or "")
    dec_match = DECISION_HINT_RE.search(nfc)
    dec_hint = dec_match.group(1) if dec_match else None

    targets: list[dict[str, str | None]] = []
    seen: set[tuple[str | None, str]] = set()
    for m in ARTICLE_CLAUSE_RE.finditer(nfc):
        clause_num, art_num = m.group(1), m.group(2)
        key = (clause_num, art_num)
        if key not in seen:
            seen.add(key)
            targets.append(
                {
                    "article_number": art_num,
                    "clause_number": clause_num,
                    "decision_hint": dec_hint,
                }
            )
    return targets


def exact_clause_lookup(
    neo4j: Neo4jClient,
    query: str,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Lookup exact Điều/Khoản nodes in Neo4j matching numbers mentioned in ``query``."""
    capped_limit = min(max(int(limit), 1), 20)
    targets = parse_clause_targets(query)
    if not targets:
        return []

    results: dict[str, dict[str, Any]] = {}
    for target in targets:
        art_num = target["article_number"]
        clause_num = target["clause_number"]
        dec_hint = target["decision_hint"]

        if clause_num:
            cypher = """
            MATCH (vb:VanBan)-[:CHUA*1..2]->(d:Dieu {number: $art_num})-[:CHUA]->(k:Khoan {number: $clause_num})
            WHERE $dec_hint IS NULL OR (vb.so_hieu IS NOT NULL AND toLower(vb.so_hieu) CONTAINS toLower($dec_hint))
            RETURN k.node_id AS node_id,
                   k.number AS clause_number,
                   k.content AS content,
                   k.breadcrumb AS breadcrumb,
                   k.has_table AS has_table,
                   vb.doc_id AS doc_id,
                   vb.title AS doc_title,
                   vb.so_hieu AS decision_number,
                   d.number AS article_number,
                   d.title AS article_title,
                   1.0 AS raw_score
            LIMIT $limit
            """
            params: dict[str, Any] = {
                "art_num": str(art_num),
                "clause_num": str(clause_num),
                "dec_hint": dec_hint,
                "limit": capped_limit,
            }
        else:
            cypher = """
            MATCH (vb:VanBan)-[:CHUA*1..2]->(d:Dieu {number: $art_num})-[:CHUA]->(k:Khoan)
            WHERE $dec_hint IS NULL OR (vb.so_hieu IS NOT NULL AND toLower(vb.so_hieu) CONTAINS toLower($dec_hint))
            RETURN k.node_id AS node_id,
                   k.number AS clause_number,
                   k.content AS content,
                   k.breadcrumb AS breadcrumb,
                   k.has_table AS has_table,
                   vb.doc_id AS doc_id,
                   vb.title AS doc_title,
                   vb.so_hieu AS decision_number,
                   d.number AS article_number,
                   d.title AS article_title,
                   1.0 AS raw_score
            ORDER BY k.order_index ASC
            LIMIT $limit
            """
            params = {
                "art_num": str(art_num),
                "dec_hint": dec_hint,
                "limit": capped_limit,
            }

        rows = neo4j.execute_read_only(cypher, params)
        for r in rows:
            r["retrieval_sources"] = ["exact_clause_lookup"]
            results[r["node_id"]] = r

    return list(results.values())[:capped_limit]
