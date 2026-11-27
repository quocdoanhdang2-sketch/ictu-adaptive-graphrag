"""Temporal Conflict Checker Skill: Detect amended / superseded / repealed regulations.

Queries Neo4j strictly via ``execute_read_only`` for:
1. Incoming ``SUA_DOI_BO_SUNG`` edges on any retrieved ``Khoan``, its parent ``Dieu``,
   or its parent ``VanBan``.
2. ``VanBan.status`` values other than ``'active'`` (e.g. ``'amended'``, ``'repealed'``).
3. Multiple documents in the same retrieval set spanning older legacy regulations
   (e.g. QĐ 25/2006/QĐ-BGDĐT, QĐ 43/2007) alongside newer ICTU regulations
   (e.g. QĐ 1117/QĐ-ĐHCNTT&TT), emitting clear Vietnamese warnings so Verifier
   prioritizes the newest effective rule.
"""

from __future__ import annotations

import re
from typing import Any

from src.graph.neo4j_client import Neo4jClient

YEAR_RE = re.compile(r"\b(199\d|20[0-3]\d)\b")


def _extract_year(text: str | None) -> int | None:
    if not text:
        return None
    years = [int(y) for y in YEAR_RE.findall(text)]
    return max(years) if years else None


def check_temporal_conflicts(
    neo4j: Neo4jClient,
    retrieved_chunks: list[dict[str, Any]],
) -> list[str]:
    """Return human-readable Vietnamese temporal conflict / superseding warnings."""
    if not retrieved_chunks:
        return []

    node_ids = list(dict.fromkeys(c["node_id"] for c in retrieved_chunks if c.get("node_id")))[:20]
    doc_ids = list(dict.fromkeys(c["doc_id"] for c in retrieved_chunks if c.get("doc_id")))[:20]

    warnings: list[str] = []

    # 1. Check explicit SUA_DOI_BO_SUNG edges targeting retrieved Khoan / Dieu / VanBan
    cypher_amend = """
    MATCH (k:Khoan)
    WHERE k.node_id IN $node_ids
    OPTIONAL MATCH (d:Dieu)-[:CHUA]->(k)
    OPTIONAL MATCH (vb:VanBan)-[:CHUA*1..3]->(k)
    OPTIONAL MATCH (newer_k)-[rk:SUA_DOI_BO_SUNG]->(k)
    OPTIONAL MATCH (newer_d)-[rd:SUA_DOI_BO_SUNG]->(d)
    OPTIONAL MATCH (newer_vb)-[rv:SUA_DOI_BO_SUNG]->(vb)
    WITH k, vb,
         collect(DISTINCT CASE WHEN newer_k IS NOT NULL THEN {action: rk.action, by: coalesce(newer_k.breadcrumb, newer_k.node_id)} END) AS k_amends,
         collect(DISTINCT CASE WHEN newer_d IS NOT NULL THEN {action: rd.action, by: coalesce(newer_d.title, newer_d.node_id)} END) AS d_amends,
         collect(DISTINCT CASE WHEN newer_vb IS NOT NULL THEN {action: rv.action, by: coalesce(newer_vb.title, newer_vb.doc_id)} END) AS vb_amends
    RETURN k.node_id AS node_id,
           k.breadcrumb AS breadcrumb,
           vb.title AS doc_title,
           vb.status AS doc_status,
           k_amends, d_amends, vb_amends
    LIMIT 20
    """
    rows = neo4j.execute_read_only(cypher_amend, {"node_ids": node_ids})
    seen_warn: set[str] = set()

    for row in rows:
        status = (row.get("doc_status") or "active").lower()
        doc_title = row.get("doc_title") or row.get("node_id")
        if status != "active":
            msg = f"Cảnh báo hiệu lực: Văn bản '{doc_title}' có trạng thái '{status}' (có thể đã bị sửa đổi/bãi bỏ)."
            if msg not in seen_warn:
                seen_warn.add(msg)
                warnings.append(msg)

        for amend_list in (row.get("k_amends") or [], row.get("d_amends") or [], row.get("vb_amends") or []):
            for item in amend_list:
                if item and item.get("by"):
                    msg = (
                        f"Cảnh báo sửa đổi ({item.get('action', 'SUA_DOI_BO_SUNG')}): "
                        f"'{row.get('breadcrumb') or doc_title}' bị điều chỉnh bởi '{item['by']}'."
                    )
                    if msg not in seen_warn:
                        seen_warn.add(msg)
                        warnings.append(msg)

    # 2. Detect multi-version document conflicts in retrieved set (e.g. old 2006/2007 vs newer ICTU regulation)
    if len(doc_ids) >= 2:
        cypher_docs = """
        MATCH (vb:VanBan)
        WHERE vb.doc_id IN $doc_ids
        RETURN vb.doc_id AS doc_id, vb.title AS title, vb.so_hieu AS so_hieu,
               vb.effective_date AS effective_date, vb.category AS category
        LIMIT 20
        """
        doc_rows = neo4j.execute_read_only(cypher_docs, {"doc_ids": doc_ids})
        dated: list[tuple[int, str]] = []
        for d in doc_rows:
            yr = _extract_year(d.get("effective_date")) or _extract_year(d.get("so_hieu")) or _extract_year(d.get("title"))
            if yr:
                dated.append((yr, d.get("title") or d["doc_id"]))
        if len(dated) >= 2:
            dated.sort(key=lambda x: x[0])
            oldest_yr, oldest_title = dated[0]
            newest_yr, newest_title = dated[-1]
            if newest_yr - oldest_yr >= 5:
                msg = (
                    f"Cảnh báo chênh lệch phiên bản văn bản: Kết quả chứa cả văn bản cũ ({oldest_yr}: '{oldest_title}') "
                    f"và văn bản mới hơn ({newest_yr}: '{newest_title}'). Ưu tiên áp dụng quy định mới nhất của ICTU."
                )
                if msg not in seen_warn:
                    seen_warn.add(msg)
                    warnings.append(msg)

    return warnings
