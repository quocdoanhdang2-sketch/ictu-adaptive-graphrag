"""Hybrid Search Skill: Neo4j Native Vector + Full-Text BM25 fused via RRF (k=60).

Strictly obeys ``neo4j-cypher-auditor``:
- Parameterized read-only Cypher via ``Neo4jClient.execute_read_only``.
- ``LIMIT <= 20``.
- Unicode NFC normalization on query text.
"""

from __future__ import annotations

import logging
import os
import re
import time
import unicodedata
from collections.abc import Callable
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.agents.state import get_gemini_key_pool
from src.graph.neo4j_client import Neo4jClient

logger = logging.getLogger("skills.hybrid_search")

# Lucene special characters to escape for Neo4j fulltext queryNodes
_LUCENE_SPECIAL_RE = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')
_EMBED_BACKOFF_SCHEDULE: tuple[int, ...] = (2, 5, 15, 30)
_GEMINI_EMBED_CLIENT: genai.Client | None = None
_GEMINI_EMBED_API_KEY: str = ""


def escape_lucene_query(text: str) -> str:
    """Normalize NFC and escape Lucene special chars for Neo4j BM25 fulltext index."""
    nfc = unicodedata.normalize("NFC", text or "").strip()
    escaped = _LUCENE_SPECIAL_RE.sub(r"\\\1", nfc)
    tokens = [tok for tok in escaped.split() if len(tok) > 0]
    return " ".join(tokens[:40])


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, Any]]],
    k: int = 60,
    top_n: int = 10,
) -> list[dict[str, Any]]:
    """Fuse multiple ranked retrieval lists using Reciprocal Rank Fusion (RRF, k=60)."""
    rrf_scores: dict[str, float] = {}
    items_by_id: dict[str, dict[str, Any]] = {}

    for rlist in ranked_lists:
        for rank, item in enumerate(rlist, start=1):
            node_id = item["node_id"]
            rrf_scores[node_id] = rrf_scores.get(node_id, 0.0) + 1.0 / (k + rank)
            if node_id not in items_by_id:
                items_by_id[node_id] = dict(item)
            else:
                # Preserve source metadata tags from both channels
                existing_sources = set(items_by_id[node_id].get("retrieval_sources", []))
                existing_sources.update(item.get("retrieval_sources", []))
                items_by_id[node_id]["retrieval_sources"] = sorted(existing_sources)

    fused: list[dict[str, Any]] = []
    for node_id, score in sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_n]:
        entry = items_by_id[node_id]
        entry["rrf_score"] = round(score, 6)
        fused.append(entry)
    return fused


def _get_embed_client(api_key: str) -> genai.Client:
    """Return a cached singleton genai.Client for query embeddings."""
    global _GEMINI_EMBED_CLIENT, _GEMINI_EMBED_API_KEY
    if _GEMINI_EMBED_CLIENT is None or _GEMINI_EMBED_API_KEY != api_key:
        _GEMINI_EMBED_CLIENT = genai.Client(api_key=api_key, http_options={"timeout": 30000})
        _GEMINI_EMBED_API_KEY = api_key
    return _GEMINI_EMBED_CLIENT


def _default_embed_query(
    query: str,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[float]:
    load_dotenv()
    model = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001").strip()
    dim = int(os.getenv("EMBEDDING_DIM", "768"))
    nfc_query = unicodedata.normalize("NFC", query)
    pool = get_gemini_key_pool()
    if pool.size() == 0:
        raise RuntimeError("GEMINI_API_KEYS / GOOGLE_API_KEY is missing for query embedding.")

    last_err: Exception | None = None
    max_tries = max(pool.size() * 2, 4)
    for _ in range(max_tries):
        acquired = pool.acquire(model)
        if acquired is None:
            raise RuntimeError(f"All Gemini keys exhausted daily quota for embedding model {model}.")
        key_idx, api_key, wait_sec = acquired
        if wait_sec > 0:
            sleep_fn(min(wait_sec, 62.0))
        client = _get_embed_client(api_key)
        try:
            resp = client.models.embed_content(
                model=model,
                contents=nfc_query,
                config=types.EmbedContentConfig(output_dimensionality=dim),
            )
            if not resp.embeddings or not resp.embeddings[0].values:
                raise RuntimeError("Empty embedding response from Gemini API.")
            return [float(v) for v in resp.embeddings[0].values]
        except Exception as exc:
            last_err = exc
            err_str = str(exc)
            low = err_str.lower()
            is_daily = "perday" in low or "requests per day" in low or "per_day" in low
            is_transient = "429" in err_str or "503" in err_str or "resource_exhausted" in low or "unavailable" in low
            if is_daily:
                pool.mark_daily_exhausted(key_idx, model)
                continue
            if is_transient:
                pool.mark_rpm_or_503(key_idx, cooldown_sec=60.0, reason="embed 429/503")
                continue
            raise
    raise RuntimeError(f"Query embedding failed across all keys: {last_err}")


def vector_search(
    neo4j: Neo4jClient,
    query: str,
    top_k: int = 10,
    embed_fn: Callable[[str], list[float]] | None = None,
) -> list[dict[str, Any]]:
    """Run native Neo4j Vector Search on ``khoan_vector_index`` (LIMIT <= 20)."""
    capped_k = min(max(int(top_k), 1), 20)
    emb = (embed_fn or _default_embed_query)(query)
    cypher = """
    CALL db.index.vector.queryNodes('khoan_vector_index', $top_k, $query_embedding)
    YIELD node, score
    MATCH (vb:VanBan)-[:CHUA*1..3]->(node)
    OPTIONAL MATCH (d:Dieu)-[:CHUA]->(node)
    RETURN node.node_id AS node_id,
           node.number AS clause_number,
           node.content AS content,
           node.breadcrumb AS breadcrumb,
           node.has_table AS has_table,
           vb.doc_id AS doc_id,
           vb.title AS doc_title,
           vb.so_hieu AS decision_number,
           d.number AS article_number,
           d.title AS article_title,
           score AS raw_score
    ORDER BY score DESC
    LIMIT $limit
    """
    rows = neo4j.execute_read_only(
        cypher,
        {"top_k": capped_k, "query_embedding": emb, "limit": capped_k},
    )
    for row in rows:
        row["retrieval_sources"] = ["vector"]
    return rows


def bm25_search(
    neo4j: Neo4jClient,
    query: str,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Run native Neo4j BM25 Full-Text Search on ``khoan_fulltext_index`` (LIMIT <= 20)."""
    capped_k = min(max(int(top_k), 1), 20)
    lucene_q = escape_lucene_query(query)
    if not lucene_q:
        return []
    cypher = """
    CALL db.index.fulltext.queryNodes('khoan_fulltext_index', $query_text)
    YIELD node, score
    MATCH (vb:VanBan)-[:CHUA*1..3]->(node)
    OPTIONAL MATCH (d:Dieu)-[:CHUA]->(node)
    RETURN node.node_id AS node_id,
           node.number AS clause_number,
           node.content AS content,
           node.breadcrumb AS breadcrumb,
           node.has_table AS has_table,
           vb.doc_id AS doc_id,
           vb.title AS doc_title,
           vb.so_hieu AS decision_number,
           d.number AS article_number,
           d.title AS article_title,
           score AS raw_score
    ORDER BY score DESC
    LIMIT $limit
    """
    rows = neo4j.execute_read_only(cypher, {"query_text": lucene_q, "limit": capped_k})
    for row in rows:
        row["retrieval_sources"] = ["bm25"]
    return rows


def hybrid_search(
    neo4j: Neo4jClient,
    query: str,
    top_k: int = 8,
    rrf_k: int = 60,
    embed_fn: Callable[[str], list[float]] | None = None,
    vector_only: bool = False,
) -> list[dict[str, Any]]:
    """Hybrid Vector + BM25 search fused with RRF (k=60)."""
    capped_k = min(max(int(top_k), 1), 20)
    vec_rows: list[dict[str, Any]] = []
    try:
        vec_rows = vector_search(neo4j, query, top_k=min(capped_k * 2, 20), embed_fn=embed_fn)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Vector search failed (%s); falling back to BM25 only.", exc)

    if vector_only:
        return vec_rows[:capped_k]

    bm25_rows: list[dict[str, Any]] = []
    try:
        bm25_rows = bm25_search(neo4j, query, top_k=min(capped_k * 2, 20))
    except Exception as exc:  # noqa: BLE001
        logger.warning("BM25 fulltext search failed (%s).", exc)

    if not vec_rows and not bm25_rows:
        return []
    return reciprocal_rank_fusion([vec_rows, bm25_rows], k=rrf_k, top_n=capped_k)
