"""Structured Table Lookup Skill (Axis 2).

Queries ``data/structured_tables.sqlite`` built by ``src/ingestion/table_to_sql.py``
to retrieve intact Markdown table headers and matching rows (grading scales, tuition
rates, scholarship tiers, credit bounds) without table fragmentation.
"""

from __future__ import annotations

import contextlib
import json
import re
import sqlite3
import unicodedata
from pathlib import Path
from typing import Any

from src.ingestion.table_to_sql import DEFAULT_SQLITE_PATH

_TOKEN_RE = re.compile(r"[a-zA-ZÀ-ỹ0-9_.,]{2,}", re.UNICODE)

_TYPE_HINTS: dict[str, tuple[str, ...]] = {
    "grading_scale": ("thang điểm", "điểm chữ", "quy đổi", "hệ 4", "thang 10"),
    "tuition": ("học phí", "mức thu", "lệ phí", "miễn giảm"),
    "scholarship": ("học bổng", "hbkkht", "mức cấp"),
    "credits": ("tín chỉ", "khối lượng", "tích lũy"),
    "discipline": ("kỷ luật", "khiển trách", "cảnh cáo", "đình chỉ"),
}


def query_structured_tables(
    query: str,
    db_path: Path = DEFAULT_SQLITE_PATH,
    top_k: int = 5,
    table_type: str | None = None,
) -> list[dict[str, Any]]:
    """Search indexed SQLite regulation tables and return top-k structured table hits."""
    if not db_path.exists() or not (query or "").strip():
        return []

    q_norm = unicodedata.normalize("NFC", query).lower()
    q_tokens = [t for t in _TOKEN_RE.findall(q_norm) if len(t) >= 2]
    if not q_tokens:
        return []

    inferred_type = table_type
    if inferred_type is None:
        for t_type, hints in _TYPE_HINTS.items():
            if any(h in q_norm for h in hints):
                inferred_type = t_type
                break

    # Open and deterministically close an independent SQLite connection per call (ThreadPoolExecutor-safe)
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT table_id, source_node_id, doc_id, breadcrumb, table_type,
                   headers_json, rows_json, row_count, searchable_text
            FROM structured_tables
            """
        ).fetchall()

    scored: list[tuple[float, dict[str, Any]]] = []
    for r in rows:
        searchable = str(r["searchable_text"] or "")
        token_hits = sum(1 for tok in q_tokens if tok in searchable)
        if token_hits == 0:
            continue
        score = float(token_hits)
        if inferred_type and r["table_type"] == inferred_type:
            score += 3.0

        headers: list[str] = json.loads(r["headers_json"])
        table_rows: list[list[str]] = json.loads(r["rows_json"])
        matched_rows = [
            row for row in table_rows if any(tok in " ".join(row).lower() for tok in q_tokens)
        ][:5]

        scored.append(
            (
                score,
                {
                    "table_id": r["table_id"],
                    "source_node_id": r["source_node_id"],
                    "doc_id": r["doc_id"],
                    "breadcrumb": r["breadcrumb"],
                    "table_type": r["table_type"],
                    "headers": headers,
                    "rows": table_rows[:10],
                    "matched_rows": matched_rows or table_rows[:3],
                    "row_count": int(r["row_count"]),
                    "score": round(score, 4),
                },
            )
        )

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[: max(1, min(top_k, 10))]]


def format_table_hit_note(hit: dict[str, Any]) -> str:
    """Render a compact single-line summary of a structured table hit for LLM context."""
    headers = " | ".join(hit.get("headers") or [])
    preview_rows = "; ".join(" | ".join(r) for r in (hit.get("matched_rows") or [])[:2])
    return f"Bảng cấu trúc ({hit.get('table_type')}) {hit.get('breadcrumb')}: [{headers}] => {preview_rows}"
