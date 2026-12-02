"""Human-in-the-Loop Escalation Ticket & Verified FAQ SQLite Store (Axis 3).

Persists low-confidence (``confidence_score < 0.5``) or ``HONEST_FALLBACK`` queries into
``data/escalations.sqlite`` with two tables:
- ``escalation_tickets``: open/resolved student tickets routed to Phòng Đào tạo / CTHSSV ICTU.
- ``verified_faqs``: officer-approved official answers automatically indexed upon ticket
  resolution so future matching student queries receive instant verified replies.
"""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_ESCALATION_DB_PATH = Path("data/escalations.sqlite")

_TOKEN_RE = re.compile(r"[a-zA-ZÀ-ỹ0-9]{2,}", re.UNICODE)


def _normalize_query(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text or "").strip().lower().split())


class EscalationStore:
    """SQLite store managing Escalation Tickets and Officer-Verified FAQs."""

    def __init__(self, db_path: Path = DEFAULT_ESCALATION_DB_PATH) -> None:
        self.db_path = db_path
        self._init_db()

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS escalation_tickets (
                    ticket_id TEXT PRIMARY KEY,
                    student_id TEXT,
                    query TEXT NOT NULL,
                    bot_answer TEXT NOT NULL,
                    confidence_score REAL NOT NULL,
                    retrieved_chunks_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'open',
                    created_at TEXT NOT NULL,
                    resolved_at TEXT,
                    officer_name TEXT,
                    official_answer TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS verified_faqs (
                    faq_id TEXT PRIMARY KEY,
                    ticket_id TEXT,
                    normalized_query TEXT NOT NULL,
                    question TEXT NOT NULL,
                    official_answer TEXT NOT NULL,
                    officer_name TEXT NOT NULL,
                    citations_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_faq_norm_query ON verified_faqs(normalized_query)"
            )
            conn.commit()

    def create_ticket(
        self,
        query: str,
        bot_answer: str,
        confidence_score: float,
        retrieved_chunks: list[dict[str, Any]] | None = None,
        student_id: str | None = None,
    ) -> dict[str, Any]:
        """Create an open escalation ticket for Phòng Đào tạo / CTHSSV ICTU."""
        ticket_id = f"ESC-{uuid.uuid4().hex[:8].upper()}"
        now = datetime.now(UTC).isoformat()
        compact_chunks = [
            {
                "node_id": c.get("node_id", ""),
                "breadcrumb": c.get("breadcrumb", ""),
                "content": str(c.get("content", ""))[:400],
            }
            for c in (retrieved_chunks or [])[:5]
        ]
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO escalation_tickets (
                    ticket_id, student_id, query, bot_answer, confidence_score,
                    retrieved_chunks_json, status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 'open', ?)
                """,
                (
                    ticket_id,
                    student_id or "",
                    query.strip(),
                    bot_answer,
                    float(confidence_score),
                    json.dumps(compact_chunks, ensure_ascii=False),
                    now,
                ),
            )
            conn.commit()
        return {
            "ticket_id": ticket_id,
            "student_id": student_id or "",
            "query": query.strip(),
            "confidence_score": float(confidence_score),
            "status": "open",
            "created_at": now,
            "retrieved_chunks": compact_chunks,
        }

    def list_tickets(self, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        """List escalation tickets (optionally filtered by status: open | resolved)."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            if status:
                rows = conn.execute(
                    """
                    SELECT * FROM escalation_tickets
                    WHERE status = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (status.strip().lower(), max(1, min(limit, 200))),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM escalation_tickets
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (max(1, min(limit, 200)),),
                ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["retrieved_chunks"] = json.loads(item.pop("retrieved_chunks_json", "[]"))
            out.append(item)
        return out

    def resolve_ticket(
        self,
        ticket_id: str,
        official_answer: str,
        officer_name: str = "Cán bộ Phòng Đào tạo ICTU",
        citations: list[str] | None = None,
    ) -> dict[str, Any] | None:
        """Resolve an open ticket and promote its official answer into ``verified_faqs``."""
        now = datetime.now(UTC).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM escalation_tickets WHERE ticket_id = ?",
                (ticket_id,),
            ).fetchone()
            if row is None:
                return None

            question = str(row["query"])
            conn.execute(
                """
                UPDATE escalation_tickets
                SET status = 'resolved', resolved_at = ?, officer_name = ?, official_answer = ?
                WHERE ticket_id = ?
                """,
                (now, officer_name, official_answer.strip(), ticket_id),
            )

            faq_id = f"FAQ-{uuid.uuid4().hex[:8].upper()}"
            conn.execute(
                """
                INSERT INTO verified_faqs (
                    faq_id, ticket_id, normalized_query, question,
                    official_answer, officer_name, citations_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    faq_id,
                    ticket_id,
                    _normalize_query(question),
                    question,
                    official_answer.strip(),
                    officer_name,
                    json.dumps(citations or [], ensure_ascii=False),
                    now,
                ),
            )
            conn.commit()

        return {
            "ticket_id": ticket_id,
            "faq_id": faq_id,
            "status": "resolved",
            "officer_name": officer_name,
            "official_answer": official_answer.strip(),
            "resolved_at": now,
        }

    def lookup_verified_faq(self, query: str, min_overlap: float = 0.65) -> dict[str, Any] | None:
        """Match a student query against officer-verified FAQs (exact or Jaccard token overlap)."""
        norm_q = _normalize_query(query)
        if not norm_q:
            return None

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            exact = conn.execute(
                "SELECT * FROM verified_faqs WHERE normalized_query = ? ORDER BY created_at DESC LIMIT 1",
                (norm_q,),
            ).fetchone()
            if exact is not None:
                return self._format_faq_row(dict(exact), match_score=1.0)

            all_rows = conn.execute("SELECT * FROM verified_faqs ORDER BY created_at DESC LIMIT 200").fetchall()

        q_toks = set(_TOKEN_RE.findall(norm_q))
        if not q_toks:
            return None

        best_row: dict[str, Any] | None = None
        best_score = 0.0
        for row in all_rows:
            r_toks = set(_TOKEN_RE.findall(str(row["normalized_query"])))
            if not r_toks:
                continue
            jaccard = len(q_toks & r_toks) / len(q_toks | r_toks)
            if jaccard >= min_overlap and jaccard > best_score:
                best_score = jaccard
                best_row = dict(row)

        if best_row is not None:
            return self._format_faq_row(best_row, match_score=round(best_score, 4))
        return None

    @staticmethod
    def _format_faq_row(row: dict[str, Any], match_score: float) -> dict[str, Any]:
        return {
            "faq_id": row["faq_id"],
            "ticket_id": row.get("ticket_id"),
            "question": row["question"],
            "official_answer": row["official_answer"],
            "officer_name": row["officer_name"],
            "citations": json.loads(row.get("citations_json") or "[]"),
            "match_score": match_score,
            "created_at": row["created_at"],
        }
