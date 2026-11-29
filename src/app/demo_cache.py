"""Local SQLite Demo Cache for resilient live thesis defense & offline demos.

Activated when ``DEMO_CACHE=true`` in ``.env`` (or passed explicitly).
Caches full ``AgentState`` snapshots keyed by SHA-256 of
``(normalized_query, ablation_mode, sorted_user_profile)`` while preserving
``trace_logs``, ``retrieved_chunks``, ``graph_context``, ``citations``, and
``confidence_score``.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

CACHED_STATE_KEYS: tuple[str, ...] = (
    "rewritten_query",
    "strategy",
    "ablation_mode",
    "user_profile",
    "context_filters",
    "retrieved_chunks",
    "graph_context",
    "temporal_warnings",
    "calculation_notes",
    "initial_hypothesis_answer",
    "hypothesis_answer",
    "claims",
    "counter_checks",
    "verifications",
    "verification_passed",
    "confidence_score",
    "retry_count",
    "max_retries",
    "final_answer",
    "citations",
    "trace_logs",
    "total_tokens",
    "latency_by_node",
)


def make_cache_key(
    query: str,
    ablation_mode: str,
    user_profile: dict[str, str] | None = None,
    chat_history: list[dict[str, str]] | None = None,
) -> str:
    norm_q = " ".join(unicodedata.normalize("NFC", query or "").strip().lower().split())
    prof_str = json.dumps(user_profile or {}, sort_keys=True, ensure_ascii=False)
    recent_hist = [
        {
            "role": str(m.get("role", "")).strip().lower(),
            "content": " ".join(unicodedata.normalize("NFC", str(m.get("content", ""))).strip().lower().split()),
        }
        for m in (chat_history or [])[-4:]
    ]
    hist_hash = (
        hashlib.sha256(json.dumps(recent_hist, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
        if recent_hist
        else ""
    )
    payload = f"{norm_q}||{ablation_mode.strip().lower()}||{prof_str}||{hist_hash}".encode()
    return hashlib.sha256(payload).hexdigest()


class DemoCache:
    """Lightweight SQLite cache for instant, reproducible demo responses."""

    def __init__(
        self,
        db_path: Path = Path("data/demo_cache.sqlite"),
        enabled: bool | None = None,
    ) -> None:
        load_dotenv()
        if enabled is None:
            self.enabled = os.getenv("DEMO_CACHE", "false").strip().lower() in {"1", "true", "yes", "on"}
        else:
            self.enabled = bool(enabled)
        self.db_path = db_path
        if self.enabled:
            self._init_db()

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS demo_responses (
                    cache_key TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    ablation_mode TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def get(
        self,
        query: str,
        ablation_mode: str,
        user_profile: dict[str, str] | None = None,
        chat_history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any] | None:
        if not self.enabled or not self.db_path.exists():
            return None
        key = make_cache_key(query, ablation_mode, user_profile, chat_history)
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT payload_json FROM demo_responses WHERE cache_key = ?",
                (key,),
            ).fetchone()
        if not row:
            return None
        return json.loads(row[0])

    def set(
        self,
        query: str,
        ablation_mode: str,
        user_profile: dict[str, str] | None,
        state: dict[str, Any],
        chat_history: list[dict[str, str]] | None = None,
    ) -> None:
        if not self.enabled:
            return
        self._init_db()
        key = make_cache_key(query, ablation_mode, user_profile, chat_history)
        snapshot = {k: state[k] for k in CACHED_STATE_KEYS if k in state}
        payload = json.dumps(snapshot, ensure_ascii=False)
        now = datetime.now(UTC).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO demo_responses (cache_key, query, ablation_mode, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (key, query, ablation_mode, payload, now),
            )
            conn.commit()
