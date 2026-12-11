"""Semantic Cache with Vector Cosine Matching & Offline Hashing Fallback (Axis 4).

Extends exact-key caching by storing compact query vectors in SQLite
(``data/semantic_cache.sqlite``) partitioned by ``context_bucket``
(``ablation_mode + user_profile + last 4 chat_history turns``).
When a paraphrased Vietnamese query achieves cosine similarity ``>= 0.92`` within the
same context bucket, returns the cached snapshot immediately without LLM/Neo4j latency.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import unicodedata
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.app.demo_cache import CACHED_STATE_KEYS, make_cache_key

DEFAULT_SEMANTIC_CACHE_PATH = Path("data/semantic_cache.sqlite")
_TOKEN_RE = re.compile(r"[a-zA-ZÀ-ỹ0-9]{2,}", re.UNICODE)
logger = logging.getLogger(__name__)


def _offline_hash_vector(text: str, dim: int = 256) -> list[float]:
    """Deterministic word + char-3gram hashed TF vector for zero-API semantic similarity."""
    norm = " ".join(unicodedata.normalize("NFC", text or "").strip().lower().split())
    vec = [0.0] * dim
    tokens = _TOKEN_RE.findall(norm)
    features: list[str] = list(tokens)
    for tok in tokens:
        if len(tok) >= 3:
            for i in range(len(tok) - 2):
                features.append(f"c:{tok[i : i + 3]}")
    if not features:
        return vec
    for feat in features:
        h = int(hashlib.sha256(feat.encode("utf-8")).hexdigest()[:8], 16)
        idx = h % dim
        vec[idx] += 1.0
    norm_val = math.sqrt(sum(v * v for v in vec))
    if norm_val > 0:
        vec = [round(v / norm_val, 6) for v in vec]
    return vec


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _make_context_bucket(
    ablation_mode: str,
    user_profile: dict[str, str] | None = None,
    chat_history: list[dict[str, str]] | None = None,
) -> str:
    prof_str = json.dumps(user_profile or {}, sort_keys=True, ensure_ascii=False)
    recent_hist = [
        {
            "role": str(m.get("role", "")).strip().lower(),
            "content": " ".join(unicodedata.normalize("NFC", str(m.get("content", ""))).strip().lower().split()),
        }
        for m in (chat_history or [])[-4:]
    ]
    hist_str = json.dumps(recent_hist, sort_keys=True, ensure_ascii=False)
    payload = f"{ablation_mode.strip().lower()}||{prof_str}||{hist_str}".encode()
    return hashlib.sha256(payload).hexdigest()


class SemanticCache:
    """Semantic cache matching paraphrased queries at cosine >= 0.92.

    Supports optional Redis backend via ``REDIS_URL`` (or injected ``redis_client``)
    with automatic fallback to local SQLite (``data/semantic_cache.sqlite``).
    """

    def __init__(
        self,
        db_path: Path = DEFAULT_SEMANTIC_CACHE_PATH,
        embed_fn: Callable[[str], list[float]] | None = None,
        similarity_threshold: float = 0.92,
        enabled: bool | None = None,
        redis_url: str | None = None,
        redis_client: Any | None = None,
        redis_ttl_sec: int = 86400,
    ) -> None:
        self.db_path = db_path
        self.embed_fn = embed_fn or _offline_hash_vector
        self.similarity_threshold = similarity_threshold
        self.redis_ttl_sec = max(60, int(redis_ttl_sec))
        self._redis: Any | None = redis_client
        if enabled is None:
            self.enabled = os.getenv("SEMANTIC_CACHE", "true").strip().lower() not in {"0", "false", "no", "off"}
        else:
            self.enabled = bool(enabled)

        if self.enabled and self._redis is None:
            url = (redis_url if redis_url is not None else os.getenv("REDIS_URL", "")).strip()
            if url:
                self._redis = self._connect_redis(url)
        if self.enabled and self._redis is None:
            self._init_db()

    @staticmethod
    def _connect_redis(url: str) -> Any | None:
        try:
            import redis  # type: ignore[import-not-found]

            client = redis.Redis.from_url(url, decode_responses=True, socket_connect_timeout=1.5)
            client.ping()
            return client
        except Exception as exc:  # noqa: BLE001
            logger.warning("Redis SemanticCache unavailable (%s); falling back to SQLite.", exc)
            return None

    @property
    def backend(self) -> str:
        return "redis" if self._redis is not None else "sqlite"

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS semantic_responses (
                    cache_key TEXT PRIMARY KEY,
                    context_bucket TEXT NOT NULL,
                    query TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sem_bucket ON semantic_responses(context_bucket)"
            )
            conn.commit()

    def _embed(self, query: str) -> list[float]:
        try:
            vec = self.embed_fn(query)
            if vec:
                return [round(float(v), 6) for v in vec]
        except Exception as exc:  # noqa: BLE001
            logger.debug("SemanticCache embed_fn failed, falling back to offline hash vector: %s", exc)
        return _offline_hash_vector(query)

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
        key = make_cache_key(query, ablation_mode, user_profile, chat_history)
        bucket = _make_context_bucket(ablation_mode, user_profile, chat_history)
        vec = self._embed(query)
        snapshot = {k: state[k] for k in CACHED_STATE_KEYS if k in state}
        now = datetime.now(UTC).isoformat()

        if self._redis is not None:
            try:
                redis_bucket_key = f"ictu:semcache:{bucket}"
                entry = json.dumps({"vector": vec, "payload": snapshot, "created_at": now}, ensure_ascii=False)
                self._redis.hset(redis_bucket_key, key, entry)
                self._redis.expire(redis_bucket_key, self.redis_ttl_sec)
                return
            except Exception as exc:  # noqa: BLE001
                logger.warning("Redis SemanticCache.set failed (%s); falling back to SQLite.", exc)

        self._init_db()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO semantic_responses (
                    cache_key, context_bucket, query, vector_json, payload_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    key,
                    bucket,
                    query,
                    json.dumps(vec),
                    json.dumps(snapshot, ensure_ascii=False),
                    now,
                ),
            )
            conn.commit()

    def get(
        self,
        query: str,
        ablation_mode: str,
        user_profile: dict[str, str] | None = None,
        chat_history: list[dict[str, str]] | None = None,
        similarity_threshold: float | None = None,
    ) -> dict[str, Any] | None:
        if not self.enabled:
            return None

        key = make_cache_key(query, ablation_mode, user_profile, chat_history)
        bucket = _make_context_bucket(ablation_mode, user_profile, chat_history)
        threshold = self.similarity_threshold if similarity_threshold is None else similarity_threshold

        if self._redis is not None:
            try:
                redis_bucket_key = f"ictu:semcache:{bucket}"
                raw_exact = self._redis.hget(redis_bucket_key, key)
                if raw_exact:
                    parsed = json.loads(raw_exact)
                    out = dict(parsed["payload"])
                    out["cache_similarity"] = 1.0
                    return out
                all_entries: dict[str, str] = self._redis.hgetall(redis_bucket_key) or {}
                if all_entries:
                    q_vec = self._embed(query)
                    redis_best_sim = -1.0
                    redis_best_payload: dict[str, Any] | None = None
                    for raw_val in all_entries.values():
                        item = json.loads(raw_val)
                        sim = _cosine_similarity(q_vec, item.get("vector") or [])
                        if sim > redis_best_sim:
                            redis_best_sim = sim
                            redis_best_payload = item.get("payload")
                    if redis_best_payload is not None and redis_best_sim >= threshold:
                        out = dict(redis_best_payload)
                        out["cache_similarity"] = round(redis_best_sim, 4)
                        return out
                return None
            except Exception as exc:  # noqa: BLE001
                logger.warning("Redis SemanticCache.get failed (%s); falling back to SQLite.", exc)

        if not self.db_path.exists():
            return None

        with sqlite3.connect(self.db_path) as conn:
            exact = conn.execute(
                "SELECT payload_json FROM semantic_responses WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if exact is not None:
                out = json.loads(exact[0])
                out["cache_similarity"] = 1.0
                return out

            candidates = conn.execute(
                "SELECT vector_json, payload_json FROM semantic_responses WHERE context_bucket = ? ORDER BY created_at DESC LIMIT 100",
                (bucket,),
            ).fetchall()

        if not candidates:
            return None

        q_vec = self._embed(query)
        best_sim = -1.0
        best_payload: str | None = None
        for vec_raw, payload_raw in candidates:
            cand_vec = json.loads(vec_raw)
            sim = _cosine_similarity(q_vec, cand_vec)
            if sim > best_sim:
                best_sim = sim
                best_payload = payload_raw

        if best_payload is not None and best_sim >= threshold:
            out = json.loads(best_payload)
            out["cache_similarity"] = round(best_sim, 4)
            return out
        return None
