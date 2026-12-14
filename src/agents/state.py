"""LangGraph AgentState & shared LLM/Telemetry helpers for ICTU Adaptive GraphRAG (Phase 3).

Follows ``.agent/rules/architecture.md`` and ``.agent/skills/langgraph-debugger/SKILL.md``:
- Full typed state for 4-node StateGraph (router, retriever, hypothesis, verifier).
- Bounded retry loop with hard cap ``max_retries = 2``.
- Per-node latency (``latency_by_node``), token accounting (``total_tokens``),
  and chronological ``trace_logs`` for Ablation Study reproducibility.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Annotated, Any, Literal, TypedDict

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

logger = logging.getLogger("agents.state")

StrategyType = Literal["DIRECT", "HYBRID_SEARCH", "GRAPH_TRAVERSAL", "DEEP_HYPOTHESIS"]
AblationMode = Literal[
    "naive_rag",
    "static_graph",
    "adaptive_only",
    "adaptive_graph_no_verify",
    "full_system",
]


def _merge_lists(left: list[Any], right: list[Any]) -> list[Any]:
    return (left or []) + (right or [])


class ClaimItem(BaseModel):
    claim_id: str = Field(description="Mã mệnh đề ngắn, VD: C1, C2")
    statement: str = Field(description="Nội dung mệnh đề cần kiểm chứng")
    cited_node_ids: list[str] = Field(default_factory=list, description="Danh sách node_id trích dẫn")
    citation_label: str = Field(default="", description="Trích dẫn dạng [Tên Văn Bản - Điều X, Khoản Y]")


class ClaimVerification(BaseModel):
    claim_id: str
    statement: str
    verdict: Literal["SUPPORTED", "CONTRADICTED", "MISSING_EVIDENCE"]
    reason: str
    supporting_node_ids: list[str] = Field(default_factory=list)


class AgentState(TypedDict, total=False):
    # User input, profile & multi-turn conversation context
    input: str
    chat_history: list[dict[str, str]]
    user_profile: dict[str, str]  # program_type, cohort, student_year
    context_filters: dict[str, str]
    rewritten_query: str

    # Adaptive routing & ablation configuration
    strategy: StrategyType
    ablation_mode: AblationMode

    # Retrieval & graph expansion outputs
    retrieved_chunks: list[dict[str, Any]]
    graph_context: list[dict[str, Any]]
    temporal_warnings: list[str]
    calculation_notes: list[str]

    # Hypothesis & counter-hypothesis outputs
    initial_hypothesis_answer: str
    hypothesis_answer: str
    claims: list[dict[str, Any]]
    unchecked_exceptions: list[str]
    counter_checks: list[str]

    # Verification & bounded retry loop (hard cap max_retries=2)
    verifications: list[dict[str, Any]]
    verification_passed: bool
    confidence_score: float
    refinement_queries: list[str]
    retry_count: int
    max_retries: int

    # Final output
    final_answer: str
    citations: list[str]

    # Telemetry for Ablation Study (mandatory per architecture.md)
    trace_logs: Annotated[list[dict[str, Any]], _merge_lists]
    total_tokens: dict[str, int]
    latency_by_node: dict[str, float]


def default_initial_state(
    user_input: str,
    chat_history: list[dict[str, str]] | None = None,
    ablation_mode: AblationMode = "full_system",
    max_retries: int = 2,
    user_profile: dict[str, str] | None = None,
) -> AgentState:
    """Create a clean initial AgentState with hard cap max_retries <= 2."""
    capped_retries = min(max(int(max_retries), 0), 2)
    return AgentState(
        input=user_input,
        chat_history=chat_history or [],
        user_profile=dict(user_profile or {}),
        context_filters={},
        rewritten_query=user_input,
        strategy="HYBRID_SEARCH",
        ablation_mode=ablation_mode,
        retrieved_chunks=[],
        graph_context=[],
        temporal_warnings=[],
        calculation_notes=[],
        initial_hypothesis_answer="",
        hypothesis_answer="",
        claims=[],
        unchecked_exceptions=[],
        counter_checks=[],
        verifications=[],
        verification_passed=False,
        confidence_score=0.0,
        refinement_queries=[],
        retry_count=0,
        max_retries=capped_retries,
        final_answer="",
        citations=[],
        trace_logs=[],
        total_tokens={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        latency_by_node={},
    )


def accumulate_tokens(
    existing: dict[str, int] | None,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
) -> dict[str, int]:
    base = dict(existing or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
    base["prompt_tokens"] = base.get("prompt_tokens", 0) + int(prompt_tokens)
    base["completion_tokens"] = base.get("completion_tokens", 0) + int(completion_tokens)
    base["total_tokens"] = base["prompt_tokens"] + base["completion_tokens"]
    return base


def accumulate_latency(
    existing: dict[str, float] | None,
    node_name: str,
    elapsed_ms: float,
) -> dict[str, float]:
    out = dict(existing or {})
    out[node_name] = round(out.get(node_name, 0.0) + elapsed_ms, 2)
    return out


RPM_BACKOFF_SCHEDULE: tuple[int, ...] = (2, 5, 15, 30)

DEFAULT_FAST_FALLBACKS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
)
DEFAULT_STRONG_FALLBACKS: tuple[str, ...] = (
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.7-flash",
)


DEPRECATED_GEMINI_MODELS: frozenset[str] = frozenset({"gemini-2.5-flash", "gemini-2.5-pro"})


def load_gemini_api_keys() -> list[str]:
    """Load deduplicated Gemini API keys from GEMINI_API_KEYS (fallback: GEMINI_API_KEY / GOOGLE_API_KEY).

    Supports comma-separated keys in any of these env vars. Never logs raw key values.
    """
    load_dotenv()
    raw_sources = [
        os.getenv("GEMINI_API_KEYS", ""),
        os.getenv("GEMINI_API_KEY", ""),
        os.getenv("GOOGLE_API_KEYS", ""),
        os.getenv("GOOGLE_API_KEY", ""),
    ]
    seen: set[str] = set()
    keys: list[str] = []
    for raw in raw_sources:
        if not raw or not raw.strip():
            continue
        for part in raw.split(","):
            cleaned = part.strip().strip('"').strip("'")
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                keys.append(cleaned)
        if keys:
            break
    return keys


class GeminiKeyPool:
    """Thread-safe multi-key rotation pool shared across LLM, Embeddings, and RAGAS Judge.

    - RPM 429 / 503: puts key on cooldown (default 60s) and rotates immediately to next healthy key.
    - RPD daily quota: marks (key_idx, model) exhausted for the session and rotates immediately;
      only when ALL keys are exhausted for a model does the caller rotate to the next model.
    - Security: NEVER logs raw API key strings (only ``key#i/N``).
    """

    def __init__(
        self,
        keys: list[str] | None = None,
        clock_fn: Any = time.monotonic,
        default_cooldown_sec: float = 60.0,
    ) -> None:
        raw_keys = keys if keys is not None else load_gemini_api_keys()
        deduped: list[str] = []
        seen: set[str] = set()
        for k in raw_keys:
            ck = k.strip()
            if ck and ck not in seen:
                seen.add(ck)
                deduped.append(ck)
        self._keys: list[str] = deduped
        self._clock = clock_fn
        self._default_cooldown = float(default_cooldown_sec)
        self._lock = threading.Lock()
        self._cursor: int = 0
        self._cooldown_until: dict[int, float] = {}
        self._daily_exhausted: set[tuple[int, str]] = set()
        self._rotation_events: int = 0

    def size(self) -> int:
        return len(self._keys)

    def label(self, key_idx: int) -> str:
        return f"key#{key_idx + 1}/{max(len(self._keys), 1)}"

    def acquire(self, model: str) -> tuple[int, str, float] | None:
        """Return ``(key_idx, api_key, wait_sec)`` for ``model``, or ``None`` if all keys are daily-exhausted."""
        with self._lock:
            n = len(self._keys)
            if n == 0:
                return None
            now = float(self._clock())
            non_exhausted = [i for i in range(n) if (i, model) not in self._daily_exhausted]
            if not non_exhausted:
                return None

            # Round-robin pick the first ready (not cooling down) key starting from _cursor
            for offset in range(n):
                idx = (self._cursor + offset) % n
                if (idx, model) in self._daily_exhausted:
                    continue
                if self._cooldown_until.get(idx, 0.0) <= now:
                    self._cursor = (idx + 1) % n
                    return idx, self._keys[idx], 0.0

            # All non-exhausted keys are temporarily in cooldown: return the soonest-available key
            best_idx = min(non_exhausted, key=lambda i: self._cooldown_until.get(i, 0.0))
            wait_sec = max(0.0, self._cooldown_until.get(best_idx, 0.0) - now)
            self._cursor = (best_idx + 1) % n
            return best_idx, self._keys[best_idx], wait_sec

    def mark_rpm_or_503(self, key_idx: int, cooldown_sec: float | None = None, reason: str = "429/503") -> None:
        cd = self._default_cooldown if cooldown_sec is None else float(cooldown_sec)
        with self._lock:
            self._cooldown_until[key_idx] = float(self._clock()) + cd
            self._rotation_events += 1
            logger.warning(
                "[GeminiKeyPool] %s hit %s -> cooldown %.0fs, rotating to next key.",
                self.label(key_idx),
                reason,
                cd,
            )

    def mark_daily_exhausted(self, key_idx: int, model: str) -> None:
        with self._lock:
            self._daily_exhausted.add((key_idx, model))
            self._rotation_events += 1
            remaining = sum(1 for i in range(len(self._keys)) if (i, model) not in self._daily_exhausted)
            logger.warning(
                "[GeminiKeyPool] %s hit daily quota for %s -> marked exhausted (%d/%d keys left for model).",
                self.label(key_idx),
                model,
                remaining,
                len(self._keys),
            )

    def stats(self) -> dict[str, Any]:
        with self._lock:
            now = float(self._clock())
            cooling = [self.label(i) for i, ts in self._cooldown_until.items() if ts > now]
            return {
                "total_keys": len(self._keys),
                "rotation_events": self._rotation_events,
                "cooling_keys": cooling,
                "daily_exhausted_pairs": len(self._daily_exhausted),
            }


_SHARED_KEY_POOL: GeminiKeyPool | None = None
_SHARED_KEY_POOL_SIG: tuple[str, ...] = ()
_SHARED_KEY_POOL_LOCK = threading.Lock()


def get_gemini_key_pool() -> GeminiKeyPool:
    """Return the process-wide GeminiKeyPool, reloading automatically if env keys change."""
    global _SHARED_KEY_POOL, _SHARED_KEY_POOL_SIG
    keys = load_gemini_api_keys()
    sig = tuple(keys)
    with _SHARED_KEY_POOL_LOCK:
        if _SHARED_KEY_POOL is None or _SHARED_KEY_POOL_SIG != sig:
            _SHARED_KEY_POOL = GeminiKeyPool(keys=keys)
            _SHARED_KEY_POOL_SIG = sig
            if keys:
                logger.info("[GeminiKeyPool] Initialized with %d unique Gemini API key(s).", len(keys))
        return _SHARED_KEY_POOL


def resolve_gemini_candidates(
    primary: str,
    defaults: tuple[str, ...],
    env_var: str = "GEMINI_FALLBACK_MODELS",
) -> list[str]:
    """Build ordered, deduplicated Gemini candidate list with optional env override."""
    env_raw = os.getenv(env_var, "").strip()
    extras = [m.strip() for m in env_raw.split(",") if m.strip()] if env_raw else list(defaults)
    ordered = [primary, *extras]
    seen: set[str] = set()
    result: list[str] = []
    for m in ordered:
        if m and m not in seen and m not in DEPRECATED_GEMINI_MODELS:
            seen.add(m)
            result.append(m)
    if not result:
        for m in defaults:
            if m and m not in seen:
                seen.add(m)
                result.append(m)
    return result


def _is_daily_quota_error(err_str: str) -> bool:
    low = err_str.lower()
    return "perday" in low or "requests per day" in low or "per_day" in low


class ResilientGeminiLLM:
    """Thin wrapper over google-genai with multi-key rotation, 60s RPM/503 cooldown & model fallback."""

    def __init__(
        self,
        tier: Literal["fast", "strong"] = "fast",
        client: Any | None = None,
        sleep_fn: Any = time.sleep,
        key_pool: GeminiKeyPool | None = None,
    ) -> None:
        load_dotenv()
        self._injected_client = client is not None
        self._clients_by_key: dict[int, Any] = {}
        self._key_pool: GeminiKeyPool | None = None

        if client is not None:
            self.client = client
        else:
            pool = key_pool or get_gemini_key_pool()
            if pool.size() == 0:
                raise RuntimeError("GEMINI_API_KEYS / GOOGLE_API_KEY is missing in .env")
            self._key_pool = pool
            first = pool.acquire("init")
            assert first is not None
            idx0, key0, _ = first
            self.client = genai.Client(api_key=key0, http_options={"timeout": 45000})
            self._clients_by_key[idx0] = self.client

        self.tier = tier
        self._sleep = sleep_fn
        if tier == "strong":
            primary = os.getenv("GEMINI_STRONG_MODEL", "gemini-3.6-flash").strip() or "gemini-3.6-flash"
            self.candidates = resolve_gemini_candidates(primary, DEFAULT_STRONG_FALLBACKS)
        else:
            primary = os.getenv("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
            self.candidates = resolve_gemini_candidates(primary, DEFAULT_FAST_FALLBACKS)
        self.active_model = self.candidates[0]
        self._exhausted: set[str] = set()

    def _get_client_for_key(self, key_idx: int, api_key: str) -> Any:
        cli = self._clients_by_key.get(key_idx)
        if cli is None:
            cli = genai.Client(api_key=api_key, http_options={"timeout": 45000})
            self._clients_by_key[key_idx] = cli
        self.client = cli
        return cli

    def _call_with_resilience(self, invoke_fn: Any) -> tuple[Any, str]:
        """Execute ``invoke_fn(model)`` with multi-key rotation (RPM/503 60s cooldown, RPD per-key) & model fallback."""
        last_err: Exception | None = None
        available = [m for m in self.candidates if m not in self._exhausted]
        if not available:
            raise RuntimeError("All Gemini models exhausted (daily quota or 404).")

        for model in available:
            if model in self._exhausted:
                continue

            if self._injected_client or self._key_pool is None:
                rpm_attempt = 0
                while True:
                    try:
                        resp = invoke_fn(model)
                        self.active_model = model
                        return resp, model
                    except Exception as exc:
                        last_err = exc
                        err_s = str(exc)
                        if "404" in err_s or "NOT_FOUND" in err_s:
                            logger.warning("Gemini model %s returned 404; marking unavailable and rotating.", model)
                            self._exhausted.add(model)
                            break
                        if "429" in err_s or "RESOURCE_EXHAUSTED" in err_s:
                            if _is_daily_quota_error(err_s):
                                logger.warning("Gemini model %s hit daily quota; rotating to next model.", model)
                                self._exhausted.add(model)
                                break
                            if rpm_attempt < len(RPM_BACKOFF_SCHEDULE):
                                wait_s = RPM_BACKOFF_SCHEDULE[rpm_attempt]
                                rpm_attempt += 1
                                self._sleep(wait_s)
                                continue
                            break
                        if "503" in err_s or "UNAVAILABLE" in err_s:
                            if rpm_attempt < len(RPM_BACKOFF_SCHEDULE):
                                wait_s = RPM_BACKOFF_SCHEDULE[rpm_attempt]
                                rpm_attempt += 1
                                self._sleep(wait_s)
                                continue
                            break
                        raise
                continue

            # Multi-key rotation path
            pool = self._key_pool
            max_key_tries = max(pool.size() * 2, 4)
            for _attempt in range(max_key_tries):
                acquired = pool.acquire(model)
                if acquired is None:
                    logger.warning("All %d key(s) exhausted daily quota for %s; rotating to next model.", pool.size(), model)
                    self._exhausted.add(model)
                    break
                key_idx, api_key, wait_sec = acquired
                if wait_sec > 0:
                    capped_wait = min(wait_sec, 62.0)
                    logger.warning(
                        "[GeminiKeyPool] All healthy keys cooling down for %s; sleeping %.1fs for %s...",
                        model,
                        capped_wait,
                        pool.label(key_idx),
                    )
                    self._sleep(capped_wait)
                self._get_client_for_key(key_idx, api_key)
                try:
                    resp = invoke_fn(model)
                    self.active_model = model
                    return resp, model
                except Exception as exc:
                    last_err = exc
                    err_s = str(exc)
                    if "404" in err_s or "NOT_FOUND" in err_s:
                        logger.warning("Gemini model %s returned 404; marking unavailable and rotating.", model)
                        self._exhausted.add(model)
                        break
                    if "429" in err_s or "RESOURCE_EXHAUSTED" in err_s:
                        if _is_daily_quota_error(err_s):
                            pool.mark_daily_exhausted(key_idx, model)
                            continue
                        pool.mark_rpm_or_503(key_idx, cooldown_sec=60.0, reason="429 RPM")
                        continue
                    if "503" in err_s or "UNAVAILABLE" in err_s:
                        pool.mark_rpm_or_503(key_idx, cooldown_sec=60.0, reason="503 UNAVAILABLE")
                        continue
                    raise

        raise RuntimeError(f"All Gemini models failed: {last_err}")

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> tuple[str, dict[str, int], str]:
        """Generate plain text; returns (text, token_dict, model_used)."""
        resp, model = self._call_with_resilience(
            lambda m: self.client.models.generate_content(
                model=m,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                ),
            )
        )
        usage = getattr(resp, "usage_metadata", None)
        tokens = {
            "prompt_tokens": int(getattr(usage, "prompt_token_count", 0) or 0),
            "completion_tokens": int(getattr(usage, "candidates_token_count", 0) or 0),
        }
        return (resp.text or "").strip(), tokens, model

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[BaseModel],
        temperature: float = 0.0,
    ) -> tuple[BaseModel, dict[str, int], str]:
        """Generate Pydantic Structured Output; returns (parsed_obj, token_dict, model_used)."""
        resp, model = self._call_with_resilience(
            lambda m: self.client.models.generate_content(
                model=m,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                    response_mime_type="application/json",
                    response_schema=schema,
                ),
            )
        )
        usage = getattr(resp, "usage_metadata", None)
        tokens = {
            "prompt_tokens": int(getattr(usage, "prompt_token_count", 0) or 0),
            "completion_tokens": int(getattr(usage, "candidates_token_count", 0) or 0),
        }
        if resp.parsed is not None and isinstance(resp.parsed, schema):
            return resp.parsed, tokens, model
        return schema.model_validate_json((resp.text or "{}").strip()), tokens, model
