"""LLMOps OpenTelemetry-Compatible Span Logger & Campus Analytics Aggregator (Axis 4).

- Records each chat request as an OpenTelemetry-compatible JSONL span in
  ``results/telemetry_spans.jsonl`` (``trace_id``, ``span_id``, ``latency_by_node``,
  ``total_tokens``, ``strategy``, ``confidence_score``, ``citation_grounding_rate``,
  ``fallback_triggered``, ``topic_cluster``).
- ``CampusAnalyticsAggregator`` computes executive analytics for ICTU leadership:
  top student question topics, ``HONEST_FALLBACK`` rate, ``citation_drift_alert``,
  P50/P95 latency, and average tokens (exposed via ``GET /api/analytics``).
"""

from __future__ import annotations

import json
import unicodedata
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.evaluation.run_ablation import compute_citation_grounding_rate

DEFAULT_SPANS_PATH = Path("results/telemetry_spans.jsonl")

_TOPIC_CLUSTERS: list[tuple[str, tuple[str, ...]]] = [
    ("hoc_bong", ("học bổng", "hbkkht", "hb kkht")),
    ("canh_bao_thoi_hoc", ("cảnh báo", "buộc thôi học", "xử lý học vụ", "trượt", "điểm f")),
    ("diem_ren_luyen", ("điểm rèn luyện", "đrl", "rèn luyện")),
    ("hoc_phi", ("học phí", "miễn giảm", "lệ phí")),
    ("tot_nghiep_van_bang", ("tốt nghiệp", "văn bằng", "bằng đại học", "chứng chỉ")),
    ("dang_ky_tin_chi", ("tín chỉ", "đăng ký học phần", "rút học phần", "thang điểm", "gpa", "cpa")),
]


def classify_topic_cluster(query: str) -> str:
    q_low = unicodedata.normalize("NFC", query or "").lower()
    for cluster, kws in _TOPIC_CLUSTERS:
        if any(k in q_low for k in kws):
            return cluster
    return "quy_che_chung"


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 2)
    idx = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return round(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]), 2)


def record_telemetry_span(
    state: dict[str, Any],
    query: str,
    spans_path: Path = DEFAULT_SPANS_PATH,
    session_id: str = "default",
) -> dict[str, Any]:
    """Append an OpenTelemetry-compatible JSONL span for one completed GraphRAG request."""
    latency_map = dict(state.get("latency_by_node") or {})
    total_latency_ms = round(sum(float(v) for v in latency_map.values()), 2)
    tokens_map = dict(state.get("total_tokens") or {})
    total_tokens = int(tokens_map.get("total_tokens", 0) or 0)
    trace_logs = list(state.get("trace_logs") or [])

    ver_logs = [t for t in trace_logs if t.get("step") == "verifier"]
    router_logs = [t for t in trace_logs if t.get("step") == "router"]
    fallback_triggered = any(t.get("decision") == "HONEST_FALLBACK" for t in ver_logs) or (
        "chưa tìm thấy đủ căn cứ" in str(state.get("final_answer") or "").lower()
    )
    router_source = str(router_logs[-1].get("router_source", "unknown")) if router_logs else "unknown"

    contexts = [str(c.get("content", "")) for c in (state.get("retrieved_chunks") or [])]
    cite_rate = compute_citation_grounding_rate(
        [{"answer": str(state.get("final_answer") or ""), "contexts": contexts}]
    )

    span = {
        "trace_id": uuid.uuid4().hex,
        "span_id": uuid.uuid4().hex[:16],
        "timestamp": datetime.now(UTC).isoformat(),
        "session_id": session_id,
        "query": query,
        "ablation_mode": str(state.get("ablation_mode", "full_system")),
        "strategy": str(state.get("strategy", "HYBRID_SEARCH")),
        "router_source": router_source,
        "latency_by_node": latency_map,
        "total_latency_ms": total_latency_ms,
        "total_tokens": total_tokens,
        "confidence_score": round(float(state.get("confidence_score", 0.0)), 4),
        "citation_grounding_rate": cite_rate,
        "fallback_triggered": fallback_triggered,
        "topic_cluster": classify_topic_cluster(query),
    }

    spans_path.parent.mkdir(parents=True, exist_ok=True)
    with spans_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(span, ensure_ascii=False) + "\n")
    return span


class CampusAnalyticsAggregator:
    """Aggregates OpenTelemetry JSONL spans into Campus Executive Analytics."""

    def __init__(self, spans_path: Path = DEFAULT_SPANS_PATH) -> None:
        self.spans_path = spans_path

    def load_spans(self) -> list[dict[str, Any]]:
        if not self.spans_path.exists():
            return []
        return [
            json.loads(line)
            for line in self.spans_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def summarize(
        self,
        drift_citation_threshold: float = 0.70,
        drift_fallback_threshold: float = 0.25,
    ) -> dict[str, Any]:
        spans = self.load_spans()
        n = len(spans)
        if n == 0:
            return {
                "total_requests": 0,
                "topic_distribution": {},
                "strategy_distribution": {},
                "honest_fallback_rate": 0.0,
                "avg_confidence_score": 0.0,
                "avg_citation_grounding_rate": 0.0,
                "citation_drift_alert": False,
                "latency_ms_p50": 0.0,
                "latency_ms_p95": 0.0,
                "avg_tokens": 0.0,
            }

        topics = Counter(str(s.get("topic_cluster", "quy_che_chung")) for s in spans)
        strategies = Counter(str(s.get("strategy", "HYBRID_SEARCH")) for s in spans)
        fallbacks = sum(1 for s in spans if s.get("fallback_triggered"))
        fallback_rate = round(fallbacks / n, 4)
        avg_conf = round(sum(float(s.get("confidence_score", 0.0)) for s in spans) / n, 4)
        avg_cite = round(sum(float(s.get("citation_grounding_rate", 0.0)) for s in spans) / n, 4)
        latencies = sorted(float(s.get("total_latency_ms", 0.0)) for s in spans)
        avg_tok = round(sum(float(s.get("total_tokens", 0.0)) for s in spans) / n, 1)

        drift_alert = n >= 3 and (avg_cite < drift_citation_threshold or fallback_rate > drift_fallback_threshold)

        return {
            "total_requests": n,
            "topic_distribution": dict(topics.most_common()),
            "strategy_distribution": dict(strategies.most_common()),
            "honest_fallback_rate": fallback_rate,
            "avg_confidence_score": avg_conf,
            "avg_citation_grounding_rate": avg_cite,
            "citation_drift_alert": drift_alert,
            "latency_ms_p50": _percentile(latencies, 50.0),
            "latency_ms_p95": _percentile(latencies, 95.0),
            "avg_tokens": avg_tok,
        }
