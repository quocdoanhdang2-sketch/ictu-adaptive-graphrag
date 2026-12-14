"""Ablation Study Benchmark Runner using RAGAS + OpenAI Judge + Wilcoxon & Error Analysis.

Compares all 5 ablation modes on the ICTU QA dataset:
1. ``naive_rag``
2. ``static_graph``
3. ``adaptive_only``
4. ``adaptive_graph_no_verify``
5. ``full_system``

Metrics computed:
- RAGAS (OpenAI LLM-as-a-Judge via ``OPENAI_JUDGE_MODEL``):
  ``faithfulness``, ``answer_correctness``, ``context_precision``, ``context_recall``
- System & Multi-Agent Telemetry:
  ``avg_latency_sec``, ``avg_tokens``, ``router_accuracy``, ``self_correction_rate``
- Statistical Significance:
  Wilcoxon signed-rank test (``scipy.stats.wilcoxon``) comparing ``full_system``
  against ``naive_rag`` and ``static_graph`` -> ``results/wilcoxon_tests.json``
- Qualitative Diagnostics:
  Top 10 lowest-scoring questions -> ``results/error_analysis.md``
- Publication Exports:
  ``results/ablation_results.csv`` & ``results/ablation_table.tex``
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import logging
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from datasets import Dataset
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from scipy.stats import wilcoxon

from src.agents.state import AblationMode, _is_daily_quota_error, get_gemini_key_pool
from src.agents.workflow import run_query
from src.graph.neo4j_client import Neo4jClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("run_ablation")

ABLATION_MODES: list[AblationMode] = [
    "naive_rag",
    "static_graph",
    "adaptive_only",
    "adaptive_graph_no_verify",
    "full_system",
]

MODE_DISPLAY_NAMES: dict[str, str] = {
    "naive_rag": "Naive RAG (Vector Only)",
    "static_graph": "Static GraphRAG",
    "adaptive_only": "Adaptive RAG (No Graph)",
    "adaptive_graph_no_verify": "Adaptive GraphRAG (No Verifier)",
    "full_system": "Full Multi-Agent GraphRAG (Ours)",
}

STRATEGY_LABELS: list[str] = [
    "DIRECT",
    "HYBRID_SEARCH",
    "GRAPH_TRAVERSAL",
    "DEEP_HYPOTHESIS",
]

CATEGORY_ORDER: list[str] = [
    "simple_lookup",
    "cross_reference",
    "multi_condition_calc",
    "exception_temporal",
    "multi_turn_context",
]


def load_eval_dataset(path: Path, limit: int = 0) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit > 0 else rows


def load_checkpoint(ckpt_path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["id"]] = rec
    return done


def append_checkpoint(ckpt_path: Path, record: dict[str, Any]) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    with ckpt_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_checkpoint_all(ckpt_path: Path, records: list[dict[str, Any]]) -> None:
    """Overwrite a mode checkpoint JSONL file with all records (including RAGAS scores)."""
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(rec, ensure_ascii=False) for rec in records]
    content = "\n".join(lines) + ("\n" if lines else "")
    ckpt_path.write_text(content, encoding="utf-8")


CIRCUIT_BREAKER_THRESHOLD = 3
CIRCUIT_BREAKER_MESSAGE = (
    "[CIRCUIT BREAKER ACTIVATED] Đã phát hiện 3 câu liên tiếp hết hạn mức/0 tokens. "
    "Dừng tiến trình an toàn để bảo vệ checkpoint."
)


def _is_quota_or_fallback_record(rec: dict[str, Any]) -> tuple[bool, str]:
    """Detect quota-exhausted (429 / RESOURCE_EXHAUSTED) or 0-token extractive fallback records."""
    if int(rec.get("total_tokens", 0)) == 0:
        return True, "zero_tokens"
    ans = str(rec.get("answer", ""))
    low = ans.lower()
    if "căn cứ trích xuất trực tiếp từ quy chế ictu" in low:
        return True, "extractive_fallback"
    if "429" in ans or "resource_exhausted" in low:
        return True, "quota_text"
    return False, ""


RAGAS_METRICS: tuple[str, ...] = (
    "faithfulness",
    "answer_correctness",
    "context_precision",
    "context_recall",
)
JudgeProvider = Literal["gemini", "openai", "both"]
JUDGE_PROVIDERS: tuple[str, ...] = ("gemini", "openai", "both")
RAGAS_VALID_STATUSES: tuple[str, ...] = ("scored", "not_applicable_direct", "judge_error")


def _is_finite_number(val: Any) -> bool:
    """Return True if ``val`` is a finite numeric value (rejects None, bool, NaN, Inf)."""
    if val is None or isinstance(val, bool):
        return False
    try:
        f = float(val)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f)


def _is_direct_without_context(rec: dict[str, Any]) -> bool:
    """Return True when a record used DIRECT strategy with empty retrieved contexts."""
    strat = str(rec.get("strategy", "")).strip().upper()
    ctxs = rec.get("contexts")
    if ctxs is None:
        ctxs = rec.get("retrieved_chunks")
    return strat == "DIRECT" and not bool(ctxs)


def classify_ragas_status(rec: dict[str, Any]) -> str:
    """Classify a checkpoint record's RAGAS status explicitly."""
    status = rec.get("ragas_status")
    if status in RAGAS_VALID_STATUSES:
        return str(status)
    if _is_direct_without_context(rec):
        return "not_applicable_direct"
    if rec.get("ragas_scored") is True:
        return "scored"
    if any(_is_finite_number(rec.get(k)) and float(rec.get(k, 0.0)) > 0.0 for k in RAGAS_METRICS):
        return "scored"
    if any(k in rec for k in RAGAS_METRICS):
        return "judge_error"
    return "pending"


def _is_ragas_scored(rec: dict[str, Any]) -> bool:
    """Return True if a checkpoint record is finalized for RAGAS (scored or not_applicable_direct).

    Genuine ``judge_error`` records always return False so resume retries them.
    """
    status = rec.get("ragas_status")
    if status == "judge_error":
        return False
    if status in ("scored", "not_applicable_direct"):
        return True
    if _is_direct_without_context(rec):
        return True
    if rec.get("ragas_scored") is True:
        return True
    return any(_is_finite_number(rec.get(k)) and float(rec.get(k, 0.0)) > 0.0 for k in RAGAS_METRICS)


def _is_ragas_metric_record(rec: dict[str, Any]) -> bool:
    """Return True if a record has evaluable RAGAS scores (excludes not_applicable_direct)."""
    if not _is_ragas_scored(rec):
        return False
    return rec.get("ragas_status") != "not_applicable_direct" and not _is_direct_without_context(rec)


def apply_ragas_scores_to_record(rec: dict[str, Any], sc: dict[str, Any]) -> dict[str, Any]:
    """Persist RAGAS scores and explicit ``ragas_status`` / ``ragas_scored`` onto a record."""
    if _is_direct_without_context(rec):
        for k in RAGAS_METRICS:
            rec[k] = 0.0
        rec["ragas_status"] = "not_applicable_direct"
        rec["ragas_scored"] = True
        rec.pop("ragas_error", None)
        return rec

    explicit_status = sc.get("ragas_status")
    has_invalid = any(not _is_finite_number(sc.get(k)) for k in RAGAS_METRICS)

    for k in RAGAS_METRICS:
        raw_v = sc.get(k)
        rec[k] = round(float(raw_v), 4) if _is_finite_number(raw_v) and raw_v is not None else 0.0

    for extra_key in ("gemini_ragas", "openai_ragas", "judge_provider", "ragas_error", "judge_partial_error"):
        if extra_key in sc:
            rec[extra_key] = sc[extra_key]

    if explicit_status == "judge_error" or has_invalid:
        rec["ragas_status"] = "judge_error"
        rec["ragas_scored"] = False
    else:
        rec["ragas_status"] = "scored"
        rec["ragas_scored"] = True
        rec.pop("ragas_error", None)
    return rec


def compute_router_accuracy(records: list[dict[str, Any]]) -> float | None:
    """Compute fraction of labeled items whose predicted strategy matches expected_strategy."""
    labeled = [r for r in records if r.get("expected_strategy")]
    if not labeled:
        return None
    correct = sum(1 for r in labeled if str(r.get("strategy", "")).upper() == str(r["expected_strategy"]).upper())
    return round(correct / len(labeled), 4)


def compute_ablation_by_category(records_by_mode: dict[str, list[dict[str, Any]]]) -> pd.DataFrame:
    """Aggregate RAGAS and telemetry metrics by ``(mode, category)`` across all 5 groups."""
    rows: list[dict[str, Any]] = []
    for mode, recs in records_by_mode.items():
        if not recs:
            continue
        by_cat: dict[str, list[dict[str, Any]]] = {}
        for r in recs:
            cat = str(r.get("category", "unknown"))
            by_cat.setdefault(cat, []).append(r)

        ordered_cats = [c for c in CATEGORY_ORDER if c in by_cat] + [
            c for c in sorted(by_cat) if c not in CATEGORY_ORDER
        ]
        for cat in ordered_cats:
            items = by_cat[cat]
            n = len(items)
            scored_items = [i for i in items if _is_ragas_metric_record(i)]
            n_sc = max(len(scored_items), 1)
            rows.append(
                {
                    "mode": mode,
                    "category": cat,
                    "faithfulness": round(sum(float(i.get("faithfulness", 0.0)) for i in scored_items) / n_sc, 4)
                    if scored_items
                    else 0.0,
                    "answer_correctness": round(
                        sum(float(i.get("answer_correctness", 0.0)) for i in scored_items) / n_sc, 4
                    )
                    if scored_items
                    else 0.0,
                    "context_precision": round(
                        sum(float(i.get("context_precision", 0.0)) for i in scored_items) / n_sc, 4
                    )
                    if scored_items
                    else 0.0,
                    "context_recall": round(sum(float(i.get("context_recall", 0.0)) for i in scored_items) / n_sc, 4)
                    if scored_items
                    else 0.0,
                    "avg_latency_sec": round(sum(float(i.get("latency_sec", 0.0)) for i in items) / n, 3),
                    "avg_tokens": round(sum(float(i.get("total_tokens", 0.0)) for i in items) / n, 1),
                    "num_samples": n,
                }
            )
    return pd.DataFrame(rows)


def compute_router_confusion_matrix(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Adaptive Router confusion matrix (expected vs predicted) and per-class/macro F1."""
    labeled = [r for r in records if r.get("expected_strategy") and r.get("strategy")]
    labels = list(STRATEGY_LABELS)
    idx_map = {lbl: i for i, lbl in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]

    for r in labeled:
        exp = str(r["expected_strategy"]).upper()
        pred = str(r["strategy"]).upper()
        if exp in idx_map and pred in idx_map:
            matrix[idx_map[exp]][idx_map[pred]] += 1

    per_class: dict[str, dict[str, float | int]] = {}
    f1_active: list[float] = []
    weighted_sum = 0.0
    total_support = 0
    total_correct = 0

    for i, lbl in enumerate(labels):
        tp = matrix[i][i]
        fp = sum(matrix[row][i] for row in range(len(labels)) if row != i)
        fn = sum(matrix[i][col] for col in range(len(labels)) if col != i)
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        if support > 0:
            f1_active.append(f1)
            weighted_sum += f1 * support
            total_support += support
        total_correct += tp

    accuracy = round(total_correct / total_support, 4) if total_support > 0 else 0.0
    macro_f1 = round(sum(f1_active) / len(f1_active), 4) if f1_active else 0.0
    weighted_f1 = round(weighted_sum / total_support, 4) if total_support > 0 else 0.0

    return {
        "labels": labels,
        "matrix": matrix,
        "per_class": per_class,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "total_labeled": total_support,
    }


def compute_self_correction_rate(
    full_records: list[dict[str, Any]],
    no_verify_map: dict[str, dict[str, Any]] | None = None,
) -> float:
    """Compute ratio of questions that triggered retry and improved faithfulness/correctness."""
    if not full_records:
        return 0.0
    improved = 0
    for rec in full_records:
        if int(rec.get("retry_count", 0)) <= 0:
            continue
        if no_verify_map and rec["id"] in no_verify_map:
            base = no_verify_map[rec["id"]]
            f_gain = float(rec.get("faithfulness", 0.0)) > float(base.get("faithfulness", 0.0))
            c_gain = float(rec.get("answer_correctness", 0.0)) > float(base.get("answer_correctness", 0.0))
            if f_gain or c_gain:
                improved += 1
        elif rec.get("conclusion_revised") and rec.get("verification_passed"):
            improved += 1
    return round(improved / len(full_records), 4)


def run_wilcoxon_comparison(
    scores_a: list[float],
    scores_b: list[float],
) -> dict[str, float | bool | str | None]:
    """Run paired Wilcoxon signed-rank test comparing ``scores_a`` (ours) vs ``scores_b`` (baseline)."""
    if len(scores_a) != len(scores_b) or len(scores_a) < 2:
        return {"statistic": None, "p_value": None, "significant_0_05": False, "note": "insufficient_samples"}

    diffs = [a - b for a, b in zip(scores_a, scores_b, strict=True)]
    if all(abs(d) < 1e-12 for d in diffs):
        return {"statistic": 0.0, "p_value": 1.0, "significant_0_05": False, "note": "identical_distributions"}

    stat, p_val = wilcoxon(scores_a, scores_b, zero_method="wilcox", alternative="two-sided")
    return {
        "statistic": round(float(stat), 4),
        "p_value": round(float(p_val), 6),
        "significant_0_05": bool(float(p_val) < 0.05),
        "mean_diff": round(sum(diffs) / len(diffs), 4),
    }


def export_error_analysis(
    full_records: list[dict[str, Any]],
    out_path: Path,
    top_n: int = 10,
) -> Path:
    """Export Top-N lowest-scoring questions from ``full_system`` to ``results/error_analysis.md``."""
    ranked = sorted(
        full_records,
        key=lambda r: (float(r.get("answer_correctness", 0.0)) + float(r.get("faithfulness", 0.0))) / 2.0,
    )[:top_n]

    lines = [
        "# Phân Tích Lỗi (Error Analysis — Top 10 Câu Điểm Thấp Nhất)",
        "",
        "Danh sách các câu hỏi đạt điểm trung bình (`answer_correctness`, `faithfulness`) thấp nhất trên cấu hình `full_system` để phục vụ phân tích nguyên nhân trong báo cáo nghiên cứu.",
        "",
        "| # | ID | Nhóm | Strategy | Retry | Conf. | Faith. | Correct. | Nguyên nhân gợi ý |",
        "|---:|---|---|---|---:|---:|---:|---:|---|",
    ]

    details: list[str] = ["", "---", "", "## Chi tiết từng trường hợp", ""]
    for idx, r in enumerate(ranked, start=1):
        faith = float(r.get("faithfulness", 0.0))
        corr = float(r.get("answer_correctness", 0.0))
        conf = float(r.get("confidence_score", 0.0))
        ctx_cnt = len(r.get("contexts") or [])
        exp_strat = r.get("expected_strategy")

        causes: list[str] = []
        if ctx_cnt == 0:
            causes.append("Truy xuất rỗng (chưa nạp văn bản nguồn)")
        if exp_strat and str(r.get("strategy")) != str(exp_strat):
            causes.append(f"Lệch Router ({r.get('strategy')} vs {exp_strat})")
        if int(r.get("retry_count", 0)) >= 2 and not r.get("verification_passed"):
            causes.append("Chạm trần max_retries=2 (Honest Fallback)")
        if faith < 0.6:
            causes.append("Faithfulness thấp (suy luận vượt ngữ cảnh)")
        if corr < 0.6 and not causes:
            causes.append("Thiếu ý hoặc khác cấu trúc so với Ground Truth")
        cause_str = "; ".join(causes) or "Cần rà soát thủ công"

        lines.append(
            f"| {idx} | `{r['id']}` | `{r.get('category', '')}` | `{r.get('strategy', '')}` | "
            f"{r.get('retry_count', 0)} | {conf:.2f} | {faith:.3f} | {corr:.3f} | {cause_str} |"
        )
        details.extend(
            [
                f"### {idx}. `{r['id']}` (`{r.get('category', '')}`)",
                f"- **Câu hỏi:** {r.get('question', '')}",
                f"- **Ground Truth:** {str(r.get('ground_truth', ''))[:400]}",
                f"- **System Answer:** {str(r.get('answer', ''))[:400]}",
                f"- **Chẩn đoán:** {cause_str}",
                "",
            ]
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines + details), encoding="utf-8")
    return out_path


_CITATION_BRACKET_RE = re.compile(r"\[[^\]]{3,160}\]")
_ARTICLE_NUM_RE = re.compile(r"điều\s+(\d+[a-z]?)", re.IGNORECASE | re.UNICODE)


def format_ragas_question(record: dict[str, Any]) -> str:
    """Prepend compact user_profile & chat_history context to question for fair RAGAS judging."""
    base_q = str(record.get("question", "")).strip()
    profile = record.get("user_profile") or {}
    history = record.get("chat_history") or []
    prefix_parts: list[str] = []
    if profile:
        prof_items = ", ".join(f"{k}={v}" for k, v in profile.items() if v)
        if prof_items:
            prefix_parts.append(f"Hồ sơ người dùng: {prof_items}")
    if history:
        recent = [f"{m.get('role', 'user')}: {str(m.get('content', ''))[:120]}" for m in history[-4:]]
        if recent:
            prefix_parts.append("Lịch sử hội thoại: " + " | ".join(recent))
    if not prefix_parts:
        return base_q
    return f"[Ngữ cảnh: {'; '.join(prefix_parts)}] {base_q}"


def compute_citation_grounding_rate(records: list[dict[str, Any]]) -> float:
    """Deterministic ratio of bracketed citations grounded in retrieved contexts."""
    total_cites = 0
    grounded_cites = 0
    for rec in records:
        ans = str(rec.get("answer", ""))
        ctx_blob = " ".join(str(c) for c in (rec.get("contexts") or [])).lower()
        cites = _CITATION_BRACKET_RE.findall(ans)
        for cite in cites:
            total_cites += 1
            arts = _ARTICLE_NUM_RE.findall(cite)
            if arts:
                if any(f"điều {a.lower()}" in ctx_blob for a in arts):
                    grounded_cites += 1
            else:
                inner = cite.strip("[] ").lower()
                tokens = [t for t in re.split(r"[\s,\-–:/]+", inner) if len(t) >= 3]
                if tokens and sum(1 for t in tokens if t in ctx_blob) / len(tokens) >= 0.4:
                    grounded_cites += 1
    return round(grounded_cites / total_cites, 4) if total_cites > 0 else 0.0


def bootstrap_ci_95(
    scores: list[float],
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute non-parametric 95% bootstrap confidence interval for a metric list."""
    if not scores:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    n = len(scores)
    mean_val = sum(scores) / n
    if n == 1:
        return {"mean": round(mean_val, 4), "ci_low": round(mean_val, 4), "ci_high": round(mean_val, 4)}
    rng = random.Random(seed)
    boot_means = sorted(sum(rng.choices(scores, k=n)) / n for _ in range(n_resamples))
    low_idx = max(0, int(0.025 * n_resamples))
    high_idx = min(n_resamples - 1, int(0.975 * n_resamples))
    return {
        "mean": round(mean_val, 4),
        "ci_low": round(boot_means[low_idx], 4),
        "ci_high": round(boot_means[high_idx], 4),
    }


GEMINI_JUDGE_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.1-flash-lite",
    "gemini-3.7-flash",
)
RAGAS_BATCH_SIZE = 3
_EXHAUSTED_JUDGE_MODELS: set[str] = set()


def _resolve_gemini_judge_candidates() -> list[str]:
    primary = os.getenv("GEMINI_JUDGE_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    candidates: list[str] = []
    for model_name in (primary, *GEMINI_JUDGE_FALLBACK_MODELS):
        if model_name in {"gemini-2.5-flash", "gemini-2.5-pro"}:
            continue
        if model_name not in candidates and model_name not in _EXHAUSTED_JUDGE_MODELS:
            candidates.append(model_name)
    return candidates


def build_judge_components(
    provider: str,
    model_name: str | None = None,
    api_key_override: str | None = None,
) -> tuple[Any, Any, str]:
    """Build ``(judge_llm, judge_embeddings, resolved_model_name)`` for ``gemini`` or ``openai``."""
    norm = provider.strip().lower()
    if norm not in ("gemini", "openai"):
        raise ValueError(f"Unsupported judge provider {provider!r}; expected 'gemini' or 'openai'.")

    load_dotenv()
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    if norm == "gemini":
        google_key = (api_key_override or "").strip()
        if not google_key:
            pool = get_gemini_key_pool()
            if pool.size() > 0:
                acq = pool.acquire(model_name or "gemini-3.5-flash-lite")
                if acq is not None:
                    google_key = acq[1]
        if not google_key:
            raise RuntimeError("GEMINI_API_KEYS / GOOGLE_API_KEY is required for Google Gemini RAGAS Judge evaluation.")
        resolved_model = (
            model_name or os.getenv("GEMINI_JUDGE_MODEL") or "gemini-3.5-flash-lite"
        ).strip() or "gemini-3.5-flash-lite"
        embedding_model = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001").strip() or "models/gemini-embedding-001"
        if not embedding_model.startswith("models/"):
            embedding_model = f"models/{embedding_model}"
        judge_llm = LangchainLLMWrapper(
            ChatGoogleGenerativeAI(
                model=resolved_model,
                temperature=0.0,
                google_api_key=google_key,  # type: ignore[arg-type]
                max_retries=2,
            )
        )
        judge_emb = LangchainEmbeddingsWrapper(
            GoogleGenerativeAIEmbeddings(model=embedding_model, google_api_key=google_key)  # type: ignore[call-arg]
        )
        return judge_llm, judge_emb, resolved_model

    # OpenAI Judge
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not openai_key:
        raise RuntimeError("OPENAI_API_KEY is required for OpenAI RAGAS Judge evaluation.")
    try:
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    except ImportError as exc:
        raise RuntimeError(
            "langchain-openai is required for OpenAI RAGAS Judge. Install it with `pip install langchain-openai`."
        ) from exc

    resolved_model = (model_name or os.getenv("OPENAI_JUDGE_MODEL") or "gpt-4o-mini").strip() or "gpt-4o-mini"
    emb_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small").strip() or "text-embedding-3-small"
    judge_llm = LangchainLLMWrapper(
        ChatOpenAI(
            model=resolved_model,
            temperature=0.0,
            api_key=openai_key,  # type: ignore[arg-type]
            max_retries=2,
        )
    )
    judge_emb = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(model=emb_model, api_key=openai_key)  # type: ignore[arg-type]
    )
    return judge_llm, judge_emb, resolved_model


def _parse_ragas_dataframe(
    df: pd.DataFrame,
    records: list[dict[str, Any]],
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Parse raw RAGAS DataFrame without masking NaN values as valid 0.0 scores."""
    per_sample: list[dict[str, Any]] = []
    for rec, (_, row) in zip(records, df.iterrows(), strict=True):
        if _is_direct_without_context(rec):
            per_sample.append(
                {
                    "faithfulness": 0.0,
                    "answer_correctness": 0.0,
                    "context_precision": 0.0,
                    "context_recall": 0.0,
                    "ragas_status": "not_applicable_direct",
                    "ragas_scored": True,
                }
            )
            continue

        raw_vals = {k: row.get(k) for k in RAGAS_METRICS}
        has_nan = any(not _is_finite_number(v) for v in raw_vals.values())
        entry: dict[str, Any] = {
            k: round(float(raw_vals[k]), 4) if _is_finite_number(raw_vals[k]) else 0.0
            for k in RAGAS_METRICS
        }
        if has_nan:
            entry["ragas_status"] = "judge_error"
            entry["ragas_scored"] = False
            entry["ragas_error"] = "RAGAS returned NaN for one or more metrics."
        else:
            entry["ragas_status"] = "scored"
            entry["ragas_scored"] = True
        per_sample.append(entry)

    scored_rows = [s for s in per_sample if s["ragas_status"] == "scored"]
    if scored_rows:
        n_sc = len(scored_rows)
        means = {k: round(sum(float(s[k]) for s in scored_rows) / n_sc, 4) for k in RAGAS_METRICS}
    else:
        means = {k: 0.0 for k in RAGAS_METRICS}
    return means, per_sample


def _build_ragas_dataset(records: list[dict[str, Any]]) -> Dataset:
    return Dataset.from_dict(
        {
            "question": [format_ragas_question(r) for r in records],
            "answer": [r["answer"] for r in records],
            "contexts": [r["contexts"] or ["(empty)"] for r in records],
            "ground_truth": [r["ground_truth"] for r in records],
        }
    )


def _evaluate_with_gemini_judge(records: list[dict[str, Any]]) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Run RAGAS evaluation using Google Gemini as LLM-as-a-Judge with Multi-KeyPool + model fallback."""
    from ragas import RunConfig
    from ragas import evaluate as ragas_evaluate
    from ragas.metrics import (
        answer_correctness,
        context_precision,
        context_recall,
        faithfulness,
    )

    dataset = _build_ragas_dataset(records)
    candidates = _resolve_gemini_judge_candidates()
    if not candidates:
        raise RuntimeError("ALL_GEMINI_JUDGE_MODELS_EXHAUSTED: 429 RESOURCE_EXHAUSTED across all Gemini models.")

    pool = get_gemini_key_pool()
    if pool.size() == 0:
        raise RuntimeError("GEMINI_API_KEYS / GOOGLE_API_KEY is required for Google Gemini RAGAS Judge evaluation.")

    run_cfg = RunConfig(max_workers=2, max_retries=3, timeout=120)
    last_err: Exception | None = None

    for cand_model in candidates:
        max_key_tries = max(pool.size(), 1)
        for _key_try in range(max_key_tries):
            acq = pool.acquire(cand_model)
            if acq is None:
                logger.warning(
                    "[RAGAS-Gemini] All %d key(s) daily-exhausted for judge=%s; rotating to next model.",
                    pool.size(),
                    cand_model,
                )
                _EXHAUSTED_JUDGE_MODELS.add(cand_model)
                break
            key_idx, api_key, wait_sec = acq
            if wait_sec > 0:
                capped = min(wait_sec, 62.0)
                logger.warning(
                    "[RAGAS-Gemini] Waiting %.1fs for %s cooldown before scoring with judge=%s...",
                    capped,
                    pool.label(key_idx),
                    cand_model,
                )
                time.sleep(capped)

            logger.info(
                "[RAGAS-Gemini] Scoring %d record(s) with judge=%s (%s)",
                len(records),
                cand_model,
                pool.label(key_idx),
            )
            try:
                judge_llm, judge_emb, _ = build_judge_components(
                    "gemini",
                    model_name=cand_model,
                    api_key_override=api_key,
                )
                result: Any = ragas_evaluate(
                    dataset=dataset,
                    metrics=[faithfulness, answer_correctness, context_precision, context_recall],
                    llm=judge_llm,
                    embeddings=judge_emb,
                    run_config=run_cfg,
                    raise_exceptions=False,
                )
                df = result.to_pandas()
                means, per_sample = _parse_ragas_dataframe(df, records)

                evaluable = [s for s in per_sample if s["ragas_status"] != "not_applicable_direct"]
                if evaluable and all(s["ragas_status"] == "judge_error" for s in evaluable):
                    logger.warning(
                        "[RAGAS-Gemini] %s on %s returned NaN/judge_error for all %d evaluable items — rotating key.",
                        pool.label(key_idx),
                        cand_model,
                        len(evaluable),
                    )
                    pool.mark_rpm_or_503(key_idx, cooldown_sec=60.0, reason="ragas all-NaN batch")
                    continue

                for entry in per_sample:
                    entry["judge_provider"] = "gemini"
                return means, per_sample
            except Exception as exc:
                last_err = exc
                err_s = str(exc)
                err_msg = err_s.upper()
                if "404" in err_msg or "NOT_FOUND" in err_msg:
                    logger.warning("[RAGAS-Gemini] Model %s returned 404; marking unavailable.", cand_model)
                    _EXHAUSTED_JUDGE_MODELS.add(cand_model)
                    break
                if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
                    if _is_daily_quota_error(err_s):
                        pool.mark_daily_exhausted(key_idx, cand_model)
                    else:
                        pool.mark_rpm_or_503(key_idx, cooldown_sec=60.0, reason="ragas 429 RPM")
                    continue
                if "503" in err_msg or "UNAVAILABLE" in err_msg:
                    pool.mark_rpm_or_503(key_idx, cooldown_sec=60.0, reason="ragas 503")
                    continue
                raise

    raise RuntimeError(
        f"ALL_GEMINI_JUDGE_MODELS_EXHAUSTED: 429 RESOURCE_EXHAUSTED across all Gemini keys/models (last_err={last_err})."
    )


def _evaluate_with_openai_judge(records: list[dict[str, Any]]) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Run RAGAS evaluation using OpenAI (``ChatOpenAI`` + ``OpenAIEmbeddings``) as Judge."""
    from ragas import RunConfig
    from ragas import evaluate as ragas_evaluate
    from ragas.metrics import (
        answer_correctness,
        context_precision,
        context_recall,
        faithfulness,
    )

    dataset = _build_ragas_dataset(records)
    judge_llm, judge_emb, resolved_model = build_judge_components("openai")
    logger.info("[RAGAS-OpenAI] Scoring %d record(s) with judge=%s", len(records), resolved_model)
    run_cfg = RunConfig(max_workers=2, max_retries=3, timeout=90)
    result: Any = ragas_evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_correctness, context_precision, context_recall],
        llm=judge_llm,
        embeddings=judge_emb,
        run_config=run_cfg,
        raise_exceptions=False,
    )
    df = result.to_pandas()
    means, per_sample = _parse_ragas_dataframe(df, records)
    for entry in per_sample:
        entry["judge_provider"] = "openai"
    return means, per_sample


def evaluate_mode_with_ragas(
    records: list[dict[str, Any]],
    judge_provider: str = "gemini",
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Run RAGAS evaluation using ``gemini``, ``openai``, or ``both`` LLM-as-a-Judge providers.

    Returns ``(mean_metrics_dict, per_sample_metrics_list)``.
    When ``judge_provider == "both"``, each per-sample entry records ``gemini_ragas`` and
    ``openai_ragas`` alongside their averaged scores.
    """
    norm_provider = judge_provider.strip().lower()
    if norm_provider not in JUDGE_PROVIDERS:
        raise ValueError(f"Unsupported judge_provider={judge_provider!r}; expected one of {JUDGE_PROVIDERS}.")

    if norm_provider == "gemini":
        return _evaluate_with_gemini_judge(records)
    if norm_provider == "openai":
        return _evaluate_with_openai_judge(records)

    # Multi-judge mode: "both"
    _, gemini_samples = _evaluate_with_gemini_judge(records)
    _, openai_samples = _evaluate_with_openai_judge(records)

    combined: list[dict[str, Any]] = []
    for rec, g_sc, o_sc in zip(records, gemini_samples, openai_samples, strict=True):
        gemini_sub = {k: float(g_sc.get(k, 0.0)) for k in RAGAS_METRICS}
        openai_sub = {k: float(o_sc.get(k, 0.0)) for k in RAGAS_METRICS}
        if _is_direct_without_context(rec):
            combined.append(
                {
                    **{k: 0.0 for k in RAGAS_METRICS},
                    "ragas_status": "not_applicable_direct",
                    "ragas_scored": True,
                    "judge_provider": "both",
                    "gemini_ragas": gemini_sub,
                    "openai_ragas": openai_sub,
                }
            )
            continue

        g_ok = g_sc.get("ragas_status") == "scored"
        o_ok = o_sc.get("ragas_status") == "scored"
        if g_ok and o_ok:
            avg_scores = {k: round((gemini_sub[k] + openai_sub[k]) / 2.0, 4) for k in RAGAS_METRICS}
            combined.append(
                {
                    **avg_scores,
                    "ragas_status": "scored",
                    "ragas_scored": True,
                    "judge_provider": "both",
                    "gemini_ragas": gemini_sub,
                    "openai_ragas": openai_sub,
                }
            )
        elif g_ok or o_ok:
            valid_sub = gemini_sub if g_ok else openai_sub
            combined.append(
                {
                    **valid_sub,
                    "ragas_status": "scored",
                    "ragas_scored": True,
                    "judge_provider": "both",
                    "judge_partial_error": True,
                    "gemini_ragas": gemini_sub,
                    "openai_ragas": openai_sub,
                }
            )
        else:
            combined.append(
                {
                    **{k: 0.0 for k in RAGAS_METRICS},
                    "ragas_status": "judge_error",
                    "ragas_scored": False,
                    "judge_provider": "both",
                    "ragas_error": "Both Gemini and OpenAI judges failed/returned NaN.",
                    "gemini_ragas": gemini_sub,
                    "openai_ragas": openai_sub,
                }
            )

    scored_rows = [s for s in combined if s["ragas_status"] == "scored"]
    if scored_rows:
        n_sc = len(scored_rows)
        means = {k: round(sum(float(s[k]) for s in scored_rows) / n_sc, 4) for k in RAGAS_METRICS}
    else:
        means = {k: 0.0 for k in RAGAS_METRICS}
    return means, combined


def export_latex_table(
    df: pd.DataFrame,
    tex_path: Path,
    judge_provider: str = "gemini",
) -> str:
    """Export a publication-ready booktabs LaTeX table bolding the best value per column."""
    higher_better = {"faithfulness", "answer_correctness", "context_precision", "context_recall"}
    lower_better = {"avg_latency_sec", "avg_tokens"}

    best_vals: dict[str, float] = {}
    for col in higher_better:
        if col in df.columns:
            best_vals[col] = float(df[col].max())
    for col in lower_better:
        if col in df.columns:
            best_vals[col] = float(df[col].min())

    def fmt(col: str, val: float, decimals: int = 3) -> str:
        s = f"{val:.{decimals}f}" if decimals > 0 else f"{round(val):,}"
        if col in best_vals and abs(val - best_vals[col]) < 1e-6:
            return rf"\textbf{{{s}}}"
        return s

    judge_label_map = {
        "gemini": "Google Gemini",
        "openai": "OpenAI",
        "both": "Multi-Judge (Google Gemini + OpenAI)",
    }
    judge_label = judge_label_map.get(judge_provider.strip().lower(), judge_provider)

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{Ablation Study Results on ICTU Regulations QA Benchmark (Judge: {judge_label})}}",
        r"\label{tab:ablation_results}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Configuration} & \textbf{Faithfulness} & \textbf{Ans. Correct.} & \textbf{Ctx. Prec.} & \textbf{Ctx. Recall} & \textbf{Latency (s)} & \textbf{Avg. Tokens} \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        name = MODE_DISPLAY_NAMES.get(str(row["mode"]), str(row["mode"]))
        lines.append(
            f"{name} & "
            f"{fmt('faithfulness', float(row['faithfulness']))} & "
            f"{fmt('answer_correctness', float(row['answer_correctness']))} & "
            f"{fmt('context_precision', float(row['context_precision']))} & "
            f"{fmt('context_recall', float(row['context_recall']))} & "
            f"{fmt('avg_latency_sec', float(row['avg_latency_sec']), 2)} & "
            f"{fmt('avg_tokens', float(row['avg_tokens']), 0)} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    tex_content = "\n".join(lines) + "\n"
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text(tex_content, encoding="utf-8")
    return tex_content


def run_ablation_study(
    dataset_path: Path,
    results_dir: Path,
    modes: list[AblationMode] | None = None,
    limit: int = 0,
    skip_ragas: bool = False,
    router_mode: str = "llm",
    aggregate_only: bool = False,
    judge_provider: str = "gemini",
) -> pd.DataFrame:
    norm_judge = judge_provider.strip().lower()
    if norm_judge not in JUDGE_PROVIDERS:
        raise ValueError(f"Unsupported judge_provider={judge_provider!r}; expected one of {JUDGE_PROVIDERS}.")

    eval_items = load_eval_dataset(dataset_path, limit=limit)
    active_modes = modes or ABLATION_MODES
    ckpt_dir = results_dir / "checkpoints"

    prev_env = {
        "ROUTER_MODE": os.environ.get("ROUTER_MODE"),
        "DEMO_CACHE": os.environ.get("DEMO_CACHE"),
        "SEMANTIC_CACHE": os.environ.get("SEMANTIC_CACHE"),
    }
    os.environ["ROUTER_MODE"] = router_mode.strip().lower() or "llm"
    os.environ["DEMO_CACHE"] = "false"
    os.environ["SEMANTIC_CACHE"] = "false"
    logger.info(
        "Ablation Study enforcing ROUTER_MODE=%s, DEMO_CACHE=false, SEMANTIC_CACHE=false, judge_provider=%s (anti-leakage & cache-free guard)",
        os.environ["ROUTER_MODE"],
        norm_judge,
    )

    try:
        return _run_ablation_study_body(
            eval_items=eval_items,
            active_modes=active_modes,
            results_dir=results_dir,
            ckpt_dir=ckpt_dir,
            skip_ragas=skip_ragas,
            aggregate_only=aggregate_only,
            judge_provider=norm_judge,
        )
    finally:
        for env_key, prev_val in prev_env.items():
            if prev_val is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = prev_val


def _run_ablation_study_body(
    eval_items: list[dict[str, Any]],
    active_modes: list[AblationMode],
    results_dir: Path,
    ckpt_dir: Path,
    skip_ragas: bool,
    aggregate_only: bool = False,
    judge_provider: str = "gemini",
) -> pd.DataFrame:
    summary_rows: list[dict[str, Any]] = []
    records_by_mode: dict[str, list[dict[str, Any]]] = {}

    consecutive_failures = 0
    newly_completed = 0

    needs_neo4j = any(
        any(item["id"] not in load_checkpoint(ckpt_dir / f"{mode}.jsonl") for item in eval_items)
        for mode in active_modes
    )
    neo4j_ctx: Any = Neo4jClient() if needs_neo4j else contextlib.nullcontext(None)
    if not needs_neo4j:
        logger.info("All %d x %d records already cached in checkpoints — skipping Neo4j connection.", len(eval_items), len(active_modes))

    with neo4j_ctx as neo4j:
        for mode in active_modes:
            ckpt_path = ckpt_dir / f"{mode}.jsonl"
            done_map = load_checkpoint(ckpt_path)
            logger.info("=== Evaluating mode=%s (%d/%d cached) ===", mode, len(done_map), len(eval_items))

            mode_records: list[dict[str, Any]] = []
            for item in eval_items:
                qid = item["id"]
                if qid in done_map:
                    cached = done_map[qid]
                    cached.setdefault("user_profile", item.get("user_profile") or {})
                    cached.setdefault("chat_history", item.get("chat_history") or [])
                    mode_records.append(cached)
                    continue
                try:
                    state = run_query(
                        question=item["question"],
                        neo4j=neo4j,
                        chat_history=item.get("chat_history") or [],
                        ablation_mode=mode,
                        max_retries=2,
                        user_profile=item.get("user_profile") or {},
                    )
                except Exception as exc:
                    err_str = str(exc)
                    is_quota_err = "429" in err_str or "RESOURCE_EXHAUSTED" in err_str.upper()
                    consecutive_failures += 1
                    logger.warning(
                        "[CIRCUIT BREAKER] %d/%d consecutive error (mode=%s, id=%s, quota=%s): %s — NOT writing to checkpoint.",
                        consecutive_failures,
                        CIRCUIT_BREAKER_THRESHOLD,
                        mode,
                        qid,
                        is_quota_err,
                        err_str[:200],
                    )
                    if consecutive_failures >= CIRCUIT_BREAKER_THRESHOLD:
                        logger.error(CIRCUIT_BREAKER_MESSAGE)
                        print(CIRCUIT_BREAKER_MESSAGE, flush=True)
                        raise SystemExit(2) from exc
                    continue

                total_lat_ms = sum((state.get("latency_by_node") or {}).values())
                ver_logs = [t for t in (state.get("trace_logs") or []) if t.get("step") == "verifier"]
                revised = bool(ver_logs[-1].get("conclusion_revised", False)) if ver_logs else False
                rec = {
                    "id": qid,
                    "category": item.get("category", "unknown"),
                    "expected_strategy": item.get("expected_strategy"),
                    "mode": mode,
                    "question": item["question"],
                    "ground_truth": item["ground_truth"],
                    "user_profile": item.get("user_profile") or {},
                    "chat_history": item.get("chat_history") or [],
                    "answer": state.get("final_answer", ""),
                    "contexts": [c.get("content", "") for c in (state.get("retrieved_chunks") or [])],
                    "strategy": state.get("strategy", ""),
                    "retry_count": int(state.get("retry_count", 0)),
                    "verification_passed": bool(state.get("verification_passed", False)),
                    "confidence_score": float(state.get("confidence_score", 0.0)),
                    "conclusion_revised": revised,
                    "latency_sec": round(total_lat_ms / 1000.0, 3),
                    "total_tokens": int((state.get("total_tokens") or {}).get("total_tokens", 0)),
                    "ragas_scored": False,
                    "ragas_status": "pending",
                }
                if _is_direct_without_context(rec):
                    rec["ragas_status"] = "not_applicable_direct"
                    rec["ragas_scored"] = True
                    for metric_k in RAGAS_METRICS:
                        rec[metric_k] = 0.0
                is_bad, bad_reason = _is_quota_or_fallback_record(rec)
                if is_bad:
                    consecutive_failures += 1
                    logger.warning(
                        "[CIRCUIT BREAKER] %d/%d consecutive degraded record (mode=%s, id=%s, reason=%s) — NOT writing to checkpoint.",
                        consecutive_failures,
                        CIRCUIT_BREAKER_THRESHOLD,
                        mode,
                        qid,
                        bad_reason,
                    )
                    if consecutive_failures >= CIRCUIT_BREAKER_THRESHOLD:
                        logger.error(CIRCUIT_BREAKER_MESSAGE)
                        print(CIRCUIT_BREAKER_MESSAGE, flush=True)
                        raise SystemExit(2)
                    continue

                consecutive_failures = 0
                append_checkpoint(ckpt_path, rec)
                mode_records.append(rec)
                newly_completed += 1
                if newly_completed % 50 == 0:
                    logger.info(
                        "[PROGRESS] Newly completed=%d | Current mode=%s (%d/%d)",
                        newly_completed,
                        mode,
                        len(mode_records),
                        len(eval_items),
                    )

            if skip_ragas and not aggregate_only:
                ragas_means = {
                    "faithfulness": 0.0,
                    "answer_correctness": 0.0,
                    "context_precision": 0.0,
                    "context_recall": 0.0,
                }
                for rec in mode_records:
                    for metric_k, metric_v in ragas_means.items():
                        rec.setdefault(metric_k, metric_v)
            else:
                if not aggregate_only:
                    direct_updated = False
                    for rec in mode_records:
                        if _is_direct_without_context(rec) and rec.get("ragas_status") != "not_applicable_direct":
                            for metric_k in RAGAS_METRICS:
                                rec.setdefault(metric_k, 0.0)
                            rec["ragas_status"] = "not_applicable_direct"
                            rec["ragas_scored"] = True
                            direct_updated = True
                    if direct_updated:
                        save_checkpoint_all(ckpt_path, mode_records)

                    unscored = [r for r in mode_records if not _is_ragas_scored(r)]
                    if unscored:
                        logger.info(
                            "[RAGAS] Mode=%s | judge=%s | scoring %d/%d unscored records in batches of %d (skipping %d already finalized)",
                            mode,
                            judge_provider,
                            len(unscored),
                            len(mode_records),
                            RAGAS_BATCH_SIZE,
                            len(mode_records) - len(unscored),
                        )
                        for start in range(0, len(unscored), RAGAS_BATCH_SIZE):
                            batch = unscored[start : start + RAGAS_BATCH_SIZE]
                            try:
                                _eval_sig = inspect.signature(evaluate_mode_with_ragas)
                                _accepts_judge = (
                                    "judge_provider" in _eval_sig.parameters
                                    or any(
                                        p.kind == inspect.Parameter.VAR_KEYWORD
                                        for p in _eval_sig.parameters.values()
                                    )
                                )
                                if _accepts_judge:
                                    _, per_sample = evaluate_mode_with_ragas(batch, judge_provider=judge_provider)
                                else:
                                    _, per_sample = evaluate_mode_with_ragas(batch)
                            except Exception as exc:
                                err_u = str(exc).upper()
                                if (
                                    "429" in err_u
                                    or "RESOURCE_EXHAUSTED" in err_u
                                    or "ALL_GEMINI_JUDGE_MODELS_EXHAUSTED" in err_u
                                ):
                                    save_checkpoint_all(ckpt_path, mode_records)
                                    msg = (
                                        f"[RAGAS CIRCUIT BREAKER] Hết hạn mức toàn bộ model Judge ({judge_provider}) tại "
                                        f"mode={mode} (đã lưu an toàn {sum(1 for r in mode_records if _is_ragas_scored(r))}/{len(mode_records)} câu). "
                                        f"Dừng tiến trình an toàn."
                                    )
                                    logger.error(msg)
                                    print(msg, flush=True)
                                    raise SystemExit(2) from exc
                                logger.warning(
                                    "[RAGAS] Judge error on mode=%s batch=%d..%d (%s) — marking judge_error for resume.",
                                    mode,
                                    start,
                                    start + len(batch) - 1,
                                    str(exc)[:200],
                                )
                                for rec in batch:
                                    for metric_k in RAGAS_METRICS:
                                        rec.setdefault(metric_k, 0.0)
                                    rec["ragas_status"] = "judge_error"
                                    rec["ragas_scored"] = False
                                    rec["ragas_error"] = str(exc)[:300]
                                save_checkpoint_all(ckpt_path, mode_records)
                                continue
                            for rec, sc in zip(batch, per_sample, strict=True):
                                apply_ragas_scores_to_record(rec, sc)
                            save_checkpoint_all(ckpt_path, mode_records)
                            done_now = sum(1 for r in mode_records if _is_ragas_scored(r))
                            logger.info(
                                "[RAGAS] Mode=%s | checkpoint saved (%d/%d finalized)",
                                mode,
                                done_now,
                                len(mode_records),
                            )
                            if start + RAGAS_BATCH_SIZE < len(unscored):
                                time.sleep(3.5)
                    else:
                        logger.info(
                            "[RAGAS] Mode=%s | all %d records already finalized in checkpoint — skipping %s Judge.",
                            mode,
                            len(mode_records),
                            judge_provider,
                        )
                scored_recs = [r for r in mode_records if _is_ragas_metric_record(r)]
                n_rec = max(len(scored_recs), 1)
                ragas_means = (
                    {
                        "faithfulness": round(sum(float(r.get("faithfulness", 0.0)) for r in scored_recs) / n_rec, 4),
                        "answer_correctness": round(
                            sum(float(r.get("answer_correctness", 0.0)) for r in scored_recs) / n_rec, 4
                        ),
                        "context_precision": round(
                            sum(float(r.get("context_precision", 0.0)) for r in scored_recs) / n_rec, 4
                        ),
                        "context_recall": round(
                            sum(float(r.get("context_recall", 0.0)) for r in scored_recs) / n_rec, 4
                        ),
                    }
                    if scored_recs
                    else {
                        "faithfulness": 0.0,
                        "answer_correctness": 0.0,
                        "context_precision": 0.0,
                        "context_recall": 0.0,
                    }
                )

            records_by_mode[mode] = mode_records
            avg_lat = round(sum(r["latency_sec"] for r in mode_records) / max(len(mode_records), 1), 3)
            avg_tok = round(sum(r["total_tokens"] for r in mode_records) / max(len(mode_records), 1), 1)
            r_acc = compute_router_accuracy(mode_records)
            cite_rate = compute_citation_grounding_rate(mode_records)
            ci_source = [r for r in mode_records if _is_ragas_metric_record(r)] or mode_records
            faith_ci = bootstrap_ci_95([float(r.get("faithfulness", 0.0)) for r in ci_source])
            corr_ci = bootstrap_ci_95([float(r.get("answer_correctness", 0.0)) for r in ci_source])

            summary_rows.append(
                {
                    "mode": mode,
                    **ragas_means,
                    "faithfulness_ci95_low": faith_ci["ci_low"],
                    "faithfulness_ci95_high": faith_ci["ci_high"],
                    "answer_correctness_ci95_low": corr_ci["ci_low"],
                    "answer_correctness_ci95_high": corr_ci["ci_high"],
                    "citation_grounding_rate": cite_rate,
                    "router_accuracy": r_acc if r_acc is not None else 0.0,
                    "self_correction_rate": 0.0,  # filled after adaptive_graph_no_verify & full_system complete
                    "avg_latency_sec": avg_lat,
                    "avg_tokens": avg_tok,
                    "num_samples": len(mode_records),
                }
            )

    # Compute self_correction_rate for full_system
    no_verify_map = {r["id"]: r for r in records_by_mode.get("adaptive_graph_no_verify", [])}
    for row in summary_rows:
        if row["mode"] == "full_system":
            row["self_correction_rate"] = compute_self_correction_rate(
                records_by_mode.get("full_system", []),
                no_verify_map=no_verify_map or None,
            )

    # Wilcoxon signed-rank tests: full_system vs naive_rag & full_system vs static_graph
    wilcoxon_report: dict[str, Any] = {}
    if "full_system" in records_by_mode:
        full_recs = records_by_mode["full_system"]
        for baseline in ("naive_rag", "static_graph"):
            if baseline in records_by_mode:
                base_map = {r["id"]: r for r in records_by_mode[baseline]}
                aligned = [
                    (r, base_map[r["id"]])
                    for r in full_recs
                    if r["id"] in base_map and _is_ragas_metric_record(r) and _is_ragas_metric_record(base_map[r["id"]])
                ]
                if not aligned:
                    aligned = [(r, base_map[r["id"]]) for r in full_recs if r["id"] in base_map]
                wilcoxon_report[f"full_system_vs_{baseline}"] = {
                    "faithfulness": run_wilcoxon_comparison(
                        [float(a.get("faithfulness", 0.0)) for a, _ in aligned],
                        [float(b.get("faithfulness", 0.0)) for _, b in aligned],
                    ),
                    "answer_correctness": run_wilcoxon_comparison(
                        [float(a.get("answer_correctness", 0.0)) for a, _ in aligned],
                        [float(b.get("answer_correctness", 0.0)) for _, b in aligned],
                    ),
                }
        export_error_analysis(full_recs, results_dir / "error_analysis.md", top_n=10)

    df = pd.DataFrame(summary_rows)
    results_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(results_dir / "ablation_results.csv", index=False, encoding="utf-8-sig")
    export_latex_table(df, results_dir / "ablation_table.tex", judge_provider=judge_provider)

    by_cat_df = compute_ablation_by_category(records_by_mode)
    by_cat_df.to_csv(results_dir / "ablation_by_category.csv", index=False, encoding="utf-8-sig")

    router_source = records_by_mode.get("full_system") or next(iter(records_by_mode.values()), [])
    cm_data = compute_router_confusion_matrix(router_source)
    (results_dir / "router_confusion_matrix.json").write_text(
        json.dumps(cm_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    (results_dir / "wilcoxon_tests.json").write_text(
        json.dumps(wilcoxon_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "Saved ablation CSV, by-category CSV, router confusion matrix, LaTeX, Wilcoxon tests, and error_analysis.md in %s",
        results_dir,
    )
    return df


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 5-mode Ablation Study with Multi-Judge RAGAS (Gemini/OpenAI/Both).")
    parser.add_argument("--dataset", type=Path, default=Path("data/eval_dataset/ictu_qa_draft.jsonl"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on questions (0 = all).")
    parser.add_argument("--skip-ragas", action="store_true", help="Collect telemetry only without Judge calls.")
    parser.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Aggregate existing RAGAS-scored checkpoints without invoking additional Judge calls.",
    )
    parser.add_argument(
        "--router-mode",
        type=str,
        choices=["llm", "hybrid", "local"],
        default="llm",
        help="Router mode for ablation study (default: 'llm' to prevent local router data leakage).",
    )
    parser.add_argument(
        "--judge-provider",
        type=str,
        choices=["gemini", "openai", "both"],
        default="gemini",
        help="RAGAS LLM-as-a-Judge provider: 'gemini' (default), 'openai', or 'both'.",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    df = run_ablation_study(
        dataset_path=args.dataset,
        results_dir=args.results_dir,
        limit=args.limit,
        skip_ragas=args.skip_ragas,
        router_mode=args.router_mode,
        aggregate_only=args.aggregate_only,
        judge_provider=args.judge_provider,
    )
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
