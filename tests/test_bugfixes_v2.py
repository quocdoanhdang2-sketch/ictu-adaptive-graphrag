"""Unit tests for v2 bugfixes:

1. Real Gemini fallback models (no non-existent gemini-3.* names) + GEMINI_FALLBACK_MODELS override.
2. ResilientGeminiLLM 429 RPM exponential backoff (2s -> 5s -> 15s -> 30s) on the same model
   without blacklisting, vs immediate rotation on daily quota (PerDay).
3. run_ablation.py RAGAS checkpoint overwrite (with user_profile & chat_history) and resume skip.
4. kg_builder.py CheckpointStore.clear_phase("B") and --force-phase-b CLI flag.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import pytest

from src.agents.state import (
    DEFAULT_FAST_FALLBACKS,
    DEFAULT_STRONG_FALLBACKS,
    ResilientGeminiLLM,
    resolve_gemini_candidates,
)
from src.evaluation import run_ablation
from src.ingestion.kg_builder import CheckpointStore, parse_args


class _FakeModelsAPI:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[str] = []

    def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        self.calls.append(model)
        return self._handler(model, len(self.calls))


class _FakeGenAIClient:
    def __init__(self, handler: Any) -> None:
        self.models = _FakeModelsAPI(handler)


def _fake_response(text: str = "ok") -> Any:
    return SimpleNamespace(
        text=text,
        parsed=None,
        usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5, total_token_count=15),
    )


def test_resolve_gemini_candidates_defaults_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_FALLBACK_MODELS", raising=False)
    fast = resolve_gemini_candidates("gemini-3.5-flash-lite", DEFAULT_FAST_FALLBACKS)
    strong = resolve_gemini_candidates("gemini-3.6-flash", DEFAULT_STRONG_FALLBACKS)

    assert fast[0] == "gemini-3.5-flash-lite"
    assert "gemini-3.1-flash-lite" in fast
    assert "gemini-3.6-flash" in fast
    assert strong[0] == "gemini-3.6-flash"
    assert "gemini-3.5-flash-lite" in strong
    assert not any(m in {"gemini-2.5-flash", "gemini-2.5-pro"} for m in fast + strong)

    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "gemini-3.1-flash-lite, gemini-3.6-flash, gemini-3.5-flash-lite")
    overridden = resolve_gemini_candidates("gemini-3.5-flash-lite", DEFAULT_FAST_FALLBACKS)
    assert overridden == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.6-flash"]


def test_resilient_gemini_rpm_backoff_keeps_same_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "")
    sleeps: list[int] = []

    def handler(model: str, call_idx: int) -> Any:
        if call_idx <= 2:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: Rate limit exceeded per minute (RPM)")
        return _fake_response("recovered")

    fake_client = _FakeGenAIClient(handler)
    llm = ResilientGeminiLLM(tier="fast", client=fake_client, sleep_fn=sleeps.append)

    text, tokens, model_used = llm.generate_text("system", "hello")
    assert text == "recovered"
    assert model_used == "gemini-3.5-flash-lite"
    assert tokens == {"prompt_tokens": 10, "completion_tokens": 5}
    assert sleeps == [2, 5]
    assert fake_client.models.calls == ["gemini-3.5-flash-lite", "gemini-3.5-flash-lite", "gemini-3.5-flash-lite"]
    assert "gemini-3.5-flash-lite" not in llm._exhausted


def test_resilient_gemini_daily_quota_rotates_immediately(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "")
    sleeps: list[int] = []

    def handler(model: str, call_idx: int) -> Any:
        if model == "gemini-3.5-flash-lite":
            raise RuntimeError("429 RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerProjectPerModel-FreeTier")
        return _fake_response(f"served-by-{model}")

    fake_client = _FakeGenAIClient(handler)
    llm = ResilientGeminiLLM(tier="fast", client=fake_client, sleep_fn=sleeps.append)

    text, _, model_used = llm.generate_text("system", "hello")
    assert text == "served-by-gemini-3.1-flash-lite"
    assert model_used == "gemini-3.1-flash-lite"
    assert sleeps == []
    assert "gemini-3.5-flash-lite" in llm._exhausted
    assert fake_client.models.calls == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]


def test_run_ablation_persists_ragas_and_skips_on_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset_path = tmp_path / "mini_eval.jsonl"
    items = [
        {
            "id": "Q01",
            "category": "multi_turn_context",
            "expected_strategy": "HYBRID_SEARCH",
            "question": "Mức học phí học kỳ này là bao nhiêu?",
            "ground_truth": "Theo quy định học phí cơ chế đặc thù.",
            "user_profile": {"program_type": "co_che_dac_thu", "cohort": "K21"},
            "chat_history": [{"role": "user", "content": "Tôi học hệ cơ chế đặc thù"}],
        },
        {
            "id": "Q02",
            "category": "simple_lookup",
            "expected_strategy": "HYBRID_SEARCH",
            "question": "Điểm F tính thế nào?",
            "ground_truth": "Điểm F là không đạt.",
            "user_profile": {"program_type": "dai_tra"},
            "chat_history": [],
        },
    ]
    dataset_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n", encoding="utf-8")

    class _DummyNeo4j:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    ragas_calls: list[int] = []

    def _fake_run_query(**kwargs: Any) -> dict[str, Any]:
        return {
            "final_answer": f"Ans: {kwargs['question']}",
            "retrieved_chunks": [{"content": "Quy định ICTU mẫu."}],
            "strategy": "HYBRID_SEARCH",
            "retry_count": 0,
            "verification_passed": True,
            "confidence_score": 0.92,
            "latency_by_node": {"router": 100.0, "retriever": 200.0},
            "total_tokens": {"total_tokens": 250},
            "trace_logs": [{"step": "verifier", "conclusion_revised": False}],
        }

    def _fake_ragas(records: list[dict[str, Any]]) -> tuple[dict[str, float], list[dict[str, float]]]:
        ragas_calls.append(len(records))
        per_sample = [
            {
                "faithfulness": 0.9,
                "answer_correctness": 0.85,
                "context_precision": 0.8,
                "context_recall": 0.88,
            }
            for _ in records
        ]
        means = {
            "faithfulness": 0.9,
            "answer_correctness": 0.85,
            "context_precision": 0.8,
            "context_recall": 0.88,
        }
        return means, per_sample

    monkeypatch.setattr(run_ablation, "Neo4jClient", _DummyNeo4j)
    monkeypatch.setattr(run_ablation, "run_query", _fake_run_query)
    monkeypatch.setattr(run_ablation, "evaluate_mode_with_ragas", _fake_ragas)

    results_dir = tmp_path / "results"
    df1 = run_ablation.run_ablation_study(
        dataset_path=dataset_path,
        results_dir=results_dir,
        modes=["full_system"],
        skip_ragas=False,
    )
    assert ragas_calls == [2]
    assert float(df1.iloc[0]["faithfulness"]) == pytest.approx(0.9)

    ckpt_path = results_dir / "checkpoints" / "full_system.jsonl"
    saved = run_ablation.load_checkpoint(ckpt_path)
    assert saved["Q01"]["ragas_scored"] is True
    assert saved["Q01"]["faithfulness"] == pytest.approx(0.9)
    assert saved["Q01"]["answer_correctness"] == pytest.approx(0.85)
    assert saved["Q01"]["user_profile"] == {"program_type": "co_che_dac_thu", "cohort": "K21"}
    assert len(saved["Q01"]["chat_history"]) == 1

    # Second run (resume): must skip OpenAI RAGAS Judge completely
    df2 = run_ablation.run_ablation_study(
        dataset_path=dataset_path,
        results_dir=results_dir,
        modes=["full_system"],
        skip_ragas=False,
    )
    assert ragas_calls == [2]
    assert float(df2.iloc[0]["faithfulness"]) == pytest.approx(0.9)
    assert float(df2.iloc[0]["answer_correctness"]) == pytest.approx(0.85)


def test_checkpoint_clear_phase_b_and_cli_flag(tmp_path: Path) -> None:
    ckpt_file = tmp_path / "ingested_ids.txt"
    store = CheckpointStore(ckpt_file)
    store.mark("A", "DOC1_D1_K1")
    store.mark("B", "DOC1_D1_K1")
    store.mark("B", "DOC1_D2_K1")
    store.mark("C", "DOC1_D1_K1")

    removed = store.clear_phase("B")
    assert removed == 2
    assert store.has("A", "DOC1_D1_K1")
    assert store.has("C", "DOC1_D1_K1")
    assert not store.has("B", "DOC1_D1_K1")

    reloaded = CheckpointStore(ckpt_file)
    assert reloaded.completed == {"A:DOC1_D1_K1", "C:DOC1_D1_K1"}

    args = parse_args(["--phase", "b", "--force-phase-b"])
    assert args.phase == "b"
    assert args.force_phase_b is True


def test_gemini_key_pool_rotation_cooldown_and_zero_leakage(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from src.agents.state import GeminiKeyPool, load_gemini_api_keys

    monkeypatch.setenv("GEMINI_API_KEYS", "secret_k1, secret_k2 , secret_k1, secret_k3")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    loaded = load_gemini_api_keys()
    assert loaded == ["secret_k1", "secret_k2", "secret_k3"]

    now = [100.0]
    pool = GeminiKeyPool(keys=loaded, clock_fn=lambda: now[0], default_cooldown_sec=60.0)
    assert pool.size() == 3

    with caplog.at_level("WARNING"):
        idx0, k0, wait0 = pool.acquire("gemini-3.5-flash-lite")  # type: ignore[misc]
        assert (idx0, k0, wait0) == (0, "secret_k1", 0.0)
        pool.mark_rpm_or_503(idx0, cooldown_sec=60.0, reason="429 RPM")

        # Next acquire immediately rotates to key#2 without waiting
        idx1, k1, wait1 = pool.acquire("gemini-3.5-flash-lite")  # type: ignore[misc]
        assert (idx1, k1, wait1) == (1, "secret_k2", 0.0)

        # Mark all 3 keys daily-exhausted for model A -> acquire returns None, model B still available
        pool.mark_daily_exhausted(0, "gemini-3.5-flash-lite")
        pool.mark_daily_exhausted(1, "gemini-3.5-flash-lite")
        pool.mark_daily_exhausted(2, "gemini-3.5-flash-lite")
        assert pool.acquire("gemini-3.5-flash-lite") is None
        next_mod = pool.acquire("gemini-3.1-flash-lite")
        assert next_mod is not None and next_mod[2] == 0.0

    # Security: raw API keys MUST NEVER appear in logs
    log_text = caplog.text
    assert "secret_k1" not in log_text
    assert "secret_k2" not in log_text
    assert "secret_k3" not in log_text
    assert "key#1/3" in log_text
