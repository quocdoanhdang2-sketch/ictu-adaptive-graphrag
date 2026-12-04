"""Self-Improving DPO / RLVR Preference Dataset Exporter (Axis 1).

Scans evaluation checkpoints (e.g. ``results/checkpoints/full_system.jsonl``) or
runtime AgentState trace logs to harvest self-correction pairs where the Verification
Agent successfully revised the initial hypothesis:
- ``conclusion_revised == True``
- ``verification_passed == True``
- ``final_answer != initial_hypothesis_answer``

Exports HuggingFace TRL-ready preference pairs (``prompt``, ``chosen``, ``rejected``,
``metadata``) to ``data/dpo/ictu_dpo_pairs.jsonl``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

DEFAULT_CHECKPOINT_PATH = Path("results/checkpoints/full_system.jsonl")
DEFAULT_DPO_OUTPUT_PATH = Path("data/dpo/ictu_dpo_pairs.jsonl")


def _normalize_text(text: str) -> str:
    return " ".join((text or "").split()).strip()


def _format_dpo_prompt(rec: dict[str, Any]) -> str:
    question = str(rec.get("question") or rec.get("input") or "").strip()
    profile = rec.get("user_profile") or {}
    contexts = rec.get("contexts") or []

    parts: list[str] = []
    if profile:
        prof_str = ", ".join(f"{k}={v}" for k, v in profile.items() if v)
        if prof_str:
            parts.append(f"[Hồ sơ sinh viên: {prof_str}]")
    if contexts:
        ctx_preview = "\n".join(f"- {str(c)[:300]}" for c in contexts[:4])
        parts.append(f"Bằng chứng quy chế ICTU:\n{ctx_preview}")
    parts.append(f"Câu hỏi: {question}")
    return "\n\n".join(parts)


def extract_dpo_pairs_from_records(
    records: list[dict[str, Any]],
    rejected_map: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Extract HuggingFace TRL DPO pairs ``(prompt, chosen, rejected, metadata)``.

    Uses ``initial_hypothesis_answer`` when persisted inside each record, and falls back
    to the corresponding unverified baseline answer from ``rejected_map`` (e.g.
    ``adaptive_graph_no_verify.jsonl``) for verified revisions when available.
    """
    pairs: list[dict[str, Any]] = []
    for rec in records:
        revised = bool(rec.get("conclusion_revised", False))
        passed = bool(rec.get("verification_passed", False))
        chosen = _normalize_text(str(rec.get("final_answer") or rec.get("answer") or ""))
        rejected = _normalize_text(str(rec.get("initial_hypothesis_answer") or ""))
        rejected_source = "initial_hypothesis"
        if not rejected and rejected_map:
            qid = str(rec.get("id", ""))
            base = rejected_map.get(qid)
            if base:
                rejected = _normalize_text(str(base.get("answer") or base.get("final_answer") or ""))
                rejected_source = str(base.get("mode") or "baseline_no_verify")

        if not (revised and passed and chosen and rejected):
            continue
        if chosen.lower() == rejected.lower():
            continue

        pairs.append(
            {
                "prompt": _format_dpo_prompt(rec),
                "chosen": chosen,
                "rejected": rejected,
                "metadata": {
                    "id": rec.get("id", ""),
                    "category": rec.get("category", "unknown"),
                    "strategy": rec.get("strategy", ""),
                    "retry_count": int(rec.get("retry_count", 0)),
                    "confidence_score": float(rec.get("confidence_score", 0.0)),
                    "faithfulness": float(rec.get("faithfulness", 0.0)),
                    "answer_correctness": float(rec.get("answer_correctness", 0.0)),
                    "rejected_source": rejected_source,
                },
            }
        )
    return pairs


def export_dpo_dataset(
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    output_path: Path = DEFAULT_DPO_OUTPUT_PATH,
    rejected_checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Read checkpoint JSONL, harvest verified self-corrections, and write TRL DPO JSONL."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    records = [
        json.loads(line)
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rejected_map: dict[str, dict[str, Any]] | None = None
    fallback_path = rejected_checkpoint_path or (checkpoint_path.parent / "adaptive_graph_no_verify.jsonl")
    if fallback_path.exists() and fallback_path != checkpoint_path:
        rejected_map = {
            str(r.get("id", "")): r
            for line in fallback_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
            for r in [json.loads(line)]
        }
    pairs = extract_dpo_pairs_from_records(records, rejected_map=rejected_map)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(p, ensure_ascii=False) for p in pairs]
    output_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    return {
        "source_records": len(records),
        "exported_pairs": len(pairs),
        "output_path": output_path.as_posix(),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export self-correction DPO pairs for HuggingFace TRL.")
    parser.add_argument("--input", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_DPO_OUTPUT_PATH)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    summary = export_dpo_dataset(checkpoint_path=args.input, output_path=args.output)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
