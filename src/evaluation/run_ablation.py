"""Ablation Study Benchmark Runner using RAGAS + OpenAI Independent Judge (Phase 4).

Compares all 5 ablation modes on the ICTU QA dataset:
1. ``naive_rag``
2. ``static_graph``
3. ``adaptive_only``
4. ``adaptive_graph_no_verify``
5. ``full_system``

Metrics:
- RAGAS (OpenAI LLM-as-a-Judge via ``OPENAI_JUDGE_MODEL``):
  ``faithfulness``, ``answer_correctness``, ``context_precision``, ``context_recall``
- System Telemetry (from ``AgentState``):
  ``avg_latency_sec``, ``avg_tokens``

Features per-question checkpointing in ``results/checkpoints/<mode>.jsonl`` and exports:
- ``results/ablation_results.csv``
- ``results/ablation_table.tex`` (booktabs LaTeX table with bolded best metrics)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import Dataset
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from src.agents.state import AblationMode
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


def evaluate_mode_with_ragas(records: list[dict[str, Any]]) -> dict[str, float]:
    """Run RAGAS evaluation using OpenAI as independent LLM-as-a-Judge."""
    load_dotenv()
    judge_model = os.getenv("OPENAI_JUDGE_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not openai_key:
        raise RuntimeError("OPENAI_API_KEY is required for independent RAGAS Judge evaluation.")

    from ragas import evaluate as ragas_evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        answer_correctness,
        context_precision,
        context_recall,
        faithfulness,
    )

    dataset = Dataset.from_dict(
        {
            "question": [r["question"] for r in records],
            "answer": [r["answer"] for r in records],
            "contexts": [r["contexts"] or ["(empty)"] for r in records],
            "ground_truth": [r["ground_truth"] for r in records],
        }
    )

    judge_llm = LangchainLLMWrapper(ChatOpenAI(model=judge_model, temperature=0.0, api_key=openai_key))
    judge_emb = LangchainEmbeddingsWrapper(OpenAIEmbeddings(api_key=openai_key))

    result = ragas_evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_correctness, context_precision, context_recall],
        llm=judge_llm,
        embeddings=judge_emb,
    )
    df = result.to_pandas()
    return {
        "faithfulness": round(float(df["faithfulness"].mean()), 4),
        "answer_correctness": round(float(df["answer_correctness"].mean()), 4),
        "context_precision": round(float(df["context_precision"].mean()), 4),
        "context_recall": round(float(df["context_recall"].mean()), 4),
    }


def export_latex_table(df: pd.DataFrame, tex_path: Path) -> str:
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

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Ablation Study Results on ICTU Regulations QA Benchmark (Judge: OpenAI GPT-4o-mini)}",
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
) -> pd.DataFrame:
    eval_items = load_eval_dataset(dataset_path, limit=limit)
    active_modes = modes or ABLATION_MODES
    ckpt_dir = results_dir / "checkpoints"
    summary_rows: list[dict[str, Any]] = []

    with Neo4jClient() as neo4j:
        for mode in active_modes:
            ckpt_path = ckpt_dir / f"{mode}.jsonl"
            done_map = load_checkpoint(ckpt_path)
            logger.info("=== Evaluating mode=%s (%d/%d cached) ===", mode, len(done_map), len(eval_items))

            mode_records: list[dict[str, Any]] = []
            for item in eval_items:
                qid = item["id"]
                if qid in done_map:
                    mode_records.append(done_map[qid])
                    continue
                state = run_query(question=item["question"], neo4j=neo4j, ablation_mode=mode, max_retries=2)
                total_lat_ms = sum((state.get("latency_by_node") or {}).values())
                rec = {
                    "id": qid,
                    "category": item.get("category", "unknown"),
                    "mode": mode,
                    "question": item["question"],
                    "ground_truth": item["ground_truth"],
                    "answer": state.get("final_answer", ""),
                    "contexts": [c.get("content", "") for c in (state.get("retrieved_chunks") or [])],
                    "strategy": state.get("strategy", ""),
                    "retry_count": int(state.get("retry_count", 0)),
                    "latency_sec": round(total_lat_ms / 1000.0, 3),
                    "total_tokens": int((state.get("total_tokens") or {}).get("total_tokens", 0)),
                }
                append_checkpoint(ckpt_path, rec)
                mode_records.append(rec)

            avg_lat = round(sum(r["latency_sec"] for r in mode_records) / max(len(mode_records), 1), 3)
            avg_tok = round(sum(r["total_tokens"] for r in mode_records) / max(len(mode_records), 1), 1)

            if skip_ragas:
                ragas_scores = {
                    "faithfulness": 0.0,
                    "answer_correctness": 0.0,
                    "context_precision": 0.0,
                    "context_recall": 0.0,
                }
            else:
                ragas_scores = evaluate_mode_with_ragas(mode_records)

            summary_rows.append(
                {
                    "mode": mode,
                    **ragas_scores,
                    "avg_latency_sec": avg_lat,
                    "avg_tokens": avg_tok,
                    "num_samples": len(mode_records),
                }
            )

    df = pd.DataFrame(summary_rows)
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "ablation_results.csv"
    tex_path = results_dir / "ablation_table.tex"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    export_latex_table(df, tex_path)
    logger.info("Saved ablation CSV -> %s and LaTeX -> %s", csv_path, tex_path)
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 5-mode Ablation Study with RAGAS + OpenAI Judge.")
    parser.add_argument("--dataset", type=Path, default=Path("data/eval_dataset/ictu_qa_draft.jsonl"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on questions (0 = all).")
    parser.add_argument("--skip-ragas", action="store_true", help="Collect telemetry only without OpenAI Judge calls.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = run_ablation_study(
        dataset_path=args.dataset,
        results_dir=args.results_dir,
        limit=args.limit,
        skip_ragas=args.skip_ragas,
    )
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
