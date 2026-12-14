"""Track 2 (GPU L4 24GB): QLoRA + DPO Fine-Tuning & Head-to-Head Eval for Qwen2.5-7B-Instruct.

Trains a 4-bit NF4 QLoRA + DPO adapter on clean ICTU preference pairs (<= 2.5 anti-length-bias),
saves the best adapter to Google Drive, and runs a direct Base vs DPO head-to-head evaluation
on the full validation split (`dpo_val.jsonl`).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
from trl import DPOConfig, DPOTrainer

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_DRIVE_BASE = Path("/content/drive/MyDrive/ictu-graphrag-train")
DEFAULT_TRAIN_DATA = DEFAULT_DRIVE_BASE / "data" / "dpo_train.jsonl"
DEFAULT_VAL_DATA = DEFAULT_DRIVE_BASE / "data" / "dpo_val.jsonl"
DEFAULT_ADAPTER_OUT = DEFAULT_DRIVE_BASE / "models" / "qwen25_7b_dpo_adapter"
DEFAULT_REPORT_OUT = DEFAULT_DRIVE_BASE / "results" / "dpo_training_report.json"
DEFAULT_LOCAL_CKPT_DIR = Path("/content/dpo_checkpoints_qwen25_7b")

SYSTEM_PROMPT = (
    "Bạn là Trợ lý Hỏi đáp Quy chế Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU). "
    "Dựa trên bằng chứng quy chế ICTU và hồ sơ sinh viên (nếu có), hãy trả lời chính xác, mạch lạc, "
    "súc tích bằng tiếng Việt và nêu rõ căn cứ quy chế."
)

TARGET_LINEAR_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

BRACKET_CITATION_RE = re.compile(r"\[[^\]]*Điều[^\]]*\]", re.IGNORECASE)
ANY_DIEU_RE = re.compile(r"Điều\s+\d+", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate Qwen2.5-7B-Instruct QLoRA + DPO on L4 GPU.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN_DATA)
    parser.add_argument("--val-file", type=Path, default=DEFAULT_VAL_DATA)
    parser.add_argument("--adapter-out", type=Path, default=DEFAULT_ADAPTER_OUT)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_OUT)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_LOCAL_CKPT_DIR)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=1536)
    parser.add_argument("--max-prompt-length", type=int, default=768)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-train", action="store_true")
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"JSONL file not found: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def truncate_prompt_text(prompt: str, tokenizer: Any, max_prompt_tokens: int) -> str:
    """Enforce max_prompt_length on user prompt tokens (leaving room for system prompt + template tokens)."""
    budget = max(64, max_prompt_tokens - 96)
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if len(ids) <= budget:
        return prompt
    return tokenizer.decode(ids[:budget], skip_special_tokens=True)


def build_dpo_hf_dataset(rows: list[dict[str, Any]], tokenizer: Any, max_prompt_tokens: int) -> Dataset:
    records = []
    for r in rows:
        user_prompt = truncate_prompt_text(str(r["prompt"]).strip(), tokenizer, max_prompt_tokens)
        chosen = str(r["chosen"]).strip()
        rejected = str(r["rejected"]).strip()
        records.append(
            {
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "chosen": [{"role": "assistant", "content": chosen}],
                "rejected": [{"role": "assistant", "content": rejected}],
            }
        )
    return Dataset.from_list(records)


def make_bnb_config() -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


def load_quantized_base_model(model_name: str) -> AutoModelForCausalLM:
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=make_bnb_config(),
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    return model


def cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def train_dpo(
    args: argparse.Namespace,
    tokenizer: Any,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("STAGE 1: QLoRA + DPO TRAINING (Qwen2.5-7B-Instruct on GPU L4 bf16)")
    print("=" * 72)

    train_ds = build_dpo_hf_dataset(train_rows, tokenizer, args.max_prompt_length)
    eval_ds = build_dpo_hf_dataset(val_rows, tokenizer, args.max_prompt_length)

    if args.checkpoint_dir.exists():
        shutil.rmtree(args.checkpoint_dir)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    model = load_quantized_base_model(args.model)
    model.config.use_cache = False

    peft_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_LINEAR_MODULES,
    )

    dpo_cfg = DPOConfig(
        output_dir=str(args.checkpoint_dir),
        bf16=True,
        fp16=False,
        optim="paged_adamw_8bit",
        beta=args.beta,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.1,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_length=args.max_length,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        logging_steps=5,
        gradient_checkpointing=True,
        seed=args.seed,
        data_seed=args.seed,
        report_to="none",
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_cfg,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=peft_cfg,
    )

    trainable_params = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in trainer.model.parameters())
    print(
        f"Trainable params: {trainable_params:,} / {total_params:,} "
        f"({100.0 * trainable_params / max(total_params, 1):.4f}%)"
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    train_result = trainer.train()
    train_elapsed_s = time.perf_counter() - t0

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3) if torch.cuda.is_available() else 0.0
    )

    # Evaluate best loaded model on validation split
    final_eval_metrics = trainer.evaluate()

    # Save best adapter + tokenizer to Google Drive
    if args.adapter_out.exists():
        shutil.rmtree(args.adapter_out)
    args.adapter_out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.adapter_out))
    tokenizer.save_pretrained(str(args.adapter_out))
    print(f"Saved best DPO LoRA adapter -> {args.adapter_out}")

    log_history = list(trainer.state.log_history)
    best_ckpt = trainer.state.best_model_checkpoint
    best_metric = trainer.state.best_metric
    global_step = trainer.state.global_step

    epoch_eval_logs = [entry for entry in log_history if "eval_loss" in entry]
    train_logs = [entry for entry in log_history if "loss" in entry and "eval_loss" not in entry]

    # Release GPU memory before clean head-to-head inference
    del trainer
    del model
    cleanup_cuda()

    return {
        "train_elapsed_seconds": round(train_elapsed_s, 2),
        "train_runtime_minutes": round(train_elapsed_s / 60.0, 2),
        "peak_vram_gb": peak_vram_gb,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(100.0 * trainable_params / max(total_params, 1), 4),
        "global_steps": global_step,
        "best_model_checkpoint": best_ckpt,
        "best_eval_loss": round(float(best_metric), 6) if best_metric is not None else None,
        "train_metrics": {k: round(float(v), 6) if isinstance(v, float) else v for k, v in train_result.metrics.items()},
        "final_best_eval_metrics": {
            k: round(float(v), 6) if isinstance(v, float) else v for k, v in final_eval_metrics.items()
        },
        "epoch_eval_history": epoch_eval_logs,
        "train_step_history": train_logs,
    }


@torch.inference_mode()
def generate_validation_responses(
    model: Any,
    tokenizer: Any,
    val_rows: list[dict[str, Any]],
    max_prompt_tokens: int,
    max_new_tokens: int,
    label: str,
) -> dict[str, Any]:
    print(f"\n--- Generating responses for [{label}] on {len(val_rows)} validation samples ---")
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True
    if hasattr(model, "base_model") and hasattr(model.base_model, "config"):
        model.base_model.config.use_cache = True

    # Ensure deterministic greedy decoding without sampling warnings
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.do_sample = False
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None

    # Warm-up pass (not timed) so CUDA kernels are initialized identically for Base and DPO
    warm_msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": truncate_prompt_text(str(val_rows[0]["prompt"]).strip(), tokenizer, max_prompt_tokens)},
    ]
    warm_text = tokenizer.apply_chat_template(warm_msgs, tokenize=False, add_generation_prompt=True)
    warm_inputs = tokenizer(warm_text, return_tensors="pt").to(model.device)
    _ = model.generate(**warm_inputs, max_new_tokens=16, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    per_sample: list[dict[str, Any]] = []
    latencies: list[float] = []
    char_lens: list[int] = []
    tok_lens: list[int] = []
    bracket_hits = 0
    any_dieu_hits = 0
    cat_stats: dict[str, dict[str, Any]] = defaultdict(lambda: {"n": 0, "bracket": 0, "any_dieu": 0, "chars": [], "lat": []})

    for idx, row in enumerate(val_rows, 1):
        meta = row.get("metadata") or {}
        qid = str(meta.get("id") or f"val_{idx}")
        cat = str(meta.get("category") or "unknown")
        user_prompt = truncate_prompt_text(str(row["prompt"]).strip(), tokenizer, max_prompt_tokens)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        prompt_tok_len = int(inputs["input_ids"].shape[1])

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_start = time.perf_counter()
        out_ids = model.generate(**inputs, **gen_kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t_start

        gen_ids = out_ids[0][prompt_tok_len:]
        answer = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        n_gen_tok = int(gen_ids.shape[0])
        n_chars = len(answer)
        has_bracket = bool(BRACKET_CITATION_RE.search(answer))
        has_any_dieu = bool(ANY_DIEU_RE.search(answer))

        latencies.append(elapsed)
        char_lens.append(n_chars)
        tok_lens.append(n_gen_tok)
        if has_bracket:
            bracket_hits += 1
        if has_any_dieu:
            any_dieu_hits += 1

        cat_stats[cat]["n"] += 1
        cat_stats[cat]["bracket"] += int(has_bracket)
        cat_stats[cat]["any_dieu"] += int(has_any_dieu)
        cat_stats[cat]["chars"].append(n_chars)
        cat_stats[cat]["lat"].append(elapsed)

        print(
            f"[{label}] ({idx:02d}/{len(val_rows)}) {qid} [{cat}] | "
            f"bracket_cite={has_bracket} | any_dieu={has_any_dieu} | "
            f"chars={n_chars} | toks={n_gen_tok} | lat={elapsed:.2f}s"
        )

        per_sample.append(
            {
                "id": qid,
                "category": cat,
                "has_bracket_citation": has_bracket,
                "has_any_dieu": has_any_dieu,
                "char_len": n_chars,
                "token_len": n_gen_tok,
                "latency_s": round(elapsed, 3),
                "chosen_char_len": len(str(row["chosen"]).strip()),
                "rejected_char_len": len(str(row["rejected"]).strip()),
                "response": answer,
            }
        )

    n = len(val_rows)
    total_toks = sum(tok_lens)
    total_time = sum(latencies)
    chosen_mean_chars = statistics.mean(len(str(r["chosen"]).strip()) for r in val_rows)
    rejected_mean_chars = statistics.mean(len(str(r["rejected"]).strip()) for r in val_rows)
    mean_chars = statistics.mean(char_lens)

    by_category = {}
    for cat, st in sorted(cat_stats.items()):
        by_category[cat] = {
            "count": st["n"],
            "bracket_citation_rate": round(st["bracket"] / st["n"], 4),
            "any_dieu_rate": round(st["any_dieu"] / st["n"], 4),
            "avg_char_len": round(statistics.mean(st["chars"]), 1),
            "avg_latency_s": round(statistics.mean(st["lat"]), 3),
        }

    summary = {
        "n_samples": n,
        "bracket_citation_count": bracket_hits,
        "bracket_citation_rate": round(bracket_hits / n, 4),
        "any_dieu_count": any_dieu_hits,
        "any_dieu_rate": round(any_dieu_hits / n, 4),
        "avg_char_len": round(mean_chars, 1),
        "median_char_len": round(statistics.median(char_lens), 1),
        "avg_token_len": round(statistics.mean(tok_lens), 1),
        "median_token_len": round(statistics.median(tok_lens), 1),
        "length_ratio_vs_val_chosen": round(mean_chars / max(chosen_mean_chars, 1.0), 3),
        "length_ratio_vs_val_rejected": round(mean_chars / max(rejected_mean_chars, 1.0), 3),
        "avg_latency_s": round(statistics.mean(latencies), 3),
        "median_latency_s": round(statistics.median(latencies), 3),
        "throughput_tok_per_s": round(total_toks / max(total_time, 1e-6), 2),
        "by_category": by_category,
    }
    return {"summary": summary, "samples": per_sample}


def run_head_to_head_eval(
    args: argparse.Namespace,
    tokenizer: Any,
    val_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("STAGE 2: HEAD-TO-HEAD EVAL (Base Qwen2.5-7B-Instruct vs DPO Adapter)")
    print("=" * 72)

    # 1. Base model (4-bit NF4 bf16, no adapter)
    base_model = load_quantized_base_model(args.model)
    base_res = generate_validation_responses(
        model=base_model,
        tokenizer=tokenizer,
        val_rows=val_rows,
        max_prompt_tokens=args.max_prompt_length,
        max_new_tokens=args.max_new_tokens,
        label="BASE",
    )

    # 2. DPO model (same 4-bit base + best saved LoRA adapter from Drive)
    if not args.adapter_out.exists():
        raise FileNotFoundError(f"DPO adapter not found at {args.adapter_out}")
    dpo_model = PeftModel.from_pretrained(base_model, str(args.adapter_out))
    dpo_res = generate_validation_responses(
        model=dpo_model,
        tokenizer=tokenizer,
        val_rows=val_rows,
        max_prompt_tokens=args.max_prompt_length,
        max_new_tokens=args.max_new_tokens,
        label="DPO",
    )

    del dpo_model
    del base_model
    cleanup_cuda()

    bs = base_res["summary"]
    ds = dpo_res["summary"]
    val_chosen_bracket = sum(1 for r in val_rows if BRACKET_CITATION_RE.search(r["chosen"])) / len(val_rows)
    val_rejected_bracket = sum(1 for r in val_rows if BRACKET_CITATION_RE.search(r["rejected"])) / len(val_rows)
    val_chosen_chars = statistics.mean(len(str(r["chosen"]).strip()) for r in val_rows)
    val_rejected_chars = statistics.mean(len(str(r["rejected"]).strip()) for r in val_rows)

    delta = {
        "bracket_citation_rate_diff": round(ds["bracket_citation_rate"] - bs["bracket_citation_rate"], 4),
        "any_dieu_rate_diff": round(ds["any_dieu_rate"] - bs["any_dieu_rate"], 4),
        "avg_char_len_diff": round(ds["avg_char_len"] - bs["avg_char_len"], 1),
        "avg_char_len_ratio_dpo_vs_base": round(ds["avg_char_len"] / max(bs["avg_char_len"], 1.0), 3),
        "avg_token_len_diff": round(ds["avg_token_len"] - bs["avg_token_len"], 1),
        "avg_latency_s_diff": round(ds["avg_latency_s"] - bs["avg_latency_s"], 3),
        "length_bias_check_passed": bool(ds["avg_char_len"] / max(bs["avg_char_len"], 1.0) <= 1.5),
    }

    return {
        "val_reference_stats": {
            "n_samples": len(val_rows),
            "chosen_bracket_citation_rate": round(val_chosen_bracket, 4),
            "rejected_bracket_citation_rate": round(val_rejected_bracket, 4),
            "chosen_avg_char_len": round(val_chosen_chars, 1),
            "rejected_avg_char_len": round(val_rejected_chars, 1),
        },
        "base": base_res,
        "dpo": dpo_res,
        "delta_dpo_minus_base": delta,
    }


def print_summary_table(report: dict[str, Any]) -> None:
    tr = report.get("training") or {}
    ev = report["head_to_head_eval"]
    bs = ev["base"]["summary"]
    ds = ev["dpo"]["summary"]
    dl = ev["delta_dpo_minus_base"]
    ref = ev["val_reference_stats"]

    print("\n" + "=" * 84)
    print("TRACK 2 SUMMARY: Qwen/Qwen2.5-7B-Instruct (Base vs QLoRA+DPO on GPU L4 bf16)")
    print("=" * 84)
    if tr:
        fe = tr.get("final_best_eval_metrics") or {}
        print(
            f"Training: {tr.get('global_steps')} steps | {tr.get('train_runtime_minutes')} min | "
            f"Peak VRAM: {tr.get('peak_vram_gb')} GB | Best eval_loss: {tr.get('best_eval_loss')} | "
            f"Eval reward acc: {fe.get('eval_rewards/accuracies')} | Margin: {fe.get('eval_rewards/margins')}"
        )
    print("-" * 84)
    print(f"{'Metric':<42} | {'Base Qwen2.5-7B':>16} | {'DPO Qwen2.5-7B':>16}")
    print("-" * 84)
    print(
        f"{'Bracket Citation [...Điều...] Rate':<42} | "
        f"{bs['bracket_citation_rate']*100:>11.1f}% ({bs['bracket_citation_count']:>2}/{bs['n_samples']}) | "
        f"{ds['bracket_citation_rate']*100:>11.1f}% ({ds['bracket_citation_count']:>2}/{ds['n_samples']})"
    )
    print(
        f"{'Any Article (Điều X) Rate':<42} | "
        f"{bs['any_dieu_rate']*100:>11.1f}% ({bs['any_dieu_count']:>2}/{bs['n_samples']}) | "
        f"{ds['any_dieu_rate']*100:>11.1f}% ({ds['any_dieu_count']:>2}/{ds['n_samples']})"
    )
    print(f"{'Avg Response Length (chars)':<42} | {bs['avg_char_len']:>16.1f} | {ds['avg_char_len']:>16.1f}")
    print(f"{'Avg Response Length (tokens)':<42} | {bs['avg_token_len']:>16.1f} | {ds['avg_token_len']:>16.1f}")
    print(
        f"{'Length Ratio vs Val Chosen':<42} | "
        f"{bs['length_ratio_vs_val_chosen']:>16.3f} | {ds['length_ratio_vs_val_chosen']:>16.3f}"
    )
    print(f"{'Avg Inference Latency (s/câu)':<42} | {bs['avg_latency_s']:>16.3f} | {ds['avg_latency_s']:>16.3f}")
    print(f"{'Throughput (tokens/s)':<42} | {bs['throughput_tok_per_s']:>16.2f} | {ds['throughput_tok_per_s']:>16.2f}")
    print("-" * 84)
    print(
        f"Val Reference (Gold Chosen): bracket_cite={ref['chosen_bracket_citation_rate']*100:.1f}%, "
        f"avg_chars={ref['chosen_avg_char_len']:.1f} | "
        f"DPO/Base Length Ratio={dl['avg_char_len_ratio_dpo_vs_base']:.3f}x "
        f"(anti-length-bias OK: {dl['length_bias_check_passed']})"
    )
    print("=" * 84)


def main() -> None:
    args = parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    set_seed(args.seed)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    gpu_vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    print(f"Device: {gpu_name} ({gpu_vram_gb} GB) | bf16_supported={torch.cuda.is_bf16_supported()}")

    train_rows = load_jsonl(args.train_file)
    val_rows = load_jsonl(args.val_file)
    print(f"Loaded DPO dataset: train={len(train_rows)}, val={len(val_rows)}, total={len(train_rows) + len(val_rows)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    training_report: dict[str, Any] = {}
    if not args.skip_train:
        training_report = train_dpo(args, tokenizer, train_rows, val_rows)

    eval_report = run_head_to_head_eval(args, tokenizer, val_rows)

    full_report = {
        "hardware": {
            "gpu_name": gpu_name,
            "gpu_vram_gb": gpu_vram_gb,
            "bf16_supported": bool(torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else False,
            "torch_version": torch.__version__,
        },
        "config": {
            "base_model": args.model,
            "quantization": {
                "load_in_4bit": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_compute_dtype": "bfloat16",
                "bnb_4bit_use_double_quant": True,
            },
            "lora": {
                "r": 16,
                "lora_alpha": 32,
                "lora_dropout": 0.05,
                "bias": "none",
                "target_modules": TARGET_LINEAR_MODULES,
            },
            "dpo": {
                "bf16": True,
                "fp16": False,
                "optim": "paged_adamw_8bit",
                "beta": args.beta,
                "learning_rate": args.lr,
                "lr_scheduler_type": "cosine",
                "warmup_steps_ratio": 0.1,
                "num_train_epochs": args.epochs,
                "per_device_train_batch_size": args.batch_size,
                "gradient_accumulation_steps": args.grad_accum,
                "effective_batch_size": args.batch_size * args.grad_accum,
                "max_length": args.max_length,
                "max_prompt_length": args.max_prompt_length,
                "eval_strategy": "epoch",
                "save_strategy": "epoch",
                "load_best_model_at_end": True,
                "seed": args.seed,
            },
            "dataset": {
                "train_file": str(args.train_file),
                "val_file": str(args.val_file),
                "train_count": len(train_rows),
                "val_count": len(val_rows),
                "anti_length_bias_threshold": "<= 2.5",
            },
            "outputs": {
                "adapter_dir": str(args.adapter_out),
                "report_json": str(args.report_out),
            },
        },
        "training": training_report,
        "head_to_head_eval": eval_report,
    }

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full DPO training & eval report -> {args.report_out}")
    print_summary_table(full_report)


if __name__ == "__main__":
    main()
