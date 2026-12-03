"""Sample GPU Training Script for Self-Improving DPO Fine-Tuning (HuggingFace TRL + LoRA).

Usage on a CUDA GPU machine (e.g. Google Colab A100 / L4 or local RTX 3090/4090):
    pip install trl peft transformers bitsandbytes accelerate
    python scripts/train_dpo_trl.py --dataset data/dpo/ictu_dpo_pairs.jsonl --model Qwen/Qwen2.5-3B-Instruct
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a LoRA DPO model on ICTU self-correction pairs.")
    parser.add_argument("--dataset", type=Path, default=Path("data/dpo/ictu_dpo_pairs.jsonl"))
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--output-dir", type=Path, default=Path("models/ictu_dpo_lora"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=2)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    if not args.dataset.exists():
        raise FileNotFoundError(
            f"DPO dataset not found: {args.dataset}. Run `uv run python -m src.evaluation.dpo_exporter` first."
        )

    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    ds: Any = load_dataset("json", data_files=str(args.dataset), split="train")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model, device_map="auto")
    peft_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    dpo_cfg = DPOConfig(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        beta=args.beta,
        logging_steps=5,
        save_strategy="epoch",
        bf16=True,
    )

    trainer = DPOTrainer(
        model=model,
        args=dpo_cfg,
        train_dataset=ds,
        processing_class=tokenizer,
        peft_config=peft_cfg,
    )
    trainer.train()
    trainer.save_model(str(args.output_dir))
    print(f"Saved DPO LoRA adapter -> {args.output_dir}")


if __name__ == "__main__":
    main()
