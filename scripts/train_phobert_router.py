"""Track 1: Fine-tune & benchmark vinai/phobert-base-v2 as a 4-class Adaptive Router.

Leakage-free protocol:
- Uses ONLY the NFC-normalized `question` field (identical input to LinearSVC baseline).
- Strictly excludes `category`, `ground_truth`, `user_profile`, and `chat_history`.
- Uses fixed splits: train (125), validation (25), test (30).
- Uses Class-Weighted Cross-Entropy Loss computed strictly from the train split.
- Selects best checkpoint by `eval_loss` (since validation has 0 DIRECT samples).
- Sweeps softmax confidence thresholds [0.50 .. 0.90, step 0.05] on validation.jsonl.
- Evaluates hold-out test.jsonl (Accuracy, Macro-F1, Per-class F1, 4x4 Confusion Matrix).
- Benchmarks batch_size=1 inference latency (mean & P95 ms/query) on GPU T4 and CPU.
- Persists best model + tokenizer + JSON benchmark report to Google Drive.
"""

from __future__ import annotations

import json
import os
import random
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_NAME = "vinai/phobert-base-v2"
SEED = 42
MAX_LENGTH = 256
LABELS = ["DEEP_HYPOTHESIS", "DIRECT", "GRAPH_TRAVERSAL", "HYBRID_SEARCH"]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for idx, label in enumerate(LABELS)}

REPO_DIR = Path("/content/ictu-adaptive-graphrag")
DATA_DIR = REPO_DIR / "exports" / "ictu_multihop_legalqa"
LINEAR_SVC_BENCHMARK_PATH = REPO_DIR / "results" / "local_router_benchmark.json"

LOCAL_CKPT_DIR = Path("/content/phobert_router_checkpoints")
DRIVE_BASE = Path("/content/drive/MyDrive/ictu-graphrag-train")
DRIVE_MODEL_DIR = DRIVE_BASE / "models" / "phobert_router"
DRIVE_BENCHMARK_PATH = DRIVE_BASE / "results" / "phobert_router_benchmark.json"

THRESHOLDS = [round(0.50 + 0.05 * i, 2) for i in range(9)]  # 0.50 .. 0.90


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    set_seed(seed)


def normalize_question(text: str) -> str:
    """NFC-normalize and collapse whitespace (preserves case for cased PhoBERT-v2)."""
    return " ".join(unicodedata.normalize("NFC", text or "").strip().split())


def load_split(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        q = normalize_question(str(item.get("question", "")))
        strat = str(item.get("expected_strategy", "")).strip().upper()
        if not q or strat not in LABEL2ID:
            raise ValueError(f"Invalid record in {path}: id={item.get('id')} strat={strat}")
        rows.append(
            {
                "id": str(item.get("id", "")),
                "text": q,
                "label": LABEL2ID[strat],
                "label_name": strat,
            }
        )
    return rows


class WeightedLossTrainer(Trainer):
    """HuggingFace Trainer with Class-Weighted Cross-Entropy Loss."""

    def __init__(self, *args: Any, class_weights: torch.Tensor, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor | Any],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Any]:
        labels = inputs.get("labels")
        outputs = model(**{k: v for k, v in inputs.items() if k != "labels"})
        logits = outputs.logits
        loss_fct = nn.CrossEntropyLoss(
            weight=self.class_weights.to(device=logits.device, dtype=torch.float32)
        )
        loss = loss_fct(logits.float().view(-1, logits.size(-1)), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred: Any) -> dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = float(accuracy_score(labels, preds))
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(labels, preds, average="weighted", zero_division=0))
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
    }


@torch.no_grad()
def predict_probs(
    model: nn.Module,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    use_fp16: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_all: list[np.ndarray] = []
    batch_size = 32
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        enc = tokenizer(
            batch_texts,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=True,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        if use_fp16 and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(**enc).logits
        else:
            logits = model(**enc).logits
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        probs_all.append(probs)
    probs_arr = np.concatenate(probs_all, axis=0)
    preds_arr = np.argmax(probs_arr, axis=-1)
    return preds_arr, probs_arr


def sweep_thresholds(
    preds: np.ndarray,
    probs: np.ndarray,
    gold: np.ndarray,
    thresholds: list[float] = THRESHOLDS,
) -> list[dict[str, Any]]:
    n = len(gold)
    confs = probs[np.arange(n), preds]
    rows: list[dict[str, Any]] = []
    for thr in thresholds:
        mask = confs >= thr
        local_count = int(mask.sum())
        escalated_count = n - local_count
        local_acc = (
            round(float((preds[mask] == gold[mask]).mean()), 4)
            if local_count > 0
            else None
        )
        rows.append(
            {
                "threshold": round(float(thr), 2),
                "total_val_samples": n,
                "local_count": local_count,
                "escalated_count": escalated_count,
                "coverage": round(local_count / n, 4),
                "escalation_rate": round(escalated_count / n, 4),
                "local_accuracy": local_acc,
            }
        )
    return rows


@torch.no_grad()
def benchmark_latency(
    model: nn.Module,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    use_fp16: bool = False,
    warmup: int = 5,
    repeats: int = 3,
) -> dict[str, Any]:
    model.to(device)
    model.eval()

    def _infer_one(q: str) -> int:
        enc = tokenizer(
            q,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        if use_fp16 and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(**enc).logits
        else:
            logits = model(**enc).logits
        probs = torch.softmax(logits.float(), dim=-1)
        return int(torch.argmax(probs, dim=-1).item())

    # Warmup
    for i in range(warmup):
        _infer_one(texts[i % len(texts)])
    if device.type == "cuda":
        torch.cuda.synchronize()

    latencies_ms: list[float] = []
    for _ in range(repeats):
        for q in texts:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _infer_one(q)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=float)
    return {
        "device": str(device),
        "precision": "fp16" if (use_fp16 and device.type == "cuda") else "fp32",
        "batch_size": 1,
        "num_runs": int(arr.size),
        "mean_ms": round(float(np.mean(arr)), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "min_ms": round(float(np.min(arr)), 4),
        "max_ms": round(float(np.max(arr)), 4),
    }


def main() -> None:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    seed_everything(SEED)

    device_gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device_gpu} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # 1. Load fixed splits (question-only, zero leakage)
    train_rows = load_split(DATA_DIR / "train.jsonl")
    val_rows = load_split(DATA_DIR / "validation.jsonl")
    test_rows = load_split(DATA_DIR / "test.jsonl")

    train_counts = Counter(r["label"] for r in train_rows)
    val_counts = Counter(r["label"] for r in val_rows)
    test_counts = Counter(r["label"] for r in test_rows)

    print(f"Loaded splits: train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}")
    print("Train class distribution:", {ID2LABEL[k]: train_counts.get(k, 0) for k in range(len(LABELS))})
    print("Val class distribution:  ", {ID2LABEL[k]: val_counts.get(k, 0) for k in range(len(LABELS))})
    print("Test class distribution: ", {ID2LABEL[k]: test_counts.get(k, 0) for k in range(len(LABELS))})

    # Compute inverse-frequency balanced class weights strictly on train split
    n_train = len(train_rows)
    num_classes = len(LABELS)
    class_weight_list = [
        round(n_train / (num_classes * max(train_counts[c], 1)), 6)
        for c in range(num_classes)
    ]
    class_weights_dict = {ID2LABEL[c]: class_weight_list[c] for c in range(num_classes)}
    class_weights_tensor = torch.tensor(class_weight_list, dtype=torch.float32)
    print("Class weights (train inverse-freq):", class_weights_dict)

    # 2. Tokenize datasets
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize_fn(batch: dict[str, Any]) -> dict[str, Any]:
        return tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH)

    train_ds = Dataset.from_list([{"text": r["text"], "label": r["label"]} for r in train_rows]).map(
        tokenize_fn, batched=True, remove_columns=["text"]
    )
    val_ds = Dataset.from_list([{"text": r["text"], "label": r["label"]} for r in val_rows]).map(
        tokenize_fn, batched=True, remove_columns=["text"]
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_classes,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    if LOCAL_CKPT_DIR.exists():
        import shutil
        shutil.rmtree(LOCAL_CKPT_DIR)

    training_args = TrainingArguments(
        output_dir=str(LOCAL_CKPT_DIR),
        learning_rate=3e-5,
        weight_decay=0.01,
        warmup_steps=0.1,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=15,
        fp16=torch.cuda.is_available(),
        bf16=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        seed=SEED,
        data_seed=SEED,
        report_to="none",
        disable_tqdm=True,
    )

    trainer = WeightedLossTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=4)],
        class_weights=class_weights_tensor,
    )

    t_train_start = time.perf_counter()
    train_result = trainer.train()
    train_elapsed_s = round(time.perf_counter() - t_train_start, 2)
    print(f"Training completed in {train_elapsed_s}s | best_metric(eval_loss)={trainer.state.best_metric} | best_ckpt={trainer.state.best_model_checkpoint}")

    # Extract per-epoch history
    epoch_history = [
        {k: (round(v, 4) if isinstance(v, float) else v) for k, v in log.items()}
        for log in trainer.state.log_history
        if "eval_loss" in log
    ]

    # 3. Save best model + tokenizer to Google Drive
    DRIVE_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(DRIVE_MODEL_DIR))
    tokenizer.save_pretrained(str(DRIVE_MODEL_DIR))
    print(f"Saved best model & tokenizer -> {DRIVE_MODEL_DIR}")

    # Reload best model cleanly from Drive to verify persistence & run evaluation
    best_model = AutoModelForSequenceClassification.from_pretrained(str(DRIVE_MODEL_DIR))
    best_tokenizer = AutoTokenizer.from_pretrained(str(DRIVE_MODEL_DIR))
    best_model.to(device_gpu)

    # 4. Validation evaluation & Cascade threshold sweep
    val_texts = [r["text"] for r in val_rows]
    val_gold = np.asarray([r["label"] for r in val_rows], dtype=int)
    val_preds, val_probs = predict_probs(
        best_model, best_tokenizer, val_texts, device=device_gpu, use_fp16=torch.cuda.is_available()
    )
    val_acc = round(float(accuracy_score(val_gold, val_preds)), 4)
    val_macro_f1 = round(float(f1_score(val_gold, val_preds, average="macro", zero_division=0)), 4)
    val_sweep = sweep_thresholds(val_preds, val_probs, val_gold, thresholds=THRESHOLDS)

    # 5. Hold-out Test evaluation (30 samples)
    test_texts = [r["text"] for r in test_rows]
    test_gold = np.asarray([r["label"] for r in test_rows], dtype=int)
    test_preds, test_probs = predict_probs(
        best_model, best_tokenizer, test_texts, device=device_gpu, use_fp16=torch.cuda.is_available()
    )
    test_acc = round(float(accuracy_score(test_gold, test_preds)), 4)
    test_macro_f1 = round(float(f1_score(test_gold, test_preds, average="macro", zero_division=0)), 4)
    test_weighted_f1 = round(float(f1_score(test_gold, test_preds, average="weighted", zero_division=0)), 4)
    test_cls_report = classification_report(
        test_gold,
        test_preds,
        labels=list(range(num_classes)),
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )
    test_cm = confusion_matrix(test_gold, test_preds, labels=list(range(num_classes))).tolist()

    misclassified_test = []
    for idx, (row, p, g) in enumerate(zip(test_rows, test_preds, test_gold)):
        if int(p) != int(g):
            misclassified_test.append(
                {
                    "id": row["id"],
                    "question": row["text"],
                    "true_label": ID2LABEL[int(g)],
                    "pred_label": ID2LABEL[int(p)],
                    "pred_confidence": round(float(test_probs[idx, int(p)]), 4),
                    "true_prob": round(float(test_probs[idx, int(g)]), 4),
                }
            )

    # 6. Latency benchmark (batch_size=1) on GPU T4 and CPU
    print("Benchmarking latency on GPU T4 (batch_size=1)...")
    gpu_latency = (
        benchmark_latency(
            best_model,
            best_tokenizer,
            test_texts,
            device=torch.device("cuda"),
            use_fp16=True,
            warmup=10,
            repeats=5,
        )
        if torch.cuda.is_available()
        else None
    )

    print("Benchmarking latency on CPU (batch_size=1)...")
    cpu_latency = benchmark_latency(
        best_model,
        best_tokenizer,
        test_texts,
        device=torch.device("cpu"),
        use_fp16=False,
        warmup=5,
        repeats=2,
    )

    # 7. Load LinearSVC baseline for direct comparison
    linear_svc_ref = (
        json.loads(LINEAR_SVC_BENCHMARK_PATH.read_text(encoding="utf-8"))
        if LINEAR_SVC_BENCHMARK_PATH.exists()
        else {}
    )

    benchmark: dict[str, Any] = {
        "model_name": MODEL_NAME,
        "saved_model_dir": str(DRIVE_MODEL_DIR),
        "input_fields_used": ["question (NFC-normalized, cased)"],
        "excluded_fields": ["category", "ground_truth", "user_profile", "chat_history"],
        "classes": LABELS,
        "training_config": {
            "seed": SEED,
            "max_length": MAX_LENGTH,
            "fp16": torch.cuda.is_available(),
            "bf16": False,
            "learning_rate": 3e-5,
            "weight_decay": 0.01,
            "warmup_ratio": 0.1,
            "per_device_train_batch_size": 16,
            "num_train_epochs_max": 15,
            "early_stopping_patience": 4,
            "metric_for_best_model": "eval_loss",
            "loss": "Class-Weighted CrossEntropyLoss (inverse frequency on train)",
            "class_weights": class_weights_dict,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        },
        "training_summary": {
            "train_samples": len(train_rows),
            "validation_samples": len(val_rows),
            "test_samples": len(test_rows),
            "train_class_counts": {ID2LABEL[k]: train_counts.get(k, 0) for k in range(num_classes)},
            "validation_class_counts": {ID2LABEL[k]: val_counts.get(k, 0) for k in range(num_classes)},
            "test_class_counts": {ID2LABEL[k]: test_counts.get(k, 0) for k in range(num_classes)},
            "epochs_trained": round(float(trainer.state.epoch or 0.0), 2),
            "best_eval_loss": round(float(trainer.state.best_metric), 4) if trainer.state.best_metric is not None else None,
            "train_time_seconds": train_elapsed_s,
            "epoch_history": epoch_history,
        },
        "validation_metrics": {
            "accuracy": val_acc,
            "macro_f1_present_classes": val_macro_f1,
            "note": "validation.jsonl contains 0 DIRECT samples; macro_f1 reflects present classes.",
            "threshold_sweep": val_sweep,
        },
        "holdout_test_metrics": {
            "samples": len(test_rows),
            "accuracy": test_acc,
            "macro_f1": test_macro_f1,
            "weighted_f1": test_weighted_f1,
            "classification_report": test_cls_report,
            "confusion_matrix": {
                "labels": LABELS,
                "matrix": test_cm,
            },
            "misclassified_samples": misclassified_test,
        },
        "latency_benchmark": {
            "gpu_t4_fp16": gpu_latency,
            "cpu_fp32": cpu_latency,
        },
        "comparison_vs_linear_svc": {
            "linear_svc": {
                "holdout_test_accuracy": linear_svc_ref.get("holdout_test_accuracy"),
                "holdout_test_macro_f1": linear_svc_ref.get("holdout_test_macro_f1"),
                "per_class_f1": {
                    lbl: round(
                        float(
                            linear_svc_ref.get("holdout_classification_report", {})
                            .get(lbl, {})
                            .get("f1-score", 0.0)
                        ),
                        4,
                    )
                    for lbl in LABELS
                },
                "cpu_avg_latency_ms": linear_svc_ref.get("avg_inference_latency_ms"),
            },
            "phobert_v2": {
                "holdout_test_accuracy": test_acc,
                "holdout_test_macro_f1": test_macro_f1,
                "per_class_f1": {
                    lbl: round(float(test_cls_report[lbl]["f1-score"]), 4) for lbl in LABELS
                },
                "gpu_t4_mean_latency_ms": gpu_latency["mean_ms"] if gpu_latency else None,
                "gpu_t4_p95_latency_ms": gpu_latency["p95_ms"] if gpu_latency else None,
                "cpu_mean_latency_ms": cpu_latency["mean_ms"],
                "cpu_p95_latency_ms": cpu_latency["p95_ms"],
            },
        },
    }

    DRIVE_BENCHMARK_PATH.parent.mkdir(parents=True, exist_ok=True)
    DRIVE_BENCHMARK_PATH.write_text(json.dumps(benchmark, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved benchmark JSON -> {DRIVE_BENCHMARK_PATH}")

    # Print concise summary to stdout
    print("\n=== VALIDATION THRESHOLD SWEEP (n=25) ===")
    print(f"{'Thr':>6} | {'Local':>5} | {'Esc':>4} | {'Coverage':>8} | {'Local Acc':>9}")
    for row in val_sweep:
        acc_str = f"{row['local_accuracy']:.4f}" if row["local_accuracy"] is not None else "   N/A"
        print(
            f"{row['threshold']:>6.2f} | {row['local_count']:>5d} | {row['escalated_count']:>4d} | "
            f"{row['coverage']*100:>7.1f}% | {acc_str:>9}"
        )

    print("\n=== HOLDOUT TEST (n=30) ===")
    print(f"Accuracy: {test_acc:.4f} | Macro-F1: {test_macro_f1:.4f} | Weighted-F1: {test_weighted_f1:.4f}")
    print("Confusion Matrix (rows=true, cols=pred):", LABELS)
    for lbl, r in zip(LABELS, test_cm):
        print(f"  {lbl:<16}: {r}")
    print("Per-class F1:", {lbl: round(test_cls_report[lbl]["f1-score"], 4) for lbl in LABELS})
    print("GPU T4 latency:", gpu_latency)
    print("CPU latency:   ", cpu_latency)


if __name__ == "__main__":
    main()
