"""Local Adaptive Router Trainer (TF-IDF Word + Char N-gram FeatureUnion + LogisticRegression / LinearSVC).

Trains an ultra-low-latency Vietnamese query router (< 2 ms/query, zero LLM tokens)
using 5-fold Stratified Cross-Validation, persists the best model to
``models/local_router.joblib``, and writes evaluation metrics to
``results/local_router_benchmark.json``.
"""

from __future__ import annotations

import argparse
import json
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

DEFAULT_MODEL_PATH = Path("models/local_router.joblib")
DEFAULT_BENCHMARK_PATH = Path("results/local_router_benchmark.json")

_CACHED_ROUTER_MODEL: Any | None = None
_CACHED_ROUTER_PATH: Path | None = None


def _normalize_query(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text or "").strip().lower().split())


def _build_pipeline(classifier_name: str) -> Pipeline:
    features = FeatureUnion(
        [
            ("word_tfidf", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ("char_tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)),
        ]
    )
    if classifier_name == "linear_svc":
        clf: Any = LinearSVC(C=1.0, class_weight="balanced", random_state=42)
    else:
        clf = LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=42)
    return Pipeline([("features", features), ("clf", clf)])


def load_training_samples(dataset_path: Path) -> tuple[list[str], list[str]]:
    """Load ``(questions, expected_strategies)`` from a JSONL benchmark file."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    texts: list[str] = []
    labels: list[str] = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        q = _normalize_query(str(item.get("question", "")))
        strat = str(item.get("expected_strategy", "")).strip().upper()
        if q and strat:
            texts.append(q)
            labels.append(strat)
    return texts, labels


DEFAULT_SWEEP_THRESHOLDS: tuple[float, ...] = (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90)


def sweep_confidence_thresholds(
    model: Any,
    val_texts: list[str],
    val_labels: list[str],
    thresholds: tuple[float, ...] = DEFAULT_SWEEP_THRESHOLDS,
) -> list[dict[str, Any]]:
    """Sweep confidence thresholds on validation split to measure local coverage vs accuracy."""
    n = len(val_texts)
    if n == 0:
        return []
    scored = [
        (*_calibrated_confidence_from_model(model, q), gold)
        for q, gold in zip(val_texts, val_labels, strict=True)
    ]
    rows: list[dict[str, Any]] = []
    for thr in thresholds:
        local_items = [(pred, gold) for pred, conf, _margin, gold in scored if conf >= thr]
        local_count = len(local_items)
        escalated_count = n - local_count
        local_acc: float | None = (
            round(sum(1 for p, g in local_items if p == g) / local_count, 4)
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


def train_local_router(
    dataset_path: Path = Path("exports/ictu_multihop_legalqa/train.jsonl"),
    model_out: Path = DEFAULT_MODEL_PATH,
    benchmark_out: Path = DEFAULT_BENCHMARK_PATH,
    n_splits: int = 5,
    val_dataset_path: Path | None = None,
    test_dataset_path: Path | None = None,
) -> dict[str, Any]:
    """Train & compare LogisticRegression vs LinearSVC via Stratified K-Fold CV, saving the best model.

    If ``test_dataset_path`` is provided and exists, evaluates the fitted model on the unseen
    hold-out test split and records both CV and hold-out metrics to prevent data leakage.
    """
    texts, labels = load_training_samples(dataset_path)
    if len(texts) < 6 or len(set(labels)) < 2:
        raise ValueError("Need at least 6 labeled samples across >= 2 strategy classes to train local router.")

    min_class_count = min(Counter(labels).values())
    effective_splits = max(2, min(n_splits, min_class_count))
    cv = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=42)

    candidates_report: dict[str, dict[str, Any]] = {}
    best_name = ""
    best_macro_f1 = -1.0
    best_preds: np.ndarray | None = None

    for name in ("logistic_regression", "linear_svc"):
        pipe = _build_pipeline(name)
        preds = cross_val_predict(pipe, texts, labels, cv=cv)
        acc = round(float(accuracy_score(labels, preds)), 4)
        macro_f1 = round(float(f1_score(labels, preds, average="macro", zero_division=0)), 4)
        candidates_report[name] = {
            "accuracy": acc,
            "macro_f1": macro_f1,
            "cv_folds": effective_splits,
        }
        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_name = name
            best_preds = preds

    # Fit winning pipeline on full training set
    best_pipeline = _build_pipeline(best_name)
    best_pipeline.fit(texts, labels)

    # Measure average single-query inference latency (ms)
    t0 = time.perf_counter()
    for q in texts:
        best_pipeline.predict([q])
    avg_latency_ms = round(((time.perf_counter() - t0) * 1000.0) / max(len(texts), 1), 4)

    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_out)

    cls_report = classification_report(
        labels,
        best_preds if best_preds is not None else labels,
        output_dict=True,
        zero_division=0,
    )
    benchmark: dict[str, Any] = {
        "best_model": best_name,
        "train_dataset": dataset_path.as_posix(),
        "num_samples": len(texts),
        "classes": sorted(set(labels)),
        "cv_folds": effective_splits,
        "cv_accuracy": candidates_report[best_name]["accuracy"],
        "cv_macro_f1": candidates_report[best_name]["macro_f1"],
        "accuracy": candidates_report[best_name]["accuracy"],
        "macro_f1": candidates_report[best_name]["macro_f1"],
        "avg_inference_latency_ms": avg_latency_ms,
        "candidates": candidates_report,
        "classification_report": cls_report,
        "model_path": model_out.as_posix(),
    }

    if val_dataset_path is not None and val_dataset_path.exists():
        val_texts, val_labels = load_training_samples(val_dataset_path)
        if val_texts:
            benchmark["validation_dataset"] = val_dataset_path.as_posix()
            benchmark["validation_samples"] = len(val_texts)
            benchmark["validation_threshold_sweep"] = sweep_confidence_thresholds(
                best_pipeline,
                val_texts,
                val_labels,
            )

    if test_dataset_path is not None and test_dataset_path.exists():
        test_texts, test_labels = load_training_samples(test_dataset_path)
        if test_texts:
            test_preds = best_pipeline.predict(test_texts)
            holdout_acc = round(float(accuracy_score(test_labels, test_preds)), 4)
            holdout_f1 = round(float(f1_score(test_labels, test_preds, average="macro", zero_division=0)), 4)
            benchmark["holdout_test_dataset"] = test_dataset_path.as_posix()
            benchmark["holdout_test_samples"] = len(test_texts)
            benchmark["holdout_test_accuracy"] = holdout_acc
            benchmark["holdout_test_macro_f1"] = holdout_f1
            benchmark["holdout_classification_report"] = classification_report(
                test_labels,
                test_preds,
                output_dict=True,
                zero_division=0,
            )

    benchmark_out.parent.mkdir(parents=True, exist_ok=True)
    benchmark_out.write_text(json.dumps(benchmark, ensure_ascii=False, indent=2), encoding="utf-8")
    return benchmark


def load_local_router(model_path: Path = DEFAULT_MODEL_PATH) -> Any | None:
    """Load and cache the trained joblib local router pipeline if present on disk."""
    global _CACHED_ROUTER_MODEL, _CACHED_ROUTER_PATH
    if not model_path.exists():
        return None
    if _CACHED_ROUTER_MODEL is not None and _CACHED_ROUTER_PATH == model_path:
        return _CACHED_ROUTER_MODEL
    model = joblib.load(model_path)
    _CACHED_ROUTER_MODEL = model
    _CACHED_ROUTER_PATH = model_path
    return model


def _calibrated_confidence_from_model(model: Any, norm_q: str) -> tuple[str, float, float]:
    """Return ``(predicted_strategy, calibrated_confidence, decision_margin)``."""
    pred = str(model.predict([norm_q])[0]).upper()
    confidence = 0.75
    margin = 0.0

    if hasattr(model, "predict_proba"):
        probs = np.asarray(model.predict_proba([norm_q])[0], dtype=float)
        sorted_p = np.sort(probs)[::-1]
        confidence = float(sorted_p[0])
        margin = float(sorted_p[0] - sorted_p[1]) if sorted_p.size >= 2 else float(sorted_p[0])
    elif hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function([norm_q]), dtype=float).ravel()
        if scores.size == 1:
            margin = float(abs(scores[0]))
            confidence = float(1.0 / (1.0 + np.exp(-2.0 * margin)))
        elif scores.size > 1:
            # Temperature-calibrated softmax + top-2 decision margin for LinearSVC
            sorted_s = np.sort(scores)[::-1]
            margin = float(sorted_s[0] - sorted_s[1])
            temp = 0.5
            shifted = (scores - np.max(scores)) / temp
            exps = np.exp(shifted)
            softmax_conf = float(np.max(exps / np.sum(exps)))
            margin_conf = float(1.0 / (1.0 + np.exp(-2.0 * margin)))
            confidence = 0.5 * softmax_conf + 0.5 * margin_conf

    return pred, round(min(max(confidence, 0.0), 1.0), 4), round(margin, 4)


def predict_local_strategy_detailed(
    query: str,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any] | None:
    """Predict strategy with calibrated confidence, margin, and inference latency (ms)."""
    model = load_local_router(model_path)
    if model is None:
        return None
    t0 = time.perf_counter()
    norm_q = _normalize_query(query)
    pred, confidence, margin = _calibrated_confidence_from_model(model, norm_q)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    return {
        "strategy": pred,
        "confidence": confidence,
        "margin": margin,
        "latency_ms": latency_ms,
    }


def predict_local_strategy(
    query: str,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> tuple[str, float] | None:
    """Predict ``(strategy, confidence)`` using the local TF-IDF router, or ``None`` if unavailable."""
    detailed = predict_local_strategy_detailed(query, model_path=model_path)
    if detailed is None:
        return None
    return str(detailed["strategy"]), float(detailed["confidence"])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Local Adaptive Router (TF-IDF + LogReg/LinearSVC).")
    parser.add_argument("--dataset", type=Path, default=Path("exports/ictu_multihop_legalqa/train.jsonl"))
    parser.add_argument(
        "--val-dataset",
        type=Path,
        default=Path("exports/ictu_multihop_legalqa/validation.jsonl"),
        help="Optional validation JSONL for confidence threshold sweep.",
    )
    parser.add_argument(
        "--test-dataset",
        type=Path,
        default=Path("exports/ictu_multihop_legalqa/test.jsonl"),
        help="Optional hold-out test JSONL for leakage-free evaluation.",
    )
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--benchmark-out", type=Path, default=DEFAULT_BENCHMARK_PATH)
    parser.add_argument("--folds", type=int, default=5)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    report = train_local_router(
        dataset_path=args.dataset,
        model_out=args.model_out,
        benchmark_out=args.benchmark_out,
        n_splits=args.folds,
        val_dataset_path=args.val_dataset,
        test_dataset_path=args.test_dataset,
    )
    holdout_info = ""
    if "holdout_test_accuracy" in report:
        holdout_info = (
            f" | holdout_acc={report['holdout_test_accuracy']} "
            f"| holdout_f1={report['holdout_test_macro_f1']} (n={report['holdout_test_samples']})"
        )
    print(
        f"Trained local router ({report['best_model']}): "
        f"cv_acc={report['cv_accuracy']} | cv_f1={report['cv_macro_f1']}{holdout_info} | "
        f"latency={report['avg_inference_latency_ms']} ms/query -> {report['model_path']}"
    )


if __name__ == "__main__":
    main()
