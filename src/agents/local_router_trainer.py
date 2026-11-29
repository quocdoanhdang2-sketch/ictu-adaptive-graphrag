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


def train_local_router(
    dataset_path: Path = Path("data/eval_dataset/ictu_qa_gold.jsonl"),
    model_out: Path = DEFAULT_MODEL_PATH,
    benchmark_out: Path = DEFAULT_BENCHMARK_PATH,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Train & compare LogisticRegression vs LinearSVC via Stratified K-Fold CV, saving the best model."""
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
    benchmark = {
        "best_model": best_name,
        "num_samples": len(texts),
        "classes": sorted(set(labels)),
        "cv_folds": effective_splits,
        "accuracy": candidates_report[best_name]["accuracy"],
        "macro_f1": candidates_report[best_name]["macro_f1"],
        "avg_inference_latency_ms": avg_latency_ms,
        "candidates": candidates_report,
        "classification_report": cls_report,
        "model_path": model_out.as_posix(),
    }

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


def predict_local_strategy(
    query: str,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> tuple[str, float] | None:
    """Predict ``(strategy, confidence)`` using the local TF-IDF router, or ``None`` if unavailable."""
    model = load_local_router(model_path)
    if model is None:
        return None
    norm_q = _normalize_query(query)
    pred = str(model.predict([norm_q])[0]).upper()
    confidence = 0.75
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([norm_q])[0]
        confidence = round(float(np.max(probs)), 4)
    elif hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function([norm_q]), dtype=float).ravel()
        if scores.size == 1:
            confidence = round(float(1.0 / (1.0 + np.exp(-abs(scores[0])))), 4)
        elif scores.size > 1:
            shifted = scores - np.max(scores)
            exps = np.exp(shifted)
            confidence = round(float(np.max(exps / np.sum(exps))), 4)
    return pred, confidence


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Local Adaptive Router (TF-IDF + LogReg/LinearSVC).")
    parser.add_argument("--dataset", type=Path, default=Path("data/eval_dataset/ictu_qa_gold.jsonl"))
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
    )
    print(
        f"Trained local router ({report['best_model']}): "
        f"accuracy={report['accuracy']} | macro_f1={report['macro_f1']} | "
        f"latency={report['avg_inference_latency_ms']} ms/query -> {report['model_path']}"
    )


if __name__ == "__main__":
    main()
