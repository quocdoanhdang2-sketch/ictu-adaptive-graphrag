"""Open Dataset Packager for ICTU-MultiHop-LegalQA (Axis 5).

Reads ``data/eval_dataset/ictu_qa_gold.jsonl`` (and optional
``results/inter_annotator_agreement.json``), redacts PII (student IDs, emails,
phone numbers) via regex, performs deterministic category-stratified
``train / validation / test`` splitting, and exports a publication-ready
HuggingFace Datasets package under ``exports/ictu_multihop_legalqa/``.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_GOLD_PATH = Path("data/eval_dataset/ictu_qa_gold.jsonl")
DEFAULT_IAA_PATH = Path("results/inter_annotator_agreement.json")
DEFAULT_EXPORT_DIR = Path("exports/ictu_multihop_legalqa")

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+84|0)(?:3|5|7|8|9)(?:[\s.-]?\d){8}(?!\d)")
_STUDENT_ID_RE = re.compile(
    r"\b(?:DTC\d{8,10}|MSSV\s*[:#-]?\s*[A-Z0-9]{6,12}|MSV\s*[:#-]?\s*[A-Z0-9]{6,12})\b",
    re.IGNORECASE,
)


def anonymize_text(text: str) -> tuple[str, int]:
    """Redact emails, Vietnamese phone numbers, and student IDs from text."""
    redactions = 0

    def _sub(pattern: re.Pattern[str], token: str, s: str) -> str:
        nonlocal redactions
        updated, count = pattern.subn(token, s)
        redactions += count
        return updated

    out = _sub(_EMAIL_RE, "[REDACTED_EMAIL]", text)
    out = _sub(_PHONE_RE, "[REDACTED_PHONE]", out)
    out = _sub(_STUDENT_ID_RE, "[REDACTED_STUDENT_ID]", out)
    return out, redactions


def _anonymize_value(value: Any) -> tuple[Any, int]:
    if isinstance(value, str):
        return anonymize_text(value)
    if isinstance(value, list):
        items: list[Any] = []
        total = 0
        for item in value:
            clean_item, count = _anonymize_value(item)
            items.append(clean_item)
            total += count
        return items, total
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        total = 0
        for k, v in value.items():
            clean_v, count = _anonymize_value(v)
            cleaned[k] = clean_v
            total += count
        return cleaned, total
    return value, 0


def anonymize_record(record: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Return a deep-anonymized copy of a dataset record and redaction count."""
    cleaned, count = _anonymize_value(record)
    return dict(cleaned), count


def stratified_split(
    records: list[dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Split records into train/validation/test stratified by ``category``."""
    if not (0.0 < train_ratio < 1.0) or not (0.0 <= val_ratio < 1.0) or (train_ratio + val_ratio >= 1.0):
        raise ValueError("train_ratio and val_ratio must satisfy 0 < train_ratio, val_ratio >= 0, sum < 1.")

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        cat = str(rec.get("category") or "uncategorized")
        buckets[cat].append(rec)

    rng = random.Random(seed)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}

    for cat in sorted(buckets.keys()):
        group = list(buckets[cat])
        rng.shuffle(group)
        n = len(group)
        if n == 1:
            splits["train"].extend(group)
            continue
        if n == 2:
            splits["train"].append(group[0])
            splits["test"].append(group[1])
            continue

        n_train = max(1, round(n * train_ratio))
        n_val = max(1, round(n * val_ratio)) if val_ratio > 0 else 0
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1
        splits["train"].extend(group[:n_train])
        splits["validation"].extend(group[n_train : n_train + n_val])
        splits["test"].extend(group[n_train + n_val :])

    for split_records in splits.values():
        rng.shuffle(split_records)
    return splits


def _size_category(total: int) -> str:
    if total < 1_000:
        return "n<1K"
    if total < 10_000:
        return "1K<n<10K"
    return "10K<n<100K"


def build_dataset_card(stats: dict[str, Any], iaa: dict[str, Any] | None = None) -> str:
    """Generate a HuggingFace Datasets README.md card with YAML frontmatter."""
    total = int(stats.get("total_records", 0))
    splits = stats.get("splits", {})
    categories = stats.get("category_distribution", {})

    cat_rows = "\n".join(f"| `{cat}` | {cnt} |" for cat, cnt in sorted(categories.items()))
    iaa_section = ""
    if iaa:
        kappa = iaa.get("cohen_kappa", iaa.get("kappa", "N/A"))
        iaa_section = (
            "\n## Inter-Annotator Agreement\n\n"
            f"- **Cohen's Kappa:** `{kappa}`\n"
            f"- **Source Metadata:** `{json.dumps(iaa, ensure_ascii=False)}`\n"
        )

    return f"""---
language:
- vi
license: mit
pretty_name: ICTU-MultiHop-LegalQA
size_categories:
- {_size_category(total)}
task_categories:
- question-answering
tags:
- vietnamese
- legal-qa
- graphrag
- multi-hop
- university-regulations
- ictu
---

# ICTU-MultiHop-LegalQA

**ICTU-MultiHop-LegalQA** is an open Vietnamese multi-hop legal question-answering benchmark built from official academic and student-affairs regulations of the **University of Information and Communication Technology (ICTU — Thai Nguyen University)**.

All records are automatically scrubbed for Personally Identifiable Information (student IDs, email addresses, and phone numbers) before export.

## Dataset Summary

- **Total examples:** `{total}`
- **Splits (stratified by `category`):**
  - `train`: `{splits.get("train", 0)}` (`train.jsonl`)
  - `validation`: `{splits.get("validation", 0)}` (`validation.jsonl`)
  - `test`: `{splits.get("test", 0)}` (`test.jsonl`)
- **PII redactions performed:** `{stats.get("pii_redactions", 0)}`
- **Generated at (UTC):** `{stats.get("generated_at", "")}`

### Category Distribution

| Category | Count |
|---|---:|
{cat_rows}

## Schema

Each line in `train.jsonl`, `validation.jsonl`, and `test.jsonl` is a JSON object with:
- `id` (`string`): Unique question identifier.
- `category` (`string`): Reasoning type (`simple_lookup`, `cross_reference`, `multi_condition_calc`, `exception_temporal`, `multi_turn_context`).
- `expected_strategy` (`string`): Target adaptive routing strategy (`DIRECT_LLM`, `HYBRID_SEARCH`, `GRAPH_TRAVERSAL`, `DEEP_HYPOTHESIS`).
- `user_profile` (`object`): Optional student context (`program_type`, `cohort`, `student_year`).
- `chat_history` (`list[object]`): Optional prior conversation turns for multi-turn disambiguation.
- `question` (`string`): User query in Vietnamese.
- `ground_truth` (`string`): Verified reference answer grounded in official regulations.
- `source_node_ids` (`list[string]`): Canonical clause IDs (`doc_id_D<dieu>_K<khoan>`).
- `expected_citations` (`list[string]`): Human-readable regulation citations.
{iaa_section}
## Authors & License

Developed by **Dang Quoc Doanh** (`@quocdoanhdang2-sketch`) and **Ngo Quang Minh** (`@dtc245160017-arch`), Computer Science K23A, University of Information and Communication Technology (ICTU), Thai Nguyen University.

Released under the **MIT License**.

## Citation

```bibtex
@dataset{{dang2026ictumultihoplegalqa,
  title     = {{ICTU-MultiHop-LegalQA: A Vietnamese Multi-Hop Regulation Question-Answering Benchmark}},
  author    = {{Dang, Quoc Doanh and Ngo, Quang Minh}},
  year      = {{2026}},
  publisher = {{University of Information and Communication Technology (ICTU), Thai Nguyen University}},
  license   = {{MIT}},
  url       = {{https://github.com/quocdoanhdang2-sketch/ictu-adaptive-graphrag}}
}}
```
"""


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def package_dataset(
    gold_path: Path = DEFAULT_GOLD_PATH,
    output_dir: Path = DEFAULT_EXPORT_DIR,
    iaa_path: Path = DEFAULT_IAA_PATH,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Anonymize, split, and export ICTU-MultiHop-LegalQA for HuggingFace Datasets."""
    if not gold_path.exists():
        raise FileNotFoundError(f"Gold dataset not found: {gold_path}")

    raw_records: list[dict[str, Any]] = []
    with gold_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                raw_records.append(json.loads(stripped))

    clean_records: list[dict[str, Any]] = []
    total_redactions = 0
    for rec in raw_records:
        cleaned, redactions = anonymize_record(rec)
        clean_records.append(cleaned)
        total_redactions += redactions

    splits = stratified_split(clean_records, train_ratio=train_ratio, val_ratio=val_ratio, seed=seed)

    iaa_data: dict[str, Any] | None = None
    if iaa_path.exists():
        try:
            loaded_iaa = json.loads(iaa_path.read_text(encoding="utf-8"))
            if isinstance(loaded_iaa, dict):
                iaa_data, iaa_redactions = anonymize_record(loaded_iaa)
                total_redactions += iaa_redactions
        except json.JSONDecodeError:
            iaa_data = None

    cat_counts = Counter(str(r.get("category") or "uncategorized") for r in clean_records)
    strat_counts = Counter(str(r.get("expected_strategy") or "UNKNOWN") for r in clean_records)
    split_cat_counts = {
        name: dict(Counter(str(r.get("category") or "uncategorized") for r in rows))
        for name, rows in splits.items()
    }

    stats: dict[str, Any] = {
        "dataset_name": "ICTU-MultiHop-LegalQA",
        "license": "MIT",
        "language": "vi",
        "total_records": len(clean_records),
        "pii_redactions": total_redactions,
        "seed": seed,
        "splits": {name: len(rows) for name, rows in splits.items()},
        "category_distribution": dict(sorted(cat_counts.items())),
        "strategy_distribution": dict(sorted(strat_counts.items())),
        "split_category_distribution": split_cat_counts,
        "has_inter_annotator_agreement": iaa_data is not None,
        "generated_at": datetime.now(UTC).isoformat(),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, split_rows in splits.items():
        _write_jsonl(output_dir / f"{split_name}.jsonl", split_rows)

    (output_dir / "dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "README.md").write_text(
        build_dataset_card(stats, iaa=iaa_data),
        encoding="utf-8",
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ICTU-MultiHop-LegalQA HuggingFace dataset package.")
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_EXPORT_DIR)
    parser.add_argument("--iaa", type=Path, default=DEFAULT_IAA_PATH)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = package_dataset(
        gold_path=args.gold,
        output_dir=args.output_dir,
        iaa_path=args.iaa,
        seed=args.seed,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
