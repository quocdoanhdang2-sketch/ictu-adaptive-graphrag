"""Two-Annotator Cross-Review & Inter-Annotator Agreement (Cohen's Kappa) Tool.

Supports independent blind review by Dang Quoc Doanh & Ngo Quang Minh (KHMT K23A — ICTU):
- ``--export``: Export ``data/eval_dataset/ictu_qa_draft.jsonl`` to two UTF-8-SIG CSV files
  (``review_doanh.csv`` and ``review_minh.csv``).
- ``--compute-kappa``: Compute Cohen's Kappa (``sklearn.metrics.cohen_kappa_score``) for both
  ``strategy`` and ``ground_truth_approval``, write ``results/inter_annotator_agreement.json``,
  list disagreements in ``results/disagreements.md``, and export consensus items to
  ``data/eval_dataset/ictu_qa_gold.jsonl``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

from sklearn.metrics import cohen_kappa_score

CSV_COLUMNS: list[str] = [
    "id",
    "category",
    "question",
    "ground_truth",
    "expected_strategy",
    "reviewer_strategy",
    "reviewer_approved",
    "reviewer_note",
]

APPROVAL_TRUE_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "y", "ok", "approved", "đạt", "dat"})


def _normalize_approval(raw: Any) -> int:
    text = str(raw or "").strip().lower()
    return 1 if text in APPROVAL_TRUE_VALUES else 0


def _safe_cohen_kappa(y1: list[Any], y2: list[Any]) -> float:
    """Compute Cohen's Kappa safely, returning 1.0 when both annotators agree on a single constant class."""
    if not y1 or len(y1) != len(y2):
        return 0.0
    if y1 == y2 and len(set(y1)) == 1:
        return 1.0
    val = float(cohen_kappa_score(y1, y2))
    if math.isnan(val):
        return 1.0 if y1 == y2 else 0.0
    return round(val, 4)


def interpret_kappa(kappa: float) -> str:
    """Landis & Koch (1977) qualitative interpretation scale for Cohen's Kappa."""
    if kappa >= 0.81:
        return "Almost perfect agreement"
    if kappa >= 0.61:
        return "Substantial agreement"
    if kappa >= 0.41:
        return "Moderate agreement"
    if kappa >= 0.21:
        return "Fair agreement"
    if kappa >= 0.0:
        return "Slight agreement"
    return "Poor agreement"


def export_review_csvs(
    draft_path: Path = Path("data/eval_dataset/ictu_qa_draft.jsonl"),
    out_dir: Path = Path("data/eval_dataset"),
) -> tuple[Path, Path]:
    """Export draft QA JSONL into two blind UTF-8-SIG review sheets (Doanh & Minh)."""
    if not draft_path.exists():
        raise FileNotFoundError(f"Draft dataset not found: {draft_path}")

    items = [json.loads(line) for line in draft_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    out_dir.mkdir(parents=True, exist_ok=True)
    doanh_csv = out_dir / "review_doanh.csv"
    minh_csv = out_dir / "review_minh.csv"

    for csv_path in (doanh_csv, minh_csv):
        with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            for item in items:
                writer.writerow(
                    {
                        "id": item.get("id", ""),
                        "category": item.get("category", ""),
                        "question": item.get("question", ""),
                        "ground_truth": item.get("ground_truth", ""),
                        "expected_strategy": item.get("expected_strategy", ""),
                        "reviewer_strategy": item.get("expected_strategy", ""),
                        "reviewer_approved": "",
                        "reviewer_note": "",
                    }
                )
    return doanh_csv, minh_csv


def _load_review_csv(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Review CSV not found: {path}")
    rows: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            qid = str(row.get("id", "")).strip()
            if qid:
                rows[qid] = {k: str(v or "").strip() for k, v in row.items() if k is not None}
    return rows


def compute_kappa_and_export_gold(
    doanh_csv: Path = Path("data/eval_dataset/review_doanh.csv"),
    minh_csv: Path = Path("data/eval_dataset/review_minh.csv"),
    draft_path: Path = Path("data/eval_dataset/ictu_qa_draft.jsonl"),
    agreement_json_out: Path = Path("results/inter_annotator_agreement.json"),
    disagreements_md_out: Path = Path("results/disagreements.md"),
    gold_out: Path = Path("data/eval_dataset/ictu_qa_gold.jsonl"),
) -> dict[str, Any]:
    """Compute inter-annotator Cohen's Kappa, export disagreements, and build consensus Gold JSONL."""
    doanh_rows = _load_review_csv(doanh_csv)
    minh_rows = _load_review_csv(minh_csv)
    draft_map: dict[str, dict[str, Any]] = {}
    if draft_path.exists():
        for line in draft_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                draft_map[str(rec.get("id", ""))] = rec

    common_ids = [qid for qid in doanh_rows if qid in minh_rows]
    if not common_ids:
        raise ValueError("No overlapping question IDs found between review_doanh.csv and review_minh.csv.")

    strat_a: list[str] = []
    strat_b: list[str] = []
    appr_a: list[int] = []
    appr_b: list[int] = []
    disagreements: list[dict[str, Any]] = []
    consensus_gold: list[dict[str, Any]] = []

    for qid in common_ids:
        ra = doanh_rows[qid]
        rb = minh_rows[qid]
        sa = (ra.get("reviewer_strategy") or ra.get("expected_strategy") or "HYBRID_SEARCH").upper()
        sb = (rb.get("reviewer_strategy") or rb.get("expected_strategy") or "HYBRID_SEARCH").upper()
        aa = _normalize_approval(ra.get("reviewer_approved"))
        ab = _normalize_approval(rb.get("reviewer_approved"))

        strat_a.append(sa)
        strat_b.append(sb)
        appr_a.append(aa)
        appr_b.append(ab)

        if sa != sb or aa != ab:
            disagreements.append(
                {
                    "id": qid,
                    "category": ra.get("category", ""),
                    "question": ra.get("question", ""),
                    "doanh_strategy": sa,
                    "minh_strategy": sb,
                    "doanh_approved": bool(aa),
                    "minh_approved": bool(ab),
                    "doanh_note": ra.get("reviewer_note", ""),
                    "minh_note": rb.get("reviewer_note", ""),
                }
            )
        elif aa == 1 and ab == 1 and sa == sb:
            base = dict(draft_map.get(qid, {}))
            base.update(
                {
                    "id": qid,
                    "category": ra.get("category") or base.get("category", "unknown"),
                    "question": ra.get("question") or base.get("question", ""),
                    "ground_truth": ra.get("ground_truth") or base.get("ground_truth", ""),
                    "expected_strategy": sa,
                    "annotator_consensus": True,
                }
            )
            consensus_gold.append(base)

    kappa_strategy = _safe_cohen_kappa(strat_a, strat_b)
    kappa_approval = _safe_cohen_kappa(appr_a, appr_b)
    exact_strat_agree = round(sum(1 for a, b in zip(strat_a, strat_b, strict=True) if a == b) / len(common_ids), 4)
    exact_appr_agree = round(sum(1 for a, b in zip(appr_a, appr_b, strict=True) if a == b) / len(common_ids), 4)

    report = {
        "annotators": ["Dang Quoc Doanh (@quocdoanhdang2-sketch)", "Ngo Quang Minh (@dtc245160017-arch)"],
        "total_reviewed": len(common_ids),
        "consensus_gold_count": len(consensus_gold),
        "disagreement_count": len(disagreements),
        "strategy_agreement": {
            "cohen_kappa": kappa_strategy,
            "interpretation": interpret_kappa(kappa_strategy),
            "raw_agreement_rate": exact_strat_agree,
        },
        "ground_truth_approval": {
            "cohen_kappa": kappa_approval,
            "interpretation": interpret_kappa(kappa_approval),
            "raw_agreement_rate": exact_appr_agree,
        },
    }

    agreement_json_out.parent.mkdir(parents=True, exist_ok=True)
    agreement_json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# Danh Sách Câu Bất Đồng Giữa 2 Người Chấm (Inter-Annotator Disagreements)",
        "",
        f"- **Tổng số câu đối chiếu:** `{len(common_ids)}`",
        f"- **Số câu đồng thuận đưa vào Gold:** `{len(consensus_gold)}`",
        f"- **Số câu bất đồng cần thảo luận:** `{len(disagreements)}`",
        f"- **Cohen's Kappa (Strategy):** `{kappa_strategy:.4f}` (*{interpret_kappa(kappa_strategy)}*)",
        f"- **Cohen's Kappa (Ground Truth Approval):** `{kappa_approval:.4f}` (*{interpret_kappa(kappa_approval)}*)",
        "",
        "| ID | Nhóm | Strategy (Doanh) | Strategy (Minh) | Duyệt (Doanh) | Duyệt (Minh) | Ghi chú |",
        "|---|---|---|---|---|---|---|",
    ]
    for d in disagreements:
        notes = " / ".join(n for n in (d["doanh_note"], d["minh_note"]) if n) or "-"
        md_lines.append(
            f"| `{d['id']}` | `{d['category']}` | `{d['doanh_strategy']}` | `{d['minh_strategy']}` | "
            f"{'OK' if d['doanh_approved'] else 'NO'} | {'OK' if d['minh_approved'] else 'NO'} | {notes} |"
        )
    disagreements_md_out.parent.mkdir(parents=True, exist_ok=True)
    disagreements_md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    gold_out.parent.mkdir(parents=True, exist_ok=True)
    gold_lines = [json.dumps(item, ensure_ascii=False) for item in consensus_gold]
    gold_out.write_text("\n".join(gold_lines) + ("\n" if gold_lines else ""), encoding="utf-8")

    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Two-annotator review CSV exporter & Cohen's Kappa calculator.")
    parser.add_argument("--export", action="store_true", help="Export draft JSONL to review_doanh.csv & review_minh.csv.")
    parser.add_argument("--compute-kappa", action="store_true", help="Compute Cohen's Kappa and build consensus Gold.")
    parser.add_argument("--draft", type=Path, default=Path("data/eval_dataset/ictu_qa_draft.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/eval_dataset"))
    parser.add_argument("--doanh-csv", type=Path, default=Path("data/eval_dataset/review_doanh.csv"))
    parser.add_argument("--minh-csv", type=Path, default=Path("data/eval_dataset/review_minh.csv"))
    parser.add_argument("--gold-out", type=Path, default=Path("data/eval_dataset/ictu_qa_gold.jsonl"))
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    if args.export:
        p1, p2 = export_review_csvs(draft_path=args.draft, out_dir=args.out_dir)
        print(f"Exported review CSVs -> {p1} & {p2}")
    if args.compute_kappa:
        report = compute_kappa_and_export_gold(
            doanh_csv=args.doanh_csv,
            minh_csv=args.minh_csv,
            draft_path=args.draft,
            gold_out=args.gold_out,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
    if not args.export and not args.compute_kappa:
        print("Specify --export or --compute-kappa (use --help for options).")


if __name__ == "__main__":
    main()
