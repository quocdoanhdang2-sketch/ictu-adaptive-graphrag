"""Table-to-SQL Structured Store Extractor (Axis 2).

Scans Markdown tables across ``data/parsed_md/chunks.jsonl``, parses headers and rows
cleanly without breaking cell alignment, classifies each table (``grading_scale``,
``tuition``, ``scholarship``, ``credits``, ``discipline``, ``other``), and persists
them into an indexed SQLite database at ``data/structured_tables.sqlite``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import unicodedata
from pathlib import Path
from typing import Any

DEFAULT_CHUNKS_PATH = Path("data/parsed_md/chunks.jsonl")
DEFAULT_SQLITE_PATH = Path("data/structured_tables.sqlite")

_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?\s*$")


def _split_md_row(line: str) -> list[str]:
    stripped = line.strip()
    stripped = stripped.removeprefix("|")
    stripped = stripped.removesuffix("|")
    return [unicodedata.normalize("NFC", cell.strip()) for cell in stripped.split("|")]


def extract_markdown_tables(text: str) -> list[tuple[list[str], list[list[str]]]]:
    """Extract all ``(headers, rows)`` Markdown table blocks from ``text``."""
    lines = unicodedata.normalize("NFC", text or "").splitlines()
    tables: list[tuple[list[str], list[list[str]]]] = []
    i = 0
    while i < len(lines) - 1:
        if "|" in lines[i] and _TABLE_SEP_RE.match(lines[i + 1]):
            headers = _split_md_row(lines[i])
            rows: list[list[str]] = []
            j = i + 2
            while j < len(lines) and "|" in lines[j] and not _TABLE_SEP_RE.match(lines[j]):
                row_cells = _split_md_row(lines[j])
                # Pad or trim to match header count
                if len(row_cells) < len(headers):
                    row_cells.extend([""] * (len(headers) - len(row_cells)))
                elif len(row_cells) > len(headers) and headers:
                    row_cells = row_cells[: len(headers)]
                if any(c for c in row_cells):
                    rows.append(row_cells)
                j += 1
            if headers and rows:
                tables.append((headers, rows))
            i = j
        else:
            i += 1
    return tables


def classify_table_type(headers: list[str], rows: list[list[str]], breadcrumb: str = "") -> str:
    """Classify a Vietnamese regulation table into a structured domain category."""
    sample_rows = " ".join(" ".join(r) for r in rows[:6])
    blob = unicodedata.normalize("NFC", f"{breadcrumb} {' '.join(headers)} {sample_rows}").lower()
    if any(k in blob for k in ("thang điểm", "điểm chữ", "điểm hệ 4", "thang điểm 10", "quy đổi điểm")):
        return "grading_scale"
    if any(k in blob for k in ("học phí", "mức thu", "đồng/tín chỉ", "miễn giảm học phí", "lệ phí")):
        return "tuition"
    if any(k in blob for k in ("học bổng", "hbkkht", "hb kkht", "mức cấp")):
        return "scholarship"
    if any(k in blob for k in ("tín chỉ", "khối lượng học tập", "tích lũy", "năm đào tạo")):
        return "credits"
    if any(k in blob for k in ("kỷ luật", "khiển trách", "cảnh cáo", "đình chỉ", "trừ điểm")):
        return "discipline"
    return "other"


def _init_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS structured_tables (
                table_id TEXT PRIMARY KEY,
                source_node_id TEXT NOT NULL,
                doc_id TEXT NOT NULL,
                breadcrumb TEXT NOT NULL,
                table_type TEXT NOT NULL,
                headers_json TEXT NOT NULL,
                rows_json TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                searchable_text TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_st_table_type ON structured_tables(table_type)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_st_doc_id ON structured_tables(doc_id)")
        conn.commit()


def build_structured_table_store(
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    db_path: Path = DEFAULT_SQLITE_PATH,
) -> dict[str, Any]:
    """Parse all Markdown tables from ``chunks.jsonl`` and load them into SQLite."""
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_path}")

    _init_db(db_path)
    chunks = [json.loads(ln) for ln in chunks_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    counts_by_type: dict[str, int] = {}
    inserted = 0

    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM structured_tables")
        for ch in chunks:
            content = str(ch.get("content") or "")
            if "|" not in content:
                continue
            tables = extract_markdown_tables(content)
            if not tables:
                continue
            node_id = str(ch.get("node_id") or "")
            doc_id = str(ch.get("doc_id") or "")
            breadcrumb = str(ch.get("breadcrumb") or node_id)

            for idx, (headers, rows) in enumerate(tables, start=1):
                table_type = classify_table_type(headers, rows, breadcrumb=breadcrumb)
                sig = hashlib.sha256(f"{node_id}::{idx}::{headers}".encode()).hexdigest()[:10]
                table_id = f"TBL_{doc_id}_{sig}"
                searchable = " ".join(
                    [breadcrumb, table_type, " ".join(headers), *(" ".join(r) for r in rows)]
                ).lower()

                conn.execute(
                    """
                    INSERT OR REPLACE INTO structured_tables (
                        table_id, source_node_id, doc_id, breadcrumb, table_type,
                        headers_json, rows_json, row_count, searchable_text
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        table_id,
                        node_id,
                        doc_id,
                        breadcrumb,
                        table_type,
                        json.dumps(headers, ensure_ascii=False),
                        json.dumps(rows, ensure_ascii=False),
                        len(rows),
                        searchable,
                    ),
                )
                counts_by_type[table_type] = counts_by_type.get(table_type, 0) + 1
                inserted += 1
        conn.commit()

    return {
        "chunks_scanned": len(chunks),
        "tables_indexed": inserted,
        "by_type": counts_by_type,
        "db_path": db_path.as_posix(),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract Markdown tables from chunks.jsonl into SQLite.")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--db", type=Path, default=DEFAULT_SQLITE_PATH)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    stats = build_structured_table_store(chunks_path=args.chunks, db_path=args.db)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
