"""Vietnamese legal structure chunker for ICTU regulations (Phase 1).

Strictly adheres to ``.agent/rules/architecture.md`` and
``.agent/skills/vn-legal-parser/SKILL.md``:
- Unicode NFC normalization on all input text.
- NO blind fixed-size character splitting.
- Hierarchical split: VanBan -> Chuong -> Dieu -> Khoan (-> Diem kept inside Khoan).
- Preserves Markdown tables intact (splitting only huge tables > 2500 chars by row
  groups with repeated header + separator).
- Extracts Vietnamese cross-references (``THAM_CHIEU``) and amendment signals
  (``SUA_DOI_BO_SUNG``).
- Exports structured chunks to ``data/parsed_md/chunks.jsonl``.
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import re
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("legal_chunker")

# ---------------------------------------------------------------------------
# Regex definitions (following vn-legal-parser SKILL.md)
# ---------------------------------------------------------------------------
CHUONG_RE = re.compile(
    r"^(?:#{1,4}\s*)?(?:\*{1,2})?CHƯƠNG\s+([IVXLCDM]+|\d+)(?:\s*[:.\-–]?\s*(.*?))?(?:\*{1,2})?\s*$",
    re.MULTILINE | re.IGNORECASE | re.UNICODE,
)

DIEU_RE = re.compile(
    r"^(?:#{1,4}\s*)?(?:\*{1,2})?Điều\s+(\d+[a-zA-Z]?)\s*[\.:–\-]\s*(.*?)(?:\*{1,2})?\s*$",
    re.MULTILINE | re.IGNORECASE | re.UNICODE,
)

GENERIC_BUTTON_TITLES: frozenset[str] = frozenset(
    {
        "xem tại đây",
        "tải về",
        "chi tiết",
        "download",
        "xem chi tiết",
        "tại đây",
        "xem thêm",
        "xem văn bản",
    }
)


def resolve_document_title(doc_title: str, markdown_text: str) -> str:
    """Replace generic button titles (e.g. 'Xem tại đây') with the real heading from Markdown."""
    clean = normalize_nfc(doc_title).strip()
    if clean and clean.lower() not in GENERIC_BUTTON_TITLES and len(clean) >= 8:
        return clean

    skip_prefixes = (
        "cộng hòa xã hội",
        "cộng hoà xã hội",
        "độc lập - tự do",
        "độc lập – tự do",
        "đại học thái nguyên",
        "trường đại học công nghệ",
        "bộ giáo dục",
        "số:",
        "---",
    )
    for raw_line in normalize_nfc(markdown_text).splitlines()[:40]:
        line = re.sub(r"^[#*\-\s_]+|[#*\s_]+$", "", raw_line).strip()
        if len(line) < 12 or line.startswith("|"):
            continue
        low = line.lower()
        if any(low.startswith(p) for p in skip_prefixes):
            continue
        if any(kw in low for kw in ("quy chế", "quy định", "quyết định", "hướng dẫn", "thông tư", "nghị định")):
            return line[:200]
    return clean or "Văn bản quy chế ICTU"

# Clause numbering at start of line (avoiding Markdown table lines starting with |)
KHOAN_RE = re.compile(
    r"^(?!\|)\s*(\d{1,2})\.\s+(.+)$",
    re.UNICODE,
)

# Sub-clause / point numbering: a), b), đ)
DIEM_RE = re.compile(
    r"^(?!\|)\s*([a-zđ])\)\s+(.+)$",
    re.MULTILINE | re.UNICODE,
)

# Cross-reference extraction (internal & cross-document)
CROSS_REF_RE = re.compile(
    r"(?:(?:tại|theo|ở|quy\s+định\s+tại|nêu\s+tại)\s+)?"
    r"(?:điểm\s+([a-zđ])\s*(?:,?\s*))?"
    r"(?:khoản\s+(\d+)\s*(?:,?\s*))?"
    r"Điều\s+(\d+[a-zA-Z]?)"
    r"(?:\s+(?:của\s+)?(?:Quy\s+(?:chế|định)|Quyết\s+định|Thông\s+tư)\s+(?:này|số\s+([\w/&\-\.]+)))?",
    re.IGNORECASE | re.UNICODE,
)

# Amendment signal extraction ("sửa đổi, bổ sung Điều X" / "thay thế Quyết định số ...")
AMENDMENT_DOC_RE = re.compile(
    r"(sửa\s+đổi(?:\s*,\s*bổ\s+sung)?|bổ\s+sung|thay\s+thế|bãi\s+bỏ)"
    r"(?:(?!(?:sửa\s+đổi|bổ\s+sung|thay\s+thế|bãi\s+bỏ))[^.;\n]){0,180}?"
    r"(?:Quyết\s+định|Quy\s+định|Quy\s+chế|Thông\s+tư|Nghị\s+định)\s+(?:số\s+)?([\w/&\-\.]+)",
    re.IGNORECASE | re.UNICODE,
)

# Multi-document number matcher within an amendment sentence (e.g. "thay thế QĐ 51/..., QĐ 365/... và QĐ ...")
LEGAL_DOC_NUM_RE = re.compile(
    r"\b(\d{1,4}(?:/\d{4})?/(?:QĐ|TT|NĐ|NQ|GD|TB|CV|HD|KH|CT)[A-ZĐa-zđ0-9&\-]*)\b",
    re.UNICODE,
)
AMENDMENT_CLAUSE_RE = re.compile(
    r"(sửa\s+đổi(?:\s*,\s*bổ\s+sung)?|bổ\s+sung|thay\s+thế|bãi\s+bỏ)([^.;\n]{0,280})",
    re.IGNORECASE | re.UNICODE,
)

AMENDMENT_ARTICLE_RE = re.compile(
    r"(sửa\s+đổi(?:\s*,\s*bổ\s+sung)?|bổ\s+sung|thay\s+thế|bãi\s+bỏ)"
    r"\s+(?:điểm\s+([a-zđ])\s+)?"
    r"(?:khoản\s+(\d+)\s+)?"
    r"Điều\s+(\d+[a-zA-Z]?)",
    re.IGNORECASE | re.UNICODE,
)

# Extended temporal relation regexes for SUA_DOI_BO_SUNG & lifecycle tracking
TEMPORAL_AMEND_DOC_RE = re.compile(
    r"(thay\s+thế|bãi\s+bỏ|sửa\s+đổi(?:\s*,\s*bổ\s+sung)?(?:\s+một\s+số\s+điều(?:\s+của)?)?|bổ\s+sung)"
    r"(?:(?!(?:thay\s+thế|bãi\s+bỏ|sửa\s+đổi|bổ\s+sung))[^.;\n]){0,60}?"
    r"(?:Quyết\s+định|Quy\s+định|Quy\s+chế|Thông\s+tư)\s*(?:số\s*)?([\w/&\-\.]{2,30})",
    re.IGNORECASE | re.UNICODE,
)

TEMPORAL_EXPIRY_RE = re.compile(
    r"(hết\s+hiệu\s+lực|có\s+hiệu\s+lực(?:\s+thi\s+hành)?)\s+(?:kể\s+)?từ\s+ngày\s+"
    r"(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{4}|\d{1,2}\s+tháng\s+\d{1,2}\s+năm\s+\d{4})",
    re.IGNORECASE | re.UNICODE,
)

TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?\s*$")
HEADING_RE = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)

MAX_TABLE_CHARS = 2500


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------
class CrossReference(BaseModel):
    raw_text: str
    target_point: str | None = None
    target_clause: str | None = None
    target_article: str
    target_doc: str | None = None


class AmendmentSignal(BaseModel):
    action: str  # sua_doi_bo_sung | sua_doi | bo_sung | thay_the | bai_bo
    raw_text: str
    target_point: str | None = None
    target_clause: str | None = None
    target_article: str | None = None
    target_doc: str | None = None


class TemporalRelation(BaseModel):
    action: str  # thay_the | sua_doi_bo_sung | bai_bo | het_hieu_luc | co_hieu_luc
    raw_text: str
    target_doc: str | None = None
    effective_date: str | None = None


class LegalChunk(BaseModel):
    node_id: str
    doc_id: str
    doc_title: str
    decision_number: str | None = None
    category: str = "unknown"
    source_url: str | None = None
    chapter_number: str | None = None
    chapter_title: str | None = None
    article_number: str
    article_title: str
    clause_number: str
    points: list[str] = Field(default_factory=list)
    breadcrumb: str
    content: str
    has_table: bool = False
    table_part_index: int | None = None
    order_index: int = 0
    cross_references: list[CrossReference] = Field(default_factory=list)
    amendments: list[AmendmentSignal] = Field(default_factory=list)
    temporal_relations: list[TemporalRelation] = Field(default_factory=list)
    valid_from: str | None = None
    valid_to: str | None = None
    tx_time: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
OCR_REPEATED_FILL_RE = re.compile(r"\.{10,}|_{10,}|…{10,}")


def normalize_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text or "")


def sanitize_ocr_noise(text: str) -> str:
    """Collapse runaway OCR dot/underscore/ellipsis leader loops (e.g. 1M+ dots in form templates)."""
    return OCR_REPEATED_FILL_RE.sub("...", text or "")


def _normalize_action(raw_action: str) -> str:
    low = raw_action.lower()
    if "sửa đổi" in low and "bổ sung" in low:
        return "sua_doi_bo_sung"
    if "sửa đổi" in low:
        return "sua_doi"
    if "bổ sung" in low:
        return "bo_sung"
    if "thay thế" in low:
        return "thay_the"
    if "bãi bỏ" in low:
        return "bai_bo"
    return "sua_doi_bo_sung"


def extract_cross_references(text: str, self_article: str | None = None) -> list[CrossReference]:
    """Extract Vietnamese cross-references from a clause body."""
    refs: list[CrossReference] = []
    seen: set[tuple[str | None, str | None, str, str | None]] = set()
    for m in CROSS_REF_RE.finditer(text):
        raw = m.group(0).strip(".,;:) ")
        point, clause, article = m.group(1), m.group(2), m.group(3)
        doc_num = m.group(4).strip(".,;:) ") if m.group(4) else None
        # Skip self-header matches like "Điều 5." at the very start of the string
        if m.start() == 0 and clause is None and point is None and article == self_article:
            continue
        key = (point, clause, article, doc_num)
        if key in seen:
            continue
        seen.add(key)
        refs.append(
            CrossReference(
                raw_text=raw,
                target_point=point,
                target_clause=clause,
                target_article=article,
                target_doc=doc_num,
            )
        )
    return refs


def extract_amendments(text: str) -> list[AmendmentSignal]:
    """Extract amendment/repeal signals for both articles and external decisions."""
    clean_text = normalize_nfc(html.unescape(text or ""))
    signals: list[AmendmentSignal] = []
    seen: set[tuple[str, str | None, str | None, str | None]] = set()

    for m in AMENDMENT_ARTICLE_RE.finditer(clean_text):
        action = _normalize_action(m.group(1))
        point, clause, article = m.group(2), m.group(3), m.group(4)
        key = (action, clause, article, None)
        if key not in seen:
            seen.add(key)
            signals.append(
                AmendmentSignal(
                    action=action,
                    raw_text=m.group(0).strip(),
                    target_point=point,
                    target_clause=clause,
                    target_article=article,
                    target_doc=None,
                )
            )

    for m in AMENDMENT_DOC_RE.finditer(clean_text):
        action = _normalize_action(m.group(1))
        doc_num = m.group(2).strip(".,;:) ")
        if not any(ch.isdigit() for ch in doc_num):
            continue
        doc_key: tuple[str, str | None, str | None, str | None] = (action, None, None, doc_num)
        if doc_key not in seen:
            seen.add(doc_key)
            signals.append(
                AmendmentSignal(
                    action=action,
                    raw_text=m.group(0).strip(),
                    target_doc=doc_num,
                )
            )

    # Also capture every legal document number mentioned inside an amendment clause
    # (handles sentences replacing multiple old decisions, e.g. QĐ 488 -> 3 old QĐs)
    for cm in AMENDMENT_CLAUSE_RE.finditer(clean_text):
        action = _normalize_action(cm.group(1))
        clause_span = cm.group(0).strip()
        for dm in LEGAL_DOC_NUM_RE.finditer(cm.group(2)):
            doc_num = dm.group(1).strip(".,;:) ")
            doc_key = (action, None, None, doc_num)
            if doc_key not in seen:
                seen.add(doc_key)
                signals.append(
                    AmendmentSignal(
                        action=action,
                        raw_text=clause_span[:180],
                        target_doc=doc_num,
                    )
                )

    return signals


def extract_temporal_relations(text: str) -> list[TemporalRelation]:
    """Extract document-level temporal & superseding relations for ``SUA_DOI_BO_SUNG``."""
    relations: list[TemporalRelation] = []
    seen: set[tuple[str, str | None, str | None]] = set()

    for m in TEMPORAL_AMEND_DOC_RE.finditer(text):
        action = _normalize_action(m.group(1))
        target_doc = m.group(2).strip(".,;:) ")
        # Filter out generic words like "này" or pure short noise
        if target_doc.lower() in {"này", "trên", "sau", "đó"} or not any(ch.isdigit() for ch in target_doc):
            continue
        key = (action, target_doc, None)
        if key not in seen:
            seen.add(key)
            relations.append(
                TemporalRelation(
                    action=action,
                    raw_text=m.group(0).strip(".,;:) "),
                    target_doc=target_doc,
                )
            )

    for m in TEMPORAL_EXPIRY_RE.finditer(text):
        action = "het_hieu_luc" if "hết" in m.group(1).lower() else "co_hieu_luc"
        eff_date = m.group(2).strip(".,;:) ")
        exp_key: tuple[str, str | None, str | None] = (action, None, eff_date)
        if exp_key not in seen:
            seen.add(exp_key)
            relations.append(
                TemporalRelation(
                    action=action,
                    raw_text=m.group(0).strip(".,;:) "),
                    effective_date=eff_date,
                )
            )

    return relations


def contains_markdown_table(text: str) -> bool:
    lines = text.splitlines()
    for i in range(len(lines) - 1):
        if "|" in lines[i] and TABLE_SEP_RE.match(lines[i + 1]):
            return True
    return False


def split_oversized_table_content(content: str, max_chars: int = MAX_TABLE_CHARS) -> list[str]:
    """Keep tables intact; only split a table if it exceeds ``max_chars``, repeating header."""
    if len(content) <= max_chars or not contains_markdown_table(content):
        return [content]

    lines = content.splitlines()
    # Find the first Markdown table block
    header_idx: int | None = None
    for i in range(len(lines) - 1):
        if "|" in lines[i] and TABLE_SEP_RE.match(lines[i + 1]):
            header_idx = i
            break
    if header_idx is None:
        return [content]

    prefix_lines = lines[:header_idx]
    header_line = lines[header_idx]
    sep_line = lines[header_idx + 1]

    table_end = header_idx + 2
    while table_end < len(lines) and lines[table_end].lstrip().startswith("|"):
        table_end += 1

    data_rows = lines[header_idx + 2 : table_end]
    suffix_lines = lines[table_end:]

    if not data_rows:
        return [content]

    parts: list[str] = []
    current_rows: list[str] = []
    base_prefix = "\n".join(prefix_lines).strip()
    table_header = f"{header_line}\n{sep_line}"

    for row in data_rows:
        candidate_lines = ([base_prefix] if (not parts and base_prefix) else []) + [
            table_header,
            *current_rows,
            row,
        ]
        if current_rows and len("\n".join(candidate_lines)) > max_chars:
            chunk_lines = ([base_prefix] if (not parts and base_prefix) else []) + [
                table_header,
                *current_rows,
            ]
            parts.append("\n".join(chunk_lines).strip())
            current_rows = [row]
        else:
            current_rows.append(row)

    if current_rows:
        chunk_lines = ([base_prefix] if (not parts and base_prefix) else []) + [
            table_header,
            *current_rows,
        ]
        if suffix_lines:
            chunk_lines.append("\n".join(suffix_lines).strip())
        parts.append("\n".join(p for p in chunk_lines if p).strip())

    return parts if parts else [content]


def _build_breadcrumb(
    doc_title: str,
    chapter_number: str | None,
    article_number: str,
    clause_number: str,
) -> str:
    parts = [doc_title]
    if chapter_number:
        parts.append(f"Chương {chapter_number}")
    parts.append(f"Điều {article_number}")
    parts.append(f"Khoản {clause_number}")
    return "[" + " > ".join(parts) + "]"


def _split_article_into_clauses(article_body: str) -> list[tuple[str, str]]:
    """Split an article body into (clause_number, clause_text) while preserving tables."""
    lines = article_body.splitlines()
    clauses: list[tuple[str, list[str]]] = []
    preamble_lines: list[str] = []
    in_table = False

    for idx, line in enumerate(lines):
        stripped = line.strip()
        # Detect Markdown table boundaries so numbered rows inside tables are never split
        if "|" in line and idx + 1 < len(lines) and TABLE_SEP_RE.match(lines[idx + 1]):
            in_table = True
        elif in_table and not stripped.startswith("|"):
            in_table = False

        if not in_table:
            m = KHOAN_RE.match(line)
            if m:
                clause_num = m.group(1)
                clauses.append((clause_num, [line]))
                continue

        if clauses:
            clauses[-1][1].append(line)
        else:
            preamble_lines.append(line)

    if not clauses:
        full_body = "\n".join(preamble_lines).strip()
        return [("0", full_body)] if full_body else [("0", "")]

    result: list[tuple[str, str]] = []
    preamble_text = "\n".join(preamble_lines).strip()
    for i, (c_num, c_lines) in enumerate(clauses):
        text = "\n".join(c_lines).strip()
        if i == 0 and preamble_text:
            text = f"{preamble_text}\n{text}"
        result.append((c_num, text))
    return result


def chunk_legal_markdown(
    markdown_text: str,
    doc_id: str,
    doc_title: str,
    decision_number: str | None = None,
    category: str = "unknown",
    source_url: str | None = None,
) -> list[LegalChunk]:
    """Parse a Vietnamese legal Markdown document into hierarchical LegalChunks."""
    text = sanitize_ocr_noise(normalize_nfc(markdown_text))
    doc_title = resolve_document_title(doc_title, text)

    # Collect chapter positions so each article inherits its enclosing chapter
    chapters: list[tuple[int, str, str]] = []
    for m in CHUONG_RE.finditer(text):
        ch_num = m.group(1).strip()
        ch_title = (m.group(2) or "").strip(" :.-–*")
        # If title is on the next non-empty line, grab it
        if not ch_title:
            after = text[m.end() :].lstrip("\n")
            first_line = after.splitlines()[0].strip(" #*") if after else ""
            if first_line and not DIEU_RE.match(first_line) and not CHUONG_RE.match(first_line):
                ch_title = first_line
        chapters.append((m.start(), ch_num, ch_title))

    def find_chapter_for_pos(pos: int) -> tuple[str | None, str | None]:
        cur: tuple[str | None, str | None] = (None, None)
        for ch_pos, ch_num, ch_title in chapters:
            if ch_pos <= pos:
                cur = (ch_num, ch_title or None)
            else:
                break
        return cur

    article_matches = list(DIEU_RE.finditer(text))
    chunks: list[LegalChunk] = []
    order_idx = 0

    if article_matches:
        for i, m in enumerate(article_matches):
            art_num = m.group(1).strip()
            art_title = (m.group(2) or "").strip(" *#")
            start_body = m.end()
            end_body = article_matches[i + 1].start() if i + 1 < len(article_matches) else len(text)
            # Trim next chapter heading if it appears before the next article
            body = text[start_body:end_body]
            next_ch = CHUONG_RE.search(body)
            if next_ch:
                body = body[: next_ch.start()]
            body = body.strip()

            # Support "Điều X." where the title appears on the immediately following line
            if not art_title and body:
                body_lines = body.splitlines()
                first_cand = body_lines[0].strip(" *#")
                if first_cand and not KHOAN_RE.match(body_lines[0]) and not first_cand.startswith("|"):
                    art_title = first_cand
                    body = "\n".join(body_lines[1:]).strip()

            ch_num, ch_title = find_chapter_for_pos(m.start())
            clause_pairs = _split_article_into_clauses(body)

            for clause_num, clause_body in clause_pairs:
                full_clause_text = (
                    f"Điều {art_num}. {art_title}\n{clause_body}".strip()
                    if clause_body
                    else f"Điều {art_num}. {art_title}"
                )
                has_table = contains_markdown_table(full_clause_text)
                parts = split_oversized_table_content(full_clause_text, max_chars=MAX_TABLE_CHARS)
                points = [pm.group(1) for pm in DIEM_RE.finditer(clause_body)]
                breadcrumb = _build_breadcrumb(doc_title, ch_num, art_num, clause_num)

                for part_idx, part_text in enumerate(parts):
                    is_split = len(parts) > 1
                    node_id = (
                        f"{doc_id}_D{art_num}_K{clause_num}_P{part_idx + 1}"
                        if is_split
                        else f"{doc_id}_D{art_num}_K{clause_num}"
                    )
                    chunks.append(
                        LegalChunk(
                            node_id=node_id,
                            doc_id=doc_id,
                            doc_title=doc_title,
                            decision_number=decision_number,
                            category=category,
                            source_url=source_url,
                            chapter_number=ch_num,
                            chapter_title=ch_title,
                            article_number=art_num,
                            article_title=art_title,
                            clause_number=clause_num,
                            points=points,
                            breadcrumb=breadcrumb,
                            content=part_text,
                            has_table=has_table,
                            table_part_index=(part_idx + 1) if is_split else None,
                            order_index=order_idx,
                            cross_references=extract_cross_references(part_text, self_article=art_num),
                            amendments=extract_amendments(part_text),
                            temporal_relations=extract_temporal_relations(part_text),
                        )
                    )
                    order_idx += 1
    else:
        # Fallback for administrative notices/guidelines without explicit "Điều X."
        # Split strictly by Markdown headings (never blind character slicing)
        heading_matches = list(HEADING_RE.finditer(text))
        if heading_matches:
            for idx, hm in enumerate(heading_matches):
                sec_title = hm.group(2).strip()
                s_start = hm.end()
                s_end = heading_matches[idx + 1].start() if idx + 1 < len(heading_matches) else len(text)
                sec_body = text[s_start:s_end].strip()
                if not sec_body:
                    continue
                sec_num = str(idx + 1)
                full_text = f"{sec_title}\n{sec_body}"
                breadcrumb = _build_breadcrumb(doc_title, None, sec_num, "0")
                chunks.append(
                    LegalChunk(
                        node_id=f"{doc_id}_S{sec_num}_K0",
                        doc_id=doc_id,
                        doc_title=doc_title,
                        decision_number=decision_number,
                        category=category,
                        source_url=source_url,
                        article_number=sec_num,
                        article_title=sec_title,
                        clause_number="0",
                        breadcrumb=breadcrumb,
                        content=full_text,
                        has_table=contains_markdown_table(full_text),
                        order_index=order_idx,
                        cross_references=extract_cross_references(full_text),
                        amendments=extract_amendments(full_text),
                        temporal_relations=extract_temporal_relations(full_text),
                    )
                )
                order_idx += 1
        elif text.strip():
            breadcrumb = _build_breadcrumb(doc_title, None, "0", "0")
            chunks.append(
                LegalChunk(
                    node_id=f"{doc_id}_D0_K0",
                    doc_id=doc_id,
                    doc_title=doc_title,
                    decision_number=decision_number,
                    category=category,
                    source_url=source_url,
                    article_number="0",
                    article_title=doc_title,
                    clause_number="0",
                    breadcrumb=breadcrumb,
                    content=text.strip(),
                    has_table=contains_markdown_table(text),
                    order_index=0,
                    cross_references=extract_cross_references(text),
                    amendments=extract_amendments(text),
                    temporal_relations=extract_temporal_relations(text),
                )
            )

    return chunks


def run_chunker(raw_dir: Path, parsed_dir: Path, output_jsonl: Path) -> dict[str, Any]:
    """Chunk all Markdown files in ``parsed_dir`` and export to ``chunks.jsonl``."""
    meta_by_id: dict[str, dict[str, Any]] = {}
    meta_path = raw_dir / "metadata.json"
    if meta_path.exists():
        for item in json.loads(meta_path.read_text(encoding="utf-8")):
            meta_by_id[item["doc_id"]] = item

    md_files = sorted(p for p in parsed_dir.glob("*.md") if p.is_file())
    all_chunks: list[LegalChunk] = []
    unique_articles: set[tuple[str, str]] = set()
    total_cross_refs = 0
    total_amendments = 0

    for md_path in md_files:
        doc_id = md_path.stem
        meta = meta_by_id.get(doc_id, {})
        doc_title = meta.get("title") or doc_id
        decision_number = meta.get("decision_number")
        category = meta.get("category", "unknown")
        source_url = meta.get("source_url")

        md_text = md_path.read_text(encoding="utf-8")
        doc_chunks = chunk_legal_markdown(
            markdown_text=md_text,
            doc_id=doc_id,
            doc_title=doc_title,
            decision_number=decision_number,
            category=category,
            source_url=source_url,
        )
        for ch in doc_chunks:
            unique_articles.add((ch.doc_id, ch.article_number))
            total_cross_refs += len(ch.cross_references)
            total_amendments += len(ch.amendments)
        all_chunks.extend(doc_chunks)
        logger.info(
            "Chunked %s -> %d clause chunks | %d cross-refs | %d amendments",
            md_path.name,
            len(doc_chunks),
            sum(len(c.cross_references) for c in doc_chunks),
            sum(len(c.amendments) for c in doc_chunks),
        )

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as fh:
        for chunk in all_chunks:
            fh.write(json.dumps(chunk.model_dump(), ensure_ascii=False) + "\n")

    stats = {
        "documents_chunked": len(md_files),
        "total_articles": len(unique_articles),
        "total_clauses": len(all_chunks),
        "total_cross_references": total_cross_refs,
        "total_amendments": total_amendments,
        "chunks_with_tables": sum(1 for c in all_chunks if c.has_table),
        "output_path": output_jsonl.as_posix(),
    }
    logger.info("Legal chunking finished: %s", json.dumps(stats, ensure_ascii=False))
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split Vietnamese legal Markdown into hierarchical chunks.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--parsed-dir", type=Path, default=Path("data/parsed_md"))
    parser.add_argument("--output", type=Path, default=Path("data/parsed_md/chunks.jsonl"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_chunker(raw_dir=args.raw_dir, parsed_dir=args.parsed_dir, output_jsonl=args.output)


if __name__ == "__main__":
    main()
