"""ICTU regulation crawler & document downloader (Phase 1).

Uses Crawl4AI to traverse seed URLs in ``configs/seed_urls.yaml``, discovers
links to PDF/DOCX/DOC files and Google Drive documents along with surrounding
Vietnamese title / decision number / issued date context, prioritizes key
academic & student-affairs regulations, downloads them into ``data/raw/``,
and writes ``data/raw/metadata.json``.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import re
import unicodedata
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urljoin, urlparse

import gdown
import httpx
import yaml
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("crawl_ictu")

# Regex patterns for Vietnamese legal metadata extraction
DECISION_NUMBER_RE = re.compile(
    r"(?:(?:Quyết\s+định|Quy\s+định|Thông\s+tư|Hướng\s+dẫn|Công\s+văn|Nghị\s+quyết)\s*(?:số\s*)?)?"
    r"(\d{1,5}(?:/\d{4})?/[A-ZĐa-zđ0-9&\-\.]{2,25})",
    re.IGNORECASE | re.UNICODE,
)
DATE_SLASH_RE = re.compile(r"\b(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{4})\b")
DATE_VN_RE = re.compile(
    r"ngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+(\d{4})",
    re.IGNORECASE | re.UNICODE,
)

DOC_EXTENSIONS = (".pdf", ".docx", ".doc")

# Priority keywords (higher weight = downloaded first under --limit)
PRIORITY_KEYWORDS: list[tuple[str, int]] = [
    ("quy chế đào tạo", 35),
    ("đào tạo trình độ đại học", 35),
    ("học bổng", 30),
    ("điểm rèn luyện", 30),
    ("rèn luyện", 25),
    ("công tác sinh viên", 28),
    ("sinh viên", 15),
    ("quy chế", 20),
    ("quy định", 15),
    ("tốt nghiệp", 18),
    ("học phí", 15),
    ("miễn giảm", 14),
    ("kỷ luật", 14),
    ("cảnh báo", 12),
    ("đánh giá", 10),
    ("112/qđ", 40),
    ("488/qđ", 40),
]

CATEGORY_PRIORITY: dict[str, int] = {
    "dao_tao_noi_bo": 20,
    "cong_tac_hssv_noi_bo": 18,
    "dao_tao_phap_quy": 12,
    "cong_tac_hssv_phap_quy": 10,
    "cong_thong_tin_sv": 5,
}


# Regulation inclusion vs non-regulation noise filter keywords
REGULATION_INCLUDE_KEYWORDS: tuple[str, ...] = (
    "quy chế",
    "quy định",
    "quyết định ban hành",
    "ban hành",
    "hướng dẫn đào tạo",
    "học bổng",
    "điểm rèn luyện",
    "rèn luyện",
    "công tác sinh viên",
    "tốt nghiệp",
    "học phí",
    "miễn giảm",
    "kỷ luật",
    "đào tạo trình độ",
    "đào tạo đại học",
    "thực tập",
    "cảnh báo học",
    "chế độ chính sách",
)

REGULATION_EXCLUDE_KEYWORDS: tuple[str, ...] = (
    "lịch thi",
    "nghỉ lễ",
    "nghỉ tết",
    "danh sách sinh viên",
    "danh sách trúng tuyển",
    "danh sách lớp",
    "thời khóa biểu",
    "lịch học",
    "lịch bảo vệ",
    "kết quả xét",
    "thông báo nộp",
    "tuyển dụng",
    "tuyển sinh đợt",
    "lịch tiếp công dân",
    "lịch trực",
)


class DocumentMetadata(BaseModel):
    doc_id: str
    title: str
    decision_number: str | None = None
    issued_date: str | None = None
    category: str
    source_url: str
    seed_url: str | None = None
    local_path: str | None = None
    file_ext: str | None = None
    content_sha256: str | None = None
    duplicate_of: str | None = None
    download_status: str = "pending"  # ok | failed | skipped | duplicate
    error: str | None = None
    priority_score: int = Field(default=0, exclude=True)


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a downloaded document for duplicate detection."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def is_regulation_document(title: str, decision_number: str | None = None, url: str = "") -> tuple[bool, str]:
    """Check whether a discovered link is a normative ICTU regulation (not a short notice/schedule)."""
    haystack = unicodedata.normalize("NFC", f"{title} {decision_number or ''} {url}").lower()
    for bad_kw in REGULATION_EXCLUDE_KEYWORDS:
        if bad_kw in haystack:
            return False, f"excluded_noise:{bad_kw}"
    for good_kw in REGULATION_INCLUDE_KEYWORDS:
        if good_kw in haystack:
            return True, f"matched:{good_kw}"
    if decision_number and any(tok in decision_number.lower() for tok in ("qđ", "tt-", "nđ-", "hd-")):
        return True, f"matched_decision:{decision_number}"
    return False, "no_regulation_keyword"


def normalize_nfc(text: str) -> str:
    """Normalize Vietnamese text to Unicode NFC and collapse whitespace."""
    cleaned = unicodedata.normalize("NFC", text or "")
    return re.sub(r"\s+", " ", cleaned).strip()


def is_document_link(href: str) -> bool:
    """Check whether a URL points to a PDF/DOCX/DOC file or Google Drive."""
    if not href:
        return False
    lower = href.lower().strip()
    if lower.startswith(("javascript:", "mailto:", "tel:", "#")):
        return False
    parsed = urlparse(lower)
    path = parsed.path
    if any(path.endswith(ext) for ext in DOC_EXTENSIONS):
        return True
    return "drive.google.com" in parsed.netloc or "docs.google.com" in parsed.netloc


def extract_decision_number(text: str) -> str | None:
    match = DECISION_NUMBER_RE.search(text)
    if match:
        candidate = match.group(1).strip(".,;:) ")
        # Filter out pure dates like 12/05/2023
        if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", candidate):
            return None
        return candidate
    return None


def extract_issued_date(text: str) -> str | None:
    m_vn = DATE_VN_RE.search(text)
    if m_vn:
        d, m, y = m_vn.groups()
        return f"{int(d):02d}/{int(m):02d}/{y}"
    m_slash = DATE_SLASH_RE.search(text)
    if m_slash:
        raw = m_slash.group(1).replace("-", "/").replace(".", "/")
        parts = raw.split("/")
        if len(parts) == 3:
            d, m, y = parts
            if 1 <= int(d) <= 31 and 1 <= int(m) <= 12 and 1990 <= int(y) <= 2100:
                return f"{int(d):02d}/{int(m):02d}/{y}"
    return None


def make_doc_id(decision_number: str | None, url: str, category: str) -> str:
    short_hash = hashlib.md5(url.encode("utf-8"), usedforsecurity=False).hexdigest()[:6]
    if decision_number:
        slug = re.sub(r"[^A-Za-z0-9]+", "_", decision_number).strip("_")
        slug = slug[:36]
        return f"ICTU_{slug}_{short_hash}"
    cat_prefix = re.sub(r"[^A-Za-z0-9]+", "_", category).upper()[:16]
    return f"ICTU_{cat_prefix}_{short_hash}"


def compute_priority(title: str, decision_number: str | None, category: str, url: str) -> int:
    score = CATEGORY_PRIORITY.get(category, 0)
    haystack = f"{title} {decision_number or ''} {url}".lower()
    for kw, weight in PRIORITY_KEYWORDS:
        if kw in haystack:
            score += weight
    if url.lower().endswith(".pdf"):
        score += 8
    elif "drive.google.com" in url.lower():
        score += 4
    return score


def extract_links_from_html(html: str, page_url: str, category: str) -> list[DocumentMetadata]:
    """Parse HTML and extract document links with surrounding Vietnamese context."""
    soup = BeautifulSoup(html, "lxml")
    found: dict[str, DocumentMetadata] = {}

    for a_tag in soup.find_all("a", href=True):
        href_val = a_tag.get("href")
        raw_href = (href_val[0] if isinstance(href_val, list) else str(href_val or "")).strip()
        full_url = urljoin(page_url, raw_href)
        if not is_document_link(full_url):
            continue

        anchor_text = normalize_nfc(a_tag.get_text(" ", strip=True))
        # Gather surrounding context from nearest row/list item/paragraph
        context_text = ""
        parent = a_tag.find_parent(["tr", "li", "p", "article", "div"])
        if parent is not None:
            context_text = normalize_nfc(parent.get_text(" ", strip=True))
            if len(context_text) > 500:
                context_text = context_text[:500]

        # Choose the most informative title
        generic_anchors = {"tải về", "download", "xem", "chi tiết", "tại đây", "link", "file", "pdf"}
        if anchor_text and anchor_text.lower() not in generic_anchors and len(anchor_text) >= 8:
            title = anchor_text
        elif context_text:
            title = context_text
        else:
            title = Path(urlparse(full_url).path).name or full_url

        # Strip trailing generic download words from title
        title = re.sub(r"\s*\b(tải về|download|xem chi tiết)\b\s*$", "", title, flags=re.IGNORECASE).strip(" -:|")
        if len(title) > 260:
            title = title[:257] + "..."

        combined = f"{title} {context_text}"
        decision_number = extract_decision_number(combined)
        issued_date = extract_issued_date(combined)
        doc_id = make_doc_id(decision_number, full_url, category)
        priority = compute_priority(title, decision_number, category, full_url)

        if full_url not in found or priority > found[full_url].priority_score:
            found[full_url] = DocumentMetadata(
                doc_id=doc_id,
                title=title,
                decision_number=decision_number,
                issued_date=issued_date,
                category=category,
                source_url=full_url,
                seed_url=page_url,
                priority_score=priority,
            )

    return list(found.values())


def detect_extension_from_bytes(header: bytes, fallback_url: str) -> str | None:
    """Detect file extension from magic bytes; return None if it looks like HTML."""
    stripped = header.lstrip()
    if stripped.startswith(b"%PDF"):
        return ".pdf"
    if header.startswith(b"PK\x03\x04"):
        return ".docx"
    if header.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        return ".doc"
    lower_head = stripped[:256].lower()
    if lower_head.startswith((b"<!doctype html", b"<html", b"<head", b"<script")):
        return None
    for ext in DOC_EXTENSIONS:
        if urlparse(fallback_url).path.lower().endswith(ext):
            return ext
    return None


def extract_gdrive_file_id(url: str) -> str | None:
    patterns = [
        r"/file/d/([a-zA-Z0-9_-]+)",
        r"/document/d/([a-zA-Z0-9_-]+)",
        r"/spreadsheets/d/([a-zA-Z0-9_-]+)",
        r"/presentation/d/([a-zA-Z0-9_-]+)",
    ]
    for pat in patterns:
        m = re.search(pat, url)
        if m:
            return m.group(1)
    qs = parse_qs(urlparse(url).query)
    if qs.get("id"):
        return qs["id"][0]
    return None


def download_via_gdown(doc: DocumentMetadata, output_dir: Path) -> tuple[bool, str | None, Path | None]:
    """Download a Google Drive / Google Docs link using gdown."""
    file_id = extract_gdrive_file_id(doc.source_url)
    tmp_path = output_dir / f"{doc.doc_id}.tmp"
    try:
        if "docs.google.com/document/d/" in doc.source_url and file_id:
            export_url = f"https://docs.google.com/document/d/{file_id}/export?format=docx"
            result = gdown.download(url=export_url, output=str(tmp_path), quiet=True)
        elif file_id:
            result = gdown.download(id=file_id, output=str(tmp_path), quiet=True)
        else:
            result = gdown.download(url=doc.source_url, output=str(tmp_path), quiet=True)

        if not result or not tmp_path.exists() or tmp_path.stat().st_size < 512:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            return False, "Google Drive download failed (private/locked or empty file)", None

        head = tmp_path.read_bytes()[:512]
        ext = detect_extension_from_bytes(head, doc.source_url)
        if not ext:
            tmp_path.unlink(missing_ok=True)
            return False, "Google Drive returned HTML/access-denied page instead of document", None

        final_path = output_dir / f"{doc.doc_id}{ext}"
        if final_path.exists():
            final_path.unlink()
        tmp_path.rename(final_path)
        return True, None, final_path
    except Exception as exc:  # noqa: BLE001
        tmp_path.unlink(missing_ok=True)
        return False, f"gdown error: {exc}", None


def download_via_httpx(doc: DocumentMetadata, output_dir: Path, timeout: float = 45.0) -> tuple[bool, str | None, Path | None]:
    """Download a direct PDF/DOCX/DOC link using httpx."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        )
    }
    try:
        with httpx.Client(follow_redirects=True, timeout=timeout, verify=True, headers=headers) as client:
            resp = client.get(doc.source_url)
            if resp.status_code != 200:
                return False, f"HTTP {resp.status_code}", None
            content = resp.content
            if len(content) < 512:
                return False, "Downloaded file too small (<512 bytes)", None
            ext = detect_extension_from_bytes(content[:512], doc.source_url)
            if not ext:
                return False, "Response is HTML or unsupported binary, not PDF/DOCX/DOC", None
            final_path = output_dir / f"{doc.doc_id}{ext}"
            final_path.write_bytes(content)
            return True, None, final_path
    except Exception as exc:  # noqa: BLE001
        return False, f"httpx error: {exc}", None


async def crawl_seed_pages(seed_file: Path) -> list[DocumentMetadata]:
    """Crawl all enabled seed URLs using Crawl4AI and collect candidate document links."""
    from crawl4ai import AsyncWebCrawler, BrowserConfig, CacheMode, CrawlerRunConfig

    config_data: dict[str, Any] = yaml.safe_load(seed_file.read_text(encoding="utf-8"))
    seeds = [s for s in config_data.get("seed_urls", []) if s.get("enabled", True)]

    browser_cfg = BrowserConfig(headless=True, verbose=False)
    run_cfg = CrawlerRunConfig(
        cache_mode=CacheMode.BYPASS,
        page_timeout=45000,
        word_count_threshold=5,
    )

    all_docs: dict[str, DocumentMetadata] = {}
    async with AsyncWebCrawler(config=browser_cfg) as crawler:
        for seed in seeds:
            url = seed["url"]
            category = seed["category"]
            logger.info("Crawling seed [%s]: %s", category, url)
            try:
                result = await crawler.arun(url=url, config=run_cfg)
                if not result.success or not result.html:
                    logger.warning("Failed to crawl %s: %s", url, getattr(result, "error_message", "empty html"))
                    continue
                docs = extract_links_from_html(result.html, url, category)
                logger.info("Found %d document link(s) on %s", len(docs), url)
                for doc in docs:
                    existing = all_docs.get(doc.source_url)
                    if existing is None or doc.priority_score > existing.priority_score:
                        all_docs[doc.source_url] = doc
            except Exception as exc:  # noqa: BLE001
                logger.error("Exception crawling %s: %s", url, exc)

    ranked = sorted(all_docs.values(), key=lambda d: (-d.priority_score, d.doc_id))
    return ranked


def run_crawler(
    seed_file: Path,
    output_dir: Path,
    limit: int | None,
    only_regulations: bool = True,
) -> list[DocumentMetadata]:
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates = asyncio.run(crawl_seed_pages(seed_file))
    logger.info("Total unique candidate document links discovered: %d", len(candidates))

    if only_regulations:
        filtered: list[DocumentMetadata] = []
        skipped_noise = 0
        for doc in candidates:
            keep, _ = is_regulation_document(doc.title, doc.decision_number, doc.source_url)
            if keep:
                filtered.append(doc)
            else:
                skipped_noise += 1
        logger.info(
            "Regulation filter (--only-regulations): kept=%d | skipped_non_regulation=%d",
            len(filtered),
            skipped_noise,
        )
        candidates = filtered

    selected = candidates[:limit] if (limit and limit > 0) else candidates
    logger.info("Downloading %d prioritized document(s) into %s", len(selected), output_dir)

    # Pre-index SHA-256 hashes of already-present files to avoid downloading identical binaries
    seen_hashes: dict[str, str] = {}
    for existing_p in output_dir.iterdir():
        if existing_p.is_file() and existing_p.suffix.lower() in DOC_EXTENSIONS and existing_p.stat().st_size >= 512:
            seen_hashes[compute_file_sha256(existing_p)] = existing_p.stem

    ok_count = 0
    dup_count = 0
    err_count = 0

    for idx, doc in enumerate(selected, start=1):
        # Skip if already downloaded locally
        existing_file = next(
            (output_dir / f"{doc.doc_id}{ext}" for ext in DOC_EXTENSIONS if (output_dir / f"{doc.doc_id}{ext}").exists()),
            None,
        )
        if existing_file is not None and existing_file.stat().st_size >= 512:
            file_hash = compute_file_sha256(existing_file)
            doc.content_sha256 = file_hash
            doc.local_path = existing_file.as_posix()
            doc.file_ext = existing_file.suffix.lower()
            doc.download_status = "ok"
            seen_hashes.setdefault(file_hash, doc.doc_id)
            ok_count += 1
            logger.info("[%d/%d] Cached: %s -> %s", idx, len(selected), doc.doc_id, existing_file.name)
            continue

        is_drive = "drive.google.com" in doc.source_url.lower() or "docs.google.com" in doc.source_url.lower()
        logger.info("[%d/%d] Downloading (%s): %s", idx, len(selected), "gdown" if is_drive else "httpx", doc.title[:80])

        if is_drive:
            ok, err, path = download_via_gdown(doc, output_dir)
        else:
            ok, err, path = download_via_httpx(doc, output_dir)

        if ok and path is not None:
            file_hash = compute_file_sha256(path)
            doc.content_sha256 = file_hash
            if file_hash in seen_hashes and seen_hashes[file_hash] != doc.doc_id:
                orig_id = seen_hashes[file_hash]
                path.unlink(missing_ok=True)
                doc.download_status = "duplicate"
                doc.duplicate_of = orig_id
                doc.local_path = None
                dup_count += 1
                logger.info("  -> DUPLICATE (sha256 matches %s); removed redundant copy.", orig_id)
            else:
                seen_hashes[file_hash] = doc.doc_id
                doc.local_path = path.as_posix()
                doc.file_ext = path.suffix.lower()
                doc.download_status = "ok"
                ok_count += 1
                logger.info("  -> OK: %s (%d KB)", path.name, path.stat().st_size // 1024)
        else:
            doc.download_status = "failed"
            doc.error = err
            err_count += 1
            logger.warning("  -> FAILED (%s): %s", doc.source_url, err)

    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps([d.model_dump() for d in selected], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "Crawl finished: total_selected=%d | success=%d | duplicates=%d | failed=%d | metadata=%s",
        len(selected),
        ok_count,
        dup_count,
        err_count,
        metadata_path,
    )
    return selected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Crawl and download ICTU regulation documents.")
    parser.add_argument(
        "--seed-file",
        type=Path,
        default=Path("configs/seed_urls.yaml"),
        help="Path to seed URLs YAML file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory to save downloaded documents and metadata.json.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Maximum number of prioritized documents to download (0 = all).",
    )
    parser.add_argument(
        "--only-regulations",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Filter out non-regulation notices/schedules/student lists (default: True).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_crawler(
        seed_file=args.seed_file,
        output_dir=args.output_dir,
        limit=args.limit,
        only_regulations=args.only_regulations,
    )


if __name__ == "__main__":
    main()
