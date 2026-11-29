"""Document-to-Markdown parser using Docling + Gemini 2.5 Flash Vision OCR fallback (Phase 1).

Converts downloaded PDF/DOCX files in ``data/raw/`` into clean Unicode NFC
Markdown files in ``data/parsed_md/``.

Strategy:
- Text-based PDFs & DOCX -> Docling ``DocumentConverter``.
- Scanned PDFs (or PDFs with pages having < 50 extracted chars/page via pypdfium2)
  -> Render scanned pages to PNG via ``pypdfium2`` and OCR with ``gemini-2.5-flash``
  preserving Markdown tables and stripping repetitive headers/footers/stamp noise.
- Automatically skips files already parsed unless ``--force`` is passed.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import re
import unicodedata
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
from dotenv import load_dotenv
from google import genai
from google.genai import types

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("parse_docs")

SCAN_CHAR_THRESHOLD = 50

OCR_PROMPT = """Bạn là chuyên gia số hóa văn bản quy chế giáo dục đại học Việt Nam (ICTU).
Hãy chuyển trang tài liệu trong ảnh sang định dạng Markdown SẠCH và CHÍNH XÁC TUYỆT ĐỐI theo quy tắc sau:
1. Giữ nguyên đầy đủ nội dung tiếng Việt có dấu, đánh số phân cấp: CHƯƠNG, Điều, Khoản (1., 2., ...), Điểm (a), b), đ)...).
2. BẢO TOÀN NGUYÊN VẸN mọi bảng biểu (thang điểm, quy đổi điểm, mức học bổng, khung kỷ luật...) dưới dạng chuẩn Markdown table (`| Cột 1 | Cột 2 |` kèm dòng `|---|---|`). Không bỏ sót hàng/cột nào.
3. LOẠI BỎ hoàn toàn: số trang ở đầu/cuối trang, tiêu đề lặp lại giữa các trang, watermark, dấu mộc đỏ / chữ ký scan bị nhòe rác.
4. KHÔNG giải thích, KHÔNG thêm lời mở đầu/kết thúc, KHÔNG bọc toàn bộ trong khối ```markdown. Chỉ xuất nội dung Markdown thuần túy của trang này."""

# Patterns to clean up repetitive PDF page numbers / noise lines
PAGE_NUMBER_LINE_RE = re.compile(
    r"^\s*(?:Trang|Page)?\s*[-–—]?\s*\d{1,3}\s*(?:/\s*\d{1,3})?\s*[-–—]?\s*$",
    re.IGNORECASE,
)


def normalize_and_clean_markdown(text: str) -> str:
    """Apply Unicode NFC normalization and remove repetitive page-number noise."""
    text = unicodedata.normalize("NFC", text or "")
    lines = text.splitlines()
    cleaned: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped and PAGE_NUMBER_LINE_RE.match(stripped):
            continue
        cleaned.append(line.rstrip())
    result = "\n".join(cleaned)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip() + "\n"


def inspect_pdf_pages(pdf_path: Path) -> tuple[int, list[int], list[int]]:
    """Return (num_pages, scanned_page_indices, text_page_indices) using pypdfium2."""
    doc = pdfium.PdfDocument(str(pdf_path))
    scanned_pages: list[int] = []
    text_pages: list[int] = []
    try:
        num_pages = len(doc)
        for idx in range(num_pages):
            page = doc[idx]
            textpage = page.get_textpage()
            raw_text = textpage.get_text_bounded() or ""
            char_count = len(re.sub(r"\s+", "", raw_text))
            if char_count < SCAN_CHAR_THRESHOLD:
                scanned_pages.append(idx)
            else:
                text_pages.append(idx)
    finally:
        doc.close()
    return num_pages, scanned_pages, text_pages


def render_pdf_page_png(pdf_path: Path, page_index: int, scale: float = 2.0) -> bytes:
    """Render a single PDF page to PNG bytes using pypdfium2."""
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        page = doc[page_index]
        bitmap = page.render(scale=scale)
        pil_img = bitmap.to_pil()
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return buf.getvalue()
    finally:
        doc.close()


def ocr_pdf_with_gemini(
    pdf_path: Path,
    page_indices: list[int],
    client: genai.Client,
    model_name: str,
    exhausted_models: set[str] | None = None,
) -> str:
    """OCR specified PDF pages using Gemini vision (with RPM backoff & daily-quota rotation)."""
    import time

    from src.agents.state import (
        DEFAULT_FAST_FALLBACKS,
        RPM_BACKOFF_SCHEDULE,
        resolve_gemini_candidates,
    )

    page_markdowns: list[str] = []
    fallback_models = resolve_gemini_candidates(model_name, DEFAULT_FAST_FALLBACKS)
    exhausted = exhausted_models if exhausted_models is not None else set()

    for p_idx in page_indices:
        png_bytes = render_pdf_page_png(pdf_path, p_idx, scale=1.5)
        response = None
        last_err: Exception | None = None

        for active_model in fallback_models:
            if active_model in exhausted:
                continue
            rpm_attempt = 0
            while True:
                logger.info("  [Gemini OCR] %s — page %d (model=%s)", pdf_path.name, p_idx + 1, active_model)
                try:
                    ocr_contents: list[Any] = [
                        types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
                        OCR_PROMPT,
                    ]
                    response = client.models.generate_content(
                        model=active_model,
                        contents=ocr_contents,
                        config=types.GenerateContentConfig(temperature=0.0),
                    )
                    break
                except Exception as exc:
                    last_err = exc
                    err_str = str(exc)
                    if "404" in err_str or "NOT_FOUND" in err_str:
                        logger.warning("OCR model %s returned 404; rotating...", active_model)
                        exhausted.add(active_model)
                        break
                    if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                        if "perday" in err_str.lower() or "requests per day" in err_str.lower():
                            logger.warning("OCR model %s hit daily quota; rotating...", active_model)
                            exhausted.add(active_model)
                            break
                        if rpm_attempt < len(RPM_BACKOFF_SCHEDULE):
                            wait_s = RPM_BACKOFF_SCHEDULE[rpm_attempt]
                            rpm_attempt += 1
                            logger.warning("OCR model %s hit 429 RPM; backing off %ds...", active_model, wait_s)
                            time.sleep(wait_s)
                            continue
                        break
                    if (
                        "503" in err_str
                        or "UNAVAILABLE" in err_str
                        or "timed out" in err_str.lower()
                        or "timeout" in err_str.lower()
                    ):
                        if rpm_attempt < len(RPM_BACKOFF_SCHEDULE):
                            wait_s = RPM_BACKOFF_SCHEDULE[rpm_attempt]
                            rpm_attempt += 1
                            logger.warning("Transient Gemini 503/timeout; backing off %ds...", wait_s)
                            time.sleep(wait_s)
                            continue
                        break
                    raise
            if response is not None:
                break

        if response is None:
            if all(m in exhausted for m in fallback_models):
                raise RuntimeError("ALL_OCR_MODELS_QUOTA_EXHAUSTED")
            raise RuntimeError(f"Gemini OCR failed on page {p_idx + 1}: {last_err}")

        page_text = (response.text or "").strip()
        page_text = re.sub(r"^```(?:markdown)?\s*", "", page_text)
        page_text = re.sub(r"\s*```$", "", page_text)
        if page_text:
            page_markdowns.append(page_text)
    return "\n\n".join(page_markdowns)


def convert_with_docling(file_path: Path, converter: Any) -> str:
    """Convert a text PDF or DOCX file to Markdown using Docling."""
    result = converter.convert(str(file_path))
    return result.document.export_to_markdown()


def build_docling_converter() -> Any:
    """Lazily initialize Docling DocumentConverter (fast text pipeline without heavy OCR)."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    pdf_opts = PdfPipelineOptions()
    pdf_opts.do_ocr = False
    pdf_opts.do_table_structure = True

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_opts),
        }
    )


def parse_single_document(
    file_path: Path,
    out_md_path: Path,
    converter_holder: dict[str, Any],
    gemini_client: genai.Client | None,
    gemini_model: str,
    force: bool = False,
    exhausted_models: set[str] | None = None,
) -> dict[str, Any]:
    """Parse one document into Markdown. Returns a status dictionary."""
    if not force and out_md_path.exists() and out_md_path.stat().st_size > 100:
        logger.info("Skip (already parsed): %s", out_md_path.name)
        return {"file": file_path.name, "output": out_md_path.as_posix(), "method": "skipped", "status": "ok"}

    ext = file_path.suffix.lower()
    if ext == ".doc":
        msg = "Legacy binary .doc format is not directly supported by Docling; convert to .docx or .pdf first."
        logger.warning("Skipping %s: %s", file_path.name, msg)
        return {"file": file_path.name, "output": None, "method": "unsupported", "status": "failed", "error": msg}

    try:
        method = "docling"
        if ext == ".pdf":
            num_pages, scanned_pages, text_pages = inspect_pdf_pages(file_path)
            logger.info(
                "Inspecting PDF %s: %d page(s) (%d text, %d scanned < %d chars)",
                file_path.name,
                num_pages,
                len(text_pages),
                len(scanned_pages),
                SCAN_CHAR_THRESHOLD,
            )
            if len(scanned_pages) > 0 and (len(text_pages) == 0 or len(scanned_pages) / max(num_pages, 1) >= 0.4):
                # Primarily scanned PDF -> full Gemini Vision OCR
                if gemini_client is None:
                    raise RuntimeError("GOOGLE_API_KEY is missing; cannot run Gemini Vision OCR on scanned PDF.")
                method = "gemini_ocr"
                raw_md = ocr_pdf_with_gemini(
                    file_path,
                    page_indices=list(range(num_pages)),
                    client=gemini_client,
                    model_name=gemini_model,
                    exhausted_models=exhausted_models,
                )
            else:
                # Text PDF -> Docling (+ Gemini OCR for any individual scanned pages)
                if "converter" not in converter_holder:
                    converter_holder["converter"] = build_docling_converter()
                raw_md = convert_with_docling(file_path, converter_holder["converter"])
                if scanned_pages and gemini_client is not None:
                    method = "docling+gemini_ocr"
                    try:
                        extra_md = ocr_pdf_with_gemini(
                            file_path,
                            page_indices=scanned_pages,
                            client=gemini_client,
                            model_name=gemini_model,
                            exhausted_models=exhausted_models,
                        )
                        if extra_md.strip():
                            raw_md = raw_md + "\n\n" + extra_md
                    except RuntimeError:
                        logger.warning("Skipped scanned-page OCR appendix on %s due to quota.", file_path.name)
        elif ext == ".docx":
            if "converter" not in converter_holder:
                converter_holder["converter"] = build_docling_converter()
            raw_md = convert_with_docling(file_path, converter_holder["converter"])
        else:
            return {
                "file": file_path.name,
                "output": None,
                "method": "unsupported",
                "status": "failed",
                "error": f"Unsupported extension: {ext}",
            }

        clean_md = normalize_and_clean_markdown(raw_md)
        out_md_path.parent.mkdir(parents=True, exist_ok=True)
        out_md_path.write_text(clean_md, encoding="utf-8")
        logger.info("Parsed [%s] -> %s (%d chars)", method, out_md_path.name, len(clean_md))
        return {
            "file": file_path.name,
            "output": out_md_path.as_posix(),
            "method": method,
            "chars": len(clean_md),
            "status": "ok",
        }
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to parse %s: %s", file_path.name, exc)
        return {
            "file": file_path.name,
            "output": None,
            "method": "error",
            "status": "failed",
            "error": str(exc),
        }


def run_parser(raw_dir: Path, output_dir: Path, force: bool = False) -> list[dict[str, Any]]:
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    gemini_model = os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    gemini_client = (
        genai.Client(api_key=api_key, http_options={"timeout": 45000}) if api_key else None
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = raw_dir / "metadata.json"

    targets: list[tuple[str, Path]] = []
    if metadata_path.exists():
        items = json.loads(metadata_path.read_text(encoding="utf-8"))
        for item in items:
            if item.get("download_status") == "ok" and item.get("local_path"):
                p = Path(item["local_path"])
                if p.exists():
                    targets.append((item["doc_id"], p))
    else:
        for p in sorted(raw_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".pdf", ".docx", ".doc"}:
                targets.append((p.stem, p))

    # Prioritize DOCX & text-based PDFs first (zero API cost), then scanned PDFs
    def _sort_key(item: tuple[str, Path]) -> tuple[int, str]:
        p = item[1]
        if p.suffix.lower() == ".docx":
            return (0, p.name)
        if p.suffix.lower() == ".pdf":
            try:
                num_p, scanned_p, text_p = inspect_pdf_pages(p)
                if len(text_p) > 0 and len(scanned_p) / max(num_p, 1) < 0.4:
                    return (1, p.name)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Could not pre-inspect PDF %s: %s", p.name, exc)
            return (2, p.name)
        return (3, p.name)

    targets.sort(key=_sort_key)
    logger.info("Found %d downloaded file(s) to parse in %s", len(targets), raw_dir)
    converter_holder: dict[str, Any] = {}
    exhausted_models: set[str] = set()
    results: list[dict[str, Any]] = []

    for doc_id, file_path in targets:
        out_md = output_dir / f"{doc_id}.md"
        res = parse_single_document(
            file_path=file_path,
            out_md_path=out_md,
            converter_holder=converter_holder,
            gemini_client=gemini_client,
            gemini_model=gemini_model,
            force=force,
            exhausted_models=exhausted_models,
        )
        res["doc_id"] = doc_id
        results.append(res)

    report_path = output_dir / "parse_report.json"
    report_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    ok = sum(1 for r in results if r["status"] == "ok")
    failed = sum(1 for r in results if r["status"] != "ok")
    logger.info("Parsing complete: ok=%d | failed=%d | report=%s", ok, failed, report_path)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parse raw ICTU PDF/DOCX documents to clean Markdown.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/parsed_md"))
    parser.add_argument("--force", action="store_true", help="Re-parse files even if Markdown already exists.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_parser(raw_dir=args.raw_dir, output_dir=args.output_dir, force=args.force)


if __name__ == "__main__":
    main()
