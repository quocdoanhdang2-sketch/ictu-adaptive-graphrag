"""3-Phase Knowledge Graph Builder for ICTU Adaptive GraphRAG (Phase 2 — Upgraded).

Reads ``data/parsed_md/chunks.jsonl`` and ingests into Neo4j 5.x with
resumable checkpointing in ``data/parsed_md/ingested_ids.txt``:

- **Phase A**: Structural Graph (``VanBan -> Chuong -> Dieu -> Khoan``) +
  dense embeddings via ``EMBEDDING_MODEL`` (``EMBEDDING_DIM`` dimensions).
- **Phase B**: Legal cross-references (``THAM_CHIEU``) and amendments / temporal
  relations (``SUA_DOI_BO_SUNG``) from extracted chunk metadata.
- **Phase C**: Article-level batched semantic extraction (max 4 ``Khoan``/request,
  ~70% fewer Gemini API calls) with 3-shot Vietnamese legal prompt explicitly
  extracting ``CheTai`` and ``NgoaiLe``, exponential backoff (``5s -> 15s -> 30s -> 60s``),
  per-``Dieu`` checkpointing, and ``--phase c-only`` resume mode.
"""

from __future__ import annotations

import argparse
import asyncio
import html
import json
import logging
import os
import re
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from src.agents.state import DEFAULT_FAST_FALLBACKS, resolve_gemini_candidates
from src.graph.multi_tenant import infer_hierarchy_and_tenant
from src.graph.neo4j_client import Neo4jClient
from src.ingestion.entity_resolver import EntityResolver, normalize_ictu_text
from src.ingestion.legal_chunker import extract_amendments

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("kg_builder")

BACKOFF_SCHEDULE_SECONDS: tuple[int, ...] = (5, 15, 30, 60)


# ---------------------------------------------------------------------------
# Structured Output Pydantic models for Phase C (Single & Article-Batched)
# ---------------------------------------------------------------------------
class ExtractedEntityItem(BaseModel):
    name: str = Field(description="Tên ngắn gọn, chuẩn hóa của thực thể tiếng Việt.")
    description: str = Field(default="", description="Mô tả ngắn gọn hoặc ngưỡng định lượng.")


class ExtractedSemantics(BaseModel):
    doi_tuong: list[ExtractedEntityItem] = Field(
        default_factory=list,
        description="Đối tượng áp dụng (VD: Sinh viên chính quy, Giảng viên, Cố vấn học tập).",
    )
    dieu_kien: list[ExtractedEntityItem] = Field(
        default_factory=list,
        description="Điều kiện, ngưỡng điểm, số tín chỉ hoặc yêu cầu tiên quyết.",
    )
    quyen_loi_nghia_vu: list[ExtractedEntityItem] = Field(
        default_factory=list,
        description="Quyền lợi, chính sách hỗ trợ, học bổng hoặc nghĩa vụ phải thực hiện.",
    )
    che_tai: list[ExtractedEntityItem] = Field(
        default_factory=list,
        description=(
            "Hình thức xử lý học vụ hoặc kỷ luật: cảnh báo học vụ, buộc thôi học, đình chỉ thi, "
            "khiển trách, cảnh cáo, trừ điểm, hủy kết quả thi, hạ bậc xếp loại tốt nghiệp..."
        ),
    )
    ngoai_le: list[ExtractedEntityItem] = Field(
        default_factory=list,
        description=(
            "Trường hợp ngoại lệ, miễn trừ, giảm trừ: trừ trường hợp, ngoại trừ, miễn giảm, "
            "diện chính sách, khuyết tật, bảo lưu, gia hạn thời gian học tập..."
        ),
    )


class ClauseSemantics(ExtractedSemantics):
    node_id: str = Field(description="Chính xác node_id của Khoản được cung cấp trong đầu vào.")


class BatchArticleSemantics(BaseModel):
    clauses: list[ClauseSemantics] = Field(
        default_factory=list,
        description="Danh sách kết quả trích xuất ngữ nghĩa tương ứng với từng node_id trong Điều.",
    )


BATCH_SEMANTIC_EXTRACTION_PROMPT = """Bạn là chuyên gia trích xuất Đồ thị Tri thức quy chế đại học Việt Nam (ICTU).
Nhiệm vụ: Với danh sách tối đa 4 Khoản thuộc cùng một Điều dưới đây, hãy trích xuất chính xác (KHÔNG bịa đặt) 5 loại thực thể cho TỪNG `node_id`:
1. `doi_tuong` (DoiTuong): Đối tượng áp dụng.
2. `dieu_kien` (DieuKien): Điều kiện, ngưỡng điểm GPA/CPA, số tín chỉ, tỷ lệ, thời hạn.
3. `quyen_loi_nghia_vu` (QuyenLoi_NghiaVu): Quyền lợi, học bổng, chính sách hỗ trợ hoặc nghĩa vụ.
4. `che_tai` (CheTai) — BẮT BUỘC CHÚ Ý: cảnh báo học vụ, buộc thôi học, đình chỉ thi, đình chỉ học tập, khiển trách, cảnh cáo, trừ 25%/50% điểm, hủy kết quả thi, hạ bậc xếp loại tốt nghiệp...
5. `ngoai_le` (NgoaiLe) — BẮT BUỘC CHÚ Ý: trừ trường hợp, ngoại trừ, miễn giảm, diện chính sách, sinh viên khuyết tật, bảo lưu kết quả, gia hạn thời gian học tập, trường hợp bất khả kháng...

### 3 VÍ DỤ FEW-SHOT MẪU (QUY CHẾ ĐH VIỆT NAM):

[Ví dụ 1 — Bắt CheTai & DieuKien]
Input: node_id="EX_D15_K1" | "Sinh viên bị cảnh báo kết quả học tập nếu tổng số tín chỉ điểm F tồn đọng vượt quá 24 tín chỉ; nếu bị cảnh báo 2 lần liên tiếp sẽ bị buộc thôi học."
Output:
- doi_tuong: [{"name": "Sinh viên"}]
- dieu_kien: [{"name": "Tổng số tín chỉ điểm F tồn đọng > 24 tín chỉ"}, {"name": "Bị cảnh báo kết quả học tập 2 lần liên tiếp"}]
- che_tai: [{"name": "Cảnh báo kết quả học tập"}, {"name": "Buộc thôi học"}]
- ngoai_le: []

[Ví dụ 2 — Bắt CheTai thi cử & NgoaiLe]
Input: node_id="EX_D20_K3" | "Sinh viên mang tài liệu vào phòng thi bị đình chỉ thi và hủy kết quả thi học phần (điểm 0), trừ trường hợp đề thi mở được phép sử dụng tài liệu theo quy định của giảng viên."
Output:
- doi_tuong: [{"name": "Sinh viên"}]
- dieu_kien: [{"name": "Mang tài liệu vào phòng thi"}]
- che_tai: [{"name": "Đình chỉ thi"}, {"name": "Hủy kết quả thi học phần (điểm 0)"}]
- ngoai_le: [{"name": "Trừ trường hợp đề thi mở được phép sử dụng tài liệu"}]

[Ví dụ 3 — Bắt NgoaiLe chính sách & QuyenLoi_NghiaVu]
Input: node_id="EX_D7_K2" | "Sinh viên phải đăng ký tối thiểu 14 tín chỉ mỗi học kỳ, ngoại trừ học kỳ cuối khóa hoặc sinh viên thuộc diện chính sách, sinh viên khuyết tật được Hiệu trưởng cho phép bảo lưu, gia hạn thời gian học tập."
Output:
- doi_tuong: [{"name": "Sinh viên"}, {"name": "Sinh viên diện chính sách"}, {"name": "Sinh viên khuyết tật"}]
- quyen_loi_nghia_vu: [{"name": "Đăng ký tối thiểu 14 tín chỉ mỗi học kỳ"}]
- ngoai_le: [{"name": "Ngoại trừ học kỳ cuối khóa"}, {"name": "Sinh viên diện chính sách/khuyết tật được bảo lưu, gia hạn thời gian học tập"}]

---
### DỮ LIỆU CẦN TRÍCH XUẤT (GIỮ NGUYÊN CHÍNH XÁC `node_id` CHO TỪNG KHOẢN):
{clauses_block}
"""

# Mapping from ExtractedSemantics field -> (Neo4j Label, Neo4j Relationship from Khoan)
SEMANTIC_FIELD_MAP: list[tuple[str, str, str]] = [
    ("doi_tuong", "DoiTuong", "AP_DUNG_CHO"),
    ("dieu_kien", "DieuKien", "YEU_CAU_DIEU_KIEN"),
    ("quyen_loi_nghia_vu", "QuyenLoi_NghiaVu", "DAN_DEN_KET_QUA"),
    ("che_tai", "CheTai", "DAN_DEN_KET_QUA"),
    ("ngoai_le", "NgoaiLe", "CO_NGOAI_LE"),
]


def group_chunks_by_article(
    chunks: list[dict[str, Any]],
    max_clauses_per_batch: int = 4,
) -> list[list[dict[str, Any]]]:
    """Group chunks by ``(doc_id, article_number)`` into batches of at most ``max_clauses_per_batch``."""
    grouped: OrderedDict[tuple[str, str], list[dict[str, Any]]] = OrderedDict()
    for chunk in chunks:
        key = (str(chunk.get("doc_id", "")), str(chunk.get("article_number", "0")))
        grouped.setdefault(key, []).append(chunk)

    batches: list[list[dict[str, Any]]] = []
    cap = max(1, int(max_clauses_per_batch))
    for article_chunks in grouped.values():
        for i in range(0, len(article_chunks), cap):
            batches.append(article_chunks[i : i + cap])
    return batches


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------
class CheckpointStore:
    """Append-only checkpoint store in ``data/parsed_md/ingested_ids.txt``."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.completed: set[str] = set()
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                key = line.strip()
                if key:
                    self.completed.add(key)

    def has(self, phase: str, node_id: str) -> bool:
        return f"{phase}:{node_id}" in self.completed

    def mark(self, phase: str, node_id: str) -> None:
        key = f"{phase}:{node_id}"
        if key not in self.completed:
            self.completed.add(key)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(key + "\n")

    def clear_phase(self, phase: str) -> int:
        """Remove all checkpoint entries for ``phase`` (e.g. 'B') and rewrite the file."""
        prefix = f"{phase}:"
        to_remove = {k for k in self.completed if k.startswith(prefix)}
        if not to_remove:
            return 0
        self.completed -= to_remove
        self.path.parent.mkdir(parents=True, exist_ok=True)
        content = "\n".join(sorted(self.completed))
        if content:
            content += "\n"
        self.path.write_text(content, encoding="utf-8")
        return len(to_remove)


# ---------------------------------------------------------------------------
# Gemini Embedding & Batched Extraction helpers
# ---------------------------------------------------------------------------
class GeminiClientHelper:
    def __init__(self) -> None:
        load_dotenv()
        api_key = os.getenv("GOOGLE_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY is missing in .env")
        self.client = genai.Client(api_key=api_key, http_options={"timeout": 60000})
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001").strip()
        self.embedding_dim = int(os.getenv("EMBEDDING_DIM", "768"))
        self.fast_model = os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
        self._fallback_models = resolve_gemini_candidates(self.fast_model, DEFAULT_FAST_FALLBACKS)
        self._exhausted_models: set[str] = set()
        self._embed_cache: dict[str, list[float]] = {}

    @staticmethod
    def _parse_retry_delay(err_str: str, default_wait: int) -> int:
        m = re.search(r"retry in (\d+(?:\.\d+)?)s", err_str, re.IGNORECASE)
        if m:
            return min(int(float(m.group(1))) + 2, 70)
        m2 = re.search(r"'retryDelay':\s*'(\d+)s'", err_str)
        if m2:
            return min(int(m2.group(1)) + 2, 70)
        return default_wait

    def embed_text(self, text: str) -> list[float]:
        """Compute a single normalized embedding with caching and exponential backoff."""
        key = text.strip()
        if key in self._embed_cache:
            return self._embed_cache[key]

        last_err: Exception | None = None
        for wait_default in BACKOFF_SCHEDULE_SECONDS:
            try:
                resp = self.client.models.embed_content(
                    model=self.embedding_model,
                    contents=key[:8000],
                    config=types.EmbedContentConfig(output_dimensionality=self.embedding_dim),
                )
                if not resp.embeddings or not resp.embeddings[0].values:
                    raise RuntimeError("Empty embedding response.")
                vec = [float(v) for v in resp.embeddings[0].values]
                self._embed_cache[key] = vec
                return vec
            except Exception as exc:
                last_err = exc
                err_str = str(exc)
                if "perday" in err_str.lower() or "requests per day" in err_str.lower():
                    raise RuntimeError(f"Embedding daily quota exceeded: {err_str}") from exc
                wait_s = self._parse_retry_delay(err_str, wait_default)
                logger.warning("Embedding error (%s); retrying in %ds...", err_str[:80], wait_s)
                time.sleep(wait_s)
        raise RuntimeError(f"Failed to embed text: {last_err}")

    def embed_batch(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Batch embed texts with automatic rate-limit backoff."""
        results: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch_contents: Any = [t[:8000] for t in texts[i : i + batch_size]]
            last_err: Exception | None = None
            for wait_default in BACKOFF_SCHEDULE_SECONDS:
                try:
                    resp = self.client.models.embed_content(
                        model=self.embedding_model,
                        contents=batch_contents,
                        config=types.EmbedContentConfig(output_dimensionality=self.embedding_dim),
                    )
                    if not resp.embeddings:
                        raise RuntimeError("Empty batch embedding response.")
                    vecs = [[float(v) for v in (e.values or [])] for e in resp.embeddings]
                    results.extend(vecs)
                    last_err = None
                    break
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    err_str = str(exc)
                    wait_s = self._parse_retry_delay(err_str, wait_default)
                    logger.warning("Batch embedding error (%s); retrying in %ds...", err_str[:80], wait_s)
                    time.sleep(wait_s)
            if last_err is not None:
                raise RuntimeError(f"Batch embedding failed: {last_err}")
        return results

    def extract_article_batch_sync(
        self,
        article_batch: list[dict[str, Any]],
        sleep_fn: Any = time.sleep,
    ) -> dict[str, ExtractedSemantics]:
        """Extract semantics for up to 4 Khoan of the same Dieu in one Gemini call.

        Applies exponential backoff (5s -> 15s -> 30s -> 60s) on 429/ResourceExhausted/503,
        and rotates across fallback Flash models if a model is 404 or hits daily quota.
        """
        clauses_block = "\n\n".join(
            f"- node_id=\"{c['node_id']}\" | Breadcrumb={c.get('breadcrumb', '')}\n{c.get('content', '')[:1800]}"
            for c in article_batch
        )
        prompt = BATCH_SEMANTIC_EXTRACTION_PROMPT.replace("{clauses_block}", clauses_block)

        last_err: Exception | None = None
        backoff_idx = 0
        max_attempts = len(self._fallback_models) + len(BACKOFF_SCHEDULE_SECONDS) + 2

        for _ in range(max_attempts):
            if self.fast_model in self._exhausted_models:
                next_m = next((m for m in self._fallback_models if m not in self._exhausted_models), None)
                if not next_m:
                    raise RuntimeError("ALL_MODELS_QUOTA_EXHAUSTED")
                self.fast_model = next_m

            try:
                resp = self.client.models.generate_content(
                    model=self.fast_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.0,
                        response_mime_type="application/json",
                        response_schema=BatchArticleSemantics,
                    ),
                )
                if resp.parsed is not None and isinstance(resp.parsed, BatchArticleSemantics):
                    batch_out = resp.parsed
                else:
                    raw = (resp.text or "{}").strip()
                    batch_out = BatchArticleSemantics.model_validate_json(raw)
                return {item.node_id: item for item in batch_out.clauses}
            except Exception as exc:
                last_err = exc
                err_str = str(exc)
                if "404" in err_str or "NOT_FOUND" in err_str:
                    self._exhausted_models.add(self.fast_model)
                    next_m = next((m for m in self._fallback_models if m not in self._exhausted_models), None)
                    if next_m:
                        logger.warning("Model %s returned 404; rotating to %s", self.fast_model, next_m)
                        self.fast_model = next_m
                        continue
                    raise RuntimeError("ALL_MODELS_QUOTA_EXHAUSTED") from exc

                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "503" in err_str or "UNAVAILABLE" in err_str:
                    # Daily quota exceeded -> rotate immediately to next model
                    if "PerDay" in err_str or "requests per day" in err_str.lower():
                        self._exhausted_models.add(self.fast_model)
                        next_m = next((m for m in self._fallback_models if m not in self._exhausted_models), None)
                        if next_m:
                            logger.warning("Model %s hit daily quota; rotating to %s", self.fast_model, next_m)
                            self.fast_model = next_m
                            continue
                        raise RuntimeError("ALL_MODELS_QUOTA_EXHAUSTED") from exc

                    # Per-minute rate limit or 503 -> exponential backoff 5s -> 15s -> 30s -> 60s
                    if backoff_idx < len(BACKOFF_SCHEDULE_SECONDS):
                        wait_s = BACKOFF_SCHEDULE_SECONDS[backoff_idx]
                        backoff_idx += 1
                        logger.warning(
                            "Rate limit / 503 on %s (%s); backing off %ds...",
                            self.fast_model,
                            err_str[:80],
                            wait_s,
                        )
                        sleep_fn(wait_s)
                        continue

                    self._exhausted_models.add(self.fast_model)
                    backoff_idx = 0
                    next_m = next((m for m in self._fallback_models if m not in self._exhausted_models), None)
                    if next_m:
                        self.fast_model = next_m
                        continue
                    raise RuntimeError("ALL_MODELS_QUOTA_EXHAUSTED") from exc

                logger.warning("Batch semantic extraction failed (%s); returning empty map.", err_str[:120])
                return {}

        logger.warning("Batch extraction exhausted retries (%s); returning empty map.", last_err)
        return {}


# ---------------------------------------------------------------------------
# Phase A: Structural Graph + Embeddings
# ---------------------------------------------------------------------------
def run_phase_a(
    chunks: list[dict[str, Any]],
    neo4j: Neo4jClient,
    gemini: GeminiClientHelper,
    checkpoint: CheckpointStore,
    doc_meta_map: dict[str, dict[str, Any]],
) -> int:
    pending = [c for c in chunks if not checkpoint.has("A", c["node_id"])]
    logger.info("[Phase A] Total chunks=%d | pending=%d", len(chunks), len(pending))
    if not pending:
        return 0

    ingested = 0
    batch_size = 32
    for start in range(0, len(pending), batch_size):
        batch_chunks = pending[start : start + batch_size]
        texts_to_embed = [f"{c['breadcrumb']}\n{c['content']}" for c in batch_chunks]
        embeddings = gemini.embed_batch(texts_to_embed, batch_size=batch_size)

        for chunk, emb in zip(batch_chunks, embeddings, strict=True):
            doc_id = chunk["doc_id"]
            meta = doc_meta_map.get(doc_id, {})
            ch_num = chunk.get("chapter_number")
            ch_node_id = f"{doc_id}_C{ch_num}" if ch_num else None
            dieu_node_id = f"{doc_id}_D{chunk['article_number']}"

            doc_title_norm = normalize_ictu_text(chunk["doc_title"])
            so_hieu_val = chunk.get("decision_number") or meta.get("decision_number")
            doc_level, doc_tenant = infer_hierarchy_and_tenant(
                doc_id=doc_id,
                so_hieu=so_hieu_val,
                title=doc_title_norm,
            )

            neo4j.execute_write(
                """
                MERGE (vb:VanBan {doc_id: $doc_id})
                SET vb.title = $title,
                    vb.so_hieu = $so_hieu,
                    vb.category = $category,
                    vb.source_url = $source_url,
                    vb.effective_date = $effective_date,
                    vb.level = $level,
                    vb.tenant_id = $tenant_id,
                    vb.status = coalesce(vb.status, 'active')
                """,
                {
                    "doc_id": doc_id,
                    "title": doc_title_norm,
                    "so_hieu": so_hieu_val,
                    "category": chunk.get("category", "unknown"),
                    "source_url": chunk.get("source_url") or meta.get("source_url"),
                    "effective_date": meta.get("issued_date"),
                    "level": doc_level,
                    "tenant_id": doc_tenant,
                },
            )

            if ch_node_id:
                neo4j.execute_write(
                    """
                    MATCH (vb:VanBan {doc_id: $doc_id})
                    MERGE (c:Chuong {node_id: $ch_node_id})
                    SET c.number = $ch_num,
                        c.title = $ch_title,
                        c.order_index = coalesce(c.order_index, $order_index)
                    MERGE (vb)-[:CHUA]->(c)
                    MERGE (d:Dieu {node_id: $dieu_node_id})
                    SET d.number = $dieu_num,
                        d.title = $dieu_title,
                        d.order_index = coalesce(d.order_index, $order_index)
                    MERGE (c)-[:CHUA]->(d)
                    """,
                    {
                        "doc_id": doc_id,
                        "ch_node_id": ch_node_id,
                        "ch_num": str(ch_num),
                        "ch_title": normalize_ictu_text(chunk.get("chapter_title") or ""),
                        "dieu_node_id": dieu_node_id,
                        "dieu_num": str(chunk["article_number"]),
                        "dieu_title": normalize_ictu_text(chunk.get("article_title") or ""),
                        "order_index": int(chunk.get("order_index", 0)),
                    },
                )
            else:
                neo4j.execute_write(
                    """
                    MATCH (vb:VanBan {doc_id: $doc_id})
                    MERGE (d:Dieu {node_id: $dieu_node_id})
                    SET d.number = $dieu_num,
                        d.title = $dieu_title,
                        d.order_index = coalesce(d.order_index, $order_index)
                    MERGE (vb)-[:CHUA]->(d)
                    """,
                    {
                        "doc_id": doc_id,
                        "dieu_node_id": dieu_node_id,
                        "dieu_num": str(chunk["article_number"]),
                        "dieu_title": normalize_ictu_text(chunk.get("article_title") or ""),
                        "order_index": int(chunk.get("order_index", 0)),
                    },
                )

            neo4j.execute_write(
                """
                MATCH (d:Dieu {node_id: $dieu_node_id})
                MERGE (k:Khoan {node_id: $node_id})
                SET k.number = $clause_num,
                    k.content = $content,
                    k.breadcrumb = $breadcrumb,
                    k.has_table = $has_table,
                    k.points = $points,
                    k.order_index = $order_index,
                    k.doc_id = $doc_id,
                    k.embedding = $embedding,
                    k.valid_from = coalesce($valid_from, k.valid_from),
                    k.valid_to = coalesce($valid_to, k.valid_to),
                    k.tx_time = coalesce($tx_time, k.tx_time)
                MERGE (d)-[:CHUA]->(k)
                """,
                {
                    "dieu_node_id": dieu_node_id,
                    "node_id": chunk["node_id"],
                    "clause_num": str(chunk["clause_number"]),
                    "content": chunk["content"],
                    "breadcrumb": chunk["breadcrumb"],
                    "has_table": bool(chunk.get("has_table", False)),
                    "points": list(chunk.get("points") or []),
                    "order_index": int(chunk.get("order_index", 0)),
                    "doc_id": doc_id,
                    "embedding": emb,
                    "valid_from": chunk.get("valid_from") or meta.get("issued_date"),
                    "valid_to": chunk.get("valid_to"),
                    "tx_time": chunk.get("tx_time"),
                },
            )

            checkpoint.mark("A", chunk["node_id"])
            ingested += 1
        logger.info("[Phase A] Progress: %d/%d structural Khoan nodes committed.", ingested, len(pending))

    return ingested


# ---------------------------------------------------------------------------
# Phase B: Cross-References (THAM_CHIEU) & Amendments / Temporal (SUA_DOI_BO_SUNG)
# ---------------------------------------------------------------------------
def run_phase_b(
    chunks: list[dict[str, Any]],
    neo4j: Neo4jClient,
    checkpoint: CheckpointStore,
) -> tuple[int, int]:
    pending = [c for c in chunks if not checkpoint.has("B", c["node_id"])]
    logger.info("[Phase B] Pending cross-ref/amendment linking for %d chunk(s)", len(pending))

    tham_chieu_edges = 0
    sua_doi_edges = 0

    for chunk in pending:
        src_id = chunk["node_id"]
        doc_id = chunk["doc_id"]

        for ref in chunk.get("cross_references") or []:
            target_art = ref.get("target_article")
            target_clause = ref.get("target_clause")
            target_doc = ref.get("target_doc")
            raw_text = ref.get("raw_text", "")

            if target_doc:
                rows = neo4j.execute_write(
                    """
                    MATCH (src:Khoan {node_id: $src_id})
                    MATCH (vb:VanBan)
                    WHERE (vb.so_hieu IS NOT NULL AND toLower(vb.so_hieu) CONTAINS toLower($target_doc))
                       OR (vb.title IS NOT NULL AND toLower(vb.title) CONTAINS toLower($target_doc))
                    MERGE (src)-[r:THAM_CHIEU {raw_text: $raw_text}]->(vb)
                    RETURN count(r) AS cnt
                    """,
                    {"src_id": src_id, "target_doc": target_doc, "raw_text": raw_text},
                )
                tham_chieu_edges += rows[0]["cnt"] if rows else 0
            elif target_art:
                linked = False
                if target_clause:
                    target_khoan_id = f"{doc_id}_D{target_art}_K{target_clause}"
                    if target_khoan_id != src_id:
                        rows = neo4j.execute_write(
                            """
                            MATCH (src:Khoan {node_id: $src_id})
                            MATCH (dst:Khoan {node_id: $dst_id})
                            MERGE (src)-[r:THAM_CHIEU {raw_text: $raw_text}]->(dst)
                            RETURN count(r) AS cnt
                            """,
                            {"src_id": src_id, "dst_id": target_khoan_id, "raw_text": raw_text},
                        )
                        cnt = rows[0]["cnt"] if rows else 0
                        if cnt > 0:
                            tham_chieu_edges += cnt
                            linked = True
                if not linked:
                    target_dieu_id = f"{doc_id}_D{target_art}"
                    rows = neo4j.execute_write(
                        """
                        MATCH (src:Khoan {node_id: $src_id})
                        MATCH (dst:Dieu {node_id: $dst_id})
                        WHERE NOT (dst)-[:CHUA]->(src)
                        MERGE (src)-[r:THAM_CHIEU {raw_text: $raw_text}]->(dst)
                        RETURN count(r) AS cnt
                        """,
                        {"src_id": src_id, "dst_id": target_dieu_id, "raw_text": raw_text},
                    )
                    tham_chieu_edges += rows[0]["cnt"] if rows else 0

        # Merge stored amendments, temporal_relations, and fresh HTML-unescaped regex matches
        fresh_amds = [sig.model_dump() for sig in extract_amendments(chunk.get("content") or "")]
        raw_amendments = list(chunk.get("amendments") or []) + list(chunk.get("temporal_relations") or []) + fresh_amds
        seen_amd_keys: set[tuple[str, str, str, str]] = set()
        for amd in raw_amendments:
            action = str(amd.get("action") or "sua_doi_bo_sung")
            raw_text = html.unescape(str(amd.get("raw_text") or "")).strip()
            raw_td = amd.get("target_doc")
            target_doc = (
                re.sub(r"&amp$", "&ĐT", html.unescape(str(raw_td)).strip(".,;:) "), flags=re.IGNORECASE)
                if raw_td
                else None
            )
            target_art = amd.get("target_article")
            target_clause = amd.get("target_clause")
            eff_date = amd.get("effective_date")

            amd_key = (
                action,
                (target_doc or "").lower(),
                str(target_art or ""),
                str(target_clause or ""),
            )
            if amd_key in seen_amd_keys:
                continue
            seen_amd_keys.add(amd_key)

            if target_doc:
                rows = neo4j.execute_write(
                    """
                    MATCH (src:VanBan {doc_id: $doc_id})
                    MATCH (dst:VanBan)
                    WHERE dst.doc_id <> src.doc_id
                      AND (
                          (dst.so_hieu IS NOT NULL AND toLower(dst.so_hieu) CONTAINS toLower($target_doc))
                          OR (dst.title IS NOT NULL AND toLower(dst.title) CONTAINS toLower($target_doc))
                      )
                    MERGE (src)-[r:SUA_DOI_BO_SUNG {action: $action}]->(dst)
                    SET r.raw_text = $raw_text,
                        r.effective_date = coalesce($effective_date, r.effective_date),
                        dst.status = CASE WHEN $action IN ['thay_the', 'bai_bo'] THEN 'repealed' ELSE 'amended' END
                    RETURN count(r) AS cnt
                    """,
                    {
                        "doc_id": doc_id,
                        "target_doc": target_doc,
                        "action": action,
                        "raw_text": raw_text,
                        "effective_date": eff_date,
                    },
                )
                matched_cnt = rows[0]["cnt"] if rows else 0
                if matched_cnt == 0 and any(ch.isdigit() for ch in target_doc):
                    slug = re.sub(r"[^A-Za-z0-9]+", "_", target_doc).strip("_")[:48]
                    stub_doc_id = f"STUB_{slug}"
                    stub_rows = neo4j.execute_write(
                        """
                        MATCH (src:VanBan {doc_id: $doc_id})
                        WHERE coalesce(toLower(src.so_hieu), '') <> toLower($target_doc)
                        MERGE (dst:VanBan {so_hieu: $target_doc})
                        ON CREATE SET dst.doc_id = $stub_doc_id,
                                      dst.title = $stub_title,
                                      dst.is_stub = true,
                                      dst.status = CASE WHEN $action IN ['thay_the', 'bai_bo'] THEN 'repealed' ELSE 'amended' END
                        MERGE (src)-[r:SUA_DOI_BO_SUNG {action: $action}]->(dst)
                        SET r.raw_text = $raw_text,
                            r.effective_date = coalesce($effective_date, r.effective_date)
                        RETURN count(r) AS cnt
                        """,
                        {
                            "doc_id": doc_id,
                            "target_doc": target_doc,
                            "stub_doc_id": stub_doc_id,
                            "stub_title": f"Văn bản cũ (stub) số {target_doc}",
                            "action": action,
                            "raw_text": raw_text,
                            "effective_date": eff_date,
                        },
                    )
                    matched_cnt = stub_rows[0]["cnt"] if stub_rows else 0
                sua_doi_edges += matched_cnt
            elif target_art and target_clause:
                dst_k = f"{doc_id}_D{target_art}_K{target_clause}"
                if dst_k != src_id:
                    rows = neo4j.execute_write(
                        """
                        MATCH (src:Khoan {node_id: $src_id})
                        MATCH (dst:Khoan {node_id: $dst_id})
                        MERGE (src)-[r:SUA_DOI_BO_SUNG {action: $action}]->(dst)
                        SET r.raw_text = $raw_text
                        RETURN count(r) AS cnt
                        """,
                        {"src_id": src_id, "dst_id": dst_k, "action": action, "raw_text": raw_text},
                    )
                    sua_doi_edges += rows[0]["cnt"] if rows else 0
            elif target_art:
                dst_d = f"{doc_id}_D{target_art}"
                rows = neo4j.execute_write(
                    """
                    MATCH (src:Dieu)-[:CHUA]->(:Khoan {node_id: $src_id})
                    MATCH (dst:Dieu {node_id: $dst_id})
                    WHERE src.node_id <> dst.node_id
                    MERGE (src)-[r:SUA_DOI_BO_SUNG {action: $action}]->(dst)
                    SET r.raw_text = $raw_text
                    RETURN count(r) AS cnt
                    """,
                    {"src_id": src_id, "dst_id": dst_d, "action": action, "raw_text": raw_text},
                )
                sua_doi_edges += rows[0]["cnt"] if rows else 0

        checkpoint.mark("B", src_id)

    logger.info("[Phase B] Linked THAM_CHIEU=%d | SUA_DOI_BO_SUNG=%d", tham_chieu_edges, sua_doi_edges)
    return tham_chieu_edges, sua_doi_edges


# ---------------------------------------------------------------------------
# Phase C: Article-Batched Semantic Extraction (max 4 Khoan/req, Semaphore=5)
# ---------------------------------------------------------------------------
async def run_phase_c(
    chunks: list[dict[str, Any]],
    neo4j: Neo4jClient,
    gemini: GeminiClientHelper,
    checkpoint: CheckpointStore,
    concurrency: int = 5,
    max_clauses_per_batch: int = 4,
) -> dict[str, int]:
    pending = [c for c in chunks if not checkpoint.has("C", c["node_id"])]
    batches = group_chunks_by_article(pending, max_clauses_per_batch=max_clauses_per_batch)
    logger.info(
        "[Phase C] Pending=%d chunk(s) grouped into %d Dieu batch(es) (max %d Khoan/req, concurrency=%d)",
        len(pending),
        len(batches),
        max_clauses_per_batch,
        concurrency,
    )
    if not batches:
        return {"processed": 0, "batches_done": 0, "canonical_entities": 0, "merged_entities": 0}

    sem = asyncio.Semaphore(concurrency)
    resolver = EntityResolver(embed_fn=gemini.embed_text, similarity_threshold=0.90)

    async def extract_batch_task(
        batch: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], dict[str, ExtractedSemantics]]:
        async with sem:
            sem_map = await asyncio.to_thread(gemini.extract_article_batch_sync, batch)
            return batch, sem_map

    processed = 0
    batches_done = 0
    # Execute in small concurrent waves and checkpoint immediately after every Dieu batch
    wave_size = max(1, concurrency)
    for start in range(0, len(batches), wave_size):
        wave = batches[start : start + wave_size]
        raw_results = await asyncio.gather(*(extract_batch_task(b) for b in wave), return_exceptions=True)

        quota_hit = False
        for res in raw_results:
            if isinstance(res, BaseException):
                if "ALL_MODELS_QUOTA_EXHAUSTED" in str(res):
                    quota_hit = True
                else:
                    logger.warning("[Phase C] Batch exception: %s", res)
                continue

            batch, sem_map = res
            for chunk in batch:
                node_id = chunk["node_id"]
                semantics = sem_map.get(node_id, ExtractedSemantics())
                for field_name, neo4j_label, rel_type in SEMANTIC_FIELD_MAP:
                    items: list[ExtractedEntityItem] = getattr(semantics, field_name, [])
                    for item in items:
                        if not item.name or len(item.name.strip()) < 2:
                            continue
                        canonical = resolver.resolve(
                            label=neo4j_label,
                            raw_name=item.name,
                            description=item.description,
                        )
                        neo4j.execute_write(
                            f"""
                            MATCH (k:Khoan {{node_id: $node_id}})
                            MERGE (e:SemanticEntity:{neo4j_label} {{entity_id: $entity_id}})
                            SET e.name = $name,
                                e.description = CASE
                                    WHEN e.description IS NULL OR e.description = '' THEN $description
                                    ELSE e.description
                                END
                            MERGE (k)-[:{rel_type}]->(e)
                            """,
                            {
                                "node_id": node_id,
                                "entity_id": canonical.entity_id,
                                "name": canonical.name,
                                "description": canonical.description,
                            },
                        )
                # Checkpoint immediately per clause after each Dieu batch commits
                checkpoint.mark("C", node_id)
                processed += 1
            batches_done += 1

        logger.info(
            "[Phase C] Progress: %d/%d Dieu batches (%d/%d Khoan) | canonical_entities=%d | dedup_merged=%d",
            batches_done,
            len(batches),
            processed,
            len(pending),
            resolver.total_canonical_entities,
            resolver.merged_count,
        )
        if quota_hit:
            logger.warning(
                "[Phase C] All Gemini Flash models reached quota. Checkpoint saved at %s (%d Khoan done). "
                "Resume later with: uv run python -m src.ingestion.kg_builder --phase c-only",
                checkpoint.path,
                processed,
            )
            break

    return {
        "processed": processed,
        "batches_done": batches_done,
        "canonical_entities": resolver.total_canonical_entities,
        "merged_entities": resolver.merged_count,
    }


def load_chunks(chunks_path: Path, limit_chunks: int | None = None) -> list[dict[str, Any]]:
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_path}")
    chunks = [
        json.loads(line)
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit_chunks and limit_chunks > 0:
        return chunks[:limit_chunks]
    return chunks


def run_kg_builder(
    chunks_path: Path,
    metadata_path: Path,
    checkpoint_path: Path,
    limit_chunks: int | None = None,
    phase: str = "all",
    skip_phase_c: bool = False,
    concurrency: int = 5,
    max_clauses_per_batch: int = 4,
    force_phase_b: bool = False,
) -> dict[str, Any]:
    chunks = load_chunks(chunks_path, limit_chunks=limit_chunks)
    doc_meta_map: dict[str, dict[str, Any]] = {}
    if metadata_path.exists():
        for item in json.loads(metadata_path.read_text(encoding="utf-8")):
            doc_meta_map[item["doc_id"]] = item

    checkpoint = CheckpointStore(checkpoint_path)
    gemini = GeminiClientHelper()
    phase_norm = phase.strip().lower()

    with Neo4jClient() as neo4j:
        neo4j.init_indexes()
        if phase_norm in ("all", "a"):
            run_phase_a(chunks, neo4j, gemini, checkpoint, doc_meta_map)
        if phase_norm in ("all", "b"):
            if force_phase_b:
                cleared = checkpoint.clear_phase("B")
                logger.info("[Phase B] --force-phase-b cleared %d checkpoint entries.", cleared)
            run_phase_b(chunks, neo4j, checkpoint)
        if phase_norm in ("all", "c", "c-only") and not skip_phase_c:
            asyncio.run(
                run_phase_c(
                    chunks,
                    neo4j,
                    gemini,
                    checkpoint,
                    concurrency=concurrency,
                    max_clauses_per_batch=max_clauses_per_batch,
                )
            )
        stats = neo4j.get_graph_stats()

    logger.info("=== NEO4J GRAPH STATS ===")
    logger.info(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ICTU Knowledge Graph in Neo4j 5.x (3 Phases).")
    parser.add_argument("--chunks", type=Path, default=Path("data/parsed_md/chunks.jsonl"))
    parser.add_argument("--metadata", type=Path, default=Path("data/raw/metadata.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("data/parsed_md/ingested_ids.txt"))
    parser.add_argument("--limit-chunks", type=int, default=0, help="Optional cap on chunks (0 = all).")
    parser.add_argument(
        "--phase",
        choices=["all", "a", "b", "c", "c-only"],
        default="all",
        help="Execution phase: all | a | b | c | c-only (resume semantic extraction only).",
    )
    parser.add_argument(
        "--force-phase-b",
        action="store_true",
        help="Clear Phase B entries in ingested_ids.txt and re-link THAM_CHIEU / SUA_DOI_BO_SUNG without re-running Phase A.",
    )
    parser.add_argument("--skip-phase-c", action="store_true", help="Skip Phase C LLM semantic extraction.")
    parser.add_argument("--concurrency", type=int, default=5, help="Async semaphore size for Phase C.")
    parser.add_argument(
        "--batch-clauses",
        type=int,
        default=4,
        help="Max Khoan per Dieu sent in a single Phase C Gemini call (default: 4).",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    stats = run_kg_builder(
        chunks_path=args.chunks,
        metadata_path=args.metadata,
        checkpoint_path=args.checkpoint,
        limit_chunks=args.limit_chunks if args.limit_chunks > 0 else None,
        phase=args.phase,
        skip_phase_c=args.skip_phase_c,
        concurrency=args.concurrency,
        max_clauses_per_batch=args.batch_clauses,
        force_phase_b=args.force_phase_b,
    )
    print("\n=== NEO4J LIVE GRAPH STATISTICS ===")
    print(f"Total Nodes: {stats['total_nodes']}")
    print(f"Total Edges: {stats['total_edges']}")
    print("\nNodes by Label:")
    for label, count in stats["nodes_by_label"].items():
        print(f"  :{label:<20} {count}")
    print("\nEdges by Type:")
    for rel_type, count in stats["edges_by_type"].items():
        print(f"  [:{rel_type:<18}] {count}")


if __name__ == "__main__":
    main()
