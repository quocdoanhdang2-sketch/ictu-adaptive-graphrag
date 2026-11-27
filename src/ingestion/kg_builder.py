"""3-Phase Knowledge Graph Builder for ICTU Adaptive GraphRAG (Phase 2).

Reads ``data/parsed_md/chunks.jsonl`` and ingests into Neo4j 5.x with
resumable checkpointing in ``data/parsed_md/ingested_ids.txt``:

- **Phase A**: Structural Graph (``VanBan -> Chuong -> Dieu -> Khoan``) +
  dense embeddings via ``EMBEDDING_MODEL`` (``EMBEDDING_DIM`` dimensions).
- **Phase B**: Legal cross-references (``THAM_CHIEU``) and amendments
  (``SUA_DOI_BO_SUNG``) from extracted chunk metadata.
- **Phase C**: Async semantic entity extraction (``Semaphore(5)``) via Gemini
  Structured Output Pydantic (``DoiTuong``, ``DieuKien``, ``QuyenLoi_NghiaVu``,
  ``CheTai``, ``NgoaiLe``), resolved through ``EntityResolver`` (ICTU
  abbreviations + cosine > 0.90 dedup) and MERGEd into Neo4j.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from src.graph.neo4j_client import Neo4jClient
from src.ingestion.entity_resolver import EntityResolver, normalize_ictu_text

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("kg_builder")


# ---------------------------------------------------------------------------
# Structured Output Pydantic models for Phase C
# ---------------------------------------------------------------------------
class ExtractedEntityItem(BaseModel):
    name: str = Field(description="Tên ngắn gọn, chuẩn hóa của thực thể tiếng Việt.")
    description: str = Field(default="", description="Mô tả ngắn gọn hoặc ngưỡng định lượng.")


class ExtractedSemantics(BaseModel):
    doi_tuong: list[ExtractedEntityItem] = Field(
        default_factory=list,
        description="Các đối tượng áp dụng (VD: Sinh viên chính quy, Giảng viên, Cố vấn học tập).",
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
        description="Hình thức xử lý học vụ, cảnh báo, kỷ luật, hạ bậc xếp loại.",
    )
    ngoai_le: list[ExtractedEntityItem] = Field(
        default_factory=list,
        description="Trường hợp ngoại lệ, miễn trừ hoặc điều kiện loại trừ.",
    )


SEMANTIC_EXTRACTION_PROMPT = """Bạn là chuyên gia trích xuất Đồ thị Tri thức quy chế đại học Việt Nam (ICTU).
Từ đoạn điều khoản quy chế dưới đây, hãy trích xuất tối đa các thực thể chính xác (KHÔNG bịa đặt) thuộc 5 nhóm:
- doi_tuong (DoiTuong): Đối tượng áp dụng.
- dieu_kien (DieuKien): Điều kiện, ngưỡng điểm/tín chỉ/thời hạn.
- quyen_loi_nghia_vu (QuyenLoi_NghiaVu): Quyền lợi hoặc nghĩa vụ.
- che_tai (CheTai): Hình thức cảnh báo học vụ, xử lý, kỷ luật.
- ngoai_le (NgoaiLe): Trường hợp ngoại lệ, miễn trừ.

Giữ tên thực thể ngắn gọn (3–15 từ), rõ nghĩa, không lặp lại. Nếu nhóm nào không có trong văn bản thì trả về danh sách rỗng [].

Breadcrumb: {breadcrumb}
Nội dung điều khoản:
{content}
"""

# Mapping from ExtractedSemantics field -> (Neo4j Label, Neo4j Relationship from Khoan)
SEMANTIC_FIELD_MAP: list[tuple[str, str, str]] = [
    ("doi_tuong", "DoiTuong", "AP_DUNG_CHO"),
    ("dieu_kien", "DieuKien", "YEU_CAU_DIEU_KIEN"),
    ("quyen_loi_nghia_vu", "QuyenLoi_NghiaVu", "DAN_DEN_KET_QUA"),
    ("che_tai", "CheTai", "DAN_DEN_KET_QUA"),
    ("ngoai_le", "NgoaiLe", "CO_NGOAI_LE"),
]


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


# ---------------------------------------------------------------------------
# Gemini Embedding & Extraction helpers
# ---------------------------------------------------------------------------
class GeminiClientHelper:
    def __init__(self) -> None:
        load_dotenv()
        api_key = os.getenv("GOOGLE_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY is missing in .env")
        self.client = genai.Client(api_key=api_key)
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001").strip()
        self.embedding_dim = int(os.getenv("EMBEDDING_DIM", "768"))
        self.fast_model = os.getenv("GEMINI_FAST_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
        self._fallback_models = [
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-3.7-flash",
            "gemini-3.6-flash",
            "gemini-3.5-flash",
            "gemini-3.8-flash",
        ]
        self._exhausted_models: set[str] = set()
        self._embed_cache: dict[str, list[float]] = {}

    @staticmethod
    def _parse_retry_delay(err_str: str, default_wait: int) -> int:
        import re as _re

        m = _re.search(r"retry in (\d+(?:\.\d+)?)s", err_str, _re.IGNORECASE)
        if m:
            return min(int(float(m.group(1))) + 2, 70)
        m2 = _re.search(r"'retryDelay':\s*'(\d+)s'", err_str)
        if m2:
            return min(int(m2.group(1)) + 2, 70)
        return default_wait

    def embed_text(self, text: str) -> list[float]:
        """Compute a single normalized embedding with caching and rate-limit retry."""
        key = text.strip()
        if key in self._embed_cache:
            return self._embed_cache[key]

        last_err: Exception | None = None
        for attempt in range(5):
            try:
                resp = self.client.models.embed_content(
                    model=self.embedding_model,
                    contents=key[:8000],
                    config=types.EmbedContentConfig(output_dimensionality=self.embedding_dim),
                )
                vec = list(resp.embeddings[0].values)
                self._embed_cache[key] = vec
                return vec
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                err_str = str(exc)
                wait_s = self._parse_retry_delay(err_str, 2 ** (attempt + 1))
                logger.warning("Embedding error (%s); retrying in %ds...", err_str[:80], wait_s)
                time.sleep(wait_s)
        raise RuntimeError(f"Failed to embed text: {last_err}")

    def embed_batch(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Batch embed texts with automatic rate-limit backoff."""
        results: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = [t[:8000] for t in texts[i : i + batch_size]]
            last_err: Exception | None = None
            for attempt in range(5):
                try:
                    resp = self.client.models.embed_content(
                        model=self.embedding_model,
                        contents=batch,
                        config=types.EmbedContentConfig(output_dimensionality=self.embedding_dim),
                    )
                    vecs = [list(e.values) for e in resp.embeddings]
                    results.extend(vecs)
                    last_err = None
                    break
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    err_str = str(exc)
                    wait_s = self._parse_retry_delay(err_str, 2 ** (attempt + 1))
                    logger.warning("Batch embedding error (%s); retrying in %ds...", err_str[:80], wait_s)
                    time.sleep(wait_s)
            if last_err is not None:
                raise RuntimeError(f"Batch embedding failed: {last_err}")
        return results

    def extract_semantics_sync(self, breadcrumb: str, content: str) -> ExtractedSemantics:
        """Call Gemini with Pydantic Structured Output (with 404 fallback & 503 retry)."""
        prompt = SEMANTIC_EXTRACTION_PROMPT.format(
            breadcrumb=breadcrumb,
            content=content[:6000],
        )
        last_err: Exception | None = None
        for attempt in range(6):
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
                        response_schema=ExtractedSemantics,
                    ),
                )
                if resp.parsed is not None and isinstance(resp.parsed, ExtractedSemantics):
                    return resp.parsed
                raw = (resp.text or "{}").strip()
                return ExtractedSemantics.model_validate_json(raw)
            except Exception as exc:
                last_err = exc
                err_str = str(exc)
                if "404" in err_str or "NOT_FOUND" in err_str or "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    self._exhausted_models.add(self.fast_model)
                    next_m = next((m for m in self._fallback_models if m not in self._exhausted_models), None)
                    if next_m:
                        logger.warning("Model %s unavailable/quota-limited; rotating to %s", self.fast_model, next_m)
                        self.fast_model = next_m
                        continue
                    raise RuntimeError("ALL_MODELS_QUOTA_EXHAUSTED") from exc
                if "503" in err_str or "UNAVAILABLE" in err_str:
                    wait_s = 2 ** (attempt + 1)
                    logger.warning("Transient Gemini error (%s); retrying in %ds...", err_str[:80], wait_s)
                    time.sleep(wait_s)
                    continue
                logger.warning("Semantic extraction failed (%s); returning empty semantics.", err_str[:120])
                return ExtractedSemantics()
        logger.warning("Semantic extraction exhausted retries (%s); returning empty semantics.", last_err)
        return ExtractedSemantics()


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

            # 1. MERGE VanBan
            neo4j.execute_write(
                """
                MERGE (vb:VanBan {doc_id: $doc_id})
                SET vb.title = $title,
                    vb.so_hieu = $so_hieu,
                    vb.category = $category,
                    vb.source_url = $source_url,
                    vb.effective_date = $effective_date,
                    vb.status = coalesce(vb.status, 'active')
                """,
                {
                    "doc_id": doc_id,
                    "title": normalize_ictu_text(chunk["doc_title"]),
                    "so_hieu": chunk.get("decision_number") or meta.get("decision_number"),
                    "category": chunk.get("category", "unknown"),
                    "source_url": chunk.get("source_url") or meta.get("source_url"),
                    "effective_date": meta.get("issued_date"),
                },
            )

            # 2. MERGE Chuong (optional) & Dieu & connect CHUA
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

            # 3. MERGE Khoan with embedding & breadcrumb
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
                    k.embedding = $embedding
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
                },
            )

            checkpoint.mark("A", chunk["node_id"])
            ingested += 1
        logger.info("[Phase A] Progress: %d/%d structural Khoan nodes committed.", ingested, len(pending))

    logger.info("[Phase A] Ingested %d structural Khoan node(s).", ingested)
    return ingested


# ---------------------------------------------------------------------------
# Phase B: Cross-References (THAM_CHIEU) & Amendments (SUA_DOI_BO_SUNG)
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
                # Cross-document reference via VanBan.so_hieu
                rows = neo4j.execute_write(
                    """
                    MATCH (src:Khoan {node_id: $src_id})
                    MATCH (vb:VanBan)
                    WHERE vb.so_hieu IS NOT NULL AND toLower(vb.so_hieu) CONTAINS toLower($target_doc)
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

        for amd in chunk.get("amendments") or []:
            action = amd.get("action", "sua_doi_bo_sung")
            raw_text = amd.get("raw_text", "")
            target_doc = amd.get("target_doc")
            target_art = amd.get("target_article")
            target_clause = amd.get("target_clause")

            if target_doc:
                rows = neo4j.execute_write(
                    """
                    MATCH (src:VanBan {doc_id: $doc_id})
                    MATCH (dst:VanBan)
                    WHERE dst.doc_id <> src.doc_id
                      AND dst.so_hieu IS NOT NULL
                      AND toLower(dst.so_hieu) CONTAINS toLower($target_doc)
                    MERGE (src)-[r:SUA_DOI_BO_SUNG {action: $action}]->(dst)
                    SET r.raw_text = $raw_text
                    RETURN count(r) AS cnt
                    """,
                    {"doc_id": doc_id, "target_doc": target_doc, "action": action, "raw_text": raw_text},
                )
                sua_doi_edges += rows[0]["cnt"] if rows else 0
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
# Phase C: Semantic Extraction (Async Semaphore=5) + EntityResolver + Neo4j
# ---------------------------------------------------------------------------
async def run_phase_c(
    chunks: list[dict[str, Any]],
    neo4j: Neo4jClient,
    gemini: GeminiClientHelper,
    checkpoint: CheckpointStore,
    concurrency: int = 5,
) -> dict[str, int]:
    pending = [c for c in chunks if not checkpoint.has("C", c["node_id"])]
    logger.info("[Phase C] Pending semantic extraction for %d chunk(s) (concurrency=%d)", len(pending), concurrency)
    if not pending:
        return {"processed": 0, "canonical_entities": 0, "merged_entities": 0}

    sem = asyncio.Semaphore(concurrency)
    resolver = EntityResolver(embed_fn=gemini.embed_text, similarity_threshold=0.90)

    async def extract_one(chunk: dict[str, Any]) -> tuple[dict[str, Any], ExtractedSemantics]:
        async with sem:
            extracted = await asyncio.to_thread(
                gemini.extract_semantics_sync,
                chunk["breadcrumb"],
                chunk["content"],
            )
            return chunk, extracted

    # Process in waves of 10 so checkpoints persist continuously if interrupted
    wave_size = 10
    processed = 0
    for start in range(0, len(pending), wave_size):
        wave = pending[start : start + wave_size]
        raw_results = await asyncio.gather(*(extract_one(c) for c in wave), return_exceptions=True)

        quota_hit = False
        for item_res in raw_results:
            if isinstance(item_res, Exception):
                if "ALL_MODELS_QUOTA_EXHAUSTED" in str(item_res):
                    quota_hit = True
                else:
                    logger.warning("[Phase C] Task exception: %s", item_res)
                continue
            chunk, semantics = item_res
            node_id = chunk["node_id"]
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
                    # Safe: neo4j_label & rel_type come strictly from hardcoded ontology map above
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
            checkpoint.mark("C", node_id)
            processed += 1

        logger.info(
            "[Phase C] Progress: %d/%d chunks | canonical_entities=%d | dedup_merged=%d",
            processed,
            len(pending),
            resolver.total_canonical_entities,
            resolver.merged_count,
        )
        if quota_hit:
            logger.warning(
                "[Phase C] All Gemini Flash free-tier models reached quota. "
                "Checkpoint saved at %s (%d chunks done). Re-run later to resume!",
                checkpoint.path,
                processed,
            )
            break

    return {
        "processed": processed,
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
    skip_phase_c: bool = False,
    concurrency: int = 5,
) -> dict[str, Any]:
    chunks = load_chunks(chunks_path, limit_chunks=limit_chunks)
    doc_meta_map: dict[str, dict[str, Any]] = {}
    if metadata_path.exists():
        for item in json.loads(metadata_path.read_text(encoding="utf-8")):
            doc_meta_map[item["doc_id"]] = item

    checkpoint = CheckpointStore(checkpoint_path)
    gemini = GeminiClientHelper()

    with Neo4jClient() as neo4j:
        neo4j.init_indexes()
        run_phase_a(chunks, neo4j, gemini, checkpoint, doc_meta_map)
        run_phase_b(chunks, neo4j, checkpoint)
        if not skip_phase_c:
            asyncio.run(run_phase_c(chunks, neo4j, gemini, checkpoint, concurrency=concurrency))
        stats = neo4j.get_graph_stats()

    logger.info("=== NEO4J GRAPH STATS ===")
    logger.info(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ICTU Knowledge Graph in Neo4j 5.x (3 Phases).")
    parser.add_argument("--chunks", type=Path, default=Path("data/parsed_md/chunks.jsonl"))
    parser.add_argument("--metadata", type=Path, default=Path("data/raw/metadata.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("data/parsed_md/ingested_ids.txt"))
    parser.add_argument("--limit-chunks", type=int, default=0, help="Optional cap on chunks (0 = all).")
    parser.add_argument("--skip-phase-c", action="store_true", help="Skip Phase C LLM semantic extraction.")
    parser.add_argument("--concurrency", type=int, default=5, help="Async semaphore size for Phase C.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = run_kg_builder(
        chunks_path=args.chunks,
        metadata_path=args.metadata,
        checkpoint_path=args.checkpoint,
        limit_chunks=args.limit_chunks if args.limit_chunks > 0 else None,
        skip_phase_c=args.skip_phase_c,
        concurrency=args.concurrency,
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
