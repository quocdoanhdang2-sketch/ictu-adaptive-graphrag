"""ICTU domain entity normalizer & cosine-similarity entity resolver (Phase 2).

Responsibilities:
1. Normalize Vietnamese text to Unicode NFC and expand ICTU abbreviations:
   - SV -> Sinh viên
   - HSSV -> Học sinh sinh viên
   - ĐHCNTT&TT / ICTU -> Trường Đại học Công nghệ Thông tin và Truyền thông
   - ĐTBTL / CPA -> Điểm trung bình tích lũy
   - ĐTBHK / GPA -> Điểm trung bình học kỳ
   - ĐRL -> Điểm rèn luyện
   - HBKKHT -> Học bổng khuyến khích học tập
   - HP -> Học phần
   - TC -> Tín chỉ
2. Deduplicate semantic entities of the same ontology label whose embedding
   cosine similarity exceeds ``similarity_threshold`` (default 0.90).
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

# Ordered longest/most-specific first to avoid partial overlapping replacements
ICTU_ABBREVIATIONS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"(?<!\w)(?:ĐH\s*CNTT\s*&\s*TT|ĐHCNTT&TT|ICTU)(?!\w)", re.IGNORECASE | re.UNICODE),
        "Trường Đại học Công nghệ Thông tin và Truyền thông",
    ),
    (
        re.compile(r"(?<!\w)HBKKHT(?!\w)", re.IGNORECASE | re.UNICODE),
        "Học bổng khuyến khích học tập",
    ),
    (
        re.compile(r"(?<!\w)(?:ĐTBTL|ĐTB\s*TL|CPA)(?!\w)", re.IGNORECASE | re.UNICODE),
        "Điểm trung bình tích lũy",
    ),
    (
        re.compile(r"(?<!\w)(?:ĐTBHK|ĐTB\s*HK|GPA)(?!\w)", re.IGNORECASE | re.UNICODE),
        "Điểm trung bình học kỳ",
    ),
    (
        re.compile(r"(?<!\w)ĐRL(?!\w)", re.IGNORECASE | re.UNICODE),
        "Điểm rèn luyện",
    ),
    (
        re.compile(r"(?<!\w)HSSV(?!\w)", re.IGNORECASE | re.UNICODE),
        "Học sinh sinh viên",
    ),
    (
        re.compile(r"(?<!\w)SV(?!\w)", re.IGNORECASE | re.UNICODE),
        "Sinh viên",
    ),
    (
        re.compile(r"(?<!\w)HP(?!\w)", re.IGNORECASE | re.UNICODE),
        "Học phần",
    ),
    (
        re.compile(r"(?<!\w)TC(?!\w)", re.IGNORECASE | re.UNICODE),
        "Tín chỉ",
    ),
]


def normalize_ictu_text(text: str) -> str:
    """Apply Unicode NFC normalization and expand ICTU domain abbreviations."""
    normalized = unicodedata.normalize("NFC", text or "")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    for pattern, replacement in ICTU_ABBREVIATIONS:
        normalized = pattern.sub(replacement, normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def make_entity_id(label: str, canonical_name: str) -> str:
    key = f"{label}:{canonical_name.lower()}".encode()
    digest = hashlib.md5(key, usedforsecurity=False).hexdigest()[:10]
    return f"SEM_{label.upper()}_{digest}"


def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


@dataclass
class CanonicalEntity:
    entity_id: str
    label: str
    name: str
    description: str = ""
    embedding: np.ndarray | None = None


class EntityResolver:
    """Resolves and deduplicates semantic entities per ontology label."""

    def __init__(
        self,
        embed_fn: Callable[[str], list[float]] | None = None,
        similarity_threshold: float = 0.90,
    ) -> None:
        self.embed_fn = embed_fn
        self.similarity_threshold = similarity_threshold
        # label -> list[CanonicalEntity]
        self._registry: dict[str, list[CanonicalEntity]] = {}
        # (label, lower_name) -> CanonicalEntity
        self._exact_index: dict[tuple[str, str], CanonicalEntity] = {}
        self.merged_count = 0

    def resolve(self, label: str, raw_name: str, description: str = "") -> CanonicalEntity:
        """Normalize an entity name and merge with existing entity if cosine > threshold."""
        clean_name = normalize_ictu_text(raw_name)
        clean_desc = normalize_ictu_text(description)
        if not clean_name:
            clean_name = "Không xác định"

        exact_key = (label, clean_name.lower())
        if exact_key in self._exact_index:
            self.merged_count += 1
            return self._exact_index[exact_key]

        vec: np.ndarray | None = None
        if self.embed_fn is not None:
            try:
                raw_vec = self.embed_fn(clean_name)
                vec = np.asarray(raw_vec, dtype=np.float32)
            except Exception:  # noqa: BLE001
                # Gracefully degrade to exact normalized matching if embedding API hits daily quota
                self.embed_fn = None
                vec = None
            if vec is not None:
                candidates = self._registry.get(label, [])
                best_entity: CanonicalEntity | None = None
                best_sim = -1.0
                for cand in candidates:
                    if cand.embedding is None:
                        continue
                    sim = _cosine_similarity(vec, cand.embedding)
                    if sim > best_sim:
                        best_sim = sim
                        best_entity = cand
                if best_entity is not None and best_sim > self.similarity_threshold:
                    self._exact_index[exact_key] = best_entity
                    self.merged_count += 1
                    return best_entity

        entity = CanonicalEntity(
            entity_id=make_entity_id(label, clean_name),
            label=label,
            name=clean_name,
            description=clean_desc,
            embedding=vec,
        )
        self._registry.setdefault(label, []).append(entity)
        self._exact_index[exact_key] = entity
        return entity

    @property
    def total_canonical_entities(self) -> int:
        return sum(len(v) for v in self._registry.values())
