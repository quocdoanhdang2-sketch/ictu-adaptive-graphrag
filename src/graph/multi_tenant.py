"""Multi-Tenant Hierarchical Knowledge Graph & Precedence Resolver (Axis 2).

Supports 3-tier institutional legal inheritance across Thai Nguyen University (ĐHTN):
- Tier 1: ``NATIONAL_MOET`` (Luật, Nghị định Chính phủ, Thông tư Bộ GD&ĐT — ``tenant_id="shared"``)
- Tier 2: ``REGIONAL_TNU`` (Quy định Đại học Thái Nguyên — ``tenant_id="shared"``)
- Tier 3: ``UNIVERSITY_ICTU`` / member universities (``ictu``, ``tnut``, ``tueba``, ``tnus``)

Precedence rule (``resolve_tenant_precedence``):
1. Exclude university-level regulations belonging to other tenants.
2. When an active university-level regulation covers the same topic as a higher-level
   framework rule, the university regulation overrides it (placed first with
   ``precedence_status="overrides_higher_level"``).
3. When the university has no specific regulation on a topic, inherit the higher-level
   MOET / TNU framework rule intact (``precedence_status="inherited_framework"``).
"""

from __future__ import annotations

import unicodedata
from typing import Any, Literal

HierarchyLevel = Literal["NATIONAL_MOET", "REGIONAL_TNU", "UNIVERSITY_ICTU"]
TenantId = Literal["ictu", "tnut", "tueba", "tnus", "shared"]

LEVEL_PRIORITY: dict[str, int] = {
    "NATIONAL_MOET": 1,
    "REGIONAL_TNU": 2,
    "UNIVERSITY_ICTU": 3,
}

SUPPORTED_TENANTS: frozenset[str] = frozenset({"ictu", "tnut", "tueba", "tnus", "shared"})

_TOPIC_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    ("scholarship", ("học bổng", "hbkkht", "hb kkht")),
    ("academic_warning", ("cảnh báo học tập", "buộc thôi học", "xử lý học vụ")),
    ("training_score", ("điểm rèn luyện", "đrl", "rèn luyện sinh viên")),
    ("tuition", ("học phí", "miễn giảm học phí", "mức thu")),
    ("credit_training", ("đào tạo trình độ đại học", "hệ thống tín chỉ", "cơ chế đặc thù", "thang điểm")),
    ("graduation", ("tốt nghiệp", "văn bằng", "bằng đại học")),
]


def infer_hierarchy_and_tenant(
    doc_id: str = "",
    so_hieu: str | None = None,
    title: str = "",
) -> tuple[HierarchyLevel, TenantId]:
    """Infer ``(level, tenant_id)`` from Vietnamese legal document metadata.

    Checks National (MOET/Gov) and Regional (TNU) markers before falling back to
    university-level tenants because crawled filenames often carry an ``ICTU_`` prefix.
    """
    blob = unicodedata.normalize("NFC", f"{doc_id} {so_hieu or ''} {title}").lower()

    # 1. National MOET / Government
    if any(
        k in blob
        for k in ("tt-bgdđt", "tt_bgd", "qđ-bgdđt", "q_bgd", "nđ-cp", "n_cp", "qđ-ttg", "q_ttg", "bộ giáo dục")
    ):
        return "NATIONAL_MOET", "shared"

    # 2. University-specific member tenants inside TNU (explicit university markers)
    if any(k in blob for k in ("tnut", "đhktcn", "kỹ thuật công nghiệp")):
        return "UNIVERSITY_ICTU", "tnut"
    if any(k in blob for k in ("tueba", "kinh tế và quản trị kinh doanh")):
        return "UNIVERSITY_ICTU", "tueba"
    if any(k in blob for k in ("tnus", "đhkh", "trường đại học khoa học")):
        return "UNIVERSITY_ICTU", "tnus"
    if any(k in blob for k in ("đhcntt&tt", "dhcntt&tt", "hcntt_tt", "công nghệ thông tin và truyền thông")):
        return "UNIVERSITY_ICTU", "ictu"

    # 3. Regional Thai Nguyen University (ĐHTN)
    if any(k in blob for k in ("qđ-đhtn", "q_htn", "đhtn", "đại học thái nguyên")):
        return "REGIONAL_TNU", "shared"

    return "UNIVERSITY_ICTU", "ictu"


def _infer_topic(chunk: dict[str, Any]) -> str:
    blob = unicodedata.normalize(
        "NFC",
        f"{chunk.get('doc_title', '')} {chunk.get('article_title', '')} {chunk.get('breadcrumb', '')} {chunk.get('content', '')[:250]}",
    ).lower()
    for topic, kws in _TOPIC_PATTERNS:
        if any(k in blob for k in kws):
            return topic
    return "general"


def resolve_tenant_precedence(
    chunks: list[dict[str, Any]],
    tenant_id: str = "ictu",
) -> dict[str, Any]:
    """Resolve 3-tier institutional precedence for ``tenant_id`` over retrieved chunks.

    Returns:
        ``{"resolved_chunks": [...], "overridden_chunks": [...], "precedence_notes": [...]}``
    """
    target_tenant = tenant_id.strip().lower() or "ictu"
    eligible: list[dict[str, Any]] = []

    for raw in chunks:
        ch = dict(raw)
        lvl = str(ch.get("level") or "")
        tid = str(ch.get("tenant_id") or "").lower()
        if not lvl or not tid:
            inferred_lvl, inferred_tid = infer_hierarchy_and_tenant(
                doc_id=str(ch.get("doc_id") or ""),
                so_hieu=ch.get("decision_number") or ch.get("so_hieu"),
                title=str(ch.get("doc_title") or ch.get("breadcrumb") or ""),
            )
            lvl = lvl or inferred_lvl
            tid = tid or inferred_tid
        ch["level"] = lvl
        ch["tenant_id"] = tid
        ch["topic_key"] = ch.get("topic_key") or _infer_topic(ch)

        # Exclude other member universities' private regulations
        if tid != "shared" and tid != target_tenant:
            continue
        eligible.append(ch)

    # Identify topics that have an active university-level regulation for target_tenant
    active_uni_topics: set[str] = {
        ch["topic_key"]
        for ch in eligible
        if ch["tenant_id"] == target_tenant
        and LEVEL_PRIORITY.get(ch["level"], 1) == 3
        and str(ch.get("status", "active")).lower() == "active"
        and ch["topic_key"] != "general"
    }

    resolved: list[dict[str, Any]] = []
    overridden: list[dict[str, Any]] = []
    notes: list[str] = []

    for ch in eligible:
        prio = LEVEL_PRIORITY.get(ch["level"], 1)
        topic = ch["topic_key"]
        is_active = str(ch.get("status", "active")).lower() == "active"

        if topic in active_uni_topics and prio < 3:
            ch["precedence_status"] = "overridden_by_university"
            overridden.append(ch)
            notes.append(
                f"Ưu tiên cấp trường ({target_tenant.upper()}): '{ch.get('breadcrumb') or ch.get('doc_id')}' "
                f"({ch['level']}) được ghi đè bởi quy định hiện hành của trường cùng chủ đề '{topic}'."
            )
        elif topic in active_uni_topics and prio == 3 and is_active:
            ch["precedence_status"] = "overrides_higher_level"
            resolved.append(ch)
        else:
            ch["precedence_status"] = "inherited_framework" if prio < 3 else "university_active"
            resolved.append(ch)

    # Sort highest institutional specificity first while preserving relative order
    resolved.sort(key=lambda c: LEVEL_PRIORITY.get(str(c.get("level")), 1), reverse=True)
    return {
        "tenant_id": target_tenant,
        "resolved_chunks": resolved,
        "overridden_chunks": overridden,
        "precedence_notes": notes,
    }
