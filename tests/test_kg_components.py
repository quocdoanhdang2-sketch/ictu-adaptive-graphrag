"""Unit tests for Neo4j read-only Cypher auditor and ICTU EntityResolver (Phase 2)."""

from __future__ import annotations

import pytest

from src.graph.neo4j_client import ReadOnlyCypherViolationError, audit_read_only_cypher
from src.ingestion.entity_resolver import EntityResolver, normalize_ictu_text


def test_audit_read_only_allows_safe_queries() -> None:
    audit_read_only_cypher(
        """
        CALL db.index.vector.queryNodes('khoan_vector_index', $top_k, $emb)
        YIELD node, score
        MATCH (vb:VanBan)-[:CHUA*1..3]->(node)
        WHERE node.content CONTAINS 'DELETE'
        RETURN node.node_id AS id, score
        LIMIT 10
        """
    )


@pytest.mark.parametrize(
    "bad_query",
    [
        "MATCH (n) DELETE n",
        "MATCH (n) DETACH DELETE n",
        "CREATE (n:VanBan {doc_id: 'x'})",
        "MERGE (n:Khoan {node_id: 'x'})",
        "MATCH (n:Khoan) SET n.content = 'hack'",
        "MATCH (n:Khoan) REMOVE n.content",
        "DROP INDEX khoan_vector_index",
        "LOAD CSV FROM 'file:///etc/passwd' AS row RETURN row",
    ],
)
def test_audit_read_only_blocks_write_queries(bad_query: str) -> None:
    with pytest.raises(ReadOnlyCypherViolationError):
        audit_read_only_cypher(bad_query)


def test_ictu_abbreviation_normalization() -> None:
    assert normalize_ictu_text("SV đạt ĐTBHK >= 3.2 và ĐRL >= 80 nhận HBKKHT") == (
        "Sinh viên đạt Điểm trung bình học kỳ >= 3.2 và Điểm rèn luyện >= 80 nhận Học bổng khuyến khích học tập"
    )
    assert normalize_ictu_text("HSSV tại ICTU phải tích lũy đủ TC của HP và CPA >= 2.0") == (
        "Học sinh sinh viên tại Trường Đại học Công nghệ Thông tin và Truyền thông "
        "phải tích lũy đủ Tín chỉ của Học phần và Điểm trung bình tích lũy >= 2.0"
    )
    assert "Trường Đại học Công nghệ Thông tin và Truyền thông" in normalize_ictu_text("Quyết định của ĐHCNTT&TT")


def test_entity_resolver_cosine_merge() -> None:
    fake_vecs = {
        "Sinh viên chính quy": [1.0, 0.0, 0.0],
        "Sinh viên hệ chính quy": [0.99, 0.14, 0.0],  # cosine ~ 0.99 > 0.90
        "Giảng viên hướng dẫn": [0.0, 1.0, 0.0],       # cosine = 0.0
    }
    resolver = EntityResolver(embed_fn=lambda s: fake_vecs[s], similarity_threshold=0.90)

    e1 = resolver.resolve("DoiTuong", "SV chính quy")
    e2 = resolver.resolve("DoiTuong", "SV hệ chính quy")
    e3 = resolver.resolve("DoiTuong", "Giảng viên hướng dẫn")

    assert e1.name == "Sinh viên chính quy"
    assert e2.entity_id == e1.entity_id  # merged!
    assert e3.entity_id != e1.entity_id
    assert resolver.total_canonical_entities == 2
    assert resolver.merged_count == 1
