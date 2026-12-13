"""Knowledge Graph Quality Auditor for ICTU Adaptive GraphRAG.

Audits the live Neo4j 5.x Knowledge Graph against ``configs/ontology.yaml`` and
``data/parsed_md/chunks.jsonl`` using strictly read-only Cypher queries:
1. Node counts per ontology Label (``VanBan``, ``Chuong``, ``Dieu``, ``Khoan``,
   and 5 semantic node labels) + Edge counts per ontology Type.
2. Data quality & anomaly checks:
   - ``Khoan`` nodes missing embeddings (``NULL`` or empty vector).
   - ``VanBan`` nodes without any linked ``Khoan``.
   - Dangling ``cross_references`` from ``chunks.jsonl`` whose target does not exist in Neo4j.
   - Top 15 highest-degree hub nodes.
3. Exports machine-readable JSON to ``results/kg_stats.json`` and a research-ready
   Markdown report to ``results/kg_audit_report.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from src.graph.neo4j_client import Neo4jClient


def load_ontology_schema(ontology_path: Path) -> dict[str, list[str]]:
    """Load expected structural labels, semantic labels, and relationship types."""
    data = yaml.safe_load(ontology_path.read_text(encoding="utf-8"))
    return {
        "structural_labels": list((data.get("structural_nodes") or {}).keys()),
        "semantic_labels": list((data.get("semantic_nodes") or {}).keys()),
        "relationship_types": list((data.get("relationships") or {}).keys()),
    }


def detect_dangling_cross_references(
    neo4j: Neo4jClient,
    chunks_path: Path,
) -> dict[str, Any]:
    """Compare cross_references in ``chunks.jsonl`` against actual Neo4j nodes."""
    if not chunks_path.exists():
        return {
            "chunks_file_found": False,
            "total_cross_references": 0,
            "resolved_count": 0,
            "dangling_count": 0,
            "dangling_references": [],
        }

    # Fetch existing IDs and VanBan.so_hieu once via read-only Cypher
    khoan_ids = {
        r["id"]
        for r in neo4j.execute_read_only("MATCH (k:Khoan) RETURN k.node_id AS id")
        if r.get("id")
    }
    dieu_ids = {
        r["id"]
        for r in neo4j.execute_read_only("MATCH (d:Dieu) RETURN d.node_id AS id")
        if r.get("id")
    }
    vanban_refs = [
        (str(r.get("so_hieu") or "").lower(), str(r.get("title") or "").lower())
        for r in neo4j.execute_read_only(
            "MATCH (v:VanBan) RETURN v.so_hieu AS so_hieu, v.title AS title"
        )
    ]

    total_refs = 0
    resolved_refs = 0
    dangling: list[dict[str, Any]] = []

    for line in chunks_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        chunk = json.loads(line)
        src_id = chunk.get("node_id", "")
        doc_id = chunk.get("doc_id", "")

        for ref in chunk.get("cross_references") or []:
            total_refs += 1
            target_art = ref.get("target_article")
            target_clause = ref.get("target_clause")
            target_doc = ref.get("target_doc")
            raw_text = ref.get("raw_text", "")

            found = False
            reason = ""
            if target_doc:
                td_low = str(target_doc).lower()
                if any((sh and td_low in sh) or (tt and td_low in tt) for sh, tt in vanban_refs):
                    found = True
                else:
                    reason = f"Không tìm thấy VanBan.so_hieu hoặc VanBan.title khớp '{target_doc}' trên Neo4j"
            elif target_art:
                k_id = f"{doc_id}_D{target_art}_K{target_clause}" if target_clause else None
                d_id = f"{doc_id}_D{target_art}"
                if (k_id and k_id in khoan_ids) or (d_id in dieu_ids):
                    found = True
                else:
                    expected = k_id or d_id
                    reason = f"Không tìm thấy nút đích '{expected}' (hoặc '{d_id}') trong cùng văn bản"
            else:
                reason = "Thiếu cả target_article lẫn target_doc"

            if found:
                resolved_refs += 1
            else:
                dangling.append(
                    {
                        "source_node_id": src_id,
                        "doc_id": doc_id,
                        "raw_text": raw_text,
                        "target_article": target_art,
                        "target_clause": target_clause,
                        "target_doc": target_doc,
                        "reason": reason,
                    }
                )

    return {
        "chunks_file_found": True,
        "total_cross_references": total_refs,
        "resolved_count": resolved_refs,
        "dangling_count": len(dangling),
        "dangling_references": dangling,
    }


def run_kg_audit(
    ontology_path: Path = Path("configs/ontology.yaml"),
    chunks_path: Path = Path("data/parsed_md/chunks.jsonl"),
    json_out: Path = Path("results/kg_stats.json"),
    md_out: Path = Path("results/kg_audit_report.md"),
) -> dict[str, Any]:
    """Execute full read-only audit of the Neo4j Knowledge Graph and write reports."""
    schema = load_ontology_schema(ontology_path)

    with Neo4jClient() as neo4j:
        base_stats = neo4j.get_graph_stats()
        raw_nodes = base_stats["nodes_by_label"]
        raw_edges = base_stats["edges_by_type"]

        # Ordered ontology breakdown (explicitly showing 0 for unpopulated labels/types)
        structural_counts = {lbl: int(raw_nodes.get(lbl, 0)) for lbl in schema["structural_labels"]}
        semantic_counts = {lbl: int(raw_nodes.get(lbl, 0)) for lbl in schema["semantic_labels"]}
        edge_counts = {rel: int(raw_edges.get(rel, 0)) for rel in schema["relationship_types"]}

        # 1. Khoan missing embeddings
        missing_emb_rows = neo4j.execute_read_only(
            """
            MATCH (k:Khoan)
            WHERE k.embedding IS NULL OR size(k.embedding) = 0
            RETURN k.node_id AS node_id, k.breadcrumb AS breadcrumb
            LIMIT 20
            """
        )
        missing_emb_total = neo4j.execute_read_only(
            """
            MATCH (k:Khoan)
            WHERE k.embedding IS NULL OR size(k.embedding) = 0
            RETURN count(k) AS cnt
            """
        )[0]["cnt"]

        # 2. VanBan without any Khoan (excluding stub VanBan nodes created for repealed external decisions)
        empty_vb_rows = neo4j.execute_read_only(
            """
            MATCH (v:VanBan)
            WHERE coalesce(v.is_stub, false) = false
              AND NOT (v)-[:CHUA*1..3]->(:Khoan)
            RETURN v.doc_id AS doc_id, v.title AS title
            LIMIT 20
            """
        )

        # 2b. Count stub VanBan nodes (referenced repealed/amended decisions outside the 52-doc corpus)
        stub_vb_count = neo4j.execute_read_only(
            """
            MATCH (v:VanBan)
            WHERE coalesce(v.is_stub, false) = true
            RETURN count(v) AS cnt
            """
        )[0]["cnt"]

        # 3. Dangling cross_references from chunks.jsonl
        dangling_report = detect_dangling_cross_references(neo4j, chunks_path)

        # 4. Top 15 hub nodes (highest total degree)
        hub_rows = neo4j.execute_read_only(
            """
            MATCH (n)
            WITH n,
                 COUNT { (n)-->() } AS out_degree,
                 COUNT { (n)<--() } AS in_degree
            WITH n, out_degree, in_degree, (out_degree + in_degree) AS total_degree
            ORDER BY total_degree DESC, out_degree DESC
            LIMIT 15
            RETURN coalesce(n.node_id, n.doc_id, n.entity_id, toString(elementId(n))) AS id,
                   labels(n) AS labels,
                   coalesce(n.name, n.title, n.breadcrumb, '') AS title,
                   in_degree,
                   out_degree,
                   total_degree
            """
        )

        # 5. Index health check
        index_rows = neo4j.execute_read_only(
            """
            SHOW INDEXES
            YIELD name, type, state, labelsOrTypes, properties
            RETURN name, type, state, labelsOrTypes, properties
            ORDER BY name
            """
        )

    audit_data: dict[str, Any] = {
        "audited_at_utc": datetime.now(UTC).isoformat(),
        "summary": {
            "total_nodes": base_stats["total_nodes"],
            "total_edges": base_stats["total_edges"],
            "semantic_entity_total": int(raw_nodes.get("SemanticEntity", 0)),
        },
        "structural_nodes": structural_counts,
        "semantic_nodes": semantic_counts,
        "edges_by_type": edge_counts,
        "data_quality": {
            "khoan_missing_embedding_count": int(missing_emb_total),
            "khoan_missing_embedding_samples": missing_emb_rows,
            "vanban_without_khoan_count": len(empty_vb_rows),
            "vanban_without_khoan": empty_vb_rows,
            "vanban_stub_count": int(stub_vb_count),
            "cross_references_audit": dangling_report,
        },
        "top_15_hub_nodes": hub_rows,
        "indexes": index_rows,
    }

    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(audit_data, ensure_ascii=False, indent=2), encoding="utf-8")

    md_content = render_markdown_report(audit_data)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(md_content, encoding="utf-8")

    return audit_data


def render_markdown_report(audit: dict[str, Any]) -> str:
    """Render a publication-ready Vietnamese Markdown audit report."""
    s = audit["summary"]
    dq = audit["data_quality"]
    cref = dq["cross_references_audit"]

    lines: list[str] = [
        "# Báo Cáo Kiểm Toán Chất Lượng Đồ Thị Tri Thức ICTU (Neo4j 5.x)",
        "",
        f"- **Thời điểm kiểm toán (UTC):** `{audit['audited_at_utc']}`",
        f"- **Tổng số nút (Nodes):** `{s['total_nodes']}` (trong đó `:SemanticEntity` = `{s['semantic_entity_total']}`)",
        f"- **Tổng số cạnh (Edges):** `{s['total_edges']}`",
        "",
        "---",
        "",
        "## 1. Thống kê Nút theo Ontology Label",
        "",
        "### 1.1. Structural Nodes",
        "| Label | Số lượng |",
        "|---|---:|",
    ]
    for lbl, cnt in audit["structural_nodes"].items():
        lines.append(f"| `:{lbl}` | {cnt} |")

    lines.extend(
        [
            "",
            "### 1.2. Semantic Nodes",
            "| Label | Số lượng |",
            "|---|---:|",
        ]
    )
    for lbl, cnt in audit["semantic_nodes"].items():
        lines.append(f"| `:{lbl}` | {cnt} |")

    lines.extend(
        [
            "",
            "## 2. Thống kê Cạnh theo Ontology Relationship Type",
            "",
            "| Relationship Type | Số lượng |",
            "|---|---:|",
        ]
    )
    for rel, cnt in audit["edges_by_type"].items():
        lines.append(f"| `[:{rel}]` | {cnt} |")

    lines.extend(
        [
            "",
            "## 3. Kiểm tra Toàn vẹn & Phát hiện Lỗi Dữ liệu",
            "",
            "| Hạng mục kiểm tra | Kết quả | Trạng thái |",
            "|---|---:|---|",
            (
                f"| Số `Khoan` thiếu embedding | {dq['khoan_missing_embedding_count']} | "
                f"{'PASS' if dq['khoan_missing_embedding_count'] == 0 else 'WARNING'} |"
            ),
            (
                f"| Số `VanBan` không có `Khoan` (bỏ qua stub) | {dq['vanban_without_khoan_count']} | "
                f"{'PASS' if dq['vanban_without_khoan_count'] == 0 else 'WARNING'} |"
            ),
            f"| Số `VanBan` dạng stub (`is_stub=true`, QĐ cũ bị thay thế/bãi bỏ) | {dq.get('vanban_stub_count', 0)} | INFO |",
            f"| Tổng `cross_references` trong `chunks.jsonl` | {cref['total_cross_references']} | INFO |",
            f"| `cross_references` nối đích thành công | {cref['resolved_count']} | INFO |",
            (
                f"| `cross_references` treo (dangling references) | {cref['dangling_count']} | "
                f"{'PASS' if cref['dangling_count'] == 0 else 'NEEDS_REVIEW'} |"
            ),
            "",
        ]
    )

    if cref["dangling_references"]:
        lines.extend(
            [
                "### Danh sách Dangling Cross-References",
                "| Nguồn (`node_id`) | Tham chiếu gốc (`raw_text`) | Đích dự kiến | Lý do |",
                "|---|---|---|---|",
            ]
        )
        for item in cref["dangling_references"]:
            target_desc = item.get("target_doc") or (
                f"Điều {item.get('target_article')}"
                + (f", Khoản {item.get('target_clause')}" if item.get("target_clause") else "")
            )
            lines.append(
                f"| `{item['source_node_id']}` | {item['raw_text']} | {target_desc} | {item['reason']} |"
            )
        lines.append("")

    lines.extend(
        [
            "## 4. Top 15 Nút có Bậc Kết nối Cao nhất (Hub Nodes)",
            "",
            "| # | Node ID | Labels | Tiêu đề / Tên | In | Out | Tổng bậc |",
            "|---:|---|---|---|---:|---:|---:|",
        ]
    )
    for idx, hub in enumerate(audit["top_15_hub_nodes"], start=1):
        lbl_str = ", ".join(f"`:{x}`" for x in (hub.get("labels") or []) if x != "SemanticEntity") or "`:Node`"
        title = str(hub.get("title") or "").replace("|", "/").strip()
        if len(title) > 65:
            title = title[:62] + "..."
        lines.append(
            f"| {idx} | `{hub['id']}` | {lbl_str} | {title} | "
            f"{hub['in_degree']} | {hub['out_degree']} | **{hub['total_degree']}** |"
        )

    lines.extend(
        [
            "",
            "## 5. Trạng thái Chỉ mục Neo4j (Vector / Full-Text / Constraints)",
            "",
            "| Index Name | Type | State | Labels | Properties |",
            "|---|---|---|---|---|",
        ]
    )
    for ix in audit["indexes"]:
        lbls = ", ".join(ix.get("labelsOrTypes") or []) or "-"
        props = ", ".join(ix.get("properties") or []) or "-"
        lines.append(f"| `{ix['name']}` | `{ix['type']}` | `{ix['state']}` | {lbls} | {props} |")

    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit ICTU Knowledge Graph quality in Neo4j 5.x.")
    parser.add_argument("--ontology", type=Path, default=Path("configs/ontology.yaml"))
    parser.add_argument("--chunks", type=Path, default=Path("data/parsed_md/chunks.jsonl"))
    parser.add_argument("--json-out", type=Path, default=Path("results/kg_stats.json"))
    parser.add_argument("--md-out", type=Path, default=Path("results/kg_audit_report.md"))
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    audit = run_kg_audit(
        ontology_path=args.ontology,
        chunks_path=args.chunks,
        json_out=args.json_out,
        md_out=args.md_out,
    )
    print("=== ICTU KNOWLEDGE GRAPH AUDIT SUMMARY ===")
    print(f"Total Nodes : {audit['summary']['total_nodes']}")
    print(f"Total Edges : {audit['summary']['total_edges']}")
    print(f"Structural  : {json.dumps(audit['structural_nodes'], ensure_ascii=False)}")
    print(f"Semantic    : {json.dumps(audit['semantic_nodes'], ensure_ascii=False)}")
    print(f"Edges       : {json.dumps(audit['edges_by_type'], ensure_ascii=False)}")
    dq = audit["data_quality"]
    cref = dq["cross_references_audit"]
    print(f"Khoan missing embedding : {dq['khoan_missing_embedding_count']}")
    print(f"VanBan without Khoan    : {dq['vanban_without_khoan_count']}")
    print(
        f"Cross-refs (total/resolved/dangling): "
        f"{cref['total_cross_references']} / {cref['resolved_count']} / {cref['dangling_count']}"
    )
    print(f"Reports saved -> {args.json_out.as_posix()} & {args.md_out.as_posix()}")


if __name__ == "__main__":
    main()
