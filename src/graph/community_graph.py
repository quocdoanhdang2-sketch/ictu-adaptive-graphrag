"""Global-to-Local Community GraphRAG for ICTU Regulations (Axis 1).

Builds a NetworkX graph over ``Dieu``/``Khoan``/``SemanticEntity`` nodes (offline from
``data/parsed_md/chunks.jsonl`` or live from Neo4j), partitions it into topical legal
communities via Louvain / Greedy Modularity clustering, persists ``CommunitySummary``
records to ``data/parsed_md/communities.json``, and provides ``search_global_communities``
for corpus-wide synthesis queries (e.g., "Tổng hợp toàn bộ chính sách/quyền lợi...").
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import networkx as nx
from pydantic import BaseModel, Field

DEFAULT_COMMUNITIES_PATH = Path("data/parsed_md/communities.json")

_VI_STOPWORDS: frozenset[str] = frozenset(
    {
        "của",
        "và",
        "các",
        "cho",
        "trong",
        "theo",
        "với",
        "được",
        "không",
        "những",
        "này",
        "hoặc",
        "từ",
        "tại",
        "về",
        "quy",
        "định",
        "điều",
        "khoản",
        "sinh",
        "viên",
        "nhà",
        "trường",
        "học",
        "có",
        "là",
        "khi",
        "đến",
        "trên",
        "dưới",
        "một",
        "như",
        "sau",
        "thực",
        "hiện",
        "phải",
    }
)

_TOKEN_RE = re.compile(r"[a-zA-ZÀ-ỹ0-9_]{2,}", re.UNICODE)


class CommunitySummary(BaseModel):
    community_id: str = Field(description="Mã định danh cộng đồng tri thức (VD: COMM_01).")
    topic: str = Field(description="Chủ đề chính đại diện cho cộng đồng quy chế.")
    keywords: list[str] = Field(default_factory=list, description="Từ khóa đặc trưng của cộng đồng.")
    representative_node_ids: list[str] = Field(default_factory=list, description="Danh sách node_id tiêu biểu.")
    doc_ids: list[str] = Field(default_factory=list, description="Danh sách mã văn bản liên quan.")
    summary: str = Field(description="Bản tóm tắt điều khoản đại diện của cộng đồng.")
    node_count: int = Field(default=0, description="Tổng số nút thuộc cộng đồng.")


def _tokenize_vi(text: str) -> list[str]:
    norm = unicodedata.normalize("NFC", text or "").lower()
    return [t for t in _TOKEN_RE.findall(norm) if t not in _VI_STOPWORDS and not t.isdigit()]


def _detect_communities(graph: nx.Graph) -> list[set[str]]:
    """Run Louvain (if available) or Greedy Modularity community detection deterministically."""
    if graph.number_of_nodes() == 0:
        return []
    if graph.number_of_edges() == 0:
        return [{str(n)} for n in graph.nodes()]

    try:
        raw_comms = nx.algorithms.community.louvain_communities(graph, seed=42)
    except Exception:  # noqa: BLE001
        raw_comms = list(nx.algorithms.community.greedy_modularity_communities(graph))
    return sorted(({str(n) for n in c} for c in raw_comms), key=len, reverse=True)


def build_communities_from_chunks(
    chunks: list[dict[str, Any]],
    max_communities: int = 25,
) -> list[CommunitySummary]:
    """Construct a NetworkX legal graph from ``chunks.jsonl`` records and summarize communities."""
    graph: nx.Graph = nx.Graph()
    chunk_by_id: dict[str, dict[str, Any]] = {}
    article_to_nodes: dict[str, list[str]] = {}
    doc_to_nodes: dict[str, list[str]] = {}
    keyword_to_nodes: dict[str, list[str]] = {}

    for ch in chunks:
        nid = str(ch.get("node_id") or "")
        if not nid:
            continue
        chunk_by_id[nid] = ch
        doc_id = str(ch.get("doc_id") or "")
        art_num = str(ch.get("article_number") or "0")
        art_key = f"{doc_id}_D{art_num}"
        graph.add_node(nid, doc_id=doc_id, title=ch.get("article_title") or ch.get("doc_title") or "")

        article_to_nodes.setdefault(art_key, []).append(nid)
        if doc_id:
            doc_to_nodes.setdefault(doc_id, []).append(nid)

        # Index top distinctive tokens for semantic co-occurrence edges
        toks = Counter(_tokenize_vi(f"{ch.get('article_title', '')} {ch.get('content', '')[:300]}"))
        for kw, _ in toks.most_common(5):
            keyword_to_nodes.setdefault(kw, []).append(nid)

    # 1. Intra-article sequential edges (strong weight = 3.0)
    for nids in article_to_nodes.values():
        for i in range(len(nids) - 1):
            graph.add_edge(nids[i], nids[i + 1], weight=3.0, rel="SAME_ARTICLE")

    # 2. Cross-reference edges (weight = 2.5)
    for nid, ch in chunk_by_id.items():
        doc_id = str(ch.get("doc_id") or "")
        for ref in ch.get("cross_references") or []:
            t_art = ref.get("target_article")
            t_clause = ref.get("target_clause")
            if t_art and t_clause:
                cand = f"{doc_id}_D{t_art}_K{t_clause}"
                if cand in chunk_by_id and cand != nid:
                    graph.add_edge(nid, cand, weight=2.5, rel="THAM_CHIEU")
            elif t_art:
                for cand in article_to_nodes.get(f"{doc_id}_D{t_art}", [])[:2]:
                    if cand != nid:
                        graph.add_edge(nid, cand, weight=2.0, rel="THAM_CHIEU")

    # 3. Selective semantic keyword bridges (connect nodes sharing rare topical terms, weight = 1.0)
    for nodes in keyword_to_nodes.values():
        if 2 <= len(nodes) <= 12:
            anchor = nodes[0]
            for other in nodes[1:]:
                if not graph.has_edge(anchor, other):
                    graph.add_edge(anchor, other, weight=1.0, rel="SHARED_TOPIC")

    communities = _detect_communities(graph)
    summaries: list[CommunitySummary] = []

    for idx, comm_nodes in enumerate(communities[:max_communities], start=1):
        ordered_nodes = sorted(
            comm_nodes,
            key=lambda n: graph.degree(n),
            reverse=True,
        )
        rep_ids = ordered_nodes[:8]
        kw_counter: Counter[str] = Counter()
        doc_ids_set: list[str] = []
        snippets: list[str] = []

        for nid in ordered_nodes:
            ch = chunk_by_id.get(nid, {})
            did = str(ch.get("doc_id") or "")
            if did and did not in doc_ids_set:
                doc_ids_set.append(did)
            kw_counter.update(_tokenize_vi(f"{ch.get('article_title', '')} {ch.get('doc_title', '')}"))

        for nid in rep_ids[:4]:
            ch = chunk_by_id.get(nid, {})
            bc = str(ch.get("breadcrumb") or nid)
            content_line = " ".join(str(ch.get("content") or "").split())[:220]
            if content_line:
                snippets.append(f"{bc}: {content_line}")

        top_kws = [w for w, _ in kw_counter.most_common(8)]
        first_ch = chunk_by_id.get(rep_ids[0], {}) if rep_ids else {}
        topic_base = str(first_ch.get("article_title") or first_ch.get("doc_title") or "Chính sách ICTU").strip()
        topic = f"{topic_base} ({', '.join(top_kws[:3])})" if top_kws else topic_base

        summaries.append(
            CommunitySummary(
                community_id=f"COMM_{idx:02d}",
                topic=topic[:180],
                keywords=top_kws,
                representative_node_ids=rep_ids,
                doc_ids=doc_ids_set[:10],
                summary=" | ".join(snippets) or topic,
                node_count=len(comm_nodes),
            )
        )
    return summaries


def build_and_save_communities(
    chunks_path: Path = Path("data/parsed_md/chunks.jsonl"),
    out_path: Path = DEFAULT_COMMUNITIES_PATH,
    max_communities: int = 25,
) -> list[CommunitySummary]:
    """Load ``chunks.jsonl``, build topical communities, and save to ``communities.json``."""
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_path}")
    chunks = [json.loads(ln) for ln in chunks_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    summaries = build_communities_from_chunks(chunks, max_communities=max_communities)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps([s.model_dump() for s in summaries], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summaries


def load_communities(communities_path: Path = DEFAULT_COMMUNITIES_PATH) -> list[CommunitySummary]:
    """Load persisted ``CommunitySummary`` records from JSON."""
    if not communities_path.exists():
        return []
    raw = json.loads(communities_path.read_text(encoding="utf-8"))
    return [CommunitySummary.model_validate(item) for item in raw]


def search_global_communities(
    query: str,
    top_k: int = 3,
    communities: list[CommunitySummary] | None = None,
    communities_path: Path = DEFAULT_COMMUNITIES_PATH,
) -> list[dict[str, Any]]:
    """Retrieve Top-K global communities relevant to a corpus-wide synthesis query."""
    pool = communities if communities is not None else load_communities(communities_path)
    if not pool:
        return []

    q_tokens = set(_tokenize_vi(query))
    q_norm = unicodedata.normalize("NFC", query or "").lower()

    scored: list[tuple[float, CommunitySummary]] = []
    for comm in pool:
        comm_text = f"{comm.topic} {' '.join(comm.keywords)} {comm.summary}".lower()
        comm_tokens = set(_tokenize_vi(comm_text))
        overlap = len(q_tokens & comm_tokens)
        kw_hits = sum(2.0 for kw in comm.keywords if kw in q_norm)
        score = overlap + kw_hits
        if score > 0:
            scored.append((score, comm))

    scored.sort(key=lambda pair: (pair[0], pair[1].node_count), reverse=True)
    if not scored:
        scored = [(0.1, c) for c in pool[:top_k]]

    results: list[dict[str, Any]] = []
    for sc, comm in scored[: max(1, top_k)]:
        item = comm.model_dump()
        item["relevance_score"] = round(float(sc), 4)
        results.append(item)
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Global-to-Local Community GraphRAG index.")
    parser.add_argument("--chunks", type=Path, default=Path("data/parsed_md/chunks.jsonl"))
    parser.add_argument("--out", type=Path, default=DEFAULT_COMMUNITIES_PATH)
    parser.add_argument("--max-communities", type=int, default=25)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    comms = build_and_save_communities(
        chunks_path=args.chunks,
        out_path=args.out,
        max_communities=args.max_communities,
    )
    print(f"Built {len(comms)} legal communities -> {args.out}")


if __name__ == "__main__":
    main()
