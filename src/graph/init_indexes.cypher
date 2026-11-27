// ============================================================================
// Neo4j 5.x Schema Constraints & Unified Retrieval Indexes (ICTU GraphRAG)
// Aligned with configs/ontology.yaml and .agent/rules/architecture.md
// ============================================================================

// 1. Structural & Semantic UNIQUE constraints
CREATE CONSTRAINT vanban_doc_id_unique IF NOT EXISTS
FOR (v:VanBan) REQUIRE v.doc_id IS UNIQUE;

CREATE CONSTRAINT chuong_node_id_unique IF NOT EXISTS
FOR (c:Chuong) REQUIRE c.node_id IS UNIQUE;

CREATE CONSTRAINT dieu_node_id_unique IF NOT EXISTS
FOR (d:Dieu) REQUIRE d.node_id IS UNIQUE;

CREATE CONSTRAINT khoan_node_id_unique IF NOT EXISTS
FOR (k:Khoan) REQUIRE k.node_id IS UNIQUE;

CREATE CONSTRAINT semantic_entity_id_unique IF NOT EXISTS
FOR (s:SemanticEntity) REQUIRE s.entity_id IS UNIQUE;

// 2. Native Neo4j Vector Index on Khoan.embedding (cosine similarity)
// Note: __EMBEDDING_DIM__ is substituted from EMBEDDING_DIM in .env (default 768)
CREATE VECTOR INDEX khoan_vector_index IF NOT EXISTS
FOR (k:Khoan) ON (k.embedding)
OPTIONS {
  indexConfig: {
    `vector.dimensions`: __EMBEDDING_DIM__,
    `vector.similarity_function`: 'cosine'
  }
};

// 3. Native Neo4j Full-Text (BM25) Index on Khoan [content, breadcrumb]
CREATE FULLTEXT INDEX khoan_fulltext_index IF NOT EXISTS
FOR (k:Khoan) ON EACH [k.content, k.breadcrumb];
