---
name: neo4j-cypher-auditor
description: Kiểm duyệt và sinh truy vấn Cypher an toàn cho Neo4j 5.x: chỉ đọc (read-only), dùng tham số hóa (parameterized), giới hạn LIMIT <= 20, và tuân thủ chặt configs/ontology.yaml.
---

# Neo4j Cypher Auditor (`neo4j-cypher-auditor`)

## Mục tiêu
Đảm bảo mọi truy vấn Cypher sinh ra bởi LLM hoặc viết trong `src/graph/` và `src/agents/retriever` đều **an toàn, chỉ đọc, hiệu năng cao, và khớp 100% với schema trong `configs/ontology.yaml`**.

## Danh sách kiểm tra bắt buộc (Audit Checklist)

### 1. Chỉ đọc tuyệt đối (Strict Read-Only) trong luồng Truy xuất
- **CẤM TUYỆT ĐỐI** các mệnh đề ghi/xóa/thay đổi schema trong truy vấn sinh bởi agent hoặc thực thi ở bước retrieval:
  - Cấm: `CREATE`, `MERGE`, `DELETE`, `DETACH DELETE`, `SET`, `REMOVE`, `DROP`, `CALL dbms.*`, `CALL apoc.cypher.doIt`, `LOAD CSV`.
- Chỉ cho phép các mệnh đề đọc: `MATCH`, `OPTIONAL MATCH`, `WHERE`, `WITH`, `RETURN`, `ORDER BY`, `LIMIT`, `UNWIND`, `CALL db.index.vector.queryNodes`, `CALL db.index.fulltext.queryNodes`.
- Phải kiểm tra bằng regex/AST validator trước khi gửi truy vấn xuống driver Neo4j; nếu phát hiện từ khóa ghi, từ chối thực thi và ghi log vào `trace_logs`.

### 2. Truy vấn tham số hóa (Parameterized Queries)
- **CẤM** nội suy chuỗi trực tiếp (`f"... '{user_input}' ..."`) vào câu lệnh Cypher để tránh Cypher Injection và tối ưu query plan cache của Neo4j.
- Mọi giá trị động (từ khóa, embedding vector, `doc_id`, `dieu_num`, `limit`) bắt buộc truyền qua tham số `$param` (ví dụ `$query_embedding`, `$keywords`, `$top_k`).

### 3. Giới hạn kết quả (`LIMIT <= 20`)
- Mọi truy vấn retrieval bắt buộc có mệnh đề `LIMIT` tường minh với giá trị `<= 20` (mặc định khuyến nghị `5`–`10` cho vector/BM25 và `<= 15` cho graph traversal).
- Với truy vấn multi-hop (variable-length path), **bắt buộc** chặn độ sâu tối đa (`*1..2` hoặc `*1..3`), cấm dùng `*` không giới hạn.

### 4. Tuân thủ chặt `configs/ontology.yaml`
Trước khi sinh hoặc duyệt Cypher, đối chiếu chính xác nhãn node và loại quan hệ:
- **Structural Nodes**: `VanBan`, `Chuong`, `Dieu`, `Khoan`
- **Semantic Nodes**: `DoiTuong`, `DieuKien`, `QuyenLoi_NghiaVu`, `CheTai`, `NgoaiLe`
- **Relationships**: `CHUA`, `THAM_CHIEU`, `SUA_DOI_BO_SUNG`, `AP_DUNG_CHO`, `YEU_CAU_DIEU_KIEN`, `DAN_DEN_KET_QUA`, `CO_NGOAI_LE`
- **Cấm** tự bịa label hoặc relationship type không có trong `configs/ontology.yaml`.

### 5. Mẫu truy vấn chuẩn trên Neo4j 5.x
- **Vector Search**:
  ```cypher
  CALL db.index.vector.queryNodes('khoan_embedding_idx', $top_k, $query_embedding)
  YIELD node, score
  MATCH (vb:VanBan)-[:CHUA*1..3]->(node)
  OPTIONAL MATCH (node)-[:THAM_CHIEU|CO_NGOAI_LE]->(related)
  RETURN node.node_id AS id, node.content AS content, vb.title AS doc_title, score,
         collect(DISTINCT {id: related.node_id, content: related.content}) AS related_nodes
  ORDER BY score DESC
  LIMIT $limit
  ```
- **BM25 Full-Text Search**:
  ```cypher
  CALL db.index.fulltext.queryNodes('khoan_fulltext_idx', $query_text)
  YIELD node, score
  RETURN node.node_id AS id, node.content AS content, score
  ORDER BY score DESC
  LIMIT $limit
  ```
