# Kiến trúc Hệ thống — ICTU Adaptive GraphRAG (Hard Rules)

Tài liệu này quy định các ràng buộc kiến trúc **bắt buộc** cho toàn bộ dự án "Hệ thống hỏi đáp quy chế ICTU sử dụng Multi-Agent Adaptive Graph RAG kết hợp Kiểm chứng giả thuyết". Mọi module, agent, và pull request đều phải tuân thủ tuyệt đối các quy tắc dưới đây.

---

## 1. Cơ sở dữ liệu hợp nhất (Unified Neo4j 5.x Stack)
- **Dùng duy nhất Neo4j 5.x** (`neo4j:5.26-community` kèm plugin APOC) cho cả 3 chế độ truy xuất:
  1. **Vector Search** (Native Neo4j Vector Index, cosine similarity, `EMBEDDING_DIM=768`, model `models/gemini-embedding-001`).
  2. **BM25 / Full-Text Search** (Native Neo4j Full-Text Index trên các thuộc tính văn bản tiếng Việt).
  3. **Graph Traversal** (Cypher multi-hop trên đồ thị cấu trúc và ngữ nghĩa quy chế).
- **CẤM** thêm bất kỳ Vector Database ngoài nào (Chroma, Qdrant, Milvus, Pinecone, Weaviate, FAISS index rời rạc làm kho chính). Mọi chỉ mục và đồ thị phải nằm tập trung trong Neo4j để đảm bảo tính nhất quán dữ liệu và tái lập thí nghiệm.

## 2. Kiến trúc Multi-Agent LangGraph (`StateGraph`)
- Luồng điều phối bắt buộc xây dựng bằng **LangGraph `StateGraph`** gồm đúng **4 node cốt lõi**:
  1. `router`: Phân loại ý định câu hỏi, xác định độ phức tạp (single-hop vs multi-hop/cross-reference vs out-of-domain), và chọn chiến lược truy xuất thích ứng (`vector`, `bm25`, `hybrid`, `graph_traversal`).
  2. `retriever`: Thực thi truy xuất hợp nhất trên Neo4j theo chiến lược từ `router` (và truy vấn bổ sung khi retry), mở rộng ngữ cảnh theo quan hệ `THAM_CHIEU`, `SUA_DOI_BO_SUNG`, `CO_NGOAI_LE`.
  3. `hypothesis`: Sinh giả thuyết/câu trả lời ứng viên có trích dẫn tường minh (`Văn bản` → `Điều` → `Khoản` → `Điểm`) dựa trên chứng cứ đã truy xuất.
  4. `verifier`: Kiểm chứng giả thuyết đối chiếu chặt với bằng chứng nguồn (entailment, phát hiện mâu thuẫn, kiểm tra ngoại lệ và văn bản sửa đổi bổ sung).
- **Chống lặp vô hạn (Bounded Retry Loop)**:
  - Cạnh điều kiện từ `verifier` quay lại `retriever` (hoặc `router`) phải có trần cứng `max_retries = 2` (tối đa 3 lần thử tổng cộng: 1 lần đầu + 2 lần retry).
  - Khi `retry_count >= max_retries` mà chứng cứ vẫn không đủ hoặc mâu thuẫn chưa giải quyết được, hệ thống **BẮT BUỘC** trả về phản hồi fallback trung thực (nêu rõ thông tin chưa đủ/không tìm thấy trong quy chế hiện hành), **cấm bịa đặt (hallucination)**.

## 3. Xử lý văn bản quy chế tiếng Việt (Vietnamese Legal Ingestion)
- **Chuẩn hóa Unicode NFC**: Mọi văn bản đầu vào (HTML, Markdown, PDF OCR/Docling, câu hỏi người dùng) phải được chuẩn hóa bằng `unicodedata.normalize("NFC", text)` ngay tại bước tiền xử lý.
- **CẤM cắt chunk mù theo số ký tự cố định** (fixed-size character chunking như `RecursiveCharacterTextSplitter` cắt ngang câu/điều khoản).
- **Bắt buộc phân tách theo cấu trúc pháp lý Việt Nam**:
  - Tách phân cấp chặt chẽ: `Văn bản` → `Chương` → `Điều` → `Khoản` → `Điểm`.
  - Bắt buộc giữ nguyên cấu trúc bảng biểu Markdown (không tách rời header và dòng bảng).
  - Bắt buộc trích xuất các tham chiếu chéo (ví dụ: *"theo quy định tại khoản 2 Điều 15"*, *"sửa đổi, bổ sung tại Quyết định số..."*) để tạo cạnh `THAM_CHIEU` và `SUA_DOI_BO_SUNG` trong Neo4j.

## 4. Telemetry & Khả năng tái lập cho Ablation Study
- Mọi node trong `StateGraph` (`router`, `retriever`, `hypothesis`, `verifier`) **BẮT BUỘC** ghi nhận đầy đủ vào `AgentState`:
  - `latency_ms`: Thời gian thực thi của từng node (tính bằng mili-giây, lưu theo từng bước/lượt retry).
  - `token_usage`: Số lượng token (`prompt_tokens`, `completion_tokens`, `total_tokens`) của từng lần gọi LLM.
  - `trace_logs`: Nhật ký có cấu trúc ghi lại quyết định của router, Cypher/truy vấn đã chạy, kết quả kiểm chứng của verifier và lý do retry (nếu có).
- Cấu trúc log phải cho phép bật/tắt từng thành phần (ví dụ: tắt Graph Traversal, tắt Verifier/Retry loop, chỉ dùng Vector) để chạy **Ablation Study** và xuất báo cáo định lượng một cách công bằng, minh bạch.

## 5. Độc lập trong Đánh giá (Anti-Self-Bias Evaluation)
- Hệ thống suy luận chính sử dụng họ mô hình **Google Gemini** (`GEMINI_FAST_MODEL`, `GEMINI_STRONG_MODEL`, `EMBEDDING_MODEL`).
- Bộ đánh giá tự động **RAGAS** bắt buộc sử dụng **OpenAI** (`OPENAI_JUDGE_MODEL`) làm LLM-as-a-Judge độc lập nhằm tránh thiên lệch tự chấm điểm (self-preference bias).
