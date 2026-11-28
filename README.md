# Hệ thống Hỏi Đáp Quy Chế ICTU sử dụng Multi-Agent Adaptive Graph RAG kết hợp Kiểm Chứng Giả Thuyết

[![CI — Lint & Unit Tests](https://github.com/quocdoanhdang2-sketch/ictu-adaptive-graphrag/actions/workflows/ci.yml/badge.svg)](https://github.com/quocdoanhdang2-sketch/ictu-adaptive-graphrag/actions/workflows/ci.yml)

Hệ thống trợ lý tra cứu và lập luận quy chế đào tạo, công tác học sinh – sinh viên của **Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU — Đại học Thái Nguyên)**, xây dựng trên nền tảng **Neo4j 5.x hợp nhất (Vector + BM25 + Knowledge Graph)** và **LangGraph Multi-Agent StateGraph** với vòng lặp **Kiểm chứng Giả thuyết (Hypothesis Verification)**.

---

## Kiến trúc hệ thống

```mermaid
flowchart LR
    U["Sinh viên / Cán bộ ICTU"] --> UI["Chainlit UI / FastAPI (/api/chat)"]
    UI --> R["1. Router Agent\n(Khử đại từ & Chọn chiến lược)"]

    R -- "DIRECT" --> OUT["Final Answer + Citations"]
    R -- "HYBRID / GRAPH / DEEP" --> RET["2. Retrieval Agent\n(6 Runtime Skills)"]

    subgraph NEO4J["Unified Neo4j 5.26 (APOC)"]
        V["Vector Index (768d Cosine)"]
        B["BM25 Full-Text Index"]
        G["Structural + Semantic KG\n(CHUA, THAM_CHIEU, CO_NGOAI_LE, SUA_DOI_BO_SUNG)"]
    end

    RET <--> NEO4J
    RET --> HYP["3. Hypothesis Agent\n(Lập luận & tách Claims)"]
    HYP --> VER["4. Verification Agent\n(Claim Grounding + Tính toán học vụ)"]

    VER -- "FAIL & retry_count < 2\n(refinement_queries)" --> RET
    VER -- "PASS / Honest Fallback" --> OUT
```

### Điểm nổi bật về kỹ thuật
- **Unified Neo4j 5.x Stack**: Không dùng Vector DB rời; toàn bộ Vector Index (`khoan_vector_index`), Full-Text BM25 (`khoan_fulltext_index`), và Đồ thị Tri thức (`VanBan → Chuong → Dieu → Khoan` + 5 lớp thực thể ngữ nghĩa) tập trung trong Neo4j 5.26.
- **Vietnamese Legal Parsing**: Chuẩn hóa Unicode NFC, tách chặt theo phân cấp `Chương → Điều → Khoản → Điểm`, bảo toàn bảng biểu Markdown và tự động trích xuất tham chiếu chéo (`THAM_CHIEU`, `SUA_DOI_BO_SUNG`).
- **Bounded Hypothesis Verification**: Vòng lặp `verifier → retriever` có trần cứng `max_retries = 2` kèm chính sách **Honest Fallback** chống ảo giác (hallucination).
- **Independent Benchmark**: Đánh giá 5 chế độ Ablation Study bằng **RAGAS** với **OpenAI (`gpt-4o-mini`)** làm LLM-as-a-Judge độc lập.

---

## Cài đặt & Khởi chạy nhanh (3 lệnh)

```bash
# 1. Khởi tạo môi trường Python 3.11 & cài thư viện
uv sync && cp .env.example .env  # Sau đó điền GOOGLE_API_KEY & OPENAI_API_KEY vào .env

# 2. Khởi chạy Neo4j 5.26 (Docker)
docker compose up -d neo4j

# 3. Bật giao diện demo Chainlit (hoặc FastAPI: uv run uvicorn src.app.api:app --reload)
uv run chainlit run src/app/ui_chainlit.py -w
```

### Chạy Pipeline Dữ liệu & Đánh giá Ablation Study
```bash
# Giai đoạn 1: Crawl -> Parse/OCR -> Legal Chunking
uv run python -m src.crawler.crawl_ictu --limit 10
uv run python -m src.ingestion.parse_docs
uv run python -m src.ingestion.legal_chunker

# Giai đoạn 2: Nạp Đồ thị Tri thức 3 pha lên Neo4j (có checkpoint)
uv run python -m src.ingestion.kg_builder

# Giai đoạn 4: Sinh tập đánh giá -> Chạy RAGAS Ablation -> Vẽ biểu đồ
uv run python -m src.evaluation.generate_eval_seed --count 40
uv run python -m src.evaluation.run_ablation
uv run python -m src.evaluation.plot_results
```

---

## Kết quả Thực nghiệm Ablation Study

> *Cập nhật tự động bằng `uv run python -m src.evaluation.sync_readme` từ `results/kg_stats.json`, `results/ablation_results.csv` và `results/wilcoxon_tests.json`.*

<!-- RESULTS_START -->
### Quy mô Đồ thị Tri thức ICTU (Neo4j 5.26)

- **Tổng nút:** `3051` (`VanBan`: 45, `Chuong`: 111, `Dieu`: 658, `Khoan`: 2161, `SemanticEntity`: 76 — `DoiTuong`: 29, `DieuKien`: 19, `QuyenLoi_NghiaVu`: 28, `CheTai`: 0, `NgoaiLe`: 0)
- **Tổng cạnh:** `3238` (`CHUA`: 2998, `THAM_CHIEU`: 157, `SUA_DOI_BO_SUNG`: 1, `AP_DUNG_CHO`: 34, `YEU_CAU_DIEU_KIEN`: 20, `DAN_DEN_KET_QUA`: 28, `CO_NGOAI_LE`: 0)

### Bảng Kết Quả Ablation Study (Judge: OpenAI `gpt-4o-mini`)

| Cấu hình (`ablation_mode`) | Faithfulness | Answer Correctness | Context Precision | Context Recall | Avg. Latency (s) | Avg. Tokens |
|---|---:|---:|---:|---:|---:|---:|
| `naive_rag` (Vector Only) | *(pending)* | *(pending)* | *(pending)* | *(pending)* | *(pending)* | *(pending)* |
| `static_graph` (Static GraphRAG) | *(pending)* | *(pending)* | *(pending)* | *(pending)* | *(pending)* | *(pending)* |
| `adaptive_only` (No Graph) | *(pending)* | *(pending)* | *(pending)* | *(pending)* | *(pending)* | *(pending)* |
| `adaptive_graph_no_verify` | *(pending)* | *(pending)* | *(pending)* | *(pending)* | *(pending)* | *(pending)* |
| **`full_system` (Ours)** | *(pending)* | *(pending)* | *(pending)* | *(pending)* | *(pending)* | *(pending)* |
<!-- RESULTS_END -->

Biểu đồ so sánh và đường biên Pareto được lưu tự động tại `results/figures/ablation_quality_bars.png` và `results/figures/pareto_correctness_vs_cost.png`.
