# Hệ thống Hỏi Đáp Quy Chế ICTU sử dụng Multi-Agent Adaptive Graph RAG kết hợp Kiểm Chứng Giả Thuyết

[![CI — Quality Gates](https://github.com/quocdoanhdang2-sketch/ictu-adaptive-graphrag/actions/workflows/ci.yml/badge.svg)](https://github.com/quocdoanhdang2-sketch/ictu-adaptive-graphrag/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Ruff](https://img.shields.io/badge/Linter-Ruff-D7FF64?logo=ruff&logoColor=black)
![Pytest](https://img.shields.io/badge/Tests-Pytest-0A9EDC?logo=pytest&logoColor=white)
![Neo4j 5.26](https://img.shields.io/badge/Graph%20DB-Neo4j%205.26-008CC1?logo=neo4j&logoColor=white)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

Hệ thống trợ lý tra cứu và lập luận quy chế đào tạo, công tác học sinh – sinh viên của **Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU — Đại học Thái Nguyên)**, xây dựng trên nền tảng **Neo4j 5.x hợp nhất (Vector + BM25 + Knowledge Graph)** và **LangGraph Multi-Agent StateGraph** với vòng lặp **Kiểm chứng Giả thuyết (Hypothesis Verification)**.

---

## Kiến trúc hệ thống

```mermaid
flowchart LR
    U["Sinh viên / Cán bộ ICTU"] --> UI["Chainlit UI / FastAPI (/api/chat)"]
    UI --> R["1. Router Agent\n(Khử đại từ & Chọn chiến lược)"]

    R -- "DIRECT" --> OUT["Final Answer + Citations"]
    R -- "HYBRID / GRAPH / DEEP" --> RET["2. Retrieval Agent\n(7 Runtime Skills)"]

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
- **Automated Benchmark**: Đánh giá 5 chế độ Ablation Study bằng **RAGAS** với **Google Gemini** làm LLM-as-a-Judge.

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

- **Tổng nút:** `4376` (`VanBan`: 77, `Chuong`: 133, `Dieu`: 758, `Khoan`: 2431, `SemanticEntity`: 977 — `DoiTuong`: 184, `DieuKien`: 313, `QuyenLoi_NghiaVu`: 392, `CheTai`: 50, `NgoaiLe`: 38)
- **Tổng cạnh:** `5018` (`CHUA`: 3403, `THAM_CHIEU`: 186, `SUA_DOI_BO_SUNG`: 33, `AP_DUNG_CHO`: 486, `YEU_CAU_DIEU_KIEN`: 362, `DAN_DEN_KET_QUA`: 508, `CO_NGOAI_LE`: 40)

### Bảng Kết Quả Ablation Study (Judge: Google Gemini)

| Cấu hình (`ablation_mode`) | Faithfulness | Answer Correctness | Context Precision | Context Recall | Avg. Latency (s) | Avg. Tokens |
|---|---:|---:|---:|---:|---:|---:|
| `naive_rag` (Vector Only) | 0.531 | 0.570 | 0.575 | 0.670 | 7.35 | 1,992 |
| `static_graph` (Static GraphRAG) | 0.548 | 0.573 | 0.535 | 0.579 | 8.32 | 4,419 |
| `adaptive_only` (No Graph) | 0.573 | 0.566 | 0.563 | 0.609 | 18.61 | 3,298 |
| `adaptive_graph_no_verify` | 0.572 | 0.608 | 0.617 | 0.635 | 39.84 | 5,100 |
| **`full_system` (Ours)** | 0.609 | 0.570 | 0.607 | 0.648 | 51.47 | 9,680 |

### Kiểm định ý nghĩa thống kê (Wilcoxon Signed-Rank Test)

| So sánh | Chỉ số | Statistic | p-value | Mean Diff | Ý nghĩa (p < 0.05) |
|---|---|---:|---:|---:|---|
| `full_system_vs_naive_rag` | `faithfulness` | 4029.5 | 0.02414 | 0.0652 | Có (p < 0.05) |
| `full_system_vs_naive_rag` | `answer_correctness` | 6109.5 | 0.185577 | -0.0209 | Chưa đủ bằng chứng |
| `full_system_vs_static_graph` | `faithfulness` | 4645.5 | 0.37993 | 0.0324 | Chưa đủ bằng chứng |
| `full_system_vs_static_graph` | `answer_correctness` | 6320.5 | 0.325331 | -0.0191 | Chưa đủ bằng chứng |
<!-- RESULTS_END -->

Biểu đồ so sánh và đường biên Pareto được lưu tự động tại `results/figures/ablation_quality_bars.png` và `results/figures/pareto_correctness_vs_cost.png`.

---

## Platform Capabilities v3.0 — 5 Future Axes

Phiên bản mở rộng v3.0 nâng cấp hệ thống lõi thành nền tảng pháp lý – học vụ đa kênh, đa trường và sẵn sàng vận hành thực tế:

- **Trục 1 — Thuật toán Lõi (Core Algorithms):**
  - *Confidence-Cascaded Router* (`src/agents/router_agent.py`, `src/agents/local_router_trainer.py`): định tuyến cục bộ ~4.5ms/0 token ở chế độ `ROUTER_MODE=hybrid`, chỉ fallback lên LLM khi độ tự tin `< 0.60`.
  - *Global-to-Local Community GraphRAG* (`src/graph/community_graph.py`): phân cụm cộng đồng đồ thị bằng NetworkX phục vụ truy vấn tổng hợp toàn cục.
  - *Neuro-Symbolic Legal Verifier* (`src/agent_skills/symbolic_verifier_skill.py`): kiểm chứng ràng buộc số học (GPA/CPA, ĐRL, tín chỉ, học phí) song song với Verification Agent.
  - *Bi-Temporal KG* (`valid_from`, `valid_to`, `tx_time` + `as_of_date`) & *DPO/RLVR Self-Improvement Exporter* (`src/evaluation/dpo_exporter.py`, `scripts/train_dpo_trl.py`).
- **Trục 2 — Dữ liệu Cấu trúc, Đa trường & Đồng bộ Liên tục:**
  - *Table-to-SQL Structured Store* (`src/ingestion/table_to_sql.py`, `src/agent_skills/structured_table_skill.py`): chỉ mục hóa bảng biểu quy chế vào SQLite (`data/structured_tables.sqlite`).
  - *Multi-Tenant 3-Tier Hierarchical KG* (`src/graph/multi_tenant.py`): kế thừa 3 tầng `NATIONAL_MOET → REGIONAL_TNU → UNIVERSITY_ICTU` hỗ trợ đa trường Đại học Thái Nguyên (`ictu`, `tnut`, `tueba`, `tnus`, `shared`).
  - *Incremental Sync & Regression Gate* (`src/ingestion/incremental_sync.py`, `.github/workflows/weekly_sync.yml`): đồng bộ vi sai theo SHA-256 kèm tự động rollback nếu tỷ lệ grounded giảm.
- **Trục 3 — Hệ sinh thái Campus (SIS, Đa kênh & Cán bộ):**
  - *Student Portal / SIS Adapter* (`src/integrations/sis_adapter.py`, `POST /api/advise`): tự động đối chiếu bảng điểm cá nhân với ngưỡng tốt nghiệp và cảnh báo học vụ.
  - *Omnichannel Webhook Gateway* (`src/app/webhooks.py`): sẵn sàng kết nối Zalo OA (`/webhooks/zalo`), Telegram (`/webhooks/telegram`) và Voice Chat (`/api/voice/chat`).
  - *Human-in-the-Loop Escalation & Verified FAQ* (`src/app/escalation_store.py`, `/api/escalations`): đẩy câu hỏi thiếu căn cứ sang Phòng Đào tạo ICTU và tự động nạp phản hồi chuẩn vào Verified FAQ.
- **Trục 4 — On-Premise LLM, Semantic Cache & LLMOps:**
  - *Hot-Swappable LLM Provider* (`src/agents/llm_providers.py`, `docker-compose.yml` profile `local-llm`): chuyển nóng giữa Gemini và OpenAI-compatible/vLLM/Ollama qua `LLM_PROVIDER`.
  - *Semantic Cache & Speculative Parallel Retrieval* (`src/app/semantic_cache.py`, `src/agents/retrieval_agent.py`): khớp câu hỏi đồng nghĩa (cosine `>= 0.92`) cô lập theo ngữ cảnh hội thoại và truy xuất song song qua `ThreadPoolExecutor`.
  - *LLMOps Telemetry & Campus Analytics* (`src/ops/telemetry_analytics.py`, `GET /api/analytics`): ghi span chuẩn OpenTelemetry và phát hiện `citation_drift_alert`, P50/P95 latency, chủ đề hỏi nhiều.
- **Trục 5 — Khoa học Mở & Chuyển giao Đa miền:**
  - *Open Dataset Packager* (`src/evaluation/hf_dataset_packager.py`): ẩn danh hóa PII, chia tập stratified và xuất `ICTU-MultiHop-LegalQA` kèm HuggingFace Dataset Card tại `exports/ictu_multihop_legalqa/`.
  - *Domain-Agnostic Transfer Architecture* (`configs/domains/ictu.yaml`, `configs/domains/labor_law_template.yaml`, `src/config/domain_loader.py`): chuyển sang miền pháp lý mới (như Luật Lao động) chỉ bằng biến môi trường `ACTIVE_DOMAIN`.

---

## Nhóm Tác Giả & Phân Công

Dự án do 2 sinh viên lớp **Khoa học máy tính K23A — Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU, Đại học Thái Nguyên)** cùng phát triển (chi tiết xem tại [AUTHORS.md](AUTHORS.md)). Cả hai thành viên đều có quyền **Write**, cùng lên ý tưởng, viết code, tự kiểm tra và gộp code linh hoạt:

- **Đặng Quốc Doanh** ([@quocdoanhdang2-sketch](https://github.com/quocdoanhdang2-sketch)): Kiến trúc hệ thống, Crawler/OCR/KG Builder 3 pha, LangGraph Multi-Agent, FastAPI & Chainlit UI.
- **Ngô Quang Minh** ([@dtc245160017-arch](https://github.com/dtc245160017-arch)): Kiểm toán đồ thị (KG Audit), đối chiếu ngưỡng quy chế ICTU, bộ Benchmark Gold & Cohen's Kappa, Agent Harness, huấn luyện Local Adaptive Router.

## Trích dẫn (Citation)

```bibtex
@misc{dang2026ictugraphrag,
  title  = {Multi-Agent Adaptive GraphRAG with Context-Awareness and Hypothesis Verification for Vietnamese University Regulations},
  author = {Dang, Quoc Doanh and Ngo, Quang Minh},
  year   = {2026},
  school = {University of Information and Communication Technology (ICTU), Thai Nguyen University},
  url    = {https://github.com/quocdoanhdang2-sketch/ictu-adaptive-graphrag}
}
```
