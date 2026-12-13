# PROJECT MASTER CONTEXT — ICTU ADAPTIVE MULTI-AGENT GRAPHRAG

> **Mục đích tệp này:** Cung cấp toàn bộ ngữ cảnh chuẩn xác, kiến trúc tổng thể (không cắt xén), hiện trạng thực nghiệm thật, lộ trình hoàn thiện và **quy trình Runtime Debug thực tế** cho **Antigravity CLI (`agy`)** trên cả môi trường **Windows Local (`D:\Projects\ictu-adaptive-graphrag`)** lẫn **Google Colab Pro**. Mọi tác vụ lập trình, kiểm lỗi, huấn luyện, đánh giá và viết báo cáo đều phải tuân thủ nghiêm ngặt tài liệu này.

---

## 1. Thông tin Dự án & Mục tiêu Nghiên cứu

* **Tên đề tài chính thức:** *Nghiên cứu phát triển mô hình RAG đồ thị đa tác tử thích ứng, nhận thức ngữ cảnh, kết hợp cơ chế hình thành và kiểm chứng giả thuyết cho hệ thống hỏi đáp tiếng Việt* (Thực nghiệm trên hệ thống văn bản quy chế **Trường Đại học Công nghệ Thông tin và Truyền thông — ICTU, Đại học Thái Nguyên**).
* **Định hướng cốt lõi (Hệ thống hợp nhất hoàn chỉnh):** Gộp trọn vẹn nghiên cứu cơ bản (Adaptive Multi-Agent + Hypothesis Verification + SLM Distillation) và bài toán ứng dụng thực tế (Graph RAG quy chế đại học phân cấp 3 tầng Bộ GD&ĐT $\rightarrow$ ĐHTN $\rightarrow$ ICTU) thành một nền tảng end-to-end.
* **Kho mã nguồn GitHub:** `https://github.com/quocdoanhdang2-sketch/ictu-adaptive-graphrag`
* **Nhóm thực hiện (2 người — KHMT K23A, ICTU):**
  * **Đặng Quốc Doanh** (`@quocdoanhdang2-sketch`): Kiến trúc hệ thống, Crawler/OCR/KG Builder 3 pha, Neo4j Hybrid Index, LangGraph 4 Agents, Runtime Skills lõi, tối ưu độ trễ, huấn luyện Tuyến 1–2 (Router & SLM-DPO), FastAPI/Docker.
  * **Ngô Quang Minh** (`@dtc245160017-arch`): Kiểm toán đồ thị (`kg_audit`), đối chiếu quy chế lõi (QĐ 488/580/112/1117), tập Gold & Cohen's Kappa, Agent Harness, thực nghiệm Ablation/Multi-Judge/Human Eval, phân tích lỗi & UI/Beta User Study.
  * *(Cả hai có quyền Write, cùng review chung, tuyệt đối không ghi email/Gmail cá nhân trong repo).*
* **Chiến lược thực thi:** **70% Hướng A (Công bố Khoa học / Khóa luận)** + **30% Hướng B (Web Production tinh gọn)**.

---

## 2. Khung Kiến trúc Tổng thể 5 Tầng (Khớp 100% Tên Đề tài — Không Cắt Xén)

Mỗi cụm từ trong tên đề tài ánh xạ trực tiếp 1–1 sang thuật toán và mô-đun có thể bật/tắt độc lập trong **Ablation Study 5 chế độ** (`naive_rag`, `static_graph`, `adaptive_only`, `adaptive_graph_no_verify`, `full_system`):

| Thành phần trong tên đề tài | Bài toán khoa học giải quyết | Cơ chế triển khai trong hệ thống ICTU | Mô-đun / Kỹ năng tương ứng |
| :--- | :--- | :--- | :--- |
| **RAG đồ thị (Graph RAG)** | Văn bản pháp quy có cấu trúc phân cấp và tham chiếu chéo dày đặc; Vector Search phẳng dễ đứt ngữ cảnh và bỏ sót điều khoản liên quan. | Neo4j 5.26 hợp nhất 3 chỉ mục (`khoan_vector_index` 768d Cosine + `khoan_fulltext_index` BM25 + Knowledge Graph); Ontology 2 tầng: cấu trúc (`VanBan → Chuong → Dieu → Khoan`) và 5 lớp ngữ nghĩa (`DoiTuong`, `DieuKien`, `QuyenLoi_NghiaVu`, `CheTai`, `NgoaiLe`) nối qua 7 loại cạnh (`CHUA`, `THAM_CHIEU`, `CO_NGOAI_LE`, `SUA_DOI_BO_SUNG`, `AP_DUNG_CHO`, `YEU_CAU_DIEU_KIEN`, `DAN_DEN_KET_QUA`); phân cụm cộng đồng toàn cục (25 cụm). | `legal_chunker.py`, `kg_builder.py`, `entity_resolver.py`, `community_graph.py`, `table_to_sql.py` |
| **Đa tác tử thích ứng (Adaptive Multi-Agent)** | Graph RAG cố định quá chậm và tốn token cho câu tra cứu đơn giản; RAG đơn giản lại yếu ở câu suy luận đa bước. | LangGraph Cyclic StateGraph 4 tác tử (`Router → Retriever → Hypothesis → Verifier`) tự chọn 1 trong 4 nhánh chiến lược (`DIRECT`, `HYBRID_SEARCH`, `GRAPH_TRAVERSAL`, `DEEP_HYPOTHESIS`) kết hợp Confidence-Cascaded Router cục bộ. | `router_agent.py`, `retrieval_agent.py`, `workflow.py`, `local_router_trainer.py` |
| **Nhận thức ngữ cảnh (Context-Aware)** | Câu hỏi sinh viên thường ngắn, chứa đại từ (*"quy định đó"*, *"hệ của em"*) và kết quả phụ thuộc hệ đào tạo (Đại trà vs Cơ chế đặc thù), khóa học và thời điểm hiệu lực. | Khử đại từ dựa trên tối đa 4 lượt `chat_history` gần nhất + tiêm `user_profile` (`program_type`, `cohort`, `student_year`) thành `context_filters` để ưu tiên văn bản và kiểm tra xung đột hiệu lực song thời gian (`valid_from` / `valid_to` / `tx_time`). | `router_agent.py`, `temporal_conflict_checker.py`, `multi_tenant.py` |
| **Hình thành & kiểm chứng giả thuyết (Hypothesis & Verification)** | LLM dễ bỏ qua ngoại lệ, tính sai ngưỡng GPA/tín chỉ hoặc tự suy diễn khi thiếu văn bản. | Hypothesis Agent tách câu trả lời nháp (`initial_hypothesis_answer`) thành mệnh đề nguyên tử (`claims`) kèm trích dẫn và tự sinh giả thuyết phản biện (`counter_checks`); Verification Agent kiểm chứng song song bằng đối chiếu trích dẫn (`claim_grounding_skill`) và bộ giải ràng buộc tất định (`symbolic_verifier_skill`), kích hoạt vòng tự sửa có trần cứng (`max_retries = 2`) hoặc **Honest Fallback** khi thiếu căn cứ. | `hypothesis_agent.py`, `verification_agent.py`, `claim_grounding_skill.py`, `academic_calculator_skill.py`, `symbolic_verifier_skill.py` |

### 2.1. Sơ đồ Kiến trúc 5 Tầng (v3.0 Platform)

```mermaid
flowchart TB
    subgraph L1["Tầng 1: Thu thập & Tiền xử lý Pháp quy Tiếng Việt"]
        C1["Crawl4AI + Lọc quy phạm + SHA-256 Dedup"]
        C2["Docling (DOCX/PDF) + Gemini Vision OCR (Scan/Bảng)"]
        C3["Legal Chunker (Unicode NFC: Chương → Điều → Khoản → Điểm)\n+ Regex THAM_CHIEU, SUA_DOI_BO_SUNG + Bi-Temporal"]
        C1 --> C2 --> C3
    end

    subgraph L2["Tầng 2: Kho Tri thức Hợp nhất Neo4j 5.26 + SQLite"]
        N1["Vector Index (khoan_vector_index, 768d Cosine)"]
        N2["Full-Text BM25 Index (khoan_fulltext_index)"]
        N3["Ontology 2 tầng (Structural + 5 Semantic Entities)\n& 7 loại cạnh (CHUA, THAM_CHIEU, CO_NGOAI_LE, SUA_DOI_BO_SUNG...)"]
        N4["SQLite Structured Tables (285 bảng) + 25 Communities"]
    end

    C3 -->|"KG Builder 3 Pha + Entity Resolution"| L2

    subgraph L3["Tầng 3: Điều phối Đa tác tử LangGraph (4 Agents + 9 Skills)"]
        U["Query + Chat History (4 lượt) + User Profile (Hệ/Khóa)"]
        A1["1. Context-Aware Adaptive Router\n(LinearSVC / PhoBERT-v2 Cascade + LLM Fallback)\n→ 4 nhánh: DIRECT | HYBRID | GRAPH | DEEP"]
        A2["2. Adaptive Retrieval Agent\n(Exact Lookup, Hybrid RRF k=60, 2-hop Graph, Temporal,\nStructured Table, Community, Rerank, ICTU Calculator)"]
        A3["3. Hypothesis & Counter-Hypothesis Agent\n(Lập luận nháp + Claims + Counter-Checks ngoại lệ)"]
        A4["4. Neuro-Symbolic Verification Agent\n(Claim Grounding + Symbolic Constraint Verifier + Confidence)"]

        U --> A1
        A1 -- "DIRECT" --> OUT["Final Answer + Citations + Subgraph + Confidence"]
        A1 -- "HYBRID / GRAPH / DEEP" --> A2
        A2 <-->|"Read-Only Audited Cypher (LIMIT <= 20)"| L2
        A2 --> A3 --> A4
        A4 -- "FAIL & retry_count < 2" --> A2
        A4 -- "PASS / Honest Fallback" --> OUT
    end

    subgraph L4["Tầng 4: Kiểm định Đa tầng & Huấn luyện"]
        H1["Agent Harness (6 bất biến) + Adversarial Tests + 4-5 Quality Gates"]
        H2["Ablation Study (5 chế độ) + Multi-Judge + Wilcoxon + Bootstrap CI"]
        H3["Colab Pro Training: Tuyến 1 (Router) + Tuyến 2 (SLM QLoRA+DPO)"]
    end

    subgraph L5["Tầng 5: Ứng dụng & Vận hành"]
        S1["FastAPI (/api/chat, /api/chat/stream SSE, /api/advise, /api/analytics)"]
        S2["Chainlit UI (Demo) → Frontend React+TS+Vite (Production tinh gọn)"]
        S3["Semantic/Demo Cache + Escalations/Verified FAQ + Backup/Restore Neo4j"]
    end

    OUT --> L5
    L3 -.->|"Telemetry"| L4
```

### 2.2. Hệ thống 9 Runtime Skills hiện có & 2 Nâng cấp Trọng tâm

* **9 Runtime Skills trong `src/agent_skills/`:**
  1. `hybrid_search_skill`: Vector Cosine + BM25 trên Neo4j hợp nhất bằng RRF ($k=60$).
  2. `exact_clause_lookup_skill`: Tra cứu trực tiếp theo số Điều/Khoản/Quyết định.
  3. `cross_reference_expander`: Mở rộng đồ thị 2-hop dọc `THAM_CHIEU` và các cạnh ngữ nghĩa (`CO_NGOAI_LE`, `YEU_CAU_DIEU_KIEN`, `DAN_DEN_KET_QUA`, `AP_DUNG_CHO`).
  4. `temporal_conflict_checker`: Kiểm tra hiệu lực song thời gian (`valid_from`, `valid_to`, `tx_time`) và cạnh `SUA_DOI_BO_SUNG`.
  5. `rerank_skill`: Xếp hạng lại ứng viên kết hợp `context_filters` từ `user_profile`.
  6. `structured_table_skill`: Truy vấn SQLite (`structured_tables.sqlite` — 285 bảng, an toàn đa luồng) cho học phí, thang điểm, định mức.
  7. `academic_calculator_skill`: Tính toán tất định bằng Python (GPA/CPA hệ $10 \leftrightarrow 4$, ĐRL QĐ 112, học bổng QĐ 488, cảnh báo/buộc thôi học QĐ 580 & QĐ 1117).
  8. `symbolic_verifier_skill`: Kiểm chứng ràng buộc toán học tất định song song trong Verification Agent.
  9. `claim_grounding_skill`: Đối chiếu từng mệnh đề (`SUPPORTED`, `CONTRADICTED`, `MISSING_EVIDENCE`) tính `confidence_score`.
* **2 Nâng cấp lõi ưu tiên số 1 cần triển khai để vá nút thắt RAGAS & Độ trễ:**
  1. **Context Pruning / Compression (Top-4 Core Chunks):** Lọc nén các đoạn mở rộng 2-hop chỉ giữ Top-4 đoạn cốt lõi (+ tối đa 2 nút ngoại lệ trực tiếp) trước khi đưa vào `Hypothesis Agent` để chấm dứt tình trạng loãng ngữ cảnh và kéo `Context Precision` tăng mạnh.
  2. **Selective Verification:** Nhánh `HYBRID_SEARCH` đơn giản chỉ chạy kiểm chứng trích dẫn xác định (~0 ms LLM); chỉ bật LLM Verifier + vòng retry cho `GRAPH_TRAVERSAL` và `DEEP_HYPOTHESIS`.

---

## 3. Hiện trạng Đã Làm Được & Số liệu Thực nghiệm Thật (Đã Xác Minh)

### 3.1. Nền tảng Mã nguồn v3.0 (5 Trục) & Kiểm định Phần mềm
* **5 Trục v3.0 đã triển khai trên nhánh `feat/v3-five-axes-platform` / `main`:**
  * *Trục 1:* Confidence-Cascaded Router, Community GraphRAG (25 cụm trong `communities.json`), Neuro-Symbolic Legal Verifier, Bi-Temporal Clause-Level KG, DPO Dataset Exporter (`dpo_exporter.py`).
  * *Trục 2:* Table-to-SQL (`structured_tables.sqlite` — 285 bảng), Multi-Tenant 3 tầng (`NATIONAL_MOET → REGIONAL_TNU → UNIVERSITY_ICTU`), Incremental Sync theo SHA-256.
  * *Trục 3:* SIS Adapter (`/api/advise`), Omnichannel Webhooks (Zalo/Telegram/Voice), Human-in-the-Loop Escalation & Verified FAQ.
  * *Trục 4:* Hot-Swappable LLM Provider (`LLM_PROVIDER=gemini|openai_compat|ollama`), Semantic Cache SQLite, Speculative Parallel Retrieval, OpenTelemetry Analytics (`/api/analytics`).
  * *Trục 5:* Open Dataset Packager (`exports/ictu_multihop_legalqa/` — 180 câu ẩn danh PII, chia 125/25/30), Domain-Agnostic Transfer (`ACTIVE_DOMAIN=ictu|labor_law_template`).
* **Quality Gates (4/4 PASS):** `ruff` (0 lỗi), `mypy src/` (0 lỗi trên 58 tệp), `bandit -ll` (0 Medium/High trên 10.729 LOC), `pytest` (73 tests PASS) + **Agent Harness 6/6 bất biến PASS** (chặn 8/8 Cypher Injection, trần `max_retries = 2`).

### 3.2. Kho Tri thức & Tập Dữ liệu Gold
* **Neo4j 5.26 Knowledge Graph:** 52 văn bản quy chế ICTU/ĐHTN/BGDĐT, **4.351 nút** (`2.431 Khoan`, `977 SemanticEntity`), **4.988 cạnh** (`186 THAM_CHIEU`, `40 CO_NGOAI_LE`, `3 SUA_DOI_BO_SUNG`), **0% thiếu embedding 768d**, 9/9 index ONLINE.
* **Tập chuẩn Gold (`ictu_qa_gold.jsonl`):** **180 câu** chia đều 5 nhóm (36 câu/nhóm: `simple_lookup`, `cross_reference`, `multi_condition_calc`, `exception_temporal`, `multi_turn_context`), duyệt chéo 2 tác giả đạt **Cohen's $\kappa = 0.9531$**.
* **Bộ chia chống rò rỉ (`exports/ictu_multihop_legalqa/`):** `train.jsonl` (125), `validation.jsonl` (25 — lưu ý `DIRECT: 0`), `test.jsonl` (30).

### 3.3. Kết quả Huấn luyện Tuyến 1 & Tuyến 2 (Trên Google Colab Pro)
* **Tuyến 1 — Adaptive Router (Hoàn tất trên Tesla T4, Zero Data Leakage — chỉ dùng `question` chuẩn hóa NFC):**

| Chỉ số (Hold-out $n=30$, Val $n=25$) | `LinearSVC` (TF-IDF) | `PhoBERT-v2` (T4 fp16, Epoch 12/15) | Ý nghĩa khoa học |
| :--- | :---: | :---: | :--- |
| **Hold-out Accuracy** | **90,00%** (27/30) | 86,67% (26/30) | Chênh đúng 1 mẫu trên tập nhỏ ($n_{\text{train}}=125$). |
| **Hold-out Macro-F1** | **0,8597** | 0,8438 | Đều đạt `1,0000` ở `DIRECT`; cùng nghẽn ở `HYBRID_SEARCH` (`F1=0,5714`). |
| **Val Cascade @ 100% Local Acc** | 24,0% (`thr=0,90`) | **80,0% (`thr=0,85`)** | `PhoBERT-v2` vượt trội **+56,0% coverage** nhờ hiệu chỉnh xác suất tốt hơn. |
| **Độ trễ CPU (bs=1)** | **4,55 ms** | 175,21 ms (P95: 291,13 ms) | `LinearSVC` nhanh hơn **38,5 lần** trên CPU. |
| **Độ trễ GPU T4 (bs=1, fp16)** | — | **13,67 ms** (P95: 17,93 ms) | Rất thực tế cho production có GPU. |
| **Lưu trữ Drive** | `< 1 MB` | `517 MB` | `/MyDrive/ictu-graphrag-train/models/phobert_router/` |

* **Tuyến 2 — SLM QLoRA + DPO (`Qwen/Qwen2.5-7B-Instruct` — Đang chạy vòng 1 trên GPU NVIDIA L4 24GB, `bf16=True`):**
  * Kiểm toán 153 cặp gốc (`data/dpo/ictu_dpo_pairs.jsonl`): 0 lỗi/trùng/fallback, độ dài max `1.228 token` (0% cắt cụt ở `max_length=1536`), tỷ lệ trích dẫn chuẩn `[...Điều...]` ở `chosen` là **95,42%** vs **3,27%** ở `rejected`.
  * Đã lọc theo ngưỡng Anti-Length-Bias `<= 2.5` giữ lại **111 cặp sạch (94 train / 17 val)**, đang huấn luyện `train_dpo_l4.py` (3 epochs) và đối chứng trực tiếp **Base 7B vs DPO 7B**.

### 3.4. Hiện trạng Ablation Study 900 câu & Các Nút Thắt Đang Xử Lý
* **Ablation Study 5 chế độ (900 lượt chạy):** Đã chạy xong **900/900 câu trả lời** (892/900 câu chấm RAGAS tạm bằng Gemini Judge).
* **Nút thắt 1 (Độ trễ):** `full_system` đang mất **24,78 s / câu** (`12.531 tokens`) do chuỗi gọi LLM tuần tự (Router + LLM Reranker + Hypothesis + Verifier Pro + Retry). **Mục tiêu:** kéo xuống **`< 6–8 s`**.
* **Nút thắt 2 (Điểm RAGAS & Thiên lệch Judge):** `Citation Grounding` đạt **98,28%**, nhưng `Faithfulness = 0,457` và `Context Precision = 0,240` (nghi do 10 chunks 2-hop gây loãng và câu trả lời quá dài). Cần **runtime debug thực tế trên log 900 câu** để xác định nguyên nhân gốc, vá bằng Context Pruning + Selective Verification, rồi chấm lại bằng **Multi-Judge độc lập (OpenAI/Claude + Gemini)**.
* **Nút thắt 3 (Cạnh `SUA_DOI_BO_SUNG`):** Mới có 3 cạnh trên Neo4j — cần chuẩn hóa so khớp số hiệu Quyết định để khai thác trọn vẹn bài toán quy định cũ/mới.

---

## 4. Kế hoạch & Lộ trình Hoàn thiện Dự án (4 Sprint)

| Sprint | Hướng A — Nghiên cứu & Số liệu (70%) | Hướng B — Kỹ thuật & Sản phẩm (30%) | Exit Gate (Đầu ra bắt buộc) |
| :--- | :--- | :--- | :--- |
| **Sprint 1 (Hiện tại)** | 1. Thu hoạch kết quả Tuyến 2 (`dpo_training_report.json`) từ Colab L4 về repo.<br>2. **Runtime Debug thực tế** log 900 câu Ablation (tìm nguyên nhân gốc `Faithfulness=0,457`, `Context Precision=0,240`, `Latency=24,78s`). | 1. Triển khai **Context Pruning (Top-4)** & **Selective Verification**.<br>2. Chuẩn hóa regex tăng cạnh `SUA_DOI_BO_SUNG` trong `kg_builder.py`. | Độ trễ `full_system < 8s`, báo cáo nguyên nhân gốc từ runtime thật, đồng bộ script & kết quả Tuyến 1–2 vào repo. |
| **Sprint 2** | 1. Chạy lại Ablation 5 chế độ (tắt cache) bằng **Multi-Judge độc lập** + Wilcoxon + Bootstrap 95% CI.<br>2. Mở rộng tập Gold lên 300+ câu (bơm mạnh `HYBRID_SEARCH` & `DIRECT`), chấm chéo Cohen's $\kappa \ge 0.85$. | Xây dựng **Gate 5 (Semantic Regression Canary — 30 câu lõi)** tích hợp vào CI để chặn tụt Citation Grounding / tăng P95 Latency. | Bảng `ablation_table.tex` mới, 4 biểu đồ 300 DPI, `case_studies.md`, `error_analysis.md`. |
| **Sprint 3** | 1. Sinh 400–500 cặp DPO sạch từ pipeline đã vá Context Pruning; chạy đối chứng **Base 7B vs SFT 7B vs DPO 7B vs Cloud LLM** trên L4.<br>2. Chạy **Blind Human Evaluation** (60–100 câu) + tương quan Spearman. | Hoàn thiện `POST /api/chat/stream` (SSE Streaming 4 tác tử) và `docker-compose.yml` + script backup/restore Neo4j `< 1 phút`. | Bảng so sánh 4 mốc SLM-DPO, tương quan Spearman Human-vs-Judge, API Streaming ổn định. |
| **Sprint 4** | Viết hoàn chỉnh Báo cáo 5 Chương / Bài báo khoa học (SOICT/KSE/RIVF) bám sát Bảng Ranh giới Trung thực Khoa học. | Hoàn thiện Explainable UI (Chainlit / React+TS+Vite tinh gọn), chạy Beta User Study với 20–30 sinh viên ICTU, gắn tag `v3.0-final`. | Báo cáo hoàn chỉnh, slide + kịch bản demo 5 phút, CI xanh 100%. |

---

## 5. Chỉ thị Thực thi cho Antigravity CLI (`agy`) — Đọc Code Bằng Skills/MCP/Harness & Runtime Debug Thực Tế

> **QUY TẮC BẮT BUỘC KHI LÀM VIỆC TRÊN REPO:**
> 1. **Không cắt xén, không tự ý thay đổi kiến trúc báo cáo** đã chốt ở Mục 2.
> 2. **Tận dụng tối đa công cụ có sẵn:** Đọc toàn bộ Dev Skills trong `.agent/skills/` (`vn-legal-parser`, `neo4j-cypher-auditor`, `langgraph-debugger`, `ragas-benchmark`), dùng **MCP** (nếu đã cấu hình trong môi trường) và **Agent Harness (`src/harness/agent_harness.py`)** để rà soát mã nguồn nhanh và chính xác.
> 3. **Runtime Debug thực tế — Cấm dựa vào unit test/mock tự viết:** Mọi kết luận về lỗi thuật toán, độ trễ, điểm `Faithfulness`/`Context Precision` hay hành vi truy xuất đều **bắt buộc phải chạy kiểm chứng trực tiếp trên hệ thống thật** (Neo4j đang chạy, log thật trong `results/checkpoints/*.jsonl`, truy vấn live qua `workflow.py` / `agent_harness --live`), **tuyệt đối không** viết mock test rồi tự kết luận hệ thống đã đúng.

### Prompt chuẩn để giao việc cho Antigravity CLI (`agy`) ngay sau khi xong Tuyến 2:

```text
Đọc toàn bộ tệp `PROJECT_MASTER_CONTEXT.md` và giữ nguyên 100% kiến trúc báo cáo (không cắt xén hay tự ý đổi cấu trúc).

Hãy áp dụng các Dev Skills trong `.agent/skills/`, công cụ MCP (nếu có sẵn trong phiên) và `src/harness/agent_harness.py` để thực hiện kiểm tra & **Runtime Debug thực tế** (KHÔNG dựa vào unit test hay dữ liệu mock do bạn tự viết):

1. Đọc lại cấu trúc thuật toán thực tế của repo (`src/agents/`, `src/agent_skills/`, `src/graph/`, `src/evaluation/`):
   - Đối chiếu 1-1 với Mục 2 của `PROJECT_MASTER_CONTEXT.md`, báo cáo chính xác những gì đã có trong code thật, những điểm nào chưa khớp hoặc đang bị lệch giữa thiết kế và triển khai.

2. Runtime Debug thực tế trên log 900 câu Ablation (`results/checkpoints/*.jsonl`) & Neo4j thật:
   - Phân tích trực tiếp các bản ghi điểm thấp nhất của `full_system` trong `results/checkpoints/full_system.jsonl` để chỉ rõ nguyên nhân gốc khiến `Faithfulness = 0,457`, `Context Precision = 0,240`, và `Latency = 24,78s` (bóc tách thời gian thực tế theo từng node trong `latency_by_node` và số lượng chunk/token thực tế đẩy vào Hypothesis Agent).
   - Chạy `uv run python -m src.harness.agent_harness --live` (và gọi trực tiếp 3–5 câu hỏi thật qua `src/agents/workflow.py` trên Neo4j live, tắt cache) để bắt tận tay hành vi runtime của `cross_reference_expander`, `rerank_skill`, `hypothesis_agent` và `verification_agent`.

3. Báo cáo kết quả Runtime Debug thực tế kèm kế hoạch vá chính xác 2 nâng cấp trọng tâm (**Context Pruning Top-4** và **Selective Verification**) trước khi sửa code.
```